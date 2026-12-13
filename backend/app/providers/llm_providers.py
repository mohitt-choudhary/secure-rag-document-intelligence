import json
import re

import httpx

from app.core.exceptions import ProviderError
from app.providers.base import LLMProvider, call_with_retry

_EXCERPT_BLOCK_RE = re.compile(
    r'<source\s+document_id="([^"]+)"\s+document_name="([^"]+)"\s+page="(\d+)">\s*(.*?)\s*</source>',
    re.DOTALL,
)


class MockLLMProvider(LLMProvider):
    """Deterministic offline LLM provider for testing grounded RAG behavior."""

    def __init__(self, model_name: str = "mock-llm-v1") -> None:
        self.provider_name = "mock"
        self.model_name = model_name

    def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
        matches = _EXCERPT_BLOCK_RE.findall(user_prompt)
        if not matches:
            return json.dumps(
                {
                    "answer": "The uploaded documents do not contain enough information to answer this question.",
                    "insufficient_context": True,
                    "citations": [],
                }
            )

        top_doc_id, top_doc_name, top_page, top_text = matches[0]
        snippet = " ".join(top_text.split())[:220]
        return json.dumps(
            {
                "answer": f"Based on the retrieved document evidence: {snippet}",
                "insufficient_context": False,
                "citations": [
                    {
                        "document_id": top_doc_id,
                        "document_name": top_doc_name,
                        "page_number": int(top_page),
                        "excerpt": snippet[:160],
                    }
                ],
            }
        )


class OllamaLLMProvider(LLMProvider):
    """Local Ollama LLM provider using a pooled httpx.Client against /api/chat."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "qwen2.5:3b",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ProviderError("OLLAMA_BASE_URL is required when LLM_PROVIDER=ollama")
        if not model_name.strip():
            raise ProviderError("OLLAMA_MODEL is required when LLM_PROVIDER=ollama")

        self.provider_name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name.strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            self._client.close()

    def check_health(self, *, timeout_seconds: float = 3.0) -> bool:
        """Verify Ollama is reachable at /api/tags and the configured model is pulled."""
        try:
            response = self._client.get(f"{self.base_url}/api/tags", timeout=timeout_seconds)
            if response.status_code != 200:
                return False
            data = response.json()
        except Exception:
            return False

        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return False

        available = {
            str(m.get("name", "")).strip()
            for m in models
            if isinstance(m, dict) and m.get("name")
        }
        if self.model_name in available:
            return True
        # Ollama implicitly treats untagged names (e.g. "qwen2.5") as ":latest"
        if ":" not in self.model_name and f"{self.model_name}:latest" in available:
            return True
        return False

    def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }

        def _call() -> str:
            try:
                response = self._client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError("Ollama chat request timed out") from exc
            except httpx.ConnectError as exc:
                raise ConnectionError(
                    f"Could not connect to Ollama at {self.base_url}; verify Ollama is running"
                ) from exc
            except httpx.HTTPError as exc:
                raise ProviderError("Ollama HTTP request failed") from exc

            if response.status_code >= 500:
                raise ConnectionError(f"Ollama server returned HTTP {response.status_code}")

            if response.status_code >= 400:
                raise ProviderError(
                    f"Ollama model '{self.model_name}' is unavailable or rejected request (HTTP {response.status_code})"
                )

            try:
                body = response.json()
            except ValueError as exc:
                raise ProviderError("Ollama returned a malformed non-JSON HTTP payload") from exc

            if not isinstance(body, dict):
                raise ProviderError("Ollama response payload must be a JSON object")

            if body.get("error"):
                raise ProviderError(f"Ollama returned error: {str(body['error'])[:200]}")

            message = body.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ProviderError("Ollama returned an empty message content")

            return content.strip()

        return call_with_retry(_call, max_retries=self.max_retries, operation="ollama_chat")


class GeminiLLMProvider(LLMProvider):
    """Google Gemini LLM provider using the official google-genai SDK."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        max_output_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ProviderError("LLM_API_KEY is required when LLM_PROVIDER=gemini")
        from google import genai

        self.provider_name = "gemini"
        self.model_name = model_name
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.client = genai.Client(api_key=api_key, http_options={"timeout": int(timeout_seconds * 1000)})

    def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
        from google.genai import types

        def _call() -> str:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    max_output_tokens=self.max_output_tokens,
                    response_mime_type="application/json",
                ),
            )
            text = (response.text or "").strip()
            if not text:
                raise ProviderError("LLM provider returned an empty response")
            return text

        return call_with_retry(_call, max_retries=self.max_retries, operation="gemini_generate_content")


class OpenAILLMProvider(LLMProvider):
    """OpenAI Chat Completions provider using the official openai SDK."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ProviderError("LLM_API_KEY is required when LLM_PROVIDER=openai")
        from openai import OpenAI

        self.provider_name = "openai"
        self.model_name = model_name
        self.max_retries = max_retries
        self.client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)

    def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
        def _call() -> str:
            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise ProviderError("LLM provider returned an empty response")
            return text

        return call_with_retry(_call, max_retries=self.max_retries, operation="openai_chat_completions")

from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.core.exceptions import ProviderError
from app.rag.chunker import TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    similarity: float


class ChromaVectorStore:
    """Persistent ChromaDB vector store enforcing mandatory user-level metadata isolation."""

    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str = "document_chunks",
        *,
        expected_embedding_model: str | None = None,
        expected_embedding_dimensions: int | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.expected_embedding_model = expected_embedding_model
        self.expected_embedding_dimensions = expected_embedding_dimensions
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        collection_metadata: dict[str, str | int] = {"hnsw:space": "cosine"}
        if expected_embedding_model:
            collection_metadata["embedding_model"] = expected_embedding_model
        if expected_embedding_dimensions:
            collection_metadata["embedding_dimensions"] = expected_embedding_dimensions

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata=collection_metadata,
        )
        self._validate_collection_compatibility()

    def _validate_collection_compatibility(self) -> None:
        existing_meta = self.collection.metadata or {}
        stored_model = existing_meta.get("embedding_model")
        stored_dims = existing_meta.get("embedding_dimensions")

        if (
            self.expected_embedding_model
            and stored_model
            and str(stored_model) != self.expected_embedding_model
        ):
            raise ProviderError(
                f"Chroma collection '{self.collection_name}' uses embedding model '{stored_model}', "
                f"which is incompatible with active model '{self.expected_embedding_model}'. "
                "Use a separate versioned collection name."
            )
        if (
            self.expected_embedding_dimensions
            and stored_dims
            and int(stored_dims) != int(self.expected_embedding_dimensions)
        ):
            raise ProviderError(
                f"Chroma collection '{self.collection_name}' uses {stored_dims}-d embeddings, "
                f"which is incompatible with active {self.expected_embedding_dimensions}-d embeddings."
            )

    def upsert_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        """Persist document chunks and their vector embeddings with ownership metadata."""
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk count and embedding count must match")

        self._validate_collection_compatibility()
        try:
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=embeddings,
                documents=[chunk.text for chunk in chunks],
                metadatas=[chunk.to_metadata() for chunk in chunks],
            )
        except Exception as exc:
            raise ProviderError(
                "Vector store rejected embeddings (check embedding model/dimension consistency)"
            ) from exc

    def query_user_chunks(
        self,
        *,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: str | None = None,
        similarity_threshold: float = 0.0,
        expected_embedding_model: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k semantically similar chunks strictly scoped to user_id."""
        self._validate_collection_compatibility()
        filters: list[dict] = [{"user_id": {"$eq": str(user_id)}}]
        if document_id:
            filters.append({"document_id": {"$eq": str(document_id)}})

        where_filter: dict = {"$and": filters} if len(filters) > 1 else filters[0]

        total_in_collection = self.collection.count()
        if total_in_collection == 0:
            return []

        n_results = min(max(top_k, 1), total_in_collection)
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise ProviderError(
                "Vector retrieval failed (check embedding dimensions against indexed collection)"
            ) from exc

        ids_list = (results.get("ids") or [[]])[0]
        docs_list = (results.get("documents") or [[]])[0]
        metas_list = (results.get("metadatas") or [[]])[0]
        distances_list = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(ids_list, docs_list, metas_list, distances_list):
            if not meta or str(meta.get("user_id")) != str(user_id):
                # Defense-in-depth tenant isolation check
                continue
            if document_id and str(meta.get("document_id")) != str(document_id):
                continue
            if (
                expected_embedding_model
                and meta.get("embedding_model")
                and str(meta.get("embedding_model")) != expected_embedding_model
            ):
                # Prevent mixing vectors generated by a different embedding model
                continue

            similarity = max(0.0, 1.0 - float(distance))
            if similarity < similarity_threshold:
                continue

            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(text),
                    document_id=str(meta["document_id"]),
                    document_name=str(meta["document_name"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    similarity=round(similarity, 4),
                )
            )

        retrieved.sort(key=lambda item: item.similarity, reverse=True)
        return retrieved[:top_k]

    def delete_document_chunks(self, *, user_id: str, document_id: str) -> None:
        """Delete all vector chunks belonging to a user's document."""
        self.collection.delete(
            where={
                "$and": [
                    {"user_id": {"$eq": str(user_id)}},
                    {"document_id": {"$eq": str(document_id)}},
                ]
            }
        )

    def count_document_chunks(self, *, user_id: str, document_id: str) -> int:
        """Count indexed chunks for a given user document."""
        result = self.collection.get(
            where={
                "$and": [
                    {"user_id": {"$eq": str(user_id)}},
                    {"document_id": {"$eq": str(document_id)}},
                ]
            },
            include=[],
        )
        return len(result.get("ids") or [])

    def health_check(self) -> bool:
        """Verify ChromaDB client connectivity."""
        _ = self.client.heartbeat()
        return True

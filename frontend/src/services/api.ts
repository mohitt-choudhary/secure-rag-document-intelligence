import type {
  ChatSession,
  ChatSessionDetail,
  ChatTurnResponse,
  DocumentItem,
  DocumentListResponse,
  ReadinessStatus,
  TokenResponse,
  User,
} from "../types/api";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  errorCode?: string;

  constructor(message: string, status: number, errorCode?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
  }
}

let unauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

async function request<T>(
  path: string,
  options: RequestInit & { token?: string | null } = {}
): Promise<T> {
  const { token, headers: customHeaders, ...rest } = options;
  const headers = new Headers(customHeaders);

  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(rest.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...rest,
      headers,
    });
  } catch {
    throw new ApiError("Unable to reach the backend API server", 0, "network_error");
  }

  if (response.status === 204) {
    return undefined as T;
  }

  let data: Record<string, unknown> | null = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      data = (await response.json()) as Record<string, unknown>;
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    if (response.status === 401 && unauthorizedHandler && !path.startsWith("/api/auth/login")) {
      unauthorizedHandler();
    }
    const detail =
      typeof data?.detail === "string"
        ? data.detail
        : `Request failed with status ${response.status}`;
    const errorCode = typeof data?.error_code === "string" ? data.error_code : undefined;
    throw new ApiError(detail, response.status, errorCode);
  }

  return data as unknown as T;
}

export const apiClient = {
  register(payload: { email: string; full_name: string; password: string }): Promise<TokenResponse> {
    return request<TokenResponse>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  login(payload: { email: string; password: string }): Promise<TokenResponse> {
    return request<TokenResponse>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  getMe(token: string): Promise<User> {
    return request<User>("/api/auth/me", { token });
  },

  listDocuments(
    token: string,
    params?: { search?: string; status?: string }
  ): Promise<DocumentListResponse> {
    const query = new URLSearchParams();
    if (params?.search) query.set("search", params.search);
    if (params?.status) query.set("status", params.status);
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return request<DocumentListResponse>(`/api/documents${suffix}`, { token });
  },

  getDocument(token: string, documentId: string): Promise<DocumentItem> {
    return request<DocumentItem>(`/api/documents/${encodeURIComponent(documentId)}`, { token });
  },

  uploadDocument(token: string, file: File): Promise<DocumentItem> {
    const formData = new FormData();
    formData.append("file", file);
    return request<DocumentItem>("/api/documents/upload", {
      method: "POST",
      token,
      body: formData,
    });
  },

  deleteDocument(token: string, documentId: string): Promise<void> {
    return request<void>(`/api/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
      token,
    });
  },

  createChatSession(
    token: string,
    payload: { title?: string; document_id?: string | null }
  ): Promise<ChatSession> {
    return request<ChatSession>("/api/chat/sessions", {
      method: "POST",
      token,
      body: JSON.stringify(payload),
    });
  },

  listChatSessions(token: string): Promise<ChatSession[]> {
    return request<ChatSession[]>("/api/chat/sessions", { token });
  },

  getChatSession(token: string, sessionId: string): Promise<ChatSessionDetail> {
    return request<ChatSessionDetail>(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, {
      token,
    });
  },

  deleteChatSession(token: string, sessionId: string): Promise<void> {
    return request<void>(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
      token,
    });
  },

  sendChatMessage(
    token: string,
    sessionId: string,
    payload: { content: string; document_id?: string | null; top_k?: number }
  ): Promise<ChatTurnResponse> {
    return request<ChatTurnResponse>(
      `/api/chat/sessions/${encodeURIComponent(sessionId)}/messages`,
      {
        method: "POST",
        token,
        body: JSON.stringify(payload),
      }
    );
  },

  async getReadiness(): Promise<ReadinessStatus> {
    let response: Response;
    try {
      response = await fetch(`${API_BASE_URL}/ready`);
    } catch {
      throw new ApiError("Unable to reach the backend API server", 0, "network_error");
    }
    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      throw new ApiError(`Readiness check failed with status ${response.status}`, response.status);
    }
    return (await response.json()) as ReadinessStatus;
  },
};

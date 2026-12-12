export interface User {
  id: string;
  email: string;
  full_name: string;
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: User;
}

export type DocumentStatus = "uploaded" | "processing" | "completed" | "failed";

export interface DocumentItem {
  id: string;
  original_filename: string;
  mime_type: string;
  file_size: number;
  page_count: number;
  chunk_count: number;
  status: DocumentStatus;
  error_message: string | null;
  embedding_provider: string | null;
  embedding_model: string | null;
  embedding_dimensions: number | null;
  created_at: string;
  updated_at: string;
  processed_at: string | null;
}

export interface DocumentStats {
  total: number;
  completed: number;
  failed: number;
  processing: number;
}

export interface DocumentListResponse {
  documents: DocumentItem[];
  stats: DocumentStats;
}

export interface SourceReference {
  document_id: string;
  document_name: string;
  page_number: number;
  excerpt: string;
  score: number | null;
}

export interface ChatMessage {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  sources: SourceReference[];
  insufficient_context: boolean;
  created_at: string;
}

export interface ChatSession {
  id: string;
  title: string;
  document_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChatSessionDetail extends ChatSession {
  messages: ChatMessage[];
}

export interface ChatTurnResponse {
  session_id: string;
  user_message: ChatMessage;
  assistant_message: ChatMessage;
}

export interface ReadinessStatus {
  status: string;
  database: string;
  vector_store: string;
  llm_provider: string;
  embedding_provider: string;
}

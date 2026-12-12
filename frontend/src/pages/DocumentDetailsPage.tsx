import { useEffect, useState } from "react";
import { ArrowLeft, MessageSquare, Trash2 } from "lucide-react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { ApiError, apiClient } from "../services/api";
import type { DocumentItem } from "../types/api";
import { formatBytes, formatDateTime } from "../utils/format";

export function DocumentDetailsPage() {
  const { documentId } = useParams<{ documentId: string }>();
  const { token } = useAuth();
  const navigate = useNavigate();
  const [doc, setDoc] = useState<DocumentItem | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    if (!token || !documentId) return;
    setLoading(true);
    apiClient
      .getDocument(token, documentId)
      .then(setDoc)
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load document"))
      .finally(() => setLoading(false));
  }, [token, documentId]);

  const handleStartScopedChat = async () => {
    if (!token || !doc) return;
    try {
      const session = await apiClient.createChatSession(token, {
        title: `Chat: ${doc.original_filename}`,
        document_id: doc.id,
      });
      navigate(`/chat/${session.id}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to start chat session");
    }
  };

  const handleDelete = async () => {
    if (!token || !doc) return;
    setDeleting(true);
    try {
      await apiClient.deleteDocument(token, doc.id);
      navigate("/documents");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete document");
      setDeleting(false);
    }
  };

  if (loading) {
    return <div className="p-8 text-center text-sm text-slate-500">Loading document details...</div>;
  }

  if (error || !doc) {
    return (
      <div className="space-y-4">
        <Link to="/documents" className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-600">
          <ArrowLeft className="h-4 w-4" /> Back to Library
        </Link>
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error || "Document not found"}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <Link to="/documents" className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-indigo-600">
        <ArrowLeft className="h-4 w-4" />
        <span>Back to Document Library</span>
      </Link>

      <div className="flex flex-wrap items-start justify-between gap-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="text-xl font-bold text-slate-900">{doc.original_filename}</h1>
            <StatusBadge status={doc.status} />
          </div>
          <p className="mt-1 text-xs text-slate-500">Document ID: {doc.id}</p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {doc.status === "completed" && (
            <button
              type="button"
              onClick={handleStartScopedChat}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700"
            >
              <MessageSquare className="h-4 w-4" />
              <span>Chat with Document</span>
            </button>
          )}
          <button
            type="button"
            onClick={handleDelete}
            disabled={deleting}
            className="inline-flex items-center gap-2 rounded-lg border border-rose-200 bg-white px-4 py-2 text-sm font-semibold text-rose-700 hover:bg-rose-50 disabled:opacity-50"
          >
            <Trash2 className="h-4 w-4" />
            <span>{deleting ? "Deleting..." : "Delete Document"}</span>
          </button>
        </div>
      </div>

      {doc.error_message && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <p className="font-semibold">Processing Error</p>
          <p className="mt-1">{doc.error_message}</p>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium uppercase text-slate-500">File Size</p>
          <p className="mt-2 text-lg font-semibold text-slate-900">{formatBytes(doc.file_size)}</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium uppercase text-slate-500">Pages Extracted</p>
          <p className="mt-2 text-lg font-semibold text-slate-900">{doc.page_count}</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium uppercase text-slate-500">Indexed Vector Chunks</p>
          <p className="mt-2 text-lg font-semibold text-slate-900">{doc.chunk_count}</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium uppercase text-slate-500">Embedding Model</p>
          <p className="mt-2 text-sm font-semibold text-slate-900">
            {doc.embedding_provider ? `${doc.embedding_provider} / ${doc.embedding_model}` : "—"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium uppercase text-slate-500">Vector Dimensions</p>
          <p className="mt-2 text-lg font-semibold text-slate-900">
            {doc.embedding_dimensions ?? "—"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium uppercase text-slate-500">Processed At</p>
          <p className="mt-2 text-sm font-semibold text-slate-900">
            {formatDateTime(doc.processed_at || doc.created_at)}
          </p>
        </div>
      </div>
    </div>
  );
}

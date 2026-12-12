import { useEffect, useState } from "react";
import { MessageSquare, Plus, Trash2 } from "lucide-react";
import { Link } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";
import { ApiError, apiClient } from "../services/api";
import type { ChatSession } from "../types/api";
import { formatDateTime } from "../utils/format";

export function ChatHistoryPage() {
  const { token } = useAuth();
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!token) return;
    apiClient
      .listChatSessions(token)
      .then(setSessions)
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load chat history"))
      .finally(() => setLoading(false));
  }, [token]);

  const handleDelete = async (sessionId: string) => {
    if (!token) return;
    try {
      await apiClient.deleteChatSession(token, sessionId);
      setSessions((prev) => prev.filter((s) => s.id !== sessionId));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete chat session");
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Chat History</h1>
          <p className="mt-1 text-sm text-slate-500">
            Revisit previous Q&amp;A sessions and inspect saved source citations.
          </p>
        </div>
        <Link
          to="/chat"
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700"
        >
          <Plus className="h-4 w-4" />
          <span>New Chat</span>
        </Link>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
        {loading ? (
          <div className="p-10 text-center text-sm text-slate-500">Loading chat history...</div>
        ) : sessions.length === 0 ? (
          <div className="p-10 text-center">
            <p className="text-sm text-slate-500">You have no saved chat sessions yet.</p>
            <Link to="/chat" className="mt-2 inline-block text-sm font-semibold text-indigo-600 hover:underline">
              Start your first conversation
            </Link>
          </div>
        ) : (
          <ul className="divide-y divide-slate-100">
            {sessions.map((session) => (
              <li key={session.id} className="flex items-center justify-between gap-4 px-5 py-4 hover:bg-slate-50">
                <div className="flex min-w-0 items-center gap-3">
                  <MessageSquare className="h-5 w-5 shrink-0 text-indigo-500" />
                  <div className="min-w-0">
                    <Link
                      to={`/chat/${session.id}`}
                      className="block truncate text-sm font-semibold text-slate-900 hover:text-indigo-600"
                    >
                      {session.title}
                    </Link>
                    <p className="text-xs text-slate-500">
                      Updated {formatDateTime(session.updated_at)}
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Link
                    to={`/chat/${session.id}`}
                    className="rounded-md border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
                  >
                    Open
                  </Link>
                  <button
                    type="button"
                    onClick={() => handleDelete(session.id)}
                    aria-label={`Delete chat ${session.title}`}
                    className="rounded-md border border-rose-200 p-1.5 text-rose-700 hover:bg-rose-50"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

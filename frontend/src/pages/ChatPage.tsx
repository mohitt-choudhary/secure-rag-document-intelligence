import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Bot,
  Check,
  Copy,
  Loader2,
  Plus,
  Send,
  User as UserIcon,
} from "lucide-react";
import { useLocation, useNavigate, useParams } from "react-router-dom";
import { SourceCitationList } from "../components/SourceCitationList";
import { useAuth } from "../contexts/AuthContext";
import { ApiError, apiClient } from "../services/api";
import type { ChatMessage, ChatSession, DocumentItem } from "../types/api";

export function ChatPage() {
  const { sessionId } = useParams<{ sessionId?: string }>();
  const { token } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const navState = location.state as { session?: ChatSession; messages?: ChatMessage[] } | null;

  const [activeSession, setActiveSession] = useState<ChatSession | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string>("");
  const [question, setQuestion] = useState("");
  const [loadingSession, setLoadingSession] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (!token) return;
    apiClient
      .listDocuments(token, { status: "completed" })
      .then((res) => setDocuments(res.documents))
      .catch(() => {});
  }, [token]);

  useEffect(() => {
    if (!token || !sessionId) {
      setActiveSession(null);
      setMessages([]);
      return;
    }
    if (navState?.session?.id === sessionId && navState.messages) {
      setActiveSession(navState.session);
      setMessages(navState.messages);
      return;
    }
    if (activeSession?.id === sessionId) {
      return;
    }

    setLoadingSession(true);
    setError(null);
    apiClient
      .getChatSession(token, sessionId)
      .then((detail) => {
        setActiveSession(detail);
        setMessages(detail.messages);
        if (detail.document_id) setSelectedDocId(detail.document_id);
      })
      .catch((err) => {
        setError(err instanceof ApiError ? err.message : "Unable to load chat session");
      })
      .finally(() => setLoadingSession(false));
  }, [token, sessionId, activeSession?.id, navState]);

  const handleNewChat = async () => {
    setActiveSession(null);
    setMessages([]);
    setError(null);
    navigate("/chat");
  };

  const handleCopy = async (msg: ChatMessage) => {
    try {
      await navigator.clipboard.writeText(msg.content);
      setCopiedId(msg.id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!token || !question.trim() || sending) return;

    const trimmed = question.trim();
    setSending(true);
    setError(null);

    try {
      let currentSession = activeSession;
      let isNewSession = false;
      if (!currentSession) {
        currentSession = await apiClient.createChatSession(token, {
          title: trimmed.length > 60 ? `${trimmed.slice(0, 57)}...` : trimmed,
          document_id: selectedDocId || null,
        });
        isNewSession = true;
      }

      const turn = await apiClient.sendChatMessage(token, currentSession.id, {
        content: trimmed,
        document_id: selectedDocId || null,
      });

      const nextMessages = [...messages, turn.user_message, turn.assistant_message];
      setActiveSession(currentSession);
      setMessages(nextMessages);
      setQuestion("");
      if (isNewSession) {
        navigate(`/chat/${currentSession.id}`, {
          replace: true,
          state: { session: currentSession, messages: nextMessages },
        });
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to generate answer");
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="flex h-[calc(100vh-8rem)] flex-col rounded-xl border border-slate-200 bg-white shadow-sm">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
        <div>
          <h1 className="text-base font-bold text-slate-900">
            {activeSession ? activeSession.title : "New Document Q&A"}
          </h1>
          <p className="text-xs text-slate-500">
            Answers are strictly grounded in your indexed documents with verified page citations.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <select
            value={selectedDocId}
            onChange={(e) => setSelectedDocId(e.target.value)}
            aria-label="Scope retrieval to document"
            className="max-w-[220px] rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 focus:border-indigo-500 focus:outline-none"
          >
            <option value="">All My Completed PDFs</option>
            {documents.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.original_filename}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={handleNewChat}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>New Chat</span>
          </button>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 space-y-4 overflow-y-auto p-5">
        {loadingSession ? (
          <div className="flex h-full items-center justify-center text-sm text-slate-500">
            Loading conversation...
          </div>
        ) : messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <Bot className="h-10 w-10 text-indigo-500" />
            <h2 className="mt-3 text-base font-semibold text-slate-900">
              Ask a question about your PDFs
            </h2>
            <p className="mt-1 max-w-md text-sm text-slate-500">
              Retrieve semantic evidence across your private library. If your documents don&apos;t
              contain enough evidence, the assistant will clearly tell you instead of guessing.
            </p>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex gap-3 ${msg.role === "user" ? "justify-end" : "justify-start"}`}
            >
              {msg.role === "assistant" && (
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-indigo-100 text-indigo-700">
                  <Bot className="h-4 w-4" />
                </div>
              )}

              <div
                className={`max-w-3xl rounded-2xl px-4 py-3 text-sm ${
                  msg.role === "user"
                    ? "bg-indigo-600 text-white"
                    : "border border-slate-200 bg-white text-slate-800 shadow-sm"
                }`}
              >
                {msg.role === "assistant" && msg.insufficient_context && (
                  <div className="mb-2 inline-flex items-center gap-1.5 rounded-md border border-amber-200 bg-amber-50 px-2 py-1 text-xs font-medium text-amber-800">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    <span>Insufficient evidence in uploaded documents</span>
                  </div>
                )}

                <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>

                {msg.role === "assistant" && (
                  <>
                    <SourceCitationList sources={msg.sources} />
                    <div className="mt-2 flex justify-end">
                      <button
                        type="button"
                        onClick={() => handleCopy(msg)}
                        className="inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-700"
                      >
                        {copiedId === msg.id ? (
                          <>
                            <Check className="h-3 w-3 text-emerald-600" />
                            <span>Copied</span>
                          </>
                        ) : (
                          <>
                            <Copy className="h-3 w-3" />
                            <span>Copy</span>
                          </>
                        )}
                      </button>
                    </div>
                  </>
                )}
              </div>

              {msg.role === "user" && (
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-200 text-slate-700">
                  <UserIcon className="h-4 w-4" />
                </div>
              )}
            </div>
          ))
        )}

        {sending && (
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-indigo-100 text-indigo-700">
              <Loader2 className="h-4 w-4 animate-spin" />
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm text-slate-600">
              Retrieving evidence and generating grounded answer...
            </div>
          </div>
        )}
      </div>

      {error && (
        <div role="alert" className="mx-5 mb-3 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Composer */}
      <form onSubmit={handleSubmit} className="border-t border-slate-200 p-4">
        <div className="flex items-center gap-3">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question about your uploaded PDFs..."
            disabled={sending}
            aria-label="Ask a question"
            className="flex-1 rounded-xl border border-slate-300 px-4 py-2.5 text-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200 disabled:bg-slate-50"
          />
          <button
            type="submit"
            disabled={sending || !question.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            <span>Send</span>
          </button>
        </div>
      </form>
    </div>
  );
}

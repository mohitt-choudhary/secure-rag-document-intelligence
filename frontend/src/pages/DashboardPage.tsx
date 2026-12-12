import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  FileUp,
  MessageSquare,
  Plus,
} from "lucide-react";
import { Link } from "react-router-dom";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { ApiError, apiClient } from "../services/api";
import type { ChatSession, DocumentItem, DocumentStats } from "../types/api";
import { formatBytes, formatDateTime } from "../utils/format";

export function DashboardPage() {
  const { token, user } = useAuth();
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [stats, setStats] = useState<DocumentStats>({
    total: 0,
    completed: 0,
    failed: 0,
    processing: 0,
  });
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!token) return;
    let active = true;

    Promise.all([apiClient.listDocuments(token), apiClient.listChatSessions(token)])
      .then(([docRes, sessionRes]) => {
        if (!active) return;
        setDocuments(docRes.documents.slice(0, 5));
        setStats(docRes.stats);
        setSessions(sessionRes.slice(0, 5));
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof ApiError ? err.message : "Failed to load dashboard data");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [token]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">
            Welcome back, {user?.full_name.split(" ")[0]}
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Monitor document ingestion health and jump into grounded AI conversations.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <Link
            to="/upload"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50"
          >
            <FileUp className="h-4 w-4" />
            <span>Upload PDF</span>
          </Link>
          <Link
            to="/chat"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700"
          >
            <Plus className="h-4 w-4" />
            <span>Ask Documents</span>
          </Link>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm font-medium text-slate-500">Total Uploaded Documents</p>
            <FileText className="h-5 w-5 text-indigo-600" />
          </div>
          <p className="mt-3 text-3xl font-bold text-slate-900">
            {loading ? "—" : stats.total}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm font-medium text-slate-500">Successfully Processed</p>
            <CheckCircle2 className="h-5 w-5 text-emerald-600" />
          </div>
          <p className="mt-3 text-3xl font-bold text-emerald-700">
            {loading ? "—" : stats.completed}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm font-medium text-slate-500">Failed Documents</p>
            <AlertTriangle className="h-5 w-5 text-rose-600" />
          </div>
          <p className="mt-3 text-3xl font-bold text-rose-700">
            {loading ? "—" : stats.failed}
          </p>
        </div>
      </div>

      {/* Recent Lists */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900">Recent Documents</h2>
            <Link to="/documents" className="text-xs font-semibold text-indigo-600 hover:underline">
              View all
            </Link>
          </div>
          {loading ? (
            <p className="py-6 text-center text-sm text-slate-500">Loading documents...</p>
          ) : documents.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-200 p-6 text-center">
              <p className="text-sm text-slate-500">No documents uploaded yet.</p>
              <Link
                to="/upload"
                className="mt-2 inline-block text-sm font-semibold text-indigo-600 hover:underline"
              >
                Upload your first PDF
              </Link>
            </div>
          ) : (
            <ul className="divide-y divide-slate-100">
              {documents.map((doc) => (
                <li key={doc.id} className="flex items-center justify-between gap-3 py-3">
                  <div className="min-w-0">
                    <Link
                      to={`/documents/${doc.id}`}
                      className="block truncate text-sm font-medium text-slate-900 hover:text-indigo-600"
                    >
                      {doc.original_filename}
                    </Link>
                    <p className="text-xs text-slate-500">
                      {formatBytes(doc.file_size)} • {formatDateTime(doc.created_at)}
                    </p>
                  </div>
                  <StatusBadge status={doc.status} />
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900">Recent Chat Sessions</h2>
            <Link to="/history" className="text-xs font-semibold text-indigo-600 hover:underline">
              View all
            </Link>
          </div>
          {loading ? (
            <p className="py-6 text-center text-sm text-slate-500">Loading chat sessions...</p>
          ) : sessions.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-200 p-6 text-center">
              <p className="text-sm text-slate-500">No chat sessions started yet.</p>
              <Link
                to="/chat"
                className="mt-2 inline-block text-sm font-semibold text-indigo-600 hover:underline"
              >
                Start a new AI chat
              </Link>
            </div>
          ) : (
            <ul className="divide-y divide-slate-100">
              {sessions.map((session) => (
                <li key={session.id} className="flex items-center justify-between gap-3 py-3">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <MessageSquare className="h-4 w-4 shrink-0 text-indigo-500" />
                    <div className="min-w-0">
                      <Link
                        to={`/chat/${session.id}`}
                        className="block truncate text-sm font-medium text-slate-900 hover:text-indigo-600"
                      >
                        {session.title}
                      </Link>
                      <p className="text-xs text-slate-500">
                        Updated {formatDateTime(session.updated_at)}
                      </p>
                    </div>
                  </div>
                  <Link
                    to={`/chat/${session.id}`}
                    className="shrink-0 rounded-md border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Open
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}

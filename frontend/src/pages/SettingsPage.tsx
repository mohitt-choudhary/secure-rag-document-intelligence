import { useEffect, useState } from "react";
import { LogOut, Server, ShieldCheck, User as UserIcon } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";
import { apiClient } from "../services/api";
import type { ReadinessStatus } from "../types/api";
import { formatDateTime } from "../utils/format";

export function SettingsPage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [readiness, setReadiness] = useState<ReadinessStatus | null>(null);
  const [readinessError, setReadinessError] = useState<string | null>(null);

  useEffect(() => {
    apiClient
      .getReadiness()
      .then(setReadiness)
      .catch(() => setReadinessError("Backend readiness endpoint unreachable"));
  }, []);

  const handleLogout = () => {
    logout();
    navigate("/login");
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Account &amp; Platform Settings</h1>
        <p className="mt-1 text-sm text-slate-500">
          Review your profile details, security posture, and live backend readiness.
        </p>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2 text-base font-semibold text-slate-900">
          <UserIcon className="h-5 w-5 text-indigo-600" />
          <h2>Profile</h2>
        </div>
        <dl className="mt-4 grid gap-4 sm:grid-cols-2 text-sm">
          <div>
            <dt className="text-xs font-medium uppercase text-slate-500">Full Name</dt>
            <dd className="mt-1 font-medium text-slate-900">{user?.full_name}</dd>
          </div>
          <div>
            <dt className="text-xs font-medium uppercase text-slate-500">Email</dt>
            <dd className="mt-1 font-medium text-slate-900">{user?.email}</dd>
          </div>
          <div>
            <dt className="text-xs font-medium uppercase text-slate-500">User ID</dt>
            <dd className="mt-1 font-mono text-xs text-slate-700">{user?.id}</dd>
          </div>
          <div>
            <dt className="text-xs font-medium uppercase text-slate-500">Member Since</dt>
            <dd className="mt-1 font-medium text-slate-900">{formatDateTime(user?.created_at)}</dd>
          </div>
        </dl>
        <div className="mt-6 border-t border-slate-100 pt-4">
          <button
            type="button"
            onClick={handleLogout}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50"
          >
            <LogOut className="h-4 w-4" />
            <span>Sign Out of Session</span>
          </button>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2 text-base font-semibold text-slate-900">
          <Server className="h-5 w-5 text-indigo-600" />
          <h2>Backend Service Readiness</h2>
        </div>
        {readinessError ? (
          <p className="mt-3 text-sm text-rose-600">{readinessError}</p>
        ) : !readiness ? (
          <p className="mt-3 text-sm text-slate-500">Checking backend services...</p>
        ) : (
          <dl className="mt-4 grid gap-4 sm:grid-cols-2 text-sm">
            <div>
              <dt className="text-xs font-medium uppercase text-slate-500">Overall Status</dt>
              <dd
                className={`mt-1 font-semibold ${
                  readiness.status === "ready" ? "text-emerald-700" : "text-amber-700"
                }`}
              >
                {readiness.status}
              </dd>
            </div>
            <div>
              <dt className="text-xs font-medium uppercase text-slate-500">PostgreSQL / DB</dt>
              <dd className="mt-1 font-semibold text-slate-900">{readiness.database}</dd>
            </div>
            <div>
              <dt className="text-xs font-medium uppercase text-slate-500">ChromaDB Vector Store</dt>
              <dd className="mt-1 font-semibold text-slate-900">{readiness.vector_store}</dd>
            </div>
            <div>
              <dt className="text-xs font-medium uppercase text-slate-500">Configured Providers</dt>
              <dd className="mt-1 font-medium text-slate-900">
                LLM: {readiness.llm_provider} • Embed: {readiness.embedding_provider}
              </dd>
            </div>
          </dl>
        )}
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2 text-base font-semibold text-slate-900">
          <ShieldCheck className="h-5 w-5 text-emerald-600" />
          <h2>Security Isolation Summary</h2>
        </div>
        <ul className="mt-3 list-disc space-y-1.5 pl-5 text-sm text-slate-600">
          <li>All API requests require a signed Bearer JWT token.</li>
          <li>Document retrieval enforces strict user-ID metadata filtering inside ChromaDB.</li>
          <li>Retrieved PDF chunks are isolated inside untrusted data tags and citation-verified.</li>
        </ul>
      </section>
    </div>
  );
}

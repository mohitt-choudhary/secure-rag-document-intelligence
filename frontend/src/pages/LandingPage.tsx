import { ArrowRight, CheckCircle2, FileSearch, Lock, ShieldCheck } from "lucide-react";
import { Link } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

export function LandingPage() {
  const { user } = useAuth();

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-500 text-white">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <span className="text-lg font-bold tracking-tight">SecureRAG</span>
        </div>

        <div className="flex items-center gap-3">
          {user ? (
            <Link
              to="/dashboard"
              className="rounded-lg bg-indigo-500 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-400"
            >
              Open Dashboard
            </Link>
          ) : (
            <>
              <Link
                to="/login"
                className="rounded-lg px-4 py-2 text-sm font-medium text-slate-300 hover:text-white"
              >
                Sign In
              </Link>
              <Link
                to="/register"
                className="rounded-lg bg-indigo-500 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-400"
              >
                Get Started
              </Link>
            </>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-16 sm:py-24">
        <div className="max-w-3xl">
          <span className="inline-flex items-center gap-2 rounded-full border border-indigo-400/30 bg-indigo-500/10 px-3 py-1 text-xs font-semibold text-indigo-300">
            Production-Oriented RAG Architecture
          </span>
          <h1 className="mt-6 text-4xl font-extrabold tracking-tight text-white sm:text-5xl">
            Ask grounded questions across private PDFs with verifiable page citations.
          </h1>
          <p className="mt-5 text-lg leading-relaxed text-slate-300">
            Secure RAG Document Intelligence Platform combines PyMuPDF extraction, sentence-aware
            chunking, tenant-isolated ChromaDB vector retrieval, PostgreSQL persistence, and
            prompt-injection defenses so every answer stays strictly grounded in your evidence.
          </p>
          <div className="mt-8 flex flex-wrap gap-4">
            <Link
              to={user ? "/dashboard" : "/register"}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-500 px-5 py-3 text-sm font-semibold text-white shadow-lg hover:bg-indigo-400"
            >
              <span>{user ? "Go to Workspace" : "Create Free Account"}</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/login"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-5 py-3 text-sm font-semibold text-slate-200 hover:bg-slate-800"
            >
              Sign In to Existing Workspace
            </Link>
          </div>
        </div>

        <div className="mt-20 grid gap-6 md:grid-cols-3">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
            <Lock className="h-6 w-6 text-indigo-400" />
            <h2 className="mt-4 text-lg font-semibold text-white">Tenant-Isolated Retrieval</h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-400">
              Every query enforces user ownership at both the PostgreSQL repository and ChromaDB
              metadata filter layers, preventing cross-user data leakage.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
            <FileSearch className="h-6 w-6 text-emerald-400" />
            <h2 className="mt-4 text-lg font-semibold text-white">Verified Page Citations</h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-400">
              Answers return exact document names, page numbers, and validated excerpts—and clearly
              state when uploaded documents lack sufficient evidence.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
            <CheckCircle2 className="h-6 w-6 text-sky-400" />
            <h2 className="mt-4 text-lg font-semibold text-white">Prompt-Injection Defense</h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-400">
              Untrusted PDF excerpts are sanitized and isolated from instructions, while structured
              response validation blocks fabricated citations and secret leaks.
            </p>
          </div>
        </div>
      </main>
    </div>
  );
}

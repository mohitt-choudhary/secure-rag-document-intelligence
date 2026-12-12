import { BookOpen, FileText } from "lucide-react";
import { Link } from "react-router-dom";
import type { SourceReference } from "../types/api";

export function SourceCitationList({ sources }: { sources: SourceReference[] }) {
  if (!sources.length) return null;

  return (
    <div className="mt-3 space-y-2 border-t border-slate-200 pt-3">
      <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
        <BookOpen className="h-3.5 w-3.5" />
        <span>Verified Sources ({sources.length})</span>
      </div>
      <div className="grid gap-2 sm:grid-cols-2">
        {sources.map((src, idx) => (
          <div
            key={`${src.document_id}-${src.page_number}-${idx}`}
            className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs"
          >
            <div className="flex items-center justify-between gap-2">
              <Link
                to={`/documents/${src.document_id}`}
                className="flex items-center gap-1.5 font-semibold text-indigo-700 hover:underline truncate"
              >
                <FileText className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">{src.document_name}</span>
              </Link>
              <span className="shrink-0 rounded bg-indigo-100 px-1.5 py-0.5 font-medium text-indigo-800">
                Page {src.page_number}
              </span>
            </div>
            {src.excerpt && (
              <p className="mt-1.5 line-clamp-3 text-slate-600 leading-relaxed">
                "{src.excerpt}"
              </p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

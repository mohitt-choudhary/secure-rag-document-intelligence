import type { DocumentStatus } from "../types/api";
import { getStatusStyles } from "../utils/format";

export function StatusBadge({ status }: { status: DocumentStatus }) {
  const { label, className } = getStatusStyles(status);
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${className}`}
    >
      {label}
    </span>
  );
}

import type { DocumentStatus } from "../types/api";

export function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / Math.pow(1024, idx);
  return `${value.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

export function getStatusStyles(status: DocumentStatus): {
  label: string;
  className: string;
} {
  switch (status) {
    case "completed":
      return {
        label: "Completed",
        className: "bg-emerald-50 text-emerald-700 border-emerald-200",
      };
    case "processing":
      return {
        label: "Processing",
        className: "bg-amber-50 text-amber-700 border-amber-200",
      };
    case "uploaded":
      return {
        label: "Uploaded",
        className: "bg-sky-50 text-sky-700 border-sky-200",
      };
    case "failed":
      return {
        label: "Failed",
        className: "bg-rose-50 text-rose-700 border-rose-200",
      };
  }
}

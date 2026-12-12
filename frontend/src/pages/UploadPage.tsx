import { useNavigate } from "react-router-dom";
import { DocumentUploadCard } from "../components/DocumentUploadCard";

export function UploadPage() {
  const navigate = useNavigate();

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Upload Document</h1>
        <p className="mt-1 text-sm text-slate-500">
          Upload a PDF document to extract page-level text, generate embeddings, and index it
          privately for semantic retrieval.
        </p>
      </div>

      <DocumentUploadCard
        onUploaded={(doc) => {
          if (doc.status === "completed") {
            setTimeout(() => navigate(`/documents/${doc.id}`), 800);
          }
        }}
      />

      <div className="rounded-xl border border-slate-200 bg-white p-5 text-sm text-slate-600">
        <h2 className="font-semibold text-slate-900">Ingestion &amp; Security Guarantees</h2>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          <li>Files are validated by extension, content type, magic bytes, and PyMuPDF parsing.</li>
          <li>Scanned or image-only PDFs are flagged cleanly as requiring OCR.</li>
          <li>Duplicate PDFs from your account are deduplicated by SHA-256 content hash.</li>
          <li>All chunks are tagged with your user ID so no other user can retrieve them.</li>
        </ul>
      </div>
    </div>
  );
}

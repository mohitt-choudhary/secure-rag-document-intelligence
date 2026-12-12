import React, { useRef, useState } from "react";
import { AlertCircle, CheckCircle2, FileUp, Loader2 } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
import { ApiError, apiClient } from "../services/api";
import type { DocumentItem } from "../types/api";

const MAX_UPLOAD_SIZE_BYTES = Number(
  import.meta.env.VITE_MAX_UPLOAD_SIZE || 10 * 1024 * 1024
);

interface DocumentUploadCardProps {
  onUploaded?: (doc: DocumentItem) => void;
}

export function DocumentUploadCard({ onUploaded }: DocumentUploadCardProps) {
  const { token } = useAuth();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resultDoc, setResultDoc] = useState<DocumentItem | null>(null);

  const selectFile = (file: File | null) => {
    setError(null);
    setResultDoc(null);
    if (!file) {
      setSelectedFile(null);
      return;
    }
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Only .pdf files are accepted.");
      setSelectedFile(null);
      return;
    }
    if (file.size === 0) {
      setError("Selected PDF file is empty (0 bytes).");
      setSelectedFile(null);
      return;
    }
    if (file.size > MAX_UPLOAD_SIZE_BYTES) {
      const maxMb = (MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)).toFixed(1);
      setError(`File exceeds the maximum allowed size of ${maxMb} MB.`);
      setSelectedFile(null);
      return;
    }
    setSelectedFile(file);
  };

  const handleUpload = async () => {
    if (!token || !selectedFile) return;
    setIsUploading(true);
    setError(null);
    setResultDoc(null);

    try {
      const doc = await apiClient.uploadDocument(token, selectedFile);
      setResultDoc(doc);
      if (doc.status === "failed") {
        setError(doc.error_message || "Document processing failed.");
      } else {
        setSelectedFile(null);
        if (inputRef.current) inputRef.current.value = "";
      }
      onUploaded?.(doc);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("Failed to upload document.");
      }
    } finally {
      setIsUploading(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0] || null;
    selectFile(file);
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
          isDragging
            ? "border-indigo-500 bg-indigo-50/50"
            : "border-slate-300 bg-slate-50/60 hover:border-slate-400"
        }`}
      >
        <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-indigo-100 text-indigo-700">
          <FileUp className="h-6 w-6" />
        </div>
        <h3 className="text-base font-semibold text-slate-900">Upload a PDF Document</h3>
        <p className="mt-1 max-w-md text-sm text-slate-500">
          Drag and drop your PDF here, or browse from your device. Text-based PDFs are extracted,
          chunked, and indexed into your private vector namespace.
        </p>

        <input
          ref={inputRef}
          type="file"
          accept=".pdf,application/pdf"
          aria-label="Select PDF file"
          className="hidden"
          onChange={(e) => selectFile(e.target.files?.[0] || null)}
        />

        <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            disabled={isUploading}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-sm hover:bg-slate-50 disabled:opacity-50"
          >
            Choose PDF File
          </button>

          {selectedFile && (
            <button
              type="button"
              onClick={handleUpload}
              disabled={isUploading}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-60"
            >
              {isUploading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Processing PDF...</span>
                </>
              ) : (
                <span>Upload &amp; Index</span>
              )}
            </button>
          )}
        </div>

        {selectedFile && (
          <p className="mt-3 text-xs font-medium text-slate-600">
            Selected: <span className="text-slate-900">{selectedFile.name}</span> (
            {(selectedFile.size / 1024).toFixed(1)} KB)
          </p>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="mt-4 flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      {resultDoc && resultDoc.status === "completed" && (
        <div
          role="status"
          className="mt-4 flex items-start gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50 p-3.5 text-sm text-emerald-800"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          <div>
            <span className="font-semibold">{resultDoc.original_filename}</span> indexed
            successfully ({resultDoc.page_count} pages, {resultDoc.chunk_count} chunks).
          </div>
        </div>
      )}
    </div>
  );
}

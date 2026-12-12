import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

import { DocumentUploadCard } from "../components/DocumentUploadCard";
import { AuthProvider } from "../contexts/AuthContext";
import { ChatPage } from "../pages/ChatPage";
import { DocumentLibraryPage } from "../pages/DocumentLibraryPage";
import { LoginPage } from "../pages/LoginPage";
import { RegisterPage } from "../pages/RegisterPage";
import { apiClient } from "../services/api";
import type { ChatTurnResponse, DocumentItem } from "../types/api";

const mockUser = {
  id: "user-1",
  email: "alice@example.com",
  full_name: "Alice Engineer",
  is_active: true,
  created_at: "2026-01-01T00:00:00Z",
};

const mockDoc: DocumentItem = {
  id: "doc-1",
  original_filename: "q4_report.pdf",
  mime_type: "application/pdf",
  file_size: 20480,
  page_count: 3,
  chunk_count: 6,
  status: "completed",
  error_message: null,
  embedding_provider: "mock",
  embedding_model: "mock-v1",
  embedding_dimensions: 128,
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  processed_at: "2026-01-01T00:00:01Z",
};

describe("Frontend Core Flows", () => {
  it("renders login validation and error state on failed login", async () => {
    vi.spyOn(apiClient, "login").mockRejectedValueOnce(new Error("Invalid email or password"));
    const user = userEvent.setup();

    render(
      <AuthProvider>
        <MemoryRouter initialEntries={["/login"]}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/dashboard" element={<div>Dashboard View</div>} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/email address/i), "alice@example.com");
    await user.type(screen.getByLabelText(/password/i), "wrongpass");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/unable to sign in/i);
    });
  });

  it("validates short passwords on registration page", async () => {
    const user = userEvent.setup();
    render(
      <AuthProvider>
        <MemoryRouter initialEntries={["/register"]}>
          <Routes>
            <Route path="/register" element={<RegisterPage />} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/full name/i), "Alice");
    await user.type(screen.getByLabelText(/email address/i), "alice@example.com");
    await user.type(screen.getByLabelText(/password/i), "short");
    await user.click(screen.getByRole("button", { name: /create account/i }));

    expect(screen.getByRole("alert")).toHaveTextContent(/at least 8 characters/i);
  });

  it("uploads a PDF file and displays success feedback", async () => {
    localStorage.setItem("secure_rag_access_token", "fake-jwt");
    vi.spyOn(apiClient, "getMe").mockResolvedValue(mockUser);
    vi.spyOn(apiClient, "uploadDocument").mockResolvedValue(mockDoc);
    const onUploaded = vi.fn();
    const user = userEvent.setup();

    render(
      <AuthProvider>
        <MemoryRouter>
          <DocumentUploadCard onUploaded={onUploaded} />
        </MemoryRouter>
      </AuthProvider>
    );

    const fileInput = screen.getByLabelText(/select pdf file/i);
    const pdfFile = new File(["%PDF-1.4 sample"], "q4_report.pdf", { type: "application/pdf" });
    await user.upload(fileInput, pdfFile);
    await user.click(screen.getByRole("button", { name: /upload & index/i }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(/q4_report\.pdf/i);
      expect(onUploaded).toHaveBeenCalledWith(mockDoc);
    });
  });

  it("rejects zero-byte and oversized PDFs client-side without calling upload API", async () => {
    localStorage.setItem("secure_rag_access_token", "fake-jwt");
    vi.spyOn(apiClient, "getMe").mockResolvedValue(mockUser);
    const uploadSpy = vi.spyOn(apiClient, "uploadDocument").mockResolvedValue(mockDoc);
    const user = userEvent.setup();

    render(
      <AuthProvider>
        <MemoryRouter>
          <DocumentUploadCard />
        </MemoryRouter>
      </AuthProvider>
    );

    const fileInput = screen.getByLabelText(/select pdf file/i);
    const emptyFile = new File([], "empty.pdf", { type: "application/pdf" });
    await user.upload(fileInput, emptyFile);
    expect(screen.getByRole("alert")).toHaveTextContent(/empty \(0 bytes\)/i);

    const bigFile = new File(["x"], "huge.pdf", { type: "application/pdf" });
    Object.defineProperty(bigFile, "size", { value: 11 * 1024 * 1024 });
    await user.upload(fileInput, bigFile);
    expect(screen.getByRole("alert")).toHaveTextContent(/maximum allowed size/i);
    expect(uploadSpy).not.toHaveBeenCalled();
  });

  it("lists documents and supports deletion in DocumentLibraryPage", async () => {
    localStorage.setItem("secure_rag_access_token", "fake-jwt");
    vi.spyOn(apiClient, "getMe").mockResolvedValue(mockUser);
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      documents: [mockDoc],
      stats: { total: 1, completed: 1, failed: 0, processing: 0 },
    });
    const deleteSpy = vi.spyOn(apiClient, "deleteDocument").mockResolvedValue(undefined);
    const user = userEvent.setup();

    render(
      <AuthProvider>
        <MemoryRouter>
          <DocumentLibraryPage />
        </MemoryRouter>
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByText("q4_report.pdf")).toBeInTheDocument();
      expect(screen.getAllByText("Completed").length).toBeGreaterThanOrEqual(2);
    });

    await user.click(screen.getByRole("button", { name: /delete q4_report\.pdf/i }));
    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith("fake-jwt", "doc-1");
      expect(screen.queryByText("q4_report.pdf")).not.toBeInTheDocument();
    });
  });

  it("renders grounded chat answers and verified source citations", async () => {
    localStorage.setItem("secure_rag_access_token", "fake-jwt");
    vi.spyOn(apiClient, "getMe").mockResolvedValue(mockUser);
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      documents: [mockDoc],
      stats: { total: 1, completed: 1, failed: 0, processing: 0 },
    });
    vi.spyOn(apiClient, "createChatSession").mockResolvedValue({
      id: "sess-1",
      title: "What was Q4 revenue?",
      document_id: null,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    });

    const mockTurn: ChatTurnResponse = {
      session_id: "sess-1",
      user_message: {
        id: "m1",
        session_id: "sess-1",
        role: "user",
        content: "What was Q4 revenue?",
        sources: [],
        insufficient_context: false,
        created_at: "2026-01-01T00:00:01Z",
      },
      assistant_message: {
        id: "m2",
        session_id: "sess-1",
        role: "assistant",
        content: "Based on the report, Q4 revenue reached 12.4 million USD.",
        sources: [
          {
            document_id: "doc-1",
            document_name: "q4_report.pdf",
            page_number: 2,
            excerpt: "Revenue summary excerpt from page 2.",
            score: 0.91,
          },
        ],
        insufficient_context: false,
        created_at: "2026-01-01T00:00:02Z",
      },
    };
    vi.spyOn(apiClient, "sendChatMessage").mockResolvedValue(mockTurn);

    const user = userEvent.setup();
    render(
      <AuthProvider>
        <MemoryRouter initialEntries={["/chat"]}>
          <Routes>
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/chat/:sessionId" element={<ChatPage />} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/ask a question/i), "What was Q4 revenue?");
    await user.click(screen.getByRole("button", { name: /send/i }));

    await waitFor(() => {
      expect(screen.getByText(/Based on the report, Q4 revenue reached 12\.4 million USD\./i)).toBeInTheDocument();
      expect(screen.getByText("Page 2")).toBeInTheDocument();
      expect(screen.getByText(/Verified Sources \(1\)/i)).toBeInTheDocument();
    });
  });

  it("displays insufficient-context indicator when documents lack evidence", async () => {
    localStorage.setItem("secure_rag_access_token", "fake-jwt");
    vi.spyOn(apiClient, "getMe").mockResolvedValue(mockUser);
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      documents: [mockDoc],
      stats: { total: 1, completed: 1, failed: 0, processing: 0 },
    });
    vi.spyOn(apiClient, "createChatSession").mockResolvedValue({
      id: "sess-2",
      title: "Unknown topic",
      document_id: null,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    });
    vi.spyOn(apiClient, "sendChatMessage").mockResolvedValue({
      session_id: "sess-2",
      user_message: {
        id: "m3",
        session_id: "sess-2",
        role: "user",
        content: "What is the CEO's favorite color?",
        sources: [],
        insufficient_context: false,
        created_at: "2026-01-01T00:00:01Z",
      },
      assistant_message: {
        id: "m4",
        session_id: "sess-2",
        role: "assistant",
        content: "The uploaded documents do not contain sufficient relevant information.",
        sources: [],
        insufficient_context: true,
        created_at: "2026-01-01T00:00:02Z",
      },
    });

    const user = userEvent.setup();
    render(
      <AuthProvider>
        <MemoryRouter initialEntries={["/chat"]}>
          <Routes>
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/chat/:sessionId" element={<ChatPage />} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/ask a question/i), "What is the CEO's favorite color?");
    await user.click(screen.getByRole("button", { name: /send/i }));

    await waitFor(() => {
      expect(screen.getByText(/Insufficient evidence in uploaded documents/i)).toBeInTheDocument();
    });
  });
});

// Pure API client mapped strictly to existing FastAPI endpoints.
// Every request keeps cookies same-origin and avoids any browser storage.

export async function fetchHealth() {
  const response = await fetch("/health", { credentials: "same-origin" });
  if (!response.ok) {
    throw new Error("Unable to reach backend health endpoint.");
  }
  return response.json();
}

export async function fetchSessionStatus() {
  const response = await fetch("/sessions/status", { credentials: "same-origin" });
  if (!response.ok) {
    throw new Error("Unable to check session status.");
  }
  return response.json();
}

export async function fetchDocuments() {
  const response = await fetch("/documents", { credentials: "same-origin" });
  if (!response.ok) {
    throw new Error("Unable to load documents.");
  }
  return response.json();
}

export async function deleteDocumentById(documentId) {
  const response = await fetch(`/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
    credentials: "same-origin",
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "Could not delete document.");
  }
  return payload;
}

export async function clearAllSessionData() {
  const response = await fetch("/sessions/me", {
    method: "DELETE",
    credentials: "same-origin",
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "Could not clear session data.");
  }
  return payload;
}

export async function searchDocuments(query, topK = 10) {
  const response = await fetch("/documents/search", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: topK }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "Search failed.");
  }
  return payload;
}

export async function fetchSuggestedQuestions(documentIds = null, count = 5) {
  const body = { count };
  if (Array.isArray(documentIds) && documentIds.length > 0) {
    body.document_ids = documentIds;
  }
  const response = await fetch("/chat/suggested-questions", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "Could not generate suggested questions.");
  }
  return payload;
}

export async function summarizeDocumentById(documentId) {
  const response = await fetch(`/chat/summarize/${encodeURIComponent(documentId)}`, {
    method: "POST",
    credentials: "same-origin",
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "Could not summarize document.");
  }
  return payload;
}

// Must stay aligned with backend settings.max_upload_mb (20 * 1024 * 1024 bytes).
export const MAX_UPLOAD_MB = 20;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const UPLOAD_TIMEOUT_MS = 180000;

function extractErrorDetail(payload) {
  if (!payload) return "";
  if (typeof payload.detail === "string") return payload.detail.trim();
  if (Array.isArray(payload.detail)) {
    const msgs = payload.detail
      .map((item) => (item && typeof item.msg === "string" ? item.msg.trim() : ""))
      .filter(Boolean);
    if (msgs.length > 0) return msgs.join("; ");
  }
  return "";
}

function formatUploadHttpError(status, payload) {
  const detail = extractErrorDetail(payload);
  if (status === 400) {
    return detail || "Invalid file or upload request (HTTP 400).";
  }
  if (status === 413) {
    return detail || `File exceeds the ${MAX_UPLOAD_MB} MB upload limit (HTTP 413).`;
  }
  if (status === 415) {
    return detail || "Unsupported file format. Upload PDF, PPTX, or DOCX (HTTP 415).";
  }
  if (status === 422) {
    return detail || "Invalid upload parameters or unprocessable file request (HTTP 422).";
  }
  if (status === 503) {
    return detail || "Document processing service unavailable right now (HTTP 503).";
  }
  if (status >= 500) {
    return detail || "Backend processing or embedding failure while indexing the file (HTTP 500).";
  }
  return detail || `Upload failed (HTTP ${status}).`;
}

export function uploadDocumentWithProgress(file, onProgress) {
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();
    const encodedName = encodeURIComponent(file.name);
    xhr.open("POST", `/documents/upload?filename=${encodedName}`, true);
    xhr.withCredentials = true;
    xhr.timeout = UPLOAD_TIMEOUT_MS;

    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && event.total > 0 && typeof onProgress === "function") {
        const pct = Math.min(95, Math.round((event.loaded / event.total) * 95));
        onProgress(pct);
      }
    });

    xhr.addEventListener("load", () => {
      let payload = null;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch {
        payload = null;
      }

      if (xhr.status >= 200 && xhr.status < 300 && payload && payload.document_id) {
        resolve({ ok: true, status: xhr.status, data: payload });
      } else {
        resolve({
          ok: false,
          status: xhr.status,
          errorType: xhr.status >= 500 ? "server" : "http",
          error: formatUploadHttpError(xhr.status, payload),
        });
      }
    });

    xhr.addEventListener("error", () => {
      resolve({
        ok: false,
        status: 0,
        errorType: "network",
        error: "Cannot reach the backend server. Check that FastAPI is running.",
      });
    });

    xhr.addEventListener("timeout", () => {
      resolve({
        ok: false,
        status: 0,
        errorType: "timeout",
        error: "Upload timed out while processing the document. Please try again.",
      });
    });

    xhr.addEventListener("abort", () => {
      resolve({
        ok: false,
        status: 0,
        errorType: "abort",
        error: "Upload was canceled.",
      });
    });

    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.send(file);
  });
}

export async function streamAskQuestion({
  question,
  documentIds = null,
  topK = 5,
  signal,
  onEvent,
}) {
  const body = { question, top_k: topK };
  if (Array.isArray(documentIds) && documentIds.length > 0) {
    body.document_ids = documentIds;
  }

  const response = await fetch("/chat/ask", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok || !response.body) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || "Unable to get an answer right now.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      let event;
      try {
        event = JSON.parse(trimmed);
      } catch {
        continue;
      }
      if (typeof onEvent === "function") {
        onEvent(event);
      }
    }
  }

  if (buffer.trim()) {
    try {
      const finalEvent = JSON.parse(buffer.trim());
      if (typeof onEvent === "function") {
        onEvent(finalEvent);
      }
    } catch {
      // Ignore trailing partial fragment if stream ended unexpectedly.
    }
  }
}

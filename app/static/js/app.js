import {
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MB,
  clearAllSessionData,
  deleteDocumentById,
  fetchDocuments,
  fetchHealth,
  fetchSessionStatus,
  fetchSuggestedQuestions,
  searchDocuments,
  streamAskQuestion,
  summarizeDocumentById,
  uploadDocumentWithProgress,
} from "./api.js";
import {
  clearChildren,
  createCitationChip,
  createDocumentListItem,
  createMessageNode,
  createSkeletonCards,
  createSuggestionCard,
  createSvgIcon,
  createUploadCard,
  formatTimestamp,
  getFileExtension,
  renderFormattedText,
  showToast,
} from "./components.js";

// Strictly RAM-only UI state — zero localStorage, sessionStorage, or IndexedDB.
const state = {
  theme: "light", // In-memory preference only for the current page load.
  sidebarCollapsed: false,
  detailsPanelOpen: false,
  detailsTab: "info", // "info" | "source"
  documents: [],
  selectedDocIds: new Set(),
  activeDocId: null,
  extractedCache: new Map(), // document_id -> [{ location, text }]
  suggestedQuestions: [],
  isLoadingSuggestions: false,
  suggestionsError: "",
  isUploading: false,
  isStreaming: false,
  activeAbortController: null,
  topK: 5,
  lastQuestion: "",
  activeSourcePreview: null,
};

const ALLOWED_EXTS = [".pdf", ".pptx", ".docx"];
const LEGACY_EXTS = [".doc", ".ppt"];

const el = {
  htmlRoot: document.documentElement,
  appShell: document.getElementById("appShell"),
  sidebar: document.getElementById("sidebar"),
  sidebarBackdrop: document.getElementById("sidebarBackdrop"),
  sidebarToggleBtn: document.getElementById("sidebarToggleBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  docCountBadge: document.getElementById("docCountBadge"),
  scopeStatusText: document.getElementById("scopeStatusText"),
  documentList: document.getElementById("documentList"),
  emptyDocsState: document.getElementById("emptyDocsState"),
  clearAllBtn: document.getElementById("clearAllBtn"),
  openSettingsBtn: document.getElementById("openSettingsBtn"),
  ollamaStatus: document.getElementById("ollamaStatus"),
  ollamaStatusText: document.getElementById("ollamaStatusText"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeToggleLabel: document.getElementById("themeToggleLabel"),
  detailsToggleBtn: document.getElementById("detailsToggleBtn"),
  chatScrollArea: document.getElementById("chatScrollArea"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  browseBtn: document.getElementById("browseBtn"),
  uploadQueue: document.getElementById("uploadQueue"),
  welcomeView: document.getElementById("welcomeView"),
  welcomeUploadBtn: document.getElementById("welcomeUploadBtn"),
  suggestionsSection: document.getElementById("suggestionsSection"),
  suggestionsList: document.getElementById("suggestionsList"),
  suggestionsStatus: document.getElementById("suggestionsStatus"),
  refreshSuggestionsBtn: document.getElementById("refreshSuggestionsBtn"),
  chatMessages: document.getElementById("chatMessages"),
  chatForm: document.getElementById("chatForm"),
  questionInput: document.getElementById("questionInput"),
  composerScopePill: document.getElementById("composerScopePill"),
  composerHint: document.getElementById("composerHint"),
  sendBtn: document.getElementById("sendBtn"),
  stopBtn: document.getElementById("stopBtn"),
  detailsPanel: document.getElementById("detailsPanel"),
  closeDetailsBtn: document.getElementById("closeDetailsBtn"),
  tabDocInfo: document.getElementById("tabDocInfo"),
  tabSourcePreview: document.getElementById("tabSourcePreview"),
  detailsBody: document.getElementById("detailsBody"),
  confirmModal: document.getElementById("confirmModal"),
  confirmTitle: document.getElementById("confirmTitle"),
  confirmMessage: document.getElementById("confirmMessage"),
  confirmCancelBtn: document.getElementById("confirmCancelBtn"),
  confirmAcceptBtn: document.getElementById("confirmAcceptBtn"),
  settingsModal: document.getElementById("settingsModal"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  settingsThemeBtn: document.getElementById("settingsThemeBtn"),
  settingsDetailsBtn: document.getElementById("settingsDetailsBtn"),
  settingsTopK: document.getElementById("settingsTopK"),
  settingsSessionInfo: document.getElementById("settingsSessionInfo"),
  toastContainer: document.getElementById("toastContainer"),
};

let pendingConfirmAction = null;

function notify(message, type = "info") {
  showToast(el.toastContainer, message, type);
}

function isMobileViewport() {
  return window.matchMedia("(max-width: 960px)").matches;
}

function applyTheme(nextTheme) {
  state.theme = nextTheme === "dark" ? "dark" : "light";
  el.htmlRoot.setAttribute("data-theme", state.theme);
  const isDark = state.theme === "dark";
  el.themeToggleBtn.setAttribute("aria-pressed", String(isDark));
  el.themeToggleLabel.textContent = isDark ? "Light" : "Dark";
  el.settingsThemeBtn.textContent = isDark ? "Switch to light theme" : "Switch to dark theme";
}

function toggleSidebar() {
  if (isMobileViewport()) {
    const opening = !el.sidebar.classList.contains("open");
    el.sidebar.classList.toggle("open", opening);
    el.sidebarBackdrop.classList.toggle("hidden", !opening);
  } else {
    state.sidebarCollapsed = !state.sidebarCollapsed;
    el.appShell.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
    el.sidebarToggleBtn.setAttribute("aria-expanded", String(!state.sidebarCollapsed));
  }
}

function closeMobileSidebar() {
  el.sidebar.classList.remove("open");
  el.sidebarBackdrop.classList.add("hidden");
}

function setDetailsPanelOpen(isOpen, tab = state.detailsTab) {
  state.detailsPanelOpen = Boolean(isOpen);
  state.detailsTab = tab;
  el.detailsPanel.classList.toggle("hidden", !state.detailsPanelOpen);
  el.detailsToggleBtn.setAttribute("aria-expanded", String(state.detailsPanelOpen));
  el.settingsDetailsBtn.textContent = state.detailsPanelOpen
    ? "Hide inspector"
    : "Show inspector";
  renderDetailsPanel();
}

function scrollToBottom() {
  el.chatScrollArea.scrollTop = el.chatScrollArea.scrollHeight;
}

function updateComposerState() {
  const hasText = el.questionInput.value.trim().length > 0;
  el.sendBtn.disabled = state.isStreaming || !hasText;
  el.sendBtn.classList.toggle("hidden", state.isStreaming);
  el.stopBtn.classList.toggle("hidden", !state.isStreaming);
  el.questionInput.disabled = state.isStreaming;

  const selectedCount = state.selectedDocIds.size;
  const totalCount = state.documents.length;

  if (totalCount === 0) {
    el.composerScopePill.textContent = "No documents added yet.";
    el.composerHint.textContent = "Add a PDF, PowerPoint or Word file to start querying.";
  } else if (selectedCount > 0 && selectedCount < totalCount) {
    el.composerScopePill.textContent = `Scope: ${selectedCount} of ${totalCount} selected`;
    el.composerHint.textContent = hasText
      ? "Enter to send · Shift+Enter for new line"
      : "Ask a question about the selected documents.";
  } else {
    el.composerScopePill.textContent = `Scope: All ${totalCount} document${totalCount > 1 ? "s" : ""}`;
    el.composerHint.textContent = hasText
      ? "Enter to send · Shift+Enter for new line"
      : "Ask a question or pick a prompt from Explore your documents.";
  }
}

function autoResizeInput() {
  el.questionInput.style.height = "auto";
  el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 160)}px`;
  updateComposerState();
}

function getActiveDocumentFilter() {
  if (state.selectedDocIds.size > 0 && state.selectedDocIds.size < state.documents.length) {
    return Array.from(state.selectedDocIds);
  }
  return null;
}

function openConfirmDialog({ title, message, confirmLabel, onConfirm }) {
  el.confirmTitle.textContent = title;
  el.confirmMessage.textContent = message;
  el.confirmAcceptBtn.textContent = confirmLabel || "Confirm";
  pendingConfirmAction = onConfirm;
  el.confirmModal.classList.remove("hidden");
  el.confirmCancelBtn.focus();
}

function closeConfirmDialog() {
  pendingConfirmAction = null;
  el.confirmModal.classList.add("hidden");
}

async function openSettingsModal() {
  el.settingsModal.classList.remove("hidden");
  el.settingsTopK.value = String(state.topK);
  el.settingsSessionInfo.textContent = "Checking current session status…";
  try {
    const status = await fetchSessionStatus();
    el.settingsSessionInfo.textContent = status.active
      ? `Active session · ${status.document_count} document(s), ${status.chunk_count} chunks · Auto-expires after ${status.expires_in_minutes} min of inactivity.`
      : `No active session yet · Upload a document to start an isolated RAM-only session (${status.expires_in_minutes} min TTL).`;
  } catch {
    el.settingsSessionInfo.textContent = "Unable to load session status right now.";
  }
}

function closeSettingsModal() {
  el.settingsModal.classList.add("hidden");
}

// ---------- Rendering ----------

function renderDocuments() {
  clearChildren(el.documentList);
  el.docCountBadge.textContent = String(state.documents.length);

  if (state.documents.length === 0) {
    el.emptyDocsState.classList.remove("hidden");
    el.scopeStatusText.textContent = "No documents added yet.";
    updateComposerState();
    return;
  }

  el.emptyDocsState.classList.add("hidden");
  const filter = getActiveDocumentFilter();
  el.scopeStatusText.textContent = filter
    ? `Filtering to ${filter.length} selected`
    : "All documents active";

  for (const doc of state.documents) {
    const item = createDocumentListItem(doc, {
      isSelected: state.selectedDocIds.has(doc.document_id),
      isActive: state.activeDocId === doc.document_id,
      onToggleSelect(docId, checked) {
        if (checked) {
          state.selectedDocIds.add(docId);
        } else {
          state.selectedDocIds.delete(docId);
        }
        renderDocuments();
        updateComposerState();
      },
      onInspect(selectedDoc) {
        state.activeDocId = selectedDoc.document_id;
        renderDocuments();
        setDetailsPanelOpen(true, "info");
        closeMobileSidebar();
      },
      onSummarize(selectedDoc) {
        state.activeDocId = selectedDoc.document_id;
        renderDocuments();
        handleSummarizeDocument(selectedDoc);
        closeMobileSidebar();
      },
      onDelete(targetDoc) {
        openConfirmDialog({
          title: "Delete document?",
          message: `Remove "${targetDoc.filename}" and its indexed chunks from your current session?`,
          confirmLabel: "Delete",
          onConfirm: () => handleDeleteDocument(targetDoc),
        });
      },
    });
    el.documentList.appendChild(item);
  }

  updateComposerState();
}

function renderSuggestions() {
  clearChildren(el.suggestionsList);

  if (state.documents.length === 0) {
    el.suggestionsSection.classList.add("hidden");
    el.suggestionsStatus.textContent = "";
    return;
  }

  el.suggestionsSection.classList.remove("hidden");
  el.refreshSuggestionsBtn.disabled = state.isLoadingSuggestions || state.isStreaming;

  if (state.isLoadingSuggestions) {
    el.suggestionsStatus.textContent = "Preparing questions from your documents…";
    el.suggestionsList.appendChild(createSkeletonCards(5));
    return;
  }

  if (state.suggestionsError) {
    el.suggestionsStatus.textContent = state.suggestionsError;
    return;
  }

  if (state.suggestedQuestions.length === 0) {
    el.suggestionsStatus.textContent = "Select Refresh to generate questions from your documents.";
    return;
  }

  el.suggestionsStatus.textContent = "";
  for (const item of state.suggestedQuestions) {
    el.suggestionsList.appendChild(
      createSuggestionCard(item, {
        disabled: state.isStreaming,
        onSelect(question) {
          el.questionInput.value = question;
          autoResizeInput();
          handleAskQuestion(question);
        },
      })
    );
  }
}

function addDetailRow(container, label, value) {
  const row = document.createElement("div");
  row.className = "detail-row";
  const dt = document.createElement("span");
  dt.className = "detail-label";
  dt.textContent = label;
  const dd = document.createElement("span");
  dd.className = "detail-value";
  dd.textContent = value;
  row.appendChild(dt);
  row.appendChild(dd);
  container.appendChild(row);
}

function renderDetailsPanel() {
  el.tabDocInfo.classList.toggle("active", state.detailsTab === "info");
  el.tabSourcePreview.classList.toggle("active", state.detailsTab === "source");
  el.tabDocInfo.setAttribute("aria-selected", String(state.detailsTab === "info"));
  el.tabSourcePreview.setAttribute("aria-selected", String(state.detailsTab === "source"));

  clearChildren(el.detailsBody);

  if (state.detailsTab === "source") {
    const src = state.activeSourcePreview;
    if (!src) {
      const empty = document.createElement("div");
      empty.className = "panel-empty";
      empty.textContent =
        "Select any citation beneath a response to inspect the referenced source excerpt.";
      el.detailsBody.appendChild(empty);
      return;
    }

    const head = document.createElement("div");
    head.className = "panel-card";
    const title = document.createElement("h3");
    title.className = "panel-card-title";
    title.textContent = src.filename || "Document";
    const meta = document.createElement("p");
    meta.className = "panel-card-meta";
    meta.textContent =
      typeof src.relevance_label === "string" && src.relevance_label.trim()
        ? `${src.location} · ${src.relevance_label.trim()}`
        : src.location || "Source excerpt";
    head.appendChild(title);
    head.appendChild(meta);
    el.detailsBody.appendChild(head);

    if (src.loading) {
      el.detailsBody.appendChild(createSkeletonCards(1));
      return;
    }

    if (src.error) {
      const errCard = document.createElement("div");
      errCard.className = "panel-empty";
      errCard.textContent = src.error;
      el.detailsBody.appendChild(errCard);
      return;
    }

    for (const excerpt of src.excerpts || []) {
      const card = document.createElement("div");
      card.className = "source-excerpt-card";
      const lbl = document.createElement("div");
      lbl.className = "source-excerpt-label";
      lbl.textContent = excerpt.label;
      const body = document.createElement("div");
      body.className = "source-excerpt-text";
      body.textContent = excerpt.text;
      card.appendChild(lbl);
      card.appendChild(body);
      el.detailsBody.appendChild(card);
    }

    return;
  }

  // Document info tab — shows only real backend-provided metadata.
  const doc =
    state.documents.find((d) => d.document_id === state.activeDocId) ||
    state.documents[0] ||
    null;

  if (!doc) {
    const empty = document.createElement("div");
    empty.className = "panel-empty";
    empty.textContent = "Add a document and select it from the sidebar to review its details.";
    el.detailsBody.appendChild(empty);
    return;
  }

  const card = document.createElement("div");
  card.className = "panel-card";

  const ext = getFileExtension(doc.filename) || "FILE";
  const badge = document.createElement("span");
  badge.className = `file-badge file-badge-${ext.toLowerCase()}`;
  badge.textContent = ext;

  const title = document.createElement("h3");
  title.className = "panel-card-title";
  title.textContent = doc.filename;

  const statusPill = document.createElement("span");
  statusPill.className = "status-chip status-chip-ok";
  statusPill.textContent = "Indexed in RAM";

  card.appendChild(badge);
  card.appendChild(title);
  card.appendChild(statusPill);
  el.detailsBody.appendChild(card);

  const metaBox = document.createElement("div");
  metaBox.className = "detail-list";
  addDetailRow(metaBox, "File type", ext);
  addDetailRow(metaBox, "Pages / sections", String(doc.pages_or_slides));
  addDetailRow(metaBox, "Indexed chunks", String(doc.chunk_count));
  addDetailRow(metaBox, "Uploaded", formatTimestamp(doc.uploaded_at));
  addDetailRow(metaBox, "Storage", "Server RAM only");
  el.detailsBody.appendChild(metaBox);

  const actions = document.createElement("div");
  actions.className = "panel-actions";

  const filterBtn = document.createElement("button");
  filterBtn.type = "button";
  filterBtn.className = "btn btn-secondary btn-full";
  const isFilteredToOnly =
    state.selectedDocIds.size === 1 && state.selectedDocIds.has(doc.document_id);
  filterBtn.textContent = isFilteredToOnly
    ? "Search all documents"
    : "Focus chat on this document";
  filterBtn.addEventListener("click", () => {
    state.selectedDocIds.clear();
    if (!isFilteredToOnly) {
      state.selectedDocIds.add(doc.document_id);
    }
    renderDocuments();
    renderDetailsPanel();
  });

  const sumBtn = document.createElement("button");
  sumBtn.type = "button";
  sumBtn.className = "btn btn-primary btn-full";
  sumBtn.textContent = "Summarize document";
  sumBtn.addEventListener("click", () => handleSummarizeDocument(doc));

  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.className = "btn btn-danger-outline btn-full";
  delBtn.textContent = "Delete document";
  delBtn.addEventListener("click", () => {
    openConfirmDialog({
      title: "Delete document?",
      message: `Remove "${doc.filename}" and its indexed chunks from your current session?`,
      confirmLabel: "Delete",
      onConfirm: () => handleDeleteDocument(doc),
    });
  });

  actions.appendChild(filterBtn);
  actions.appendChild(sumBtn);
  actions.appendChild(delBtn);
  el.detailsBody.appendChild(actions);
}

// ---------- Actions ----------

async function refreshHealth() {
  try {
    const data = await fetchHealth();
    if (data.ollama === "connected" && data.model_available) {
      el.ollamaStatus.className = "status-pill status-online";
      el.ollamaStatusText.textContent = `Ready · ${data.model}`;
    } else if (data.ollama === "connected") {
      el.ollamaStatus.className = "status-pill";
      el.ollamaStatusText.textContent = "Ollama connected · model missing";
    } else {
      el.ollamaStatus.className = "status-pill status-offline";
      el.ollamaStatusText.textContent = "Ollama disconnected";
    }
  } catch {
    el.ollamaStatus.className = "status-pill status-offline";
    el.ollamaStatusText.textContent = "Backend unreachable";
  }
}

async function refreshDocuments() {
  try {
    const data = await fetchDocuments();
    state.documents = Array.isArray(data.documents) ? data.documents : [];
    const validIds = new Set(state.documents.map((d) => d.document_id));
    for (const id of Array.from(state.selectedDocIds)) {
      if (!validIds.has(id)) state.selectedDocIds.delete(id);
    }
    if (state.activeDocId && !validIds.has(state.activeDocId)) {
      state.activeDocId = state.documents[0]?.document_id || null;
    } else if (!state.activeDocId && state.documents.length > 0) {
      state.activeDocId = state.documents[0].document_id;
    }
    renderDocuments();
    if (state.detailsPanelOpen) renderDetailsPanel();
  } catch {
    notify("Could not refresh document list.", "error");
  }
}

async function refreshSuggestedQuestions() {
  if (state.documents.length === 0) {
    state.suggestedQuestions = [];
    state.suggestionsError = "";
    renderSuggestions();
    return;
  }

  state.isLoadingSuggestions = true;
  state.suggestionsError = "";
  renderSuggestions();

  try {
    const data = await fetchSuggestedQuestions(getActiveDocumentFilter(), 5);
    state.suggestedQuestions = Array.isArray(data.questions) ? data.questions : [];
  } catch (err) {
    state.suggestedQuestions = [];
    state.suggestionsError = err.message || "Unable to load suggested questions.";
  } finally {
    state.isLoadingSuggestions = false;
    renderSuggestions();
  }
}

const inFlightUploads = new WeakSet();

async function runSingleUpload(file, existingUi = null) {
  const ui =
    existingUi ||
    createUploadCard(file, {
      onRetry: async (retryFile, retryUi) => {
        if (inFlightUploads.has(retryUi) || retryUi.card.classList.contains("is-done")) {
          return;
        }
        const ok = await runSingleUpload(retryFile, retryUi);
        if (ok) {
          refreshSuggestedQuestions();
        }
      },
    });

  if (!existingUi) {
    el.uploadQueue.appendChild(ui.card);
  }

  if (inFlightUploads.has(ui) || ui.card.classList.contains("is-done")) {
    return false;
  }

  const lower = file.name.toLowerCase();
  if (LEGACY_EXTS.some((ext) => lower.endsWith(ext))) {
    ui.setError("Legacy .doc/.ppt files are not supported. Convert to .docx/.pptx.", false);
    return false;
  }
  if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
    ui.setError("Unsupported file type. Upload PDF, PPTX, or DOCX.", false);
    return false;
  }
  if (file.size === 0) {
    ui.setError("Empty file cannot be uploaded.", false);
    return false;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    ui.setError(`File size must not exceed ${MAX_UPLOAD_MB} MB.`, false);
    return false;
  }

  inFlightUploads.add(ui);
  ui.setProgress(8, "Uploading…");

  try {
    const result = await uploadDocumentWithProgress(file, (pct) => {
      ui.setProgress(
        pct,
        pct >= 95 ? "Parsing & embedding in RAM…" : `Uploading ${pct}%`
      );
    });

    if (result.ok) {
      const payload = result.data;
      ui.setSuccess(`Ready · ${payload.chunk_count} chunks`);
      if (Array.isArray(payload.content)) {
        state.extractedCache.set(payload.document_id, payload.content);
      }
      state.activeDocId = payload.document_id;
      await refreshDocuments();
      notify("Document added successfully.", "success");
      return true;
    }

    if (result.errorType === "network") {
      refreshHealth();
    }
    const canRetry = result.errorType === "network" || result.errorType === "timeout" || result.status >= 500;
    ui.setError(result.error, canRetry);
    notify(result.error, "error");
    return false;
  } finally {
    inFlightUploads.delete(ui);
  }
}

async function handleFilesSelected(fileList) {
  if (!fileList || fileList.length === 0 || state.isUploading) return;
  state.isUploading = true;

  let uploadedAny = false;
  for (const file of Array.from(fileList)) {
    const ok = await runSingleUpload(file);
    if (ok) uploadedAny = true;
  }

  state.isUploading = false;
  el.fileInput.value = "";

  if (uploadedAny) {
    refreshSuggestedQuestions();
  }
}

async function handleDeleteDocument(doc) {
  try {
    await deleteDocumentById(doc.document_id);
    state.extractedCache.delete(doc.document_id);
    state.selectedDocIds.delete(doc.document_id);
    if (state.activeSourcePreview?.document_id === doc.document_id) {
      state.activeSourcePreview = null;
    }
    await refreshDocuments();
    notify(`Deleted "${doc.filename}".`, "info");
    refreshSuggestedQuestions();
  } catch (err) {
    notify(err.message || "Failed to delete document.", "error");
  }
}

async function handleClearAllData() {
  if (state.activeAbortController) {
    state.activeAbortController.abort();
  }

  try {
    await clearAllSessionData();
  } catch (err) {
    notify(err.message || "Failed to clear session data.", "error");
    return;
  }

  state.documents = [];
  state.selectedDocIds.clear();
  state.activeDocId = null;
  state.extractedCache.clear();
  state.suggestedQuestions = [];
  state.suggestionsError = "";
  state.lastQuestion = "";
  state.activeSourcePreview = null;

  clearChildren(el.uploadQueue);
  resetConversationView();
  renderDocuments();
  renderSuggestions();
  setDetailsPanelOpen(false);
  closeMobileSidebar();
  notify("Session cleared. All documents and conversation data were removed.", "success");
}

function resetConversationView() {
  clearChildren(el.chatMessages);
  el.welcomeView.classList.remove("hidden");
  state.lastQuestion = "";
}

function populateMessageActions(actionsBar, { getAnswerText, onRegenerate, onRetry, showRetry = false }) {
  clearChildren(actionsBar);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "msg-action-btn";
  copyBtn.appendChild(createSvgIcon("copy", 13));
  const copyLabel = document.createElement("span");
  copyLabel.textContent = "Copy";
  copyBtn.appendChild(copyLabel);
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getAnswerText());
      copyLabel.textContent = "Copied";
      notify("Answer copied to clipboard.", "success");
      setTimeout(() => {
        copyLabel.textContent = "Copy";
      }, 1800);
    } catch {
      notify("Could not copy to clipboard.", "error");
    }
  });
  actionsBar.appendChild(copyBtn);

  if (typeof onRegenerate === "function") {
    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "msg-action-btn";
    regenBtn.appendChild(createSvgIcon("refresh", 13));
    regenBtn.appendChild(document.createTextNode("Regenerate"));
    regenBtn.addEventListener("click", () => {
      if (!state.isStreaming) onRegenerate();
    });
    actionsBar.appendChild(regenBtn);
  }

  if (showRetry && typeof onRetry === "function") {
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "msg-action-btn msg-action-retry";
    retryBtn.appendChild(createSvgIcon("refresh", 13));
    retryBtn.appendChild(document.createTextNode("Retry"));
    retryBtn.addEventListener("click", () => {
      if (!state.isStreaming) onRetry();
    });
    actionsBar.appendChild(retryBtn);
  }

  actionsBar.classList.remove("hidden");
}

function renderMessageCitations(citationsBar, citations, referenceQuestion) {
  clearChildren(citationsBar);
  if (!Array.isArray(citations) || citations.length === 0) {
    citationsBar.classList.add("hidden");
    return;
  }

  for (const cite of citations) {
    citationsBar.appendChild(
      createCitationChip(cite, (clickedCite) => openCitationPreview(clickedCite, referenceQuestion))
    );
  }
  citationsBar.classList.remove("hidden");
}

async function openCitationPreview(cite, referenceQuestion) {
  state.activeDocId = cite.document_id || state.activeDocId;
  renderDocuments();

  // Check exact extracted section stored in RAM from this tab's upload first.
  const cachedSections = cite.document_id ? state.extractedCache.get(cite.document_id) : null;
  if (Array.isArray(cachedSections)) {
    const match = cachedSections.find((sec) => sec.location === cite.location);
    if (match && match.text) {
      state.activeSourcePreview = {
        document_id: cite.document_id,
        filename: cite.filename,
        location: cite.location,
        relevance_label: cite.relevance_label || "",
        excerpts: [{ label: `Extracted content · ${cite.location}`, text: match.text }],
      };
      setDetailsPanelOpen(true, "source");
      return;
    }
  }

  // Otherwise query existing POST /documents/search endpoint (never invents a viewer endpoint).
  state.activeSourcePreview = {
    document_id: cite.document_id,
    filename: cite.filename,
    location: cite.location,
    relevance_label: cite.relevance_label || "",
    loading: true,
    excerpts: [],
  };
  setDetailsPanelOpen(true, "source");

  try {
    const query = (referenceQuestion || state.lastQuestion || cite.location || "").trim();
    const data = await searchDocuments(query, 10);
    const hits = (data.results || []).filter(
      (r) =>
        (!cite.document_id || r.document_id === cite.document_id) &&
        (!cite.location || r.location === cite.location)
    );

    if (hits.length === 0) {
      state.activeSourcePreview = {
        ...state.activeSourcePreview,
        loading: false,
        error: "Source verified in session. Re-upload this file in the current tab to view the full raw page text.",
      };
    } else {
      state.activeSourcePreview = {
        ...state.activeSourcePreview,
        loading: false,
        excerpts: hits.map((hit) => ({
          label: `Indexed chunk #${hit.chunk_index + 1} · ${hit.location}`,
          text: hit.text,
        })),
      };
    }
  } catch {
    state.activeSourcePreview = {
      ...state.activeSourcePreview,
      loading: false,
      error: "Unable to load source excerpt right now.",
    };
  }
  renderDetailsPanel();
}

async function handleSummarizeDocument(doc) {
  if (state.isStreaming) return;
  state.isStreaming = true;
  updateComposerState();

  el.welcomeView.classList.add("hidden");
  const userMsg = createMessageNode("user", `Summarize ${doc.filename}`);
  el.chatMessages.appendChild(userMsg.article);

  const aiMsg = createMessageNode("assistant", "", { loading: true });
  el.chatMessages.appendChild(aiMsg.article);
  scrollToBottom();

  let summaryText = "";
  try {
    const data = await summarizeDocumentById(doc.document_id);
    summaryText = data.summary || "No summary returned.";
    renderFormattedText(aiMsg.bubble, summaryText);
    renderMessageCitations(aiMsg.citationsBar, data.citations || [], `Summary of ${doc.filename}`);
    populateMessageActions(aiMsg.actionsBar, {
      getAnswerText: () => summaryText,
      onRegenerate: () => handleSummarizeDocument(doc),
    });
  } catch (err) {
    aiMsg.article.classList.add("is-error");
    summaryText = err.message || "Could not summarize this document.";
    renderFormattedText(aiMsg.bubble, summaryText);
    populateMessageActions(aiMsg.actionsBar, {
      getAnswerText: () => summaryText,
      showRetry: true,
      onRetry: () => handleSummarizeDocument(doc),
    });
  } finally {
    state.isStreaming = false;
    updateComposerState();
    scrollToBottom();
  }
}

async function handleAskQuestion(rawQuestion) {
  const question = String(rawQuestion || "").trim();
  if (!question || state.isStreaming) return;

  state.isStreaming = true;
  state.lastQuestion = question;
  state.activeAbortController = new AbortController();
  el.questionInput.value = "";
  autoResizeInput();
  renderSuggestions();

  el.welcomeView.classList.add("hidden");
  const userMsg = createMessageNode("user", question);
  el.chatMessages.appendChild(userMsg.article);

  const aiMsg = createMessageNode("assistant", "", { loading: true });
  el.chatMessages.appendChild(aiMsg.article);
  scrollToBottom();

  let fullText = "";
  let citations = [];
  let firstToken = false;
  let hadError = false;
  let wasStopped = false;

  try {
    await streamAskQuestion({
      question,
      documentIds: getActiveDocumentFilter(),
      topK: state.topK,
      signal: state.activeAbortController.signal,
      onEvent(event) {
        if (event.type === "metadata") {
          citations = Array.isArray(event.citations) ? event.citations : [];
        } else if (event.type === "token") {
          if (!firstToken) {
            firstToken = true;
            aiMsg.bubble.classList.add("streaming-cursor");
          }
          fullText += event.content || "";
          renderFormattedText(aiMsg.bubble, fullText);
          scrollToBottom();
        } else if (event.type === "error") {
          hadError = true;
          aiMsg.bubble.classList.remove("streaming-cursor");
          aiMsg.article.classList.add("is-error");
          fullText = event.detail || "Local Ollama service is unavailable.";
          renderFormattedText(aiMsg.bubble, fullText);
        } else if (event.type === "done") {
          aiMsg.bubble.classList.remove("streaming-cursor");
          fullText = event.answer || fullText;
          renderFormattedText(aiMsg.bubble, fullText);
          const finalCitations = Array.isArray(event.citations)
            ? event.citations
            : citations;
          renderMessageCitations(aiMsg.citationsBar, finalCitations, question);
        }
      },
    });
  } catch (err) {
    aiMsg.bubble.classList.remove("streaming-cursor");
    if (err && err.name === "AbortError") {
      wasStopped = true;
      if (!fullText) {
        fullText = "Generation stopped.";
      } else {
        fullText = `${fullText}\n\n(Generation stopped)`;
      }
      renderFormattedText(aiMsg.bubble, fullText);
    } else {
      hadError = true;
      aiMsg.article.classList.add("is-error");
      fullText = err.message || "Network error while contacting the backend.";
      renderFormattedText(aiMsg.bubble, fullText);
    }
  } finally {
    aiMsg.bubble.classList.remove("streaming-cursor");
    state.activeAbortController = null;
    state.isStreaming = false;
    populateMessageActions(aiMsg.actionsBar, {
      getAnswerText: () => fullText,
      onRegenerate: !hadError && !wasStopped ? () => handleAskQuestion(question) : null,
      showRetry: hadError || wasStopped,
      onRetry: () => handleAskQuestion(question),
    });
    renderSuggestions();
    updateComposerState();
    el.questionInput.focus();
    scrollToBottom();
  }
}

// ---------- Event Listeners ----------

el.sidebarToggleBtn.addEventListener("click", toggleSidebar);
el.closeSidebarBtn.addEventListener("click", closeMobileSidebar);
el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

el.themeToggleBtn.addEventListener("click", () => {
  applyTheme(state.theme === "light" ? "dark" : "light");
});
el.settingsThemeBtn.addEventListener("click", () => {
  applyTheme(state.theme === "light" ? "dark" : "light");
});

el.detailsToggleBtn.addEventListener("click", () => {
  setDetailsPanelOpen(!state.detailsPanelOpen);
});
el.closeDetailsBtn.addEventListener("click", () => setDetailsPanelOpen(false));
el.settingsDetailsBtn.addEventListener("click", () => {
  setDetailsPanelOpen(!state.detailsPanelOpen);
});

el.tabDocInfo.addEventListener("click", () => {
  state.detailsTab = "info";
  renderDetailsPanel();
});
el.tabSourcePreview.addEventListener("click", () => {
  state.detailsTab = "source";
  renderDetailsPanel();
});

el.newChatBtn.addEventListener("click", () => {
  if (state.activeAbortController) state.activeAbortController.abort();
  resetConversationView();
  closeMobileSidebar();
  notify("Started a new conversation. Added documents remain available.", "info");
});

el.clearAllBtn.addEventListener("click", () => {
  openConfirmDialog({
    title: "Clear session?",
    message:
      "This removes all added documents, vector indexes, conversation history, and your session cookie from server RAM.",
    confirmLabel: "Clear session",
    onConfirm: handleClearAllData,
  });
});

el.confirmCancelBtn.addEventListener("click", closeConfirmDialog);
el.confirmAcceptBtn.addEventListener("click", () => {
  const action = pendingConfirmAction;
  closeConfirmDialog();
  if (typeof action === "function") action();
});

el.openSettingsBtn.addEventListener("click", openSettingsModal);
el.closeSettingsBtn.addEventListener("click", closeSettingsModal);
el.settingsTopK.addEventListener("change", () => {
  const parsed = Number.parseInt(el.settingsTopK.value, 10);
  if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 10) {
    state.topK = parsed;
    notify(`Retrieval set to top ${state.topK} chunks.`, "info");
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    if (!el.confirmModal.classList.contains("hidden")) closeConfirmDialog();
    else if (!el.settingsModal.classList.contains("hidden")) closeSettingsModal();
    else if (isMobileViewport() && el.sidebar.classList.contains("open")) closeMobileSidebar();
  }
});

el.refreshSuggestionsBtn.addEventListener("click", refreshSuggestedQuestions);
el.browseBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  el.fileInput.click();
});
el.welcomeUploadBtn.addEventListener("click", () => el.fileInput.click());
el.dropZone.addEventListener("click", () => el.fileInput.click());
el.dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    el.fileInput.click();
  }
});
el.fileInput.addEventListener("change", (event) => handleFilesSelected(event.target.files));

["dragenter", "dragover"].forEach((evtName) => {
  el.dropZone.addEventListener(evtName, (event) => {
    event.preventDefault();
    el.dropZone.classList.add("drag-over");
  });
});
["dragleave", "drop"].forEach((evtName) => {
  el.dropZone.addEventListener(evtName, (event) => {
    event.preventDefault();
    el.dropZone.classList.remove("drag-over");
  });
});
el.dropZone.addEventListener("drop", (event) => {
  if (event.dataTransfer?.files) {
    handleFilesSelected(event.dataTransfer.files);
  }
});

el.questionInput.addEventListener("input", autoResizeInput);
el.questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!el.sendBtn.disabled) {
      handleAskQuestion(el.questionInput.value);
    }
  }
});

el.chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  handleAskQuestion(el.questionInput.value);
});

el.stopBtn.addEventListener("click", () => {
  if (state.activeAbortController) {
    state.activeAbortController.abort();
  }
});

window.addEventListener("resize", () => {
  if (!isMobileViewport()) {
    closeMobileSidebar();
  }
});

// Subtle pointer-driven 3D parallax for the hero scene.
// Automatically pauses when offscreen, tab is hidden, or reduced-motion is enabled.
function initHero3DScene() {
  const stage = document.getElementById("heroStage");
  const scene = document.getElementById("heroScene");
  if (!stage || !scene) return;

  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  let isVisible = true;
  let rafId = null;
  let targetX = 10;
  let targetY = -16;

  const setPaused = (paused) => {
    stage.classList.toggle("is-paused", paused);
  };

  const applyTilt = () => {
    rafId = null;
    scene.style.setProperty("--tilt-x", `${targetX.toFixed(2)}deg`);
    scene.style.setProperty("--tilt-y", `${targetY.toFixed(2)}deg`);
  };

  const scheduleTilt = (rx, ry) => {
    if (prefersReduced.matches || !isVisible || document.hidden) return;
    targetX = rx;
    targetY = ry;
    if (rafId === null) {
      rafId = window.requestAnimationFrame(applyTilt);
    }
  };

  stage.addEventListener("pointermove", (event) => {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const normX = (event.clientX - rect.left) / rect.width - 0.5;
    const normY = (event.clientY - rect.top) / rect.height - 0.5;
    scheduleTilt(10 - normY * 10, -16 + normX * 14);
  });

  stage.addEventListener("pointerleave", () => {
    scheduleTilt(10, -16);
  });

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        isVisible = Boolean(entries[0]?.isIntersecting);
        setPaused(!isVisible || document.hidden || prefersReduced.matches);
      },
      { threshold: 0.05 }
    );
    observer.observe(stage);
  }

  document.addEventListener("visibilitychange", () => {
    setPaused(document.hidden || !isVisible || prefersReduced.matches);
  });

  if (typeof prefersReduced.addEventListener === "function") {
    prefersReduced.addEventListener("change", () => {
      setPaused(prefersReduced.matches || document.hidden || !isVisible);
    });
  }

  setPaused(prefersReduced.matches || document.hidden);
}

// Boot
applyTheme("light");
updateComposerState();
initHero3DScene();
refreshHealth();
refreshDocuments().then(() => {
  if (state.documents.length > 0) {
    refreshSuggestedQuestions();
  }
});

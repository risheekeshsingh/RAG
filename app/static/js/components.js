// Reusable XSS-safe DOM builders.
// All text is inserted with textContent / createTextNode — never raw HTML strings.

const SVG_NS = "http://www.w3.org/2000/svg";

export function clearChildren(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function createSvgIcon(name, size = 16) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.9");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");

  const add = (tag, attrs) => {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, v);
    }
    svg.appendChild(el);
  };

  if (name === "file") {
    add("path", { d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" });
    add("polyline", { points: "14 2 14 8 20 8" });
  } else if (name === "trash") {
    add("polyline", { points: "3 6 5 6 21 6" });
    add("path", { d: "M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" });
    add("path", { d: "M10 11v6" });
    add("path", { d: "M14 11v6" });
  } else if (name === "spark") {
    add("path", { d: "M12 3l1.9 4.6L18.5 9.5l-4.6 1.9L12 16l-1.9-4.6L5.5 9.5l4.6-1.9L12 3z" });
  } else if (name === "copy") {
    add("rect", { x: "9", y: "9", width: "13", height: "13", rx: "2", ry: "2" });
    add("path", { d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" });
  } else if (name === "refresh") {
    add("polyline", { points: "23 4 23 10 17 10" });
    add("path", { d: "M20.49 15a9 9 0 1 1-2.12-9.36L23 10" });
  } else if (name === "check") {
    add("polyline", { points: "20 6 9 17 4 12" });
  } else if (name === "alert") {
    add("circle", { cx: "12", cy: "12", r: "10" });
    add("line", { x1: "12", y1: "8", x2: "12", y2: "12" });
    add("line", { x1: "12", y1: "16", x2: "12.01", y2: "16" });
  } else if (name === "info") {
    add("circle", { cx: "12", cy: "12", r: "10" });
    add("line", { x1: "12", y1: "16", x2: "12", y2: "12" });
    add("line", { x1: "12", y1: "8", x2: "12.01", y2: "8" });
  } else if (name === "close") {
    add("line", { x1: "18", y1: "6", x2: "6", y2: "18" });
    add("line", { x1: "6", y1: "6", x2: "18", y2: "18" });
  } else if (name === "book") {
    add("path", { d: "M4 19.5A2.5 2.5 0 0 1 6.5 17H20" });
    add("path", { d: "M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" });
  } else if (name === "arrow-up-right") {
    add("line", { x1: "7", y1: "17", x2: "17", y2: "7" });
    add("polyline", { points: "7 7 17 7 17 17" });
  }

  return svg;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function getFileExtension(filename) {
  const idx = String(filename || "").lastIndexOf(".");
  if (idx === -1) return "";
  return String(filename).slice(idx + 1).toUpperCase();
}

export function formatTimestamp(isoString) {
  if (!isoString) return "Not provided";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "Not provided";
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function appendInlineFormatting(container, text) {
  // Supports safe **bold** and `code` spans using DOM nodes only.
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      container.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      container.appendChild(strong);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      container.appendChild(code);
    }
    lastIndex = tokenRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    container.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

export function renderFormattedText(target, rawText) {
  clearChildren(target);
  const lines = String(rawText || "").split(/\r?\n/);
  let listEl = null;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      listEl = null;
      continue;
    }

    const bulletMatch = trimmed.match(/^[-*•]\s+(.*)$/);
    const orderedMatch = trimmed.match(/^\d+\.\s+(.*)$/);
    const headingMatch = trimmed.match(/^#{1,3}\s+(.*)$/);

    if (headingMatch) {
      listEl = null;
      const heading = document.createElement("h4");
      heading.className = "msg-heading";
      appendInlineFormatting(heading, headingMatch[1]);
      target.appendChild(heading);
    } else if (bulletMatch) {
      if (!listEl || listEl.tagName !== "UL") {
        listEl = document.createElement("ul");
        target.appendChild(listEl);
      }
      const li = document.createElement("li");
      appendInlineFormatting(li, bulletMatch[1]);
      listEl.appendChild(li);
    } else if (orderedMatch) {
      if (!listEl || listEl.tagName !== "OL") {
        listEl = document.createElement("ol");
        target.appendChild(listEl);
      }
      const li = document.createElement("li");
      appendInlineFormatting(li, orderedMatch[1]);
      listEl.appendChild(li);
    } else {
      listEl = null;
      const p = document.createElement("p");
      appendInlineFormatting(p, trimmed);
      target.appendChild(p);
    }
  }
}

export function showToast(container, message, type = "info", durationMs = 4500) {
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.setAttribute("role", type === "error" ? "alert" : "status");

  const iconName = type === "success" ? "check" : type === "error" ? "alert" : "info";
  const iconWrap = document.createElement("span");
  iconWrap.className = "toast-icon";
  iconWrap.appendChild(createSvgIcon(iconName, 16));

  const text = document.createElement("span");
  text.className = "toast-text";
  text.textContent = message;

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "toast-close";
  closeBtn.setAttribute("aria-label", "Dismiss notification");
  closeBtn.appendChild(createSvgIcon("close", 14));

  const remove = () => {
    toast.classList.add("toast-leaving");
    setTimeout(() => toast.remove(), 180);
  };

  closeBtn.addEventListener("click", remove);
  toast.appendChild(iconWrap);
  toast.appendChild(text);
  toast.appendChild(closeBtn);
  container.appendChild(toast);

  if (durationMs > 0) {
    setTimeout(remove, durationMs);
  }
}

export function createDocumentListItem(doc, options) {
  const {
    isSelected,
    isActive,
    onToggleSelect,
    onInspect,
    onSummarize,
    onDelete,
  } = options;

  const li = document.createElement("li");
  li.className = "doc-item";
  if (isActive) li.classList.add("is-active");

  const top = document.createElement("div");
  top.className = "doc-item-top";

  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.className = "doc-checkbox";
  checkbox.checked = isSelected;
  checkbox.setAttribute("aria-label", `Include ${doc.filename} in chat scope`);
  checkbox.addEventListener("change", (event) => {
    event.stopPropagation();
    onToggleSelect(doc.document_id, checkbox.checked);
  });

  const ext = getFileExtension(doc.filename) || "FILE";
  const badge = document.createElement("span");
  badge.className = `file-badge file-badge-${ext.toLowerCase()}`;
  badge.textContent = ext.slice(0, 4);

  const infoBtn = document.createElement("button");
  infoBtn.type = "button";
  infoBtn.className = "doc-info-btn";
  infoBtn.title = `Inspect ${doc.filename}`;
  infoBtn.addEventListener("click", () => onInspect(doc));

  const name = document.createElement("span");
  name.className = "doc-name";
  name.textContent = doc.filename;

  const meta = document.createElement("span");
  meta.className = "doc-meta";
  meta.textContent = `${doc.pages_or_slides} sections · ${doc.chunk_count} chunks`;

  infoBtn.appendChild(name);
  infoBtn.appendChild(meta);

  top.appendChild(checkbox);
  top.appendChild(badge);
  top.appendChild(infoBtn);

  const actions = document.createElement("div");
  actions.className = "doc-actions";

  const sumBtn = document.createElement("button");
  sumBtn.type = "button";
  sumBtn.className = "mini-btn";
  sumBtn.appendChild(createSvgIcon("spark", 12));
  sumBtn.appendChild(document.createTextNode("Summarize"));
  sumBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    onSummarize(doc);
  });

  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.className = "mini-btn mini-btn-danger";
  delBtn.appendChild(createSvgIcon("trash", 12));
  delBtn.appendChild(document.createTextNode("Delete"));
  delBtn.setAttribute("aria-label", `Delete ${doc.filename}`);
  delBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    onDelete(doc);
  });

  actions.appendChild(sumBtn);
  actions.appendChild(delBtn);

  li.appendChild(top);
  li.appendChild(actions);
  return li;
}

export function createSuggestionCard(item, { disabled, onSelect }) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "suggestion-card";
  btn.disabled = Boolean(disabled);
  btn.addEventListener("click", () => onSelect(item.question));

  const top = document.createElement("div");
  top.className = "suggestion-card-top";
  const label = document.createElement("span");
  label.className = "suggestion-source";
  label.textContent = item.filename || "Uploaded documents";
  top.appendChild(label);
  top.appendChild(createSvgIcon("arrow-up-right", 14));

  const question = document.createElement("span");
  question.className = "suggestion-text";
  question.textContent = item.question;

  btn.appendChild(top);
  btn.appendChild(question);
  return btn;
}

export function createSkeletonCards(count = 3) {
  const frag = document.createDocumentFragment();
  for (let i = 0; i < count; i += 1) {
    const skel = document.createElement("div");
    skel.className = "skeleton-card";
    skel.setAttribute("aria-hidden", "true");
    const l1 = document.createElement("div");
    l1.className = "skeleton-line short";
    const l2 = document.createElement("div");
    l2.className = "skeleton-line";
    const l3 = document.createElement("div");
    l3.className = "skeleton-line mid";
    skel.appendChild(l1);
    skel.appendChild(l2);
    skel.appendChild(l3);
    frag.appendChild(skel);
  }
  return frag;
}

export function createCitationChip(cite, onClick) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "citation-chip";
  chip.appendChild(createSvgIcon("book", 12));

  const text = document.createElement("span");
  text.textContent = `${cite.filename || "Document"} · ${cite.location || "Source"}`;
  chip.appendChild(text);

  if (typeof cite.relevance_label === "string" && cite.relevance_label.trim()) {
    const labelText = cite.relevance_label.trim();
    const badge = document.createElement("span");
    const tier = labelText.toLowerCase().split(" ")[0];
    badge.className = `citation-score relevance-${tier}`;
    badge.textContent = labelText;
    chip.appendChild(badge);
  }

  chip.title = "Inspect referenced source";
  chip.addEventListener("click", () => onClick(cite));
  return chip;
}

export function createUploadCard(file, { onRetry }) {
  const card = document.createElement("div");
  card.className = "upload-item";

  const row = document.createElement("div");
  row.className = "upload-item-row";

  const nameGroup = document.createElement("div");
  nameGroup.className = "upload-name-group";

  const name = document.createElement("span");
  name.className = "upload-filename";
  name.textContent = file.name;

  const size = document.createElement("span");
  size.className = "upload-filesize";
  size.textContent = formatBytes(file.size);

  nameGroup.appendChild(name);
  nameGroup.appendChild(size);

  const right = document.createElement("div");
  right.className = "upload-status-group";

  const status = document.createElement("span");
  status.className = "upload-status";
  status.textContent = "Queued…";

  const retryBtn = document.createElement("button");
  retryBtn.type = "button";
  retryBtn.className = "mini-btn hidden";
  retryBtn.textContent = "Retry";
  retryBtn.addEventListener("click", () => onRetry(file, ui));

  right.appendChild(status);
  right.appendChild(retryBtn);

  row.appendChild(nameGroup);
  row.appendChild(right);

  const track = document.createElement("div");
  track.className = "progress-track";
  const fill = document.createElement("div");
  fill.className = "progress-fill";
  track.appendChild(fill);

  card.appendChild(row);
  card.appendChild(track);

  const ui = {
    card,
    status,
    fill,
    retryBtn,
    setProgress(pct, label) {
      card.classList.remove("is-done", "is-error");
      retryBtn.classList.add("hidden");
      fill.style.width = `${pct}%`;
      status.textContent = label;
    },
    setSuccess(label) {
      card.classList.remove("is-error");
      card.classList.add("is-done");
      retryBtn.classList.add("hidden");
      fill.style.width = "100%";
      status.textContent = label;
    },
    setError(label, canRetry = false) {
      card.classList.remove("is-done");
      card.classList.add("is-error");
      fill.style.width = "100%";
      status.textContent = label;
      retryBtn.classList.toggle("hidden", !canRetry);
    },
  };

  return ui;
}

export function createMessageNode(role, text = "", { loading = false } = {}) {
  const article = document.createElement("article");
  article.className = `message message-${role}`;

  const header = document.createElement("div");
  header.className = "message-header";
  const roleLabel = document.createElement("span");
  roleLabel.className = "message-role";
  roleLabel.textContent = role === "user" ? "You" : "Assistant";
  header.appendChild(roleLabel);

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";

  if (loading) {
    const typing = document.createElement("div");
    typing.className = "typing-indicator";
    typing.setAttribute("aria-label", "Generating answer");
    for (let i = 0; i < 3; i += 1) {
      typing.appendChild(document.createElement("span"));
    }
    bubble.appendChild(typing);
  } else if (role === "user") {
    bubble.textContent = text;
  } else {
    renderFormattedText(bubble, text);
  }

  const citationsBar = document.createElement("div");
  citationsBar.className = "citations-bar hidden";

  const actionsBar = document.createElement("div");
  actionsBar.className = "message-actions hidden";

  article.appendChild(header);
  article.appendChild(bubble);
  article.appendChild(citationsBar);
  article.appendChild(actionsBar);

  return { article, bubble, citationsBar, actionsBar };
}

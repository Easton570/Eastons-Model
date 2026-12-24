"use strict";

function validateChatResult(result) {
  if (!result || typeof result.reply !== "string" || !Array.isArray(result.history)
      || !result.history.every((turn) => turn && typeof turn.user === "string" && typeof turn.assistant === "string")) {
    throw new Error("The server returned an unexpected response. Please try again.");
  }
  return result;
}

async function readChatStream(response, onDelta) {
  if (!response.body) throw new Error("The server returned an empty stream. Please try again.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let buffer = "";
  let result = null;

  function consume(line) {
    if (!line.trim()) return;
    let event;
    try { event = JSON.parse(line); } catch {
      throw new Error("The reply stream was interrupted. Please try again.");
    }
    if (event && event.type === "delta" && typeof event.text === "string") {
      onDelta(event.text);
    } else if (event && event.type === "done") {
      result = validateChatResult(event);
    } else if (event && event.type === "error") {
      throw new Error(typeof event.detail === "string" ? event.detail : "Generation failed. Please try again.");
    } else {
      throw new Error("The server returned an unexpected stream event. Please try again.");
    }
  }

  try {
    while (!result) {
      const { value, done } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let newline;
      while (!result && (newline = buffer.indexOf("\n")) !== -1) {
        consume(buffer.slice(0, newline));
        buffer = buffer.slice(newline + 1);
      }
      if (done) {
        if (!result && buffer.trim()) consume(buffer);
        if (!result) throw new Error("The connection ended before the reply finished. Please try again.");
        break;
      }
    }
    return result;
  } finally {
    try { await reader.cancel(); } catch { /* The network may already be closed. */ }
    reader.releaseLock();
  }
}

// The protocol reader can be tested in Node without a browser or model weights.
if (typeof module !== "undefined" && module.exports) {
  module.exports = { readChatStream, validateChatResult };
}

if (typeof document !== "undefined") (() => {
  const apiBase = (typeof window !== "undefined" && typeof window.EASTON_API_BASE === "string")
    ? window.EASTON_API_BASE.trim().replace(/\/+$/, "")
    : "";
  const apiUrl = (path) => `${apiBase}${path}`;
  const isStaticHost = (() => {
    if (apiBase) return false;
    if (typeof window === "undefined" || !window.location) return false;
    const protocol = typeof window.location.protocol === "string" ? window.location.protocol.toLowerCase() : "";
    if (protocol === "file:") return true;
    const host = typeof window.location.hostname === "string" ? window.location.hostname.toLowerCase() : "";
    if (!host) return false;
    return host !== "localhost" && host !== "127.0.0.1" && host !== "::1" && host !== "[::1]";
  })();

  const form = document.getElementById("chat-form");
  const input = document.getElementById("message");
  const sendButton = document.getElementById("send");
  const resetButton = document.getElementById("reset");
  const connectionButton = document.getElementById("connection");
  const connectionLabel = document.getElementById("connection-label");
  const welcome = document.getElementById("welcome");
  const transcript = document.getElementById("transcript");
  const messages = document.getElementById("messages");
  const template = document.getElementById("message-template");
  const errorNotice = document.getElementById("error-notice");
  const errorText = document.getElementById("error-text");
  const retryButton = document.getElementById("retry");
  const suggestionButtons = [...document.querySelectorAll(".suggestion")];

  const navChat = document.getElementById("nav-chat");
  const navResearch = document.getElementById("nav-research");
  const navWriting = document.getElementById("nav-writing");
  const avatarHome = document.getElementById("avatar-home");
  const chatView = document.getElementById("chat-view");

  const researchView = document.getElementById("research-view");
  const researchListView = document.getElementById("research-list-view");
  const researchPublicationsSection = document.getElementById("research-publications-section");
  const researchList = document.getElementById("research-list");
  const researchExplorationSection = document.getElementById("research-exploration-section");
  const researchExplorationList = document.getElementById("research-exploration-list");
  const researchArticleView = document.getElementById("research-article-view");
  const researchBack = document.getElementById("research-back");
  const paperMeta = document.getElementById("paper-meta");
  const paperTitle = document.getElementById("paper-title");
  const paperAuthors = document.getElementById("paper-authors");
  const paperVenue = document.getElementById("paper-venue");
  const paperLinks = document.getElementById("paper-links");
  const paperBibtex = document.getElementById("paper-bibtex");
  const paperBibtexText = document.getElementById("paper-bibtex-text");
  const paperBibtexCopy = document.getElementById("paper-bibtex-copy");
  const paperDraftNote = document.getElementById("paper-draft-note");
  const paperTldr = document.getElementById("paper-tldr");
  const paperTldrText = document.getElementById("paper-tldr-text");
  const paperBody = document.getElementById("paper-body");
  const paperDiscuss = document.getElementById("paper-discuss");

  const writingView = document.getElementById("writing-view");
  const writingListView = document.getElementById("writing-list-view");
  const writingList = document.getElementById("writing-list");
  const writingEmpty = document.getElementById("writing-empty");
  const writingColophon = document.getElementById("writing-colophon");
  const writingArticleView = document.getElementById("writing-article-view");
  const writingBack = document.getElementById("writing-back");
  const articleMeta = document.getElementById("article-meta");
  const articleTitle = document.getElementById("article-title");
  const articleBody = document.getElementById("article-body");
  const articleDiscuss = document.getElementById("article-discuss");

  const researchEntries = (typeof window !== "undefined" && Array.isArray(window.EASTON_RESEARCH))
    ? window.EASTON_RESEARCH
    : [];
  const writingEntries = (typeof window !== "undefined" && Array.isArray(window.EASTON_WRITING))
    ? window.EASTON_WRITING
    : [];

  // Use the canonical history returned by the server after context trimming.
  // Keep the full visible transcript until the user starts a new chat.
  let history = [];
  let busy = false;
  let serviceReady = false;
  let healthRequest = null;
  let previewActive = null;
  let conversationVersion = 0;
  let composing = false;
  let failedTurn = null;
  let modelName = "Easton";
  let baseChatTitle = "Easton — AI Digital Counterpart";
  let activeView = "chat";
  let activePaper = null;
  let activeArticle = null;
  let streaming = false;
  let generationSettings = { temperature: 0.8, top_k: 50, max_new_tokens: 64, do_sample: true };

  function syncDocumentTitle() {
    if (activeView === "research") {
      document.title = activePaper
        ? `${activePaper.title} — ${modelName}`
        : `${modelName} · Research`;
    } else if (activeView === "writing") {
      document.title = activeArticle
        ? `${activeArticle.title} — ${modelName}`
        : `${modelName} · Writing`;
    } else {
      document.title = baseChatTitle;
    }
  }

  function updateModel(result) {
    const preview = result.experiment_arm === "C" && result.fact_mode === "off";
    if (previewActive !== null && previewActive !== preview) clearTranscript();
    previewActive = preview;
    modelName = typeof result.model === "string" ? result.model : "Easton";
    streaming = result.streaming === true;
    const label = preview ? `${modelName} · Preview C` : modelName;
    const isCounterpart = result.backend === "mlx";
    const identity = isCounterpart ? `${label} — AI Digital Counterpart` : `Chat with ${label}`;
    baseChatTitle = isCounterpart ? identity : `${label} · Chat`;
    syncDocumentTitle();
    document.getElementById("brand").setAttribute("aria-label", identity);
    document.getElementById("brand-name").textContent = label;
    document.getElementById("brand-mark").textContent = modelName.charAt(0).toLowerCase();
    document.getElementById("welcome-title").textContent = isCounterpart ? "AI Counterpart" : `Chat with ${label}`;
    document.getElementById("welcome-description").textContent = isCounterpart
      ? "Hi — I'm Easton's AI counterpart, grounded in curated personal memory and post-trained local weights. Replies are automated rather than live messages. Ask me about our AAAI 2027 Trust4RSI-Agent paper on Parabox, my ongoing representation-alignment exploration, or anything else on your mind."
      : `Start a conversation with ${label}.`;
    document.getElementById("powered-by").textContent = isCounterpart ? "AI counterpart" : `Powered by ${label}`;
    document.getElementById("model-note").textContent = preview
      ? "Closed-book preview. Personal answers are generated without looking up reviewed facts."
      : result.backend === "mlx"
      ? (result.fact_mode === "persona_rag"
        ? (result.adapter_active
          ? "Persona v2 active. Replies blend Easton's structured memory with fine-tuned generation."
          : "Persona v2 memory active. Add the trained MLX adapter in adapters/easton-persona-v2 for full voice alignment.")
        : result.fact_mode === "grounded"
        ? "Personal answers use reviewed facts. General answers may contain mistakes."
        : "Chat in English or Chinese. Earlier turns may be shortened to fit the context.")
      : "GPT-2 works best in English. Replies may repeat or drift off topic.";
    const defaults = result.defaults || {};
    generationSettings = {
      temperature: defaults.temperature ?? 0.8,
      top_k: defaults.top_k ?? 50,
      max_new_tokens: defaults.max_new_tokens ?? 64,
      do_sample: defaults.do_sample ?? true,
    };
  }

  function updateSendButton() {
    sendButton.disabled = busy || !serviceReady || !input.value.trim();
  }

  function resizeInput() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight || 0, 180) || 26}px`;
  }

  const STATIC_CHAT_HINT =
    "Live chat runs on local Apple Silicon weights via Easton's Model (or any configured API endpoint). Research and Writing are live on this site.";

  function showNotice(text, { info = false } = {}) {
    errorText.textContent = text;
    errorNotice.classList.toggle("is-info", info);
    retryButton.hidden = info;
    errorNotice.hidden = false;
  }

  function applyStaticModeCopy() {
    form.classList.add("is-static");
    input.placeholder = "Live chat runs locally via Easton's Model or a configured API endpoint…";
    const modelNote = document.getElementById("model-note");
    if (modelNote) modelNote.textContent = STATIC_CHAT_HINT;
    const poweredBy = document.getElementById("powered-by");
    if (poweredBy) poweredBy.textContent = "On-device weights";
  }

  function setConnection(state) {
    serviceReady = state === "ready";
    connectionButton.classList.toggle("is-connecting", state === "connecting");
    connectionButton.classList.toggle("is-offline", state === "offline");
    connectionButton.classList.toggle("is-static", state === "static");
    const label = {
      ready: "Model ready",
      connecting: "Connecting",
      offline: "Offline",
      static: "On-device · Local weights",
    }[state];
    connectionLabel.textContent = label;
    connectionButton.setAttribute(
      "aria-label",
      state === "static"
        ? "On-device mode. Live chat runs locally on Apple Silicon or via a configured API endpoint."
        : `${label}. Click to check the server again`
    );
    if (state === "static") {
      connectionButton.title = "Runs locally via Easton's Model or any configured API endpoint";
    }
    updateSendButton();
  }

  function checkHealth(showConnecting = false) {
    if (isStaticHost) {
      applyStaticModeCopy();
      setConnection("static");
      return Promise.resolve(false);
    }
    if (!healthRequest) healthRequest = fetchHealth(showConnecting).finally(() => { healthRequest = null; });
    return healthRequest;
  }

  async function fetchHealth(showConnecting) {
    if (showConnecting) setConnection("connecting");
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch(apiUrl("/api/health"), { signal: controller.signal, cache: "no-store" });
      const result = await response.json();
      if (!response.ok || result.status !== "ready") throw new Error("not-ready");
      updateModel(result);
      setConnection("ready");
    } catch {
      setConnection("offline");
    } finally {
      clearTimeout(timer);
    }
    return serviceReady;
  }

  function setBusy(value) {
    busy = value;
    input.disabled = value;
    resetButton.disabled = value;
    retryButton.disabled = value;
    suggestionButtons.forEach((button) => { button.disabled = value; });
    sendButton.classList.toggle("is-busy", value);
    sendButton.setAttribute("aria-label", value ? `${modelName} is generating a reply` : "Send a message");
    form.setAttribute("aria-busy", String(value));
    updateSendButton();
  }

  function scrollToLatest() {
    transcript.scrollTop = transcript.scrollHeight;
    if (typeof window !== "undefined" && typeof window.scrollBy === "function"
        && typeof form.getBoundingClientRect === "function") {
      const rect = form.getBoundingClientRect();
      const viewportHeight = window.innerHeight || 0;
      if (viewportHeight > 0 && rect.bottom > viewportHeight - 20) {
        window.scrollBy({ top: rect.bottom - viewportHeight + 32, behavior: "auto" });
      }
    }
  }

  function appendMessage(role, text = "") {
    const node = template.content.firstElementChild.cloneNode(true);
    node.classList.add(role === "user" ? "is-user" : "is-assistant");
    node.querySelector(".message-speaker").textContent = role === "user" ? "You" : modelName;
    node.querySelector(".message-body").textContent = text;
    messages.appendChild(node);
    welcome.hidden = true;
    transcript.dataset.empty = "false";
    scrollToLatest();
    return node;
  }

  function appendPending() {
    const node = appendMessage("assistant");
    node.classList.add("is-pending");
    const body = node.querySelector(".message-body");
    body.setAttribute("role", "status");
    body.setAttribute("aria-label", `${modelName} is generating a reply`);
    for (let i = 0; i < 3; i += 1) {
      const dot = document.createElement("span");
      dot.className = "thinking-dot";
      dot.setAttribute("aria-hidden", "true");
      body.appendChild(dot);
    }
    scrollToLatest();
    return node;
  }

  function serverError(response) {
    if (response.status === 400) return "This message does not fit the model context. Shorten it and try again.";
    if (response.status === 413) return "This message is too long. Shorten it and try again.";
    if (response.status === 422) return "The message or generation settings are invalid. Please check and try again.";
    if (response.status === 429) return "The model is handling another message. Please try again shortly.";
    if (response.status === 503) return "The model is not ready yet. Please try again shortly.";
    return "The model could not complete its reply. Please try again.";
  }

  async function submitMessage() {
    const message = input.value.trim();
    if (busy || !message) return;
    if (isStaticHost) {
      showNotice(STATIC_CHAT_HINT, { info: true });
      return;
    }
    setBusy(true);
    if (!await checkHealth(!serviceReady)) {
      showNotice("Could not connect to the model server. Make sure it is running, then try again.");
      setBusy(false);
      return;
    }

    const version = conversationVersion;
    let userNode;
    if (failedTurn && failedTurn.message === message) {
      userNode = failedTurn.node;
    } else {
      // Failed requests are not part of the server history. Avoid duplicate messages on retry.
      if (failedTurn) failedTurn.node.remove();
      userNode = appendMessage("user", message);
    }
    failedTurn = null;
    errorNotice.hidden = true;
    input.value = "";
    resizeInput();
    const pendingNode = appendPending();
    const useStreaming = streaming;

    try {
      const response = await fetch(apiUrl(useStreaming ? "/api/chat/stream" : "/api/chat"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, history, ...generationSettings }),
      });
      if (!response.ok) throw new Error(serverError(response));
      let result;
      if (useStreaming) {
        let partialReply = "";
        result = await readChatStream(response, (delta) => {
          partialReply += delta;
          pendingNode.classList.remove("is-pending");
          const body = pendingNode.querySelector(".message-body");
          body.removeAttribute("role");
          body.removeAttribute("aria-label");
          body.textContent = partialReply;
          scrollToLatest();
        });
      } else {
        try { result = await response.json(); } catch { result = null; }
        validateChatResult(result);
      }

      if (version !== conversationVersion) return;
      history = result.history;
      pendingNode.classList.remove("is-pending");
      const body = pendingNode.querySelector(".message-body");
      body.removeAttribute("role");
      body.removeAttribute("aria-label");
      body.replaceChildren();
      if (result.reply.trim()) {
        body.textContent = result.reply;
      } else {
        body.classList.add("is-empty");
        body.textContent = "The model ended this turn without a visible reply.";
      }
      if (Number.isFinite(result.elapsed_ms)) {
        pendingNode.querySelector(".message-timing").textContent = `${(result.elapsed_ms / 1000).toFixed(1)} s`;
      }
      setConnection("ready");
    } catch (error) {
      if (version !== conversationVersion) return;
      pendingNode.remove();
      failedTurn = { message, node: userNode };
      input.value = message;
      showNotice(error instanceof TypeError
        ? "The connection was interrupted. Make sure the server is running, then try again."
        : error.message);
      void checkHealth();
    } finally {
      setBusy(false);
      resizeInput();
      scrollToLatest();
      input.focus();
    }
  }

  function updateHash(targetHash) {
    if (typeof window === "undefined" || !window.location) return;
    if (window.location.hash === targetHash) return;
    if (window.history && typeof window.history.pushState === "function") {
      window.history.pushState(null, "", targetHash);
    } else {
      window.location.hash = targetHash;
    }
  }

  function setActiveNav(tab) {
    const items = [
      [navChat, "chat"],
      [navResearch, "research"],
      [navWriting, "writing"],
    ];
    items.forEach(([el, name]) => {
      const active = tab === name;
      el.classList.toggle("is-active", active);
      if (active) {
        el.setAttribute("aria-current", "page");
      } else {
        el.removeAttribute("aria-current");
      }
    });
  }

  function handoffPromptToChat(prompt) {
    showChatView(true);
    if (prompt && !busy) {
      input.value = prompt;
      resizeInput();
      updateSendButton();
      if (isStaticHost) {
        showNotice(STATIC_CHAT_HINT, { info: true });
      }
      input.focus();
      if (typeof form.scrollIntoView === "function") {
        form.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }
  }

  function showChatView(syncUrl = true) {
    activeView = "chat";
    activePaper = null;
    activeArticle = null;
    chatView.hidden = false;
    researchView.hidden = true;
    writingView.hidden = true;
    setActiveNav("chat");
    syncDocumentTitle();
    if (syncUrl) updateHash("#chat");
  }

  function showResearchIndex(syncUrl = true) {
    activeView = "research";
    activePaper = null;
    activeArticle = null;
    chatView.hidden = true;
    researchView.hidden = false;
    writingView.hidden = true;
    researchListView.hidden = false;
    researchArticleView.hidden = true;
    setActiveNav("research");
    syncDocumentTitle();
    if (syncUrl) updateHash("#research");
  }

  function showWritingIndex(syncUrl = true) {
    activeView = "writing";
    activePaper = null;
    activeArticle = null;
    chatView.hidden = true;
    researchView.hidden = true;
    writingView.hidden = false;
    writingListView.hidden = false;
    writingArticleView.hidden = true;
    setActiveNav("writing");
    syncDocumentTitle();
    if (syncUrl) updateHash("#writing");
  }

  function renderAuthorNodes(target, authors, highlightAuthor) {
    target.replaceChildren();
    const list = Array.isArray(authors) ? authors : [];
    list.forEach((name, idx) => {
      if (idx > 0) {
        const sep = document.createElement("span");
        sep.textContent = ", ";
        target.appendChild(sep);
      }
      if (highlightAuthor && name === highlightAuthor) {
        const selfNode = document.createElement("strong");
        selfNode.className = "author-self";
        selfNode.textContent = name;
        target.appendChild(selfNode);
      } else {
        const span = document.createElement("span");
        span.textContent = name;
        target.appendChild(span);
      }
    });
  }

  function copyTextToClipboard(text, buttonEl) {
    if (!text) return;
    if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(() => {
        buttonEl.textContent = "Copied";
        setTimeout(() => { buttonEl.textContent = "Copy"; }, 1600);
      }).catch(() => {});
    }
  }

  function renderMathNodes(container) {
    if (!container || typeof container.querySelectorAll !== "function") return;
    if (typeof window === "undefined" || !window.katex || typeof window.katex.render !== "function") return;
    container.querySelectorAll(".math-block[data-latex], .math-inline[data-latex]").forEach((node) => {
      if (node.dataset && node.dataset.rendered === "true") return;
      const latex = (node.dataset && node.dataset.latex) || node.getAttribute("data-latex") || "";
      const displayMode = node.classList.contains("math-block");
      try {
        window.katex.render(latex, node, { displayMode, throwOnError: false });
        if (node.dataset) node.dataset.rendered = "true";
      } catch {
        /* Keep readable LaTeX fallback text if KaTeX fails. */
      }
    });
  }

  function openPaper(slug, syncUrl = true) {
    const entry = researchEntries.find((item) => item && item.slug === slug);
    if (!entry) {
      showResearchIndex(syncUrl);
      return;
    }
    const isExploration = entry.kind === "exploration";
    activeView = "research";
    activePaper = entry;
    activeArticle = null;
    chatView.hidden = true;
    researchView.hidden = false;
    writingView.hidden = true;
    researchListView.hidden = true;
    researchArticleView.hidden = false;
    setActiveNav("research");

    paperMeta.textContent = [entry.date, entry.venue_short, entry.status].filter(Boolean).join(" · ");
    paperTitle.textContent = entry.title;
    renderAuthorNodes(paperAuthors, entry.authors, entry.highlight_author);
    paperVenue.textContent = entry.venue || "";

    paperLinks.replaceChildren();
    paperBibtex.hidden = true;
    paperBibtexText.textContent = entry.bibtex || "";

    if (entry.pdf_url) {
      const pdfLink = document.createElement("a");
      pdfLink.className = "research-action-link";
      pdfLink.href = entry.pdf_url;
      pdfLink.target = "_blank";
      pdfLink.rel = "noopener noreferrer";
      pdfLink.textContent = "PDF ↗";
      paperLinks.appendChild(pdfLink);
    } else if (entry.pdf_note) {
      const pdfNote = document.createElement("span");
      pdfNote.className = "research-pdf-note";
      pdfNote.textContent = entry.pdf_note;
      paperLinks.appendChild(pdfNote);
    }

    if (entry.code_url) {
      const codeLink = document.createElement("a");
      codeLink.className = "research-action-link";
      codeLink.href = entry.code_url;
      codeLink.target = "_blank";
      codeLink.rel = "noopener noreferrer";
      codeLink.textContent = "GitHub ↗";
      paperLinks.appendChild(codeLink);
    }

    if (entry.workshop_url) {
      const wsLink = document.createElement("a");
      wsLink.className = "research-action-link";
      wsLink.href = entry.workshop_url;
      wsLink.target = "_blank";
      wsLink.rel = "noopener noreferrer";
      wsLink.textContent = "Workshop ↗";
      paperLinks.appendChild(wsLink);
    }

    if (entry.bibtex) {
      const bibBtn = document.createElement("button");
      bibBtn.type = "button";
      bibBtn.className = "research-action-link";
      bibBtn.textContent = "BibTeX";
      bibBtn.addEventListener("click", () => {
        paperBibtex.hidden = !paperBibtex.hidden;
      });
      paperLinks.appendChild(bibBtn);
    }

    paperDraftNote.hidden = !isExploration;

    if (entry.tldr) {
      paperTldr.hidden = false;
      paperTldrText.textContent = entry.tldr;
    } else {
      paperTldr.hidden = true;
      paperTldrText.textContent = "";
    }

    paperBody.innerHTML = typeof entry.html === "string" ? entry.html : "";
    renderMathNodes(paperBody);
    paperDiscuss.hidden = !entry.prompt;
    paperDiscuss.textContent = isExploration
      ? "Ask Easton's model about this report →"
      : "Ask Easton's model about this paper →";
    syncDocumentTitle();
    if (syncUrl) updateHash(`#research/${encodeURIComponent(entry.slug)}`);
    if (typeof window !== "undefined" && typeof window.scrollTo === "function") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function createResearchItem(entry) {
    const isExploration = entry.kind === "exploration";
    const item = document.createElement("div");
    item.className = "research-item";
    item.setAttribute("role", "listitem");

    const kicker = document.createElement("div");
    kicker.className = "research-kicker";
    const badge = document.createElement("span");
    badge.className = "research-venue-badge";
    badge.textContent = entry.venue_short || entry.venue || "";
    kicker.appendChild(badge);
    if (entry.status) {
      const statusSpan = document.createElement("span");
      statusSpan.textContent = `· ${entry.status}`;
      kicker.appendChild(statusSpan);
    }
    item.appendChild(kicker);

    const titleBtn = document.createElement("button");
    titleBtn.type = "button";
    titleBtn.className = "research-title-button";
    titleBtn.textContent = entry.title;
    titleBtn.addEventListener("click", () => { openPaper(entry.slug, true); });
    item.appendChild(titleBtn);

    const authorsRow = document.createElement("p");
    authorsRow.className = "research-authors";
    renderAuthorNodes(authorsRow, entry.authors, entry.highlight_author);
    item.appendChild(authorsRow);

    if (entry.venue) {
      const venueRow = document.createElement("p");
      venueRow.className = "research-venue";
      venueRow.textContent = entry.venue;
      item.appendChild(venueRow);
    }

    if (entry.tldr) {
      const tldrRow = document.createElement("p");
      tldrRow.className = "research-tldr";
      tldrRow.textContent = entry.tldr;
      item.appendChild(tldrRow);
    }

    const linksRow = document.createElement("div");
    linksRow.className = "research-links";

    const overviewBtn = document.createElement("button");
    overviewBtn.type = "button";
    overviewBtn.className = "research-action-link";
    overviewBtn.textContent = isExploration ? "Working report →" : "Paper overview →";
    overviewBtn.addEventListener("click", () => { openPaper(entry.slug, true); });
    linksRow.appendChild(overviewBtn);

    if (entry.pdf_url) {
      const pdfLink = document.createElement("a");
      pdfLink.className = "research-action-link";
      pdfLink.href = entry.pdf_url;
      pdfLink.target = "_blank";
      pdfLink.rel = "noopener noreferrer";
      pdfLink.textContent = "PDF ↗";
      linksRow.appendChild(pdfLink);
    }

    if (entry.code_url) {
      const codeLink = document.createElement("a");
      codeLink.className = "research-action-link";
      codeLink.href = entry.code_url;
      codeLink.target = "_blank";
      codeLink.rel = "noopener noreferrer";
      codeLink.textContent = "GitHub ↗";
      linksRow.appendChild(codeLink);
    }

    if (entry.workshop_url) {
      const wsLink = document.createElement("a");
      wsLink.className = "research-action-link";
      wsLink.href = entry.workshop_url;
      wsLink.target = "_blank";
      wsLink.rel = "noopener noreferrer";
      wsLink.textContent = "Workshop ↗";
      linksRow.appendChild(wsLink);
    }

    let inlineBibPanel = null;
    if (entry.bibtex) {
      inlineBibPanel = document.createElement("div");
      inlineBibPanel.className = "bibtex-panel";
      inlineBibPanel.hidden = true;

      const bibHeader = document.createElement("div");
      bibHeader.className = "bibtex-header";
      const bibLabel = document.createElement("span");
      bibLabel.textContent = "BibTeX Citation";
      const bibCopy = document.createElement("button");
      bibCopy.type = "button";
      bibCopy.className = "bibtex-copy";
      bibCopy.textContent = "Copy";
      bibCopy.addEventListener("click", () => { copyTextToClipboard(entry.bibtex, bibCopy); });
      bibHeader.appendChild(bibLabel);
      bibHeader.appendChild(bibCopy);

      const bibPre = document.createElement("pre");
      bibPre.className = "bibtex-pre";
      bibPre.textContent = entry.bibtex;

      inlineBibPanel.appendChild(bibHeader);
      inlineBibPanel.appendChild(bibPre);

      const bibBtn = document.createElement("button");
      bibBtn.type = "button";
      bibBtn.className = "research-action-link";
      bibBtn.textContent = "BibTeX";
      bibBtn.addEventListener("click", () => {
        inlineBibPanel.hidden = !inlineBibPanel.hidden;
      });
      linksRow.appendChild(bibBtn);
    }

    if (entry.prompt) {
      const askBtn = document.createElement("button");
      askBtn.type = "button";
      askBtn.className = "research-action-link";
      askBtn.textContent = "Ask Easton's model →";
      askBtn.addEventListener("click", () => { handoffPromptToChat(entry.prompt); });
      linksRow.appendChild(askBtn);
    }

    if (!entry.pdf_url && entry.pdf_note) {
      const pdfNote = document.createElement("span");
      pdfNote.className = "research-pdf-note";
      pdfNote.textContent = entry.pdf_note;
      linksRow.appendChild(pdfNote);
    }

    item.appendChild(linksRow);
    if (inlineBibPanel) item.appendChild(inlineBibPanel);
    return item;
  }

  function renderResearchList() {
    researchList.replaceChildren();
    researchExplorationList.replaceChildren();
    let pubCount = 0;
    let expCount = 0;

    researchEntries.forEach((entry) => {
      if (!entry || typeof entry.title !== "string") return;
      const item = createResearchItem(entry);
      if (entry.kind === "exploration") {
        researchExplorationList.appendChild(item);
        expCount += 1;
      } else {
        researchList.appendChild(item);
        pubCount += 1;
      }
    });

    researchPublicationsSection.hidden = pubCount === 0;
    researchExplorationSection.hidden = expCount === 0;
  }

  function openArticle(slug, syncUrl = true) {
    const entry = writingEntries.find((item) => item && item.slug === slug);
    if (!entry) {
      showWritingIndex(syncUrl);
      return;
    }
    activeView = "writing";
    activePaper = null;
    activeArticle = entry;
    chatView.hidden = true;
    researchView.hidden = true;
    writingView.hidden = false;
    writingListView.hidden = true;
    writingArticleView.hidden = false;
    setActiveNav("writing");

    const minutes = Number.isFinite(entry.reading_minutes) ? `${entry.reading_minutes} min read` : "";
    articleMeta.textContent = [entry.date, entry.category, minutes].filter(Boolean).join(" · ");
    articleTitle.textContent = entry.title;
    articleBody.innerHTML = typeof entry.html === "string" ? entry.html : "";
    renderMathNodes(articleBody);
    articleDiscuss.hidden = !entry.prompt;
    syncDocumentTitle();
    if (syncUrl) updateHash(`#writing/${encodeURIComponent(entry.slug)}`);
    if (typeof window !== "undefined" && typeof window.scrollTo === "function") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function renderWritingList() {
    writingList.replaceChildren();
    let count = 0;
    writingEntries.forEach((entry) => {
      if (!entry || typeof entry.title !== "string") return;
      count += 1;
      const row = document.createElement("div");
      row.className = "writing-item";
      row.setAttribute("role", "listitem");

      const dateCol = document.createElement("div");
      dateCol.className = "writing-date";
      dateCol.textContent = entry.date || "";

      const mainCol = document.createElement("div");
      mainCol.className = "writing-main";

      const headingRow = document.createElement("div");
      headingRow.className = "writing-heading-row";

      const titleBtn = document.createElement("button");
      titleBtn.type = "button";
      titleBtn.className = "writing-title-button";
      titleBtn.textContent = entry.title;
      titleBtn.addEventListener("click", () => { openArticle(entry.slug, true); });

      const tag = document.createElement("span");
      tag.className = "writing-tag";
      const minutes = Number.isFinite(entry.reading_minutes) ? `${entry.reading_minutes} min` : "";
      tag.textContent = [entry.category, minutes].filter(Boolean).join(" · ");

      headingRow.appendChild(titleBtn);
      if (tag.textContent) headingRow.appendChild(tag);
      mainCol.appendChild(headingRow);

      if (entry.summary) {
        const summary = document.createElement("p");
        summary.className = "writing-summary";
        summary.textContent = entry.summary;
        mainCol.appendChild(summary);
      }

      row.appendChild(dateCol);
      row.appendChild(mainCol);
      writingList.appendChild(row);
    });

    writingList.hidden = count === 0;
    if (writingEmpty) writingEmpty.hidden = count > 0;
    if (writingColophon) writingColophon.hidden = count === 0;
  }

  function applyHashRoute() {
    if (typeof window === "undefined" || !window.location || typeof window.location.hash !== "string") return;
    const rawHash = window.location.hash.replace(/^#/, "");
    if (rawHash === "research") {
      showResearchIndex(false);
    } else if (rawHash.startsWith("research/")) {
      const slug = decodeURIComponent(rawHash.slice("research/".length));
      openPaper(slug, false);
    } else if (rawHash === "writing") {
      showWritingIndex(false);
    } else if (rawHash.startsWith("writing/")) {
      const slug = decodeURIComponent(rawHash.slice("writing/".length));
      openArticle(slug, false);
    } else if (rawHash === "chat") {
      showChatView(false);
    }
  }

  navChat.addEventListener("click", () => { showChatView(true); });
  navResearch.addEventListener("click", () => { showResearchIndex(true); });
  navWriting.addEventListener("click", () => { showWritingIndex(true); });
  avatarHome.addEventListener("click", (event) => {
    event.preventDefault();
    showChatView(true);
  });
  researchBack.addEventListener("click", () => { showResearchIndex(true); });
  paperBibtexCopy.addEventListener("click", () => {
    copyTextToClipboard(activePaper ? activePaper.bibtex : "", paperBibtexCopy);
  });
  paperDiscuss.addEventListener("click", () => {
    handoffPromptToChat(activePaper && typeof activePaper.prompt === "string" ? activePaper.prompt : "");
  });
  writingBack.addEventListener("click", () => { showWritingIndex(true); });
  articleDiscuss.addEventListener("click", () => {
    handoffPromptToChat(activeArticle && typeof activeArticle.prompt === "string" ? activeArticle.prompt : "");
  });
  window.addEventListener("hashchange", applyHashRoute);

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void submitMessage();
  });
  input.addEventListener("input", () => { resizeInput(); updateSendButton(); });
  input.addEventListener("compositionstart", () => { composing = true; });
  input.addEventListener("compositionend", () => { composing = false; });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !composing && event.keyCode !== 229) {
      event.preventDefault();
      if (!sendButton.disabled) form.requestSubmit();
    }
  });
  suggestionButtons.forEach((button) => {
    button.addEventListener("click", () => {
      if (busy) return;
      input.value = button.dataset.prompt;
      resizeInput();
      updateSendButton();
      input.focus();
      void submitMessage();
    });
  });
  function clearTranscript() {
    conversationVersion += 1;
    history = [];
    failedTurn = null;
    messages.replaceChildren();
    welcome.hidden = false;
    transcript.dataset.empty = "true";
    errorNotice.hidden = true;
  }
  resetButton.addEventListener("click", () => {
    if (busy) return;
    clearTranscript();
    input.value = "";
    resizeInput();
    updateSendButton();
    input.focus();
  });
  retryButton.addEventListener("click", () => { void submitMessage(); });
  connectionButton.addEventListener("click", () => {
    if (isStaticHost) {
      showNotice(STATIC_CHAT_HINT, { info: true });
      return;
    }
    void checkHealth(true);
  });
  if (!isStaticHost) {
    window.addEventListener("online", () => { void checkHealth(true); });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) void checkHealth();
    });
  }

  window.addEventListener("load", () => {
    renderMathNodes(paperBody);
    renderMathNodes(articleBody);
  });

  renderResearchList();
  renderWritingList();
  applyHashRoute();
  resizeInput();
  void checkHealth(true);
  if (!isStaticHost) {
    setInterval(() => { if (!document.hidden) void checkHealth(); }, 15000);
  }
})();

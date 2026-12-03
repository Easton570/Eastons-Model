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
  let streaming = false;
  let generationSettings = { temperature: 0.8, top_k: 50, max_new_tokens: 64, do_sample: true };

  function updateModel(result) {
    const preview = result.experiment_arm === "C" && result.fact_mode === "off";
    if (previewActive !== null && previewActive !== preview) clearTranscript();
    previewActive = preview;
    modelName = typeof result.model === "string" ? result.model : "Easton";
    streaming = result.streaming === true;
    const label = preview ? `${modelName} · Preview C` : modelName;
    const isCounterpart = result.backend === "mlx";
    const identity = isCounterpart ? `${label} — AI Digital Counterpart` : `Chat with ${label}`;
    document.title = isCounterpart ? identity : `${label} · Chat`;
    document.getElementById("brand").setAttribute("aria-label", identity);
    document.getElementById("brand-name").textContent = label;
    document.getElementById("brand-mark").textContent = modelName.charAt(0).toLowerCase();
    document.getElementById("welcome-title").textContent = identity;
    document.getElementById("welcome-description").textContent = isCounterpart
      ? "An AI representation of Easton. Replies are automated, not live messages from the creator."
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
    input.style.height = `${Math.min(input.scrollHeight, 164)}px`;
  }

  function setConnection(state) {
    serviceReady = state === "ready";
    connectionButton.classList.toggle("is-connecting", state === "connecting");
    connectionButton.classList.toggle("is-offline", state === "offline");
    const label = { ready: "Model ready", connecting: "Connecting", offline: "Offline" }[state];
    connectionLabel.textContent = label;
    connectionButton.setAttribute("aria-label", `${label}. Click to check the server again`);
    updateSendButton();
  }

  function checkHealth(showConnecting = false) {
    if (!healthRequest) healthRequest = fetchHealth(showConnecting).finally(() => { healthRequest = null; });
    return healthRequest;
  }

  async function fetchHealth(showConnecting) {
    if (showConnecting) setConnection("connecting");
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch("/api/health", { signal: controller.signal, cache: "no-store" });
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
    setBusy(true);
    if (!await checkHealth(!serviceReady)) {
      errorText.textContent = "Could not connect to the server. Make sure it is running, then try again.";
      errorNotice.hidden = false;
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
      const response = await fetch(useStreaming ? "/api/chat/stream" : "/api/chat", {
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
      errorText.textContent = error instanceof TypeError
        ? "The connection was interrupted. Make sure the server is running, then try again."
        : error.message;
      errorNotice.hidden = false;
      void checkHealth();
    } finally {
      setBusy(false);
      resizeInput();
      scrollToLatest();
      input.focus();
    }
  }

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
  connectionButton.addEventListener("click", () => { void checkHealth(true); });
  window.addEventListener("online", () => { void checkHealth(true); });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void checkHealth();
  });
  resizeInput();
  void checkHealth(true);
  setInterval(() => { if (!document.hidden) void checkHealth(); }, 15000);
})();

"use strict";

(() => {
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
  let healthPending = false;
  let composing = false;
  let failedTurn = null;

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

  async function checkHealth(showConnecting = false) {
    if (healthPending) return serviceReady;
    healthPending = true;
    if (showConnecting) setConnection("connecting");
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch("/api/health", { signal: controller.signal, cache: "no-store" });
      const result = await response.json();
      if (!response.ok || result.status !== "ready") throw new Error("not-ready");
      setConnection("ready");
    } catch {
      setConnection("offline");
    } finally {
      clearTimeout(timer);
      healthPending = false;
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
    sendButton.setAttribute("aria-label", value ? "GPT-2 is generating a reply" : "Send a message");
    form.setAttribute("aria-busy", String(value));
    updateSendButton();
  }

  function scrollToLatest() {
    transcript.scrollTop = transcript.scrollHeight;
  }

  function appendMessage(role, text = "") {
    const node = template.content.firstElementChild.cloneNode(true);
    node.classList.add(role === "user" ? "is-user" : "is-assistant");
    node.querySelector(".message-speaker").textContent = role === "user" ? "You" : "GPT-2";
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
    body.setAttribute("aria-label", "GPT-2 is generating a reply");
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
    if (response.status === 413) return "This message is too long. Shorten it and try again.";
    if (response.status === 422) return "The message or generation settings are invalid. Please check and try again.";
    if (response.status === 429) return "The model is handling another message. Please try again shortly.";
    if (response.status === 503) return "The model is not ready yet. Please try again shortly.";
    return "The model could not complete its reply. Please try again.";
  }

  async function submitMessage() {
    const message = input.value.trim();
    if (busy || !message) return;
    if (!serviceReady && !await checkHealth(true)) {
      errorText.textContent = "Could not connect to the server. Make sure it is running, then try again.";
      errorNotice.hidden = false;
      return;
    }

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
    setBusy(true);
    const pendingNode = appendPending();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, history, temperature: 0.8, top_k: 50, max_new_tokens: 64, do_sample: true }),
      });
      let result;
      try { result = await response.json(); } catch { result = {}; }
      if (!response.ok) throw new Error(serverError(response));
      if (typeof result.reply !== "string" || !Array.isArray(result.history)) {
        throw new Error("The server returned an unexpected response. Please try again.");
      }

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
  resetButton.addEventListener("click", () => {
    if (busy) return;
    history = [];
    failedTurn = null;
    messages.replaceChildren();
    welcome.hidden = false;
    transcript.dataset.empty = "true";
    errorNotice.hidden = true;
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

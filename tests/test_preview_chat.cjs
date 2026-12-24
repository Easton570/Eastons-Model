"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const test = require("node:test");

class Element extends EventTarget {
  constructor() {
    super();
    this.classList = { toggle() {}, add() {}, remove() {} };
    this.style = {};
    this.dataset = {};
    this.value = "";
    this.textContent = "";
    this.children = [];
    this.elements = new Map();
  }
  get(id) {
    if (!this.elements.has(id)) this.elements.set(id, new Element());
    return this.elements.get(id);
  }
  querySelector(id) { return this.get(id); }
  cloneNode() { return new Element(); }
  replaceChildren() { this.children = []; }
  appendChild(child) { this.children.push(child); }
  setAttribute() {}
  removeAttribute() {}
  focus() {}
}

const nextTurn = () => new Promise(resolve => setImmediate(resolve));

test("health identifies Preview C and keeps canonical histories apart across same-origin switches", async () => {
  const document = new Element();
  document.getElementById = id => document.get(id);
  document.querySelectorAll = () => [];
  document.createElement = () => new Element();
  document.get("message-template").content = { firstElementChild: new Element() };
  const baseline = { model: "Easton", status: "ready", backend: "mlx", fact_mode: "grounded",
    streaming: false, defaults: { temperature: 0.51, top_k: 11, max_new_tokens: 48, do_sample: true } };
  let health = baseline;
  let holdResponse;
  const posts = [];
  const fetch = async (url, options) => {
    if (url === "/api/health") return { ok: true, json: async () => health };
    assert.equal(url, "/api/chat");
    const request = JSON.parse(options.body);
    posts.push(request);
    if (request.message === "delayed") await new Promise(resolve => { holdResponse = resolve; });
    return { ok: true, json: async () => ({
      reply: "ok", history: [...request.history, { user: request.message, assistant: "ok" }],
    }) };
  };
  vm.runInNewContext(fs.readFileSync(require.resolve("../web/app.js"), "utf8"), {
    document, window: new Element(), fetch, setTimeout, clearTimeout, setInterval() {}, AbortController,
  });
  await nextTurn();
  const send = async value => {
    document.get("message").value = value;
    document.get("chat-form").dispatchEvent(new Event("submit", { cancelable: true }));
    await nextTurn();
  };

  assert.equal(document.title, "Easton — AI Digital Counterpart");
  await send("baseline turn");
  health = { ...baseline, fact_mode: "off", experiment_arm: "C" };
  await send("candidate turn");
  assert.equal(document.get("brand-name").textContent, "Easton · Preview C");
  assert.match(document.get("model-note").textContent, /closed-book/i);
  assert.deepEqual(posts[1].history, []);
  assert.equal(posts[1].temperature, baseline.defaults.temperature);
  assert.equal(document.get("messages").children.length, 2);
  await send("delayed");
  assert.deepEqual(posts[2].history, [{ user: "candidate turn", assistant: "ok" }]);

  health = baseline;
  document.get("connection").dispatchEvent(new Event("click"));
  await nextTurn();
  holdResponse();
  await nextTurn();
  assert.equal(document.get("brand-name").textContent, "Easton");
  assert.equal(document.get("messages").children.length, 0);
  assert.match(document.get("model-note").textContent, /use reviewed facts/);
  await send("back to baseline");
  assert.deepEqual(posts[3].history, []);
});

test("writing tab renders compiled notes, opens the reader, and hands off discussion prompts to Chat", async () => {
  const document = new Element();
  document.getElementById = id => document.get(id);
  document.querySelectorAll = () => [];
  document.createElement = () => new Element();
  document.get("message-template").content = { firstElementChild: new Element() };

  const win = new Element();
  win.location = { hash: "" };
  win.history = { pushState(_state, _title, hash) { win.location.hash = hash; } };
  win.EASTON_WRITING = [
    {
      slug: "fuzzy-certainty",
      title: "Fuzzy Certainty and Creative Agency",
      date: "2026.12",
      category: "Essay",
      reading_minutes: 3,
      summary: "Moving forward before consensus forms.",
      prompt: "What do you mean by walking forward with fuzzy certainty?",
      html: "<p>Essay body</p>",
    },
  ];

  const fetch = async (url) => {
    assert.equal(url, "/api/health");
    return {
      ok: true,
      json: async () => ({
        model: "Easton",
        status: "ready",
        backend: "mlx",
        fact_mode: "persona_rag",
        adapter_active: true,
        streaming: true,
      }),
    };
  };

  vm.runInNewContext(fs.readFileSync(require.resolve("../web/app.js"), "utf8"), {
    document, window: win, fetch, setTimeout, clearTimeout, setInterval() {}, AbortController,
  });
  await nextTurn();

  assert.equal(document.get("writing-list").children.length, 1);
  assert.equal(document.get("writing-list").hidden, false);
  assert.equal(document.get("writing-empty").hidden, true);
  assert.equal(document.get("writing-colophon").hidden, false);

  document.get("nav-writing").dispatchEvent(new Event("click"));
  assert.equal(document.get("chat-view").hidden, true);
  assert.equal(document.get("writing-view").hidden, false);
  assert.equal(win.location.hash, "#writing");
  assert.equal(document.title, "Easton · Writing");

  const firstRow = document.get("writing-list").children[0];
  const titleButton = firstRow.children[1].children[0].children[0];
  titleButton.dispatchEvent(new Event("click"));
  assert.equal(document.get("writing-list-view").hidden, true);
  assert.equal(document.get("writing-article-view").hidden, false);
  assert.equal(document.get("article-title").textContent, "Fuzzy Certainty and Creative Agency");
  assert.equal(win.location.hash, "#writing/fuzzy-certainty");
  assert.equal(document.title, "Fuzzy Certainty and Creative Agency — Easton");

  document.get("article-discuss").dispatchEvent(new Event("click"));
  assert.equal(document.get("chat-view").hidden, false);
  assert.equal(document.get("writing-view").hidden, true);
  assert.equal(document.get("message").value, "What do you mean by walking forward with fuzzy certainty?");
  assert.equal(document.get("send").disabled, false);
});

test("empty writing archive hides list/colophon, shows clean empty state, and falls back unknown article hashes", async () => {
  const document = new Element();
  document.getElementById = id => document.get(id);
  document.querySelectorAll = () => [];
  document.createElement = () => new Element();
  document.get("message-template").content = { firstElementChild: new Element() };

  const win = new Element();
  win.location = { protocol: "https:", hostname: "easton570.github.io", hash: "#writing/removed-note" };
  win.history = { pushState(_state, _title, hash) { win.location.hash = hash; } };
  win.EASTON_WRITING = [];

  vm.runInNewContext(fs.readFileSync(require.resolve("../web/app.js"), "utf8"), {
    document, window: win, fetch: async () => { throw new Error("unexpected fetch"); },
    setTimeout, clearTimeout, setInterval() {}, AbortController,
  });
  await nextTurn();

  assert.equal(document.get("writing-list").children.length, 0);
  assert.equal(document.get("writing-list").hidden, true);
  assert.equal(document.get("writing-empty").hidden, false);
  assert.equal(document.get("writing-colophon").hidden, true);
  assert.equal(document.get("writing-view").hidden, false);
  assert.equal(document.get("writing-list-view").hidden, false);
  assert.equal(document.get("writing-article-view").hidden, true);
});

test("research tab separates publications and ongoing working reports, toggles draft note, and hands off prompts to Chat", async () => {
  const document = new Element();
  document.getElementById = id => document.get(id);
  document.querySelectorAll = () => [];
  document.createElement = () => new Element();
  document.get("message-template").content = { firstElementChild: new Element() };

  const win = new Element();
  win.location = { hash: "" };
  win.history = { pushState(_state, _title, hash) { win.location.hash = hash; } };
  win.EASTON_RESEARCH = [
    {
      slug: "sacrifice-without-negotiation",
      kind: "publication",
      title: "Sacrifice without Negotiation: Collective Behavior across Isolated AI Agents",
      authors: ["Senquan Gao", "Luo Wenyang", "Haicheng Wang", "Junbo Yan"],
      highlight_author: "Luo Wenyang",
      venue: "AAAI 2027 Workshop on Trustworthy Evolution of AI Agents (W14: Trust4RSI-Agent)",
      venue_short: "AAAI 2027 Workshop · Trust4RSI-Agent",
      date: "2027.02",
      status: "Accepted (30.7% acceptance rate)",
      pdf_url: "",
      pdf_note: "Camera-ready PDF coming soon",
      code_url: "",
      workshop_url: "https://trust4rsi-agent.github.io/AAAI2027/",
      tldr: "Isolated agents sacrifice score or spread shortcuts through one-way persistent files.",
      prompt: "In your AAAI 2027 Trust4RSI-Agent paper on Parabox, what collective behaviors emerged?",
      bibtex: "@inproceedings{gao2027sacrifice, title={Sacrifice without Negotiation}}",
      html: "<h3>Abstract</h3><p>Parabox benchmark</p>",
    },
    {
      slug: "platos-blind-spot",
      kind: "exploration",
      title: "Plato's Blind Spot: Why Static Representation Similarity Fails Across Autoregressive Circuits",
      authors: ["Easton"],
      highlight_author: "Easton",
      venue: "Technical Blog Report · Ongoing Research Exploration (Living Draft)",
      venue_short: "Technical Report · Representation Alignment",
      date: "2026.12",
      status: "Ongoing Exploration (Living Draft)",
      pdf_url: "",
      pdf_note: "",
      code_url: "https://github.com/Easton570/platos-blind-spot",
      workshop_url: "",
      tldr: "Ongoing exploratory study comparing static geometric similarity against causal cross-model latent transfer.",
      prompt: "Tell me about your ongoing platos-blind-spot exploration.",
      bibtex: "@misc{easton2026platosblindspot, title={Plato's Blind Spot}}",
      html: "<h3>1. Introduction</h3><p>Ongoing exploration</p>",
    },
  ];

  const fetch = async (url) => {
    assert.equal(url, "/api/health");
    return {
      ok: true,
      json: async () => ({
        model: "Easton",
        status: "ready",
        backend: "mlx",
        fact_mode: "persona_rag",
        adapter_active: true,
        streaming: true,
      }),
    };
  };

  vm.runInNewContext(fs.readFileSync(require.resolve("../web/app.js"), "utf8"), {
    document, window: win, fetch, setTimeout, clearTimeout, setInterval() {}, AbortController,
  });
  await nextTurn();

  assert.equal(document.get("research-list").children.length, 1);
  assert.equal(document.get("research-exploration-list").children.length, 1);
  assert.equal(document.get("research-publications-section").hidden, false);
  assert.equal(document.get("research-exploration-section").hidden, false);

  document.get("nav-research").dispatchEvent(new Event("click"));
  assert.equal(document.get("chat-view").hidden, true);
  assert.equal(document.get("research-view").hidden, false);
  assert.equal(document.get("writing-view").hidden, true);
  assert.equal(win.location.hash, "#research");
  assert.equal(document.title, "Easton · Research");

  const pubTitleBtn = document.get("research-list").children[0].children[1];
  pubTitleBtn.dispatchEvent(new Event("click"));
  assert.equal(document.get("research-list-view").hidden, true);
  assert.equal(document.get("research-article-view").hidden, false);
  assert.equal(document.get("paper-draft-note").hidden, true);
  assert.equal(win.location.hash, "#research/sacrifice-without-negotiation");

  document.get("research-back").dispatchEvent(new Event("click"));
  const expTitleBtn = document.get("research-exploration-list").children[0].children[1];
  expTitleBtn.dispatchEvent(new Event("click"));
  assert.equal(document.get("paper-draft-note").hidden, false);
  assert.equal(win.location.hash, "#research/platos-blind-spot");
  assert.equal(document.get("paper-discuss").textContent, "Ask Easton's model about this report →");

  document.get("paper-discuss").dispatchEvent(new Event("click"));
  assert.equal(document.get("chat-view").hidden, false);
  assert.equal(document.get("research-view").hidden, true);
  assert.equal(document.get("message").value, "Tell me about your ongoing platos-blind-spot exploration.");
  assert.equal(document.get("send").disabled, false);
});

test("static public host shows calm on-device status without polling /api/health until EASTON_API_BASE is set", async () => {
  const document = new Element();
  document.getElementById = id => document.get(id);
  document.querySelectorAll = () => [];
  document.createElement = () => new Element();
  document.get("message-template").content = { firstElementChild: new Element() };

  const win = new Element();
  win.location = { protocol: "https:", hostname: "easton570.github.io", hash: "" };
  win.history = { pushState(_state, _title, hash) { win.location.hash = hash; } };
  win.EASTON_API_BASE = "";

  let healthCalls = 0;
  const fetch = async () => {
    healthCalls += 1;
    throw new Error("should not call fetch on static host");
  };

  vm.runInNewContext(fs.readFileSync(require.resolve("../web/app.js"), "utf8"), {
    document, window: win, fetch, setTimeout, clearTimeout, setInterval() {}, AbortController,
  });
  await nextTurn();

  assert.equal(healthCalls, 0);
  assert.equal(document.get("connection-label").textContent, "On-device · Local weights");
  assert.equal(document.get("send").disabled, true);
  assert.match(document.get("model-note").textContent, /local Apple Silicon weights/i);

  document.get("message").value = "Hello";
  document.get("chat-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await nextTurn();
  assert.equal(healthCalls, 0);
  assert.equal(document.get("error-notice").hidden, false);
  assert.equal(document.get("retry").hidden, true);
  assert.match(document.get("error-text").textContent, /local Apple Silicon/i);

  // When EASTON_API_BASE is later configured on the same GitHub Pages host, live health checks activate automatically.
  const docLive = new Element();
  docLive.getElementById = id => docLive.get(id);
  docLive.querySelectorAll = () => [];
  docLive.createElement = () => new Element();
  docLive.get("message-template").content = { firstElementChild: new Element() };

  const winLive = new Element();
  winLive.location = { protocol: "https:", hostname: "easton570.github.io", hash: "" };
  winLive.EASTON_API_BASE = "https://api.example.com/";

  const requestedUrls = [];
  const fetchLive = async (url) => {
    requestedUrls.push(url);
    return {
      ok: true,
      json: async () => ({ model: "Easton", status: "ready", backend: "mlx", fact_mode: "persona_rag", adapter_active: true }),
    };
  };

  vm.runInNewContext(fs.readFileSync(require.resolve("../web/app.js"), "utf8"), {
    document: docLive, window: winLive, fetch: fetchLive, setTimeout, clearTimeout, setInterval() {}, AbortController,
  });
  await nextTurn();

  assert.deepEqual(requestedUrls, ["https://api.example.com/api/health"]);
  assert.equal(docLive.get("connection-label").textContent, "Model ready");
});





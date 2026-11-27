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

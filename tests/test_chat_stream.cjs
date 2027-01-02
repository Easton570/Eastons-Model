"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {
  readChatStream,
  validateChatResult,
  parseInlineTokens,
  parseMarkdownBlocks,
  renderAssistantMarkdown,
} = require("../web/app.js");

function responseFrom(text, bytesPerChunk = 1) {
  const bytes = new TextEncoder().encode(text);
  return new Response(new ReadableStream({
    start(controller) {
      for (let offset = 0; offset < bytes.length; offset += bytesPerChunk) {
        controller.enqueue(bytes.slice(offset, offset + bytesPerChunk));
      }
      controller.close();
    },
  }));
}

const finalEvent = {
  type: "done",
  reply: "Hello!",
  history: [{ user: "Hi", assistant: "Hello!" }],
  elapsed_ms: 1234,
};

test("UTF-8 tokens survive arbitrary network splits and canonical history wins", async () => {
  const greeting = "\u4f60\u597d\ud83d\udc4b";
  const done = { ...finalEvent, reply: greeting, history: [{ user: "Hi", assistant: greeting }] };
  const events = [
    { type: "delta", text: greeting.slice(0, 1) },
    { type: "delta", text: greeting.slice(1) },
    done,
  ];
  const fragments = [];
  const result = await readChatStream(responseFrom(events.map(JSON.stringify).join("\n") + "\n"), (text) => fragments.push(text));
  assert.equal(fragments.join(""), greeting);
  assert.deepEqual(result, done);
});

test("multiple events in one chunk, blank lines, and no trailing newline work", async () => {
  const text = `\n${JSON.stringify({ type: "delta", text: "Hello!" })}\r\n${JSON.stringify(finalEvent)}`;
  const fragments = [];
  assert.deepEqual(await readChatStream(responseFrom(text, 10000), (part) => fragments.push(part)), finalEvent);
  assert.deepEqual(fragments, ["Hello!"]);
});

test("a disconnected stream never commits incomplete history", async () => {
  const fragments = [];
  await assert.rejects(
    readChatStream(responseFrom('{"type":"delta","text":"Partial"}\n'), (part) => fragments.push(part)),
    /before the reply finished/,
  );
  assert.deepEqual(fragments, ["Partial"]);
});

test("server errors inside a successful HTTP stream propagate", async () => {
  await assert.rejects(
    readChatStream(responseFrom('{"type":"error","detail":"Message exceeds context."}\n'), () => {}),
    /Message exceeds context/,
  );
});

test("malformed, unexpected, and incomplete events are rejected", async () => {
  for (const line of ["{broken", "null", '{"type":"other"}', '{"type":"delta"}', '{"type":"done","reply":"x","history":[{}]}']) {
    await assert.rejects(readChatStream(responseFrom(line + "\n"), () => {}));
  }
});

test("an empty model reply with valid history remains valid", async () => {
  const done = { type: "done", reply: "", history: [{ user: "Hi", assistant: "" }] };
  assert.deepEqual(await readChatStream(responseFrom(JSON.stringify(done)), () => {}), done);
  assert.deepEqual(validateChatResult(done), done);
});

test("done closes the reader without waiting for the connection to end", async () => {
  let cancelled = false;
  const response = new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(JSON.stringify(finalEvent) + "\n"));
    },
    cancel() { cancelled = true; },
  }));
  assert.deepEqual(await readChatStream(response, () => {}), finalEvent);
  assert.equal(cancelled, true);
});

test("reader cancellation on a stream error releases the server request", async () => {
  let cancelled = false;
  const response = new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('{"type":"error","detail":"Failed"}\n'));
    },
    cancel() { cancelled = true; },
  }));
  await assert.rejects(readChatStream(response, () => {}), /Failed/);
  assert.equal(cancelled, true);
});

function collectNodeText(node) {
  if (!node) return "";
  if (typeof node.data === "string") return node.data;
  if (!node.children || !node.children.length) return node.textContent || "";
  return node.children.map(collectNodeText).join("");
}

function makeMockDom() {
  class MockNode {
    constructor(tag) {
      this.tag = tag;
      this.children = [];
      this.attributes = {};
      this.textContent = "";
      this.className = "";
      this.classList = {
        set: new Set(),
        add(c) { this.set.add(c); },
        remove(c) { this.set.delete(c); },
        contains(c) { return this.set.has(c); },
      };
    }
    appendChild(child) { this.children.push(child); return child; }
    replaceChildren() { this.children = []; }
    setAttribute(k, v) { this.attributes[k] = v; }
  }
  return {
    createElement: (tag) => new MockNode(tag),
    createTextNode: (data) => ({ tag: "#text", data }),
  };
}

test("chat Markdown renderer converts **, ***, *, lists, and code without leaking literal asterisks", () => {
  const sample = [
    "我坚持**“权责一致”**，并合著了 ***Sacrifice without Negotiation*** 与 *Plato's Blind Spot*。",
    "",
    "* 第一项：用 `Plato's Blind Spot` 测试静态指标",
    "- 第二项：保留算术 2 * 3 = 6 与 2*x + 3*y，以及费用 $30/month",
    "",
    "```python",
    "def demo(*args, **kwargs):",
    "    return 2 * 3",
    "```",
  ].join("\n");

  const doc = makeMockDom();
  const container = doc.createElement("div");
  renderAssistantMarkdown(container, sample, { doc, streaming: false });

  assert.equal(container.classList.contains("is-markdown"), true);
  assert.deepEqual(container.children.map((c) => c.tag), ["p", "ul", "pre"]);

  // Paragraph has strong, strong>em, and em with zero stray '*'
  const para = container.children[0];
  assert.equal(collectNodeText(para), "我坚持“权责一致”，并合著了 Sacrifice without Negotiation 与 Plato's Blind Spot。");
  assert.equal(collectNodeText(para).includes("*"), false);
  assert.equal(para.children.some((c) => c.tag === "strong"), true);
  assert.equal(para.children.some((c) => c.tag === "em"), true);

  // List preserves arithmetic '*' and currency '$30/month'
  const list = container.children[1];
  assert.equal(list.children.length, 2);
  assert.match(collectNodeText(list.children[0]), /Plato's Blind Spot/);
  assert.equal(collectNodeText(list.children[0]).includes("*"), false);
  assert.match(collectNodeText(list.children[1]), /2 \* 3 = 6/);
  assert.match(collectNodeText(list.children[1]), /2\*x \+ 3\*y/);
  assert.match(collectNodeText(list.children[1]), /\$30\/month/);

  // Code block keeps Python *args, **kwargs intact
  const codeBlock = container.children[2];
  assert.equal(codeBlock.children[0].tag, "code");
  assert.match(codeBlock.children[0].textContent, /\*args, \*\*kwargs/);
});

test("streaming and truncated emphasis markers never flash stray asterisks", () => {
  for (const snippet of ["我是 **", "我是 ***", "我是 **皇家马", "合作论文 ***Sacrifice without Negotiation"]) {
    const doc = makeMockDom();
    const container = doc.createElement("div");
    renderAssistantMarkdown(container, snippet, { doc, streaming: true });
    assert.equal(collectNodeText(container).includes("*"), false, `Unexpected '*' in rendered: ${snippet}`);
  }

  // Inline math renders via KaTeX when available while leaving prices untouched
  const renderedMath = [];
  const doc = makeMockDom();
  const container = doc.createElement("div");
  renderAssistantMarkdown(
    container,
    "均值 $ \\mu_t = \\frac{1}{n} \\sum_{i=1}^n h_{t,i} $，费用约 $225k。",
    { doc, katex: { render: (expr, el) => { renderedMath.push(expr); el.textContent = `[math:${expr}]`; } } },
  );
  assert.equal(renderedMath.length, 1);
  assert.match(renderedMath[0], /\\mu_t/);
  assert.match(collectNodeText(container), /\$225k/);
});

test("chat Markdown renderer neutralizes raw HTML and unsafe link protocols", () => {
  const blocks = parseMarkdownBlocks("<img src=x onerror=alert(1)> and [bad](javascript:alert(1)) and [ok](https://example.com)");
  assert.equal(blocks.length, 1);
  const inline = parseInlineTokens("[bad](javascript:alert(1)) and [ok](https://example.com)");
  assert.equal(inline.some((t) => t.type === "link" && t.href.startsWith("javascript:")), false);
  assert.equal(inline.some((t) => t.type === "link" && t.href === "https://example.com"), true);

  const doc = makeMockDom();
  const container = doc.createElement("div");
  renderAssistantMarkdown(container, "<script>alert(1)</script>", { doc });
  assert.equal(container.children[0].tag, "p");
  assert.equal(collectNodeText(container), "<script>alert(1)</script>");
});

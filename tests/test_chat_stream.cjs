"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { readChatStream, validateChatResult } = require("../web/app.js");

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

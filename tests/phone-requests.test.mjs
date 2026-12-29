import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {test} from "node:test";

function inbox() {
  const waiting = [], messages = [];
  return {
    send(message) {
      if (waiting.length) waiting.shift()(message);
      else messages.push(message);
    },
    async receive() {
      if (messages.length) return messages.shift();
      return new Promise(resolve => waiting.push(resolve));
    },
  };
}

let documentNumber = 0;

async function phone(context, fragment = "#the%20key") {
  const requests = [], timers = new Set(), deadlines = [];
  const requestArrived = inbox(), timerArmed = inbox();
  let now = 1_000_000;
  // [LAW:effects-at-boundaries] Control the tab's time and transport, and leave native abort and response semantics in use.
  context.mock.method(Date, "now", () => now);
  context.mock.method(AbortSignal, "timeout", delay => {
    const deadline = new AbortController();
    deadlines.push({delay, expire: () => deadline.abort(new DOMException("The deadline passed", "TimeoutError"))});
    return deadline.signal;
  });
  context.mock.method(globalThis, "setTimeout", (run, delay) => {
    const timer = {delay, fire: () => { timers.delete(timer); run(); }};
    timers.add(timer);
    timerArmed.send(timer);
    return timer;
  });
  context.mock.method(globalThis, "clearTimeout", timer => timers.delete(timer));
  context.mock.method(globalThis, "fetch", (path, init) => {
    if (init.signal.aborted) return Promise.reject(init.signal.reason);
    const response = Promise.withResolvers();
    const cancel = () => response.reject(init.signal.reason);
    init.signal.addEventListener("abort", cancel, {once: true});
    const request = {path, ...init, deadline: deadlines.at(-1), reply: response.resolve, lose: response.reject};
    requests.push(request);
    requestArrived.send(request);
    return response.promise.finally(() => init.signal.removeEventListener("abort", cancel));
  });
  const address = new URL(`https://phone.invalid/${fragment}`);
  for (const [name, value] of Object.entries({document: {}, location: address})) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {value, configurable: true});
    context.after(() => {
      if (previous) Object.defineProperty(globalThis, name, previous);
      else delete globalThis[name];
    });
  }
  const module = await import(`../src/hands/voice/hands.js?request-test=${++documentNumber}`);
  return {module, requests, timers, nextRequest: requestArrived.receive, nextTimer: timerArmed.receive,
    advance: milliseconds => { now += milliseconds; }};
}

test("a page sends its decoded key and its choice as JSON", async context => {
  const {module, nextRequest} = await phone(context);
  assert.equal(module.carriesToken, true);
  const answer = module.asked(module.PAGE_OPEN, "POST", "/choose", {voice: "mary"});
  const {path, method, headers, body, deadline, reply} = await nextRequest();
  assert.deepEqual({path, method, headers, body, within: deadline.delay}, {
    path: "/choose", method: "POST", headers: {Authorization: "Bearer the key", "Content-Type": "application/json"},
    body: '{"voice":"mary"}', within: 60_000,
  });
  reply(Response.json({said: "Mary it is."}));
  assert.deepEqual(await answer, {kind: "answered", body: {said: "Mary it is."}});
});

for (const fragment of ["", "#"]) {
  test(`an address ending in ${fragment ? "an empty fragment" : "no fragment"} carries no key`, async context => {
    const {module} = await phone(context, fragment);
    assert.equal(module.carriesToken, false);
  });
}

test("an empty successful answer is a choice with nothing to say back", async context => {
  const {module, nextRequest} = await phone(context);
  const answer = module.asked(module.PAGE_OPEN, "POST", "/choose");
  (await nextRequest()).reply(new Response(null, {status: 204}));
  assert.deepEqual(await answer, {kind: "answered", body: null});
});

for (const status of [400, 401, 404, 500]) {
  test(`a ${status} refusal says why and ends retries`, async context => {
    const {module, nextRequest, requests, timers} = await phone(context);
    const waiting = [];
    const answer = module.patiently(module.PAGE_OPEN, why => waiting.push(why), module.asked, "GET", "/settings");
    (await nextRequest()).reply(new Response("these settings are unavailable", {status}));
    assert.deepEqual(await answer, {kind: "refused", status, transient: false, text: "these settings are unavailable"});
    assert.deepEqual(waiting, []);
    assert.equal(requests.length, 1);
    assert.equal(timers.size, 0);
  });
}

test("transient refusals and expired requests retry after a pause and clear the waiting message", async context => {
  const {module, nextRequest, nextTimer, requests} = await phone(context);
  const waiting = [];
  const answer = module.patiently(module.PAGE_OPEN, why => waiting.push(why), module.asked, "GET", "/settings");
  (await nextRequest()).reply(new Response(null, {status: 503}));
  const firstPause = await nextTimer();
  assert.equal(firstPause.delay, 2_000);
  assert.deepEqual(waiting, ["hands refused with 503"]);
  assert.equal(requests.length, 1);
  firstPause.fire();
  (await nextRequest()).deadline.expire();
  const secondPause = await nextTimer();
  assert.equal(secondPause.delay, 2_000);
  assert.equal(requests.length, 2);
  assert.deepEqual(waiting, ["hands refused with 503", "hands did not answer within 60 s"]);
  secondPause.fire();
  (await nextRequest()).reply(Response.json({phrase: "hey jarvis"}));
  assert.deepEqual(await answer, {kind: "answered", body: {phrase: "hey jarvis"}});
  assert.deepEqual(waiting, ["hands refused with 503", "hands did not answer within 60 s", null]);
  assert.deepEqual(requests.map(request => request.path), ["/settings", "/settings", "/settings"]);
});

test("a cut-off answer can be asked for again, and malformed JSON cannot", async context => {
  const {module, nextRequest, requests, timers} = await phone(context);
  const cutOff = module.asked(module.PAGE_OPEN, "GET", "/settings");
  const brokenBody = new ReadableStream({start: controller => controller.error(new Error("connection reset"))});
  (await nextRequest()).reply(new Response(brokenBody));
  assert.deepEqual(await cutOff, {kind: "lost", transient: true, why: "hands' answer was cut off: connection reset"});

  const malformed = module.patiently(module.PAGE_OPEN, assert.fail, module.asked, "GET", "/settings");
  (await nextRequest()).reply(new Response("<html>"));
  const outcome = await malformed;
  assert.equal(outcome.kind, "lost");
  assert.equal(outcome.transient, false);
  assert.match(outcome.why, /^hands' answer is not one this page reads:/);
  assert.equal(requests.length, 2);
  assert.equal(timers.size, 0);
});

test("leaving cancels an in-flight choice without reporting a failure", async context => {
  const {module, nextRequest, requests, timers} = await phone(context);
  const leaving = new AbortController();
  const answer = module.patiently(leaving.signal, assert.fail, module.asked, "POST", "/choose", {voice: "mary"});
  const request = await nextRequest();
  leaving.abort();
  assert.deepEqual(await answer, {kind: "left", transient: false});
  assert.ok(request.signal.aborted);
  assert.equal(requests.length, 1);
  assert.equal(timers.size, 0);
});

test("leaving ends a retry pause without another request", async context => {
  const {module, nextRequest, nextTimer, requests, timers} = await phone(context);
  const leaving = new AbortController(), waiting = [];
  const answer = module.patiently(leaving.signal, why => waiting.push(why), module.asked, "GET", "/settings");
  (await nextRequest()).lose(new TypeError("offline"));
  await nextTimer();
  leaving.abort();
  assert.deepEqual(await answer, {kind: "left", transient: false});
  assert.deepEqual(waiting, ["hands is out of reach: offline", null]);
  assert.equal(requests.length, 1);
  assert.equal(timers.size, 0);
});

const read = (seen, shown, now) => Response.json({seen, shown, now, waits: 20});

test("a read carries its last version and clock, redrawing only on change until the view leaves", async context => {
  const {module, nextRequest, requests, advance} = await phone(context);
  const leaving = new AbortController(), drawn = [], unread = [];
  const loop = module.reading(leaving.signal, "/state", shown => drawn.push(shown), why => unread.push(why));

  const first = await nextRequest();
  assert.equal(first.path, "/state");
  assert.equal(first.deadline.delay, 60_000);
  first.reply(read("v 1", {voice: "mary"}, 5_000));
  const second = await nextRequest();
  assert.deepEqual(drawn, [{voice: "mary"}]);
  assert.equal(second.path, "/state?seen=v%201");
  assert.equal(second.deadline.delay, 35_000);
  assert.equal(module.handsNow(), 5_000);
  advance(1_000);
  assert.equal(module.handsNow(), 5_001);

  second.reply(read("v 1", {voice: "mary"}, 5_025));
  const third = await nextRequest();
  assert.deepEqual(drawn, [{voice: "mary"}]);
  assert.equal(module.handsNow(), 5_025);
  third.reply(read("v2", {voice: "bill"}, 5_030));
  const fourth = await nextRequest();
  assert.equal(fourth.path, "/state?seen=v2");
  assert.deepEqual(drawn, [{voice: "mary"}, {voice: "bill"}]);
  leaving.abort();
  await loop;
  assert.equal(fourth.signal.aborted, true);
  assert.deepEqual(unread, []);
  assert.equal(requests.length, 4);
});

test("a lost read retries without a version and redraws the recovered state", async context => {
  const {module, nextRequest, nextTimer, requests} = await phone(context);
  const leaving = new AbortController(), drawn = [], unread = [];
  const loop = module.reading(leaving.signal, "/state", shown => drawn.push(shown), why => unread.push(why));
  (await nextRequest()).reply(read("v1", {voice: "mary"}, 5_000));
  (await nextRequest()).lose(new TypeError("offline"));
  const pause = await nextTimer();
  assert.equal(pause.delay, 2_000);
  assert.equal(requests.length, 2);
  assert.deepEqual(unread, ["hands is out of reach: offline; reading it again…"]);
  pause.fire();
  const retry = await nextRequest();
  assert.equal(retry.path, "/state");
  assert.equal(retry.deadline.delay, 60_000);
  retry.reply(read("v1", {voice: "mary"}, 5_025));
  await nextRequest();
  assert.deepEqual(drawn, [{voice: "mary"}, {voice: "mary"}]);
  leaving.abort();
  await loop;
});

test("a terminal refusal ends a read with the provider's words", async context => {
  const {module, nextRequest, requests, timers} = await phone(context);
  const unread = [];
  const loop = module.reading(module.PAGE_OPEN, "/state", assert.fail, why => unread.push(why));
  (await nextRequest()).reply(new Response("page retired", {status: 404}));
  await loop;
  assert.deepEqual(unread, ["page retired"]);
  assert.equal(requests.length, 1);
  assert.equal(timers.size, 0);
});

test("leaving between reads cancels the retry pause", async context => {
  const {module, nextRequest, nextTimer, requests, timers} = await phone(context);
  const leaving = new AbortController(), unread = [];
  const loop = module.reading(leaving.signal, "/state", assert.fail, why => unread.push(why));
  (await nextRequest()).reply(new Response("back in a moment", {status: 503}));
  await nextTimer();
  leaving.abort();
  await loop;
  assert.deepEqual(unread, ["back in a moment; reading it again…"]);
  assert.equal(requests.length, 1);
  assert.equal(timers.size, 0);
});

test("a malformed read ends without redrawing or retrying", async context => {
  const {module, nextRequest, requests, timers} = await phone(context);
  const unread = [], error = context.mock.method(console, "error", () => {});
  const loop = module.reading(module.PAGE_OPEN, "/state", assert.fail, why => unread.push(why));
  (await nextRequest()).reply(Response.json({seen: "v1", waits: 20, now: 5_000}));
  await loop;
  assert.deepEqual(unread, ["This page stopped reading hands: hands' answer is not a read. Open it again to read again."]);
  assert.equal(error.mock.callCount(), 1);
  assert.equal(requests.length, 1);
  assert.equal(timers.size, 0);
});

test("a view already left starts no read", async context => {
  const {module, requests, timers} = await phone(context);
  await module.reading(AbortSignal.abort(), "/state", assert.fail, assert.fail);
  assert.deepEqual(requests, []);
  assert.equal(timers.size, 0);
});

test("a page that cannot draw the answer reports its own error and stops", async context => {
  const {module, nextRequest, requests, timers} = await phone(context);
  const unread = [], error = context.mock.method(console, "error", () => {});
  const failure = new Error("the state has no voice");
  const loop = module.reading(module.PAGE_OPEN, "/state", () => { throw failure; }, why => unread.push(why));
  (await nextRequest()).reply(read("v1", {}, 5_000));
  await loop;
  assert.deepEqual(unread, ["This page stopped reading hands: the state has no voice. Open it again to read again."]);
  assert.deepEqual(error.mock.calls.map(call => call.arguments), [[failure]]);
  assert.equal(requests.length, 1);
  assert.equal(timers.size, 0);
});

const modelBytes = Uint8Array.of(1, 2, 255);
const digest = `sha-256=:${createHash("sha256").update(modelBytes).digest("base64")}:`;
const modelPath = "/wake/models/word.onnx";
const signed = bytes => new Response(bytes, {headers: {"Repr-Digest": digest}});

test("a file can be used only when its bytes match the declared representation digest", async context => {
  const {module, nextRequest} = await phone(context);
  const ask = module.fileAsks(modelPath, 90_000);
  const unsigned = ask(module.PAGE_OPEN);
  const first = await nextRequest();
  assert.equal(first.path, modelPath);
  assert.equal(first.cache, "default");
  assert.equal(first.deadline.delay, 90_000);
  assert.equal(first.headers.Authorization, "Bearer the key");
  first.reply(new Response(modelBytes));
  assert.deepEqual(await unsigned, {kind: "lost", transient: true, why: `${modelPath} arrived with no sha-256 to hold it to`});

  const verified = ask(module.PAGE_OPEN);
  const second = await nextRequest();
  assert.equal(second.cache, "reload");
  second.reply(signed(modelBytes));
  assert.deepEqual(await verified, {kind: "answered", body: modelBytes});
});

test("three mismatched file answers stop retries; a network loss brings no mismatched bytes", async context => {
  const {module, nextRequest, nextTimer, requests, timers} = await phone(context);
  const waiting = [];
  const answer = module.patiently(module.PAGE_OPEN, why => waiting.push(why), module.fileAsks(modelPath, 90_000));
  (await nextRequest()).reply(signed(Uint8Array.of(0, 0, 0)));
  (await nextTimer()).fire();
  (await nextRequest()).lose(new TypeError("offline"));
  (await nextTimer()).fire();
  (await nextRequest()).reply(signed(Uint8Array.of(0, 0, 0)));
  (await nextTimer()).fire();
  (await nextRequest()).reply(signed(Uint8Array.of(0, 0, 0)));
  const outcome = await answer;
  assert.equal(outcome.kind, "lost");
  assert.equal(outcome.transient, false);
  assert.match(outcome.why, /arrived as 3 bytes of sha-256 .* not .* hands sent/);
  assert.deepEqual(requests.map(request => request.cache), ["default", "reload", "reload", "reload"]);
  assert.deepEqual(waiting, [outcome.why, "hands is out of reach: offline", outcome.why, null]);
  assert.equal(timers.size, 0);
});

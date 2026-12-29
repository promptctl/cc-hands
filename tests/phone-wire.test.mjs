// The browser consumer runs on the same HTTP exchanges as the provider, without starting the provider.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";

const wire = JSON.parse(readFileSync(new URL("fixtures/phone_wire.json", import.meta.url), "utf8"));

function tabFor(context, script) {
  const requests = [];
  const replacements = [];
  const storage = new Map();
  const events = new EventTarget();
  const {address, code} = wire.invite.response.body;
  const location = new URL(`/?view=call#${code}`, address);
  const browser = {
    document: {}, location,
    sessionStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
    history: {
      replaceState: (_state, _title, path) => {
        location.href = new URL(path, location);
        replacements.push(location.pathname + location.search + location.hash);
      },
    },
    dispatchEvent: events.dispatchEvent.bind(events),
    async fetch(path, init) {
      const sent = new Request(new URL(path, location), init);
      const expected = script[requests.length];
      const url = new URL(sent.url);
      requests.push({
        method: sent.method, path: url.pathname + url.search, headers: Object.fromEntries(sent.headers),
        ...(sent.cache === "default" ? {} : {cache: sent.cache}),
        ...(sent.body === null ? {} : {body: await sent.json()}),
      });
      assert.ok(expected, `Unexpected request to ${path}`);
      const {status, headers, body} = expected.response;
      return new Response(body === null || typeof body === "string" ? body : JSON.stringify(body), {status, headers});
    },
  };

  // [LAW:effects-at-boundaries] Only the browser's capabilities are faked. Its production HTTP code makes each request.
  for (const [name, value] of Object.entries(browser)) {
    const prior = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {value, configurable: true});
    context.after(() => {
      if (prior) Object.defineProperty(globalThis, name, prior);
      else delete globalThis[name];
    });
  }
  return {requests, replacements, storage, events, location};
}

function openPage(document) {
  // Each fresh module instance represents a document. Reloading keeps the tab and its sessionStorage.
  return import(`../src/hands/voice/hands.js?document=${document}`);
}

const callInputs = ({sdp, rate, page, claim, device}) => ({sdp, rate, page, claim, device});

test("a paired phone reconnects, keeps its grant on reload, and retires it on refusal", async context => {
  const script = [wire.join, wire.paired, wire.take, wire.resume, wire.paired, wire.revoked, wire.spent];
  const tab = tabFor(context, script);
  const {signal} = new AbortController();
  let disconnects = 0;
  tab.events.addEventListener("hands-disconnected", () => disconnects++);

  const scanned = await openPage("scan");
  assert.deepEqual(tab.replacements, ["/?view=call", "/?view=call#paired"]);
  assert.deepEqual([...tab.storage.values()], [wire.join.response.body]);
  assert.ok(scanned.paired && scanned.carriesToken);
  assert.deepEqual(await scanned.checkPairing(signal, 10_000), {kind: "answered", body: null});
  assert.deepEqual(await scanned.offerCall(signal, callInputs(wire.take.request.body), 10_000), {kind: "answered", body: wire.take.response.body});
  assert.deepEqual(await scanned.offerCall(signal, callInputs(wire.resume.request.body), 10_000), {kind: "answered", body: wire.resume.response.body});

  const refreshed = await openPage("refresh");
  assert.ok(refreshed.paired && refreshed.carriesToken);
  assert.deepEqual(await refreshed.checkPairing(signal, 10_000), {kind: "answered", body: null});

  assert.deepEqual(await refreshed.checkPairing(signal, 10_000), {
    kind: "refused", transient: false, status: wire.revoked.response.status, text: wire.revoked.response.body,
  });
  assert.equal(disconnects, 1);
  assert.equal(refreshed.carriesToken, false);
  assert.equal(tab.storage.size, 0);
  assert.equal((await openPage("after-revoke")).carriesToken, false);

  tab.location.hash = wire.invite.response.body.code;
  const scannedAgain = await openPage("spent");
  assert.equal(scannedAgain.carriesToken, false);
  assert.match(scannedAgain.pairingProblem, /scan a fresh code/i);
  assert.equal(tab.location.hash, "");

  assert.deepEqual(tab.requests, script.map(({request}) => ({
    ...request, headers: Object.fromEntries(new Headers(request.headers)),
  })));
});

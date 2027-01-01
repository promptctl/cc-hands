// How every phone page asks hands (hands.voice.phonepage serves it at /hands.js), a module each page imports: one request,
// whose outcome is hands' answer, hands' refusal in its own words, no answer and why, or that its asker left; a request
// asked again for as long as what came of it may pass; a read of what a page shows, until whoever reads it leaves; and
// hands' clock, as its reads last said it. Each page draws what it is answered and words what came of its own choices;
// nothing else is a page's own.

// A scan is exchanged once before the views run. A refresh and the companion tabs use the
// tab's copy. An invalid scan never inherits a previous grant from storage.
const storageKey = "Hands phone pairing";
const rescan = "Choose Connect phone on your Mac and scan a fresh code.";
export let pairingProblem = "";
async function access() {
  if (typeof document === "undefined") return ""; // The detector's first message carries its access.
  let fragment;
  try { fragment = decodeURIComponent(location.hash.slice(1)); }
  catch { pairingProblem = rescan; return ""; }
  if (fragment === "paired") {
    try {
      const stored = sessionStorage.getItem(storageKey);
      if (stored) return stored;
    } catch {}
    pairingProblem = rescan;
    return "";
  }
  if (!fragment.startsWith("join.")) return fragment; // Existing LAN and tailnet links.
  history.replaceState(null, "", location.pathname + location.search);
  try {
    const response = await fetch("/phone/join", {
      method: "POST", headers: { Authorization: `Bearer ${fragment}` }, cache: "no-store",
      signal: AbortSignal.timeout(15000),
    });
    if (!response.ok) { pairingProblem = rescan; return ""; }
    const grant = await response.text();
    sessionStorage.setItem(storageKey, grant);
    history.replaceState(null, "", location.pathname + location.search + "#paired");
    return grant;
  } catch {
    pairingProblem = "Keep this tab on the same Wi-Fi and allow tab storage. " + rescan;
    return "";
  }
}

let token = await access();
export let carriesToken = token !== "";
export function retirePairing() {
  if (!paired || !carriesToken) return;
  try {
    if (sessionStorage.getItem(storageKey) === token) sessionStorage.removeItem(storageKey);
  } catch {}
  carriesToken = false;
  token = "";
  pairingProblem = "Phone disconnected. " + rescan;
  dispatchEvent(new Event("hands-disconnected"));
}
export const paired = token.startsWith("phone.");
export function authorizeDetector(worker, rate) { worker.postMessage({ rate, token }); }
export function detectorAccess(credential) { token = credential; }

// How long any request is given to be answered once hands has it: a minute.
// A read that has seen something waits at hands, for as long as hands said its reads wait, and is then answered at
// once: it is given that wait and the time an answer takes to cross back, so a phone that lost its way to hands says
// so soon after.
const ANSWER_MS = 60000, CROSSING_MS = 15000;

// The signal of a request no one aborts, so it lasts as long as the page: what a page that is never left asks with, as the
// worker does, and a deed that is done whichever view is shown.
export const PAGE_OPEN = new AbortController().signal;

// [LAW:one-source-of-truth] every request a page makes of hands' routes crosses here, and what came of it is one of four
// outcomes. One that is not an answer says whether asking again can change it, and every page that asks again reads that
// alone (`transient`). A 503 is hands saying what it could not do now may pass (a fetch that failed on its way,
// hands.voice.phonewake); any other refusal is read as one it would make the same again: the page's own mistake (a 4xx:
// its token, its path, what it sent), a cause hands said would not pass (a 500), and a failure no route stated (aiohttp's
// 500 for an exception a route did not catch), which asked again would be raised again. An answer that never came may
// pass; one the page cannot read would come again the same, and so would a request whose asker left. The browser's own
// loads, a script's import among them, carry no token and fail in the browser's words. `readBody` reads an answer's
// response as the request wants it. `cache` is the request's (Request.cache): "reload" is answered by hands itself, past
// any copy the browser kept.
// `signal` is the lifetime of whoever asks, a view's or the page's: aborted, it ends the fetch in flight and the connection
// to hands with it, and what came of the request is `left`, no failure of hands' nor of the way to it.
async function crossed(signal, method, path, body, within, cache, readBody) {
  const init = { method, cache, headers: { "Authorization": `Bearer ${token}` }, signal: AbortSignal.any([AbortSignal.timeout(within), signal]) };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  // Each step of the crossing fails its own way: never reached, or an answer cut off on its way back.
  // A bound that runs out fails the fetch with the TimeoutError AbortSignal.timeout names it by.
  let response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    return lost(signal, error.name === "TimeoutError" ? `hands did not answer within ${Math.round(within / 1000)} s` : `hands is out of reach: ${error.message}`);
  }
  if (response.status === 401) retirePairing();
  // A refusal is always words, whatever the request wanted.
  let answer;
  try {
    answer = response.ok ? await readBody(response) : await response.text();
  } catch (error) {
    return lost(signal, `hands' answer was cut off: ${error.message}`);
  }
  if (!response.ok) return { kind: "refused", status: response.status, transient: response.status === 503, text: answer || `hands refused with ${response.status}` };
  return { kind: "answered", body: answer };
}

// [LAW:single-enforcer] the one place a failure of the crossing is told from the asker's leaving: whatever failed a fetch
// whose signal has aborted, the asker is gone and nothing is lost to it. A crossing that failed may pass, unless the asker
// says otherwise.
const lost = (signal, why, transient = true) => signal.aborted ? { kind: "left", transient: false } : { kind: "lost", transient, why };

// A request whose answer is JSON, or nothing, for as long as `signal` is not aborted.
export async function asked(signal, method, path, body, within = ANSWER_MS) {
  const outcome = await crossed(signal, method, path, body, within, "default", response => response.text());
  if (outcome.kind !== "answered") return outcome;
  // A choice hands took with nothing to say back answers with no body at all.
  if (outcome.body === "") return { kind: "answered", body: null };
  try {
    return { kind: "answered", body: JSON.parse(outcome.body) };
  } catch (error) {
    return { kind: "lost", transient: false, why: `hands' answer is not one this page reads: ${error.message}` };
  }
}

// [LAW:locality-or-seam] The call view and its HTTP contract use the same requests.
export function checkPairing(signal, within) {
  return asked(signal, "GET", "/phone/paired", undefined, within);
}

export function offerCall(signal, {sdp, rate, page, claim, device, resumeFrom}, within) {
  return asked(signal, "POST", "/offer", {
    sdp, type: "offer", rate, page, claim, device, resume_from: resumeFrom, readback: "pcm", gesture: "arm",
  }, within);
}

// How many answers of a file's that do not hold to hands' sha-256 a page takes before they are what asking again would not
// change: the first may be a copy the browser kept, the later ones are hands' own, and a run once had two of the runtime's
// in a row arrive as other bytes (promptctl-testing-c3u.sm9).
const FILE_ASKS = 3;

// A request whose answer is a file: its bytes, as a Uint8Array, held to the sha-256 hands sent them with (Repr-Digest, RFC
// 9530, hands.voice.phonewake), asked with `cache` as the browser's copy may answer it; or what arrived instead, `unheld`.
// [LAW:no-silent-failure] bytes that do not hold are said with what arrived, the digests in hex as hands records them.
async function askedForBytes(signal, cache, path, within) {
  const outcome = await crossed(signal, "GET", path, undefined, within, cache, async response => ({ sent: digestOf(response.headers.get("Repr-Digest")), bytes: new Uint8Array(await response.arrayBuffer()) }));
  if (outcome.kind !== "answered") return outcome;
  const { sent, bytes } = outcome.body;
  const arrived = hex(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)));
  if (arrived === sent) return { kind: "answered", body: bytes };
  return { kind: "unheld", why: sent === null ? `${path} arrived with no sha-256 to hold it to` : `${path} arrived as ${bytes.length} bytes of sha-256 ${arrived}, not the ${sent} hands sent` };
}

// The asks for the file at `path`, each given `within`, as `patiently` makes them: [LAW:one-source-of-truth] each answer
// that did not hold is counted, and the count alone says both how the next is asked and whether it may pass. Once one has
// not held, the next is asked of hands itself ("reload"), past any copy the browser kept, one from before hands sent its
// digest among them; and answers that do not hold may pass until FILE_ASKS of them have arrived. An ask that failed on its
// way brought no bytes, so it counts against none.
export function fileAsks(path, within) {
  let unheld = 0;
  return async signal => {
    const outcome = await askedForBytes(signal, unheld === 0 ? "default" : "reload", path, within);
    if (outcome.kind !== "unheld") return outcome;
    unheld += 1;
    return lost(signal, outcome.why, unheld < FILE_ASKS);
  };
}

const hex = bytes => Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");

// [LAW:parse-dont-validate] the sha-256 a Repr-Digest names (`sha-256=:<base64>:`), in hex, or null if it names none.
function digestOf(header) {
  const named = /^sha-256=:([A-Za-z0-9+/]{43}=):$/.exec(header);
  return named === null ? null : hex(Uint8Array.from(atob(named[1]), each => each.charCodeAt(0)));
}

// What a request hands did not answer says: its refusal, why no answer came, or that its asker was gone.
export const unanswered = outcome => outcome.kind === "refused" ? outcome.text : outcome.kind === "left" ? "the view that asked was left" : outcome.why;

// What a thrown value says: a promise can be rejected with any value, and a thing with no message says what it is.
export const wording = error => error?.message || String(error);

// [LAW:parse-dont-validate] a read's answer (hands.voice.longpoll.Read) as the page reads it, or thrown: one that does not
// say what it shows would be asked for again at once, and again, never waiting at hands.
function readOf(body) {
  const { seen, waits, now, shown } = body ?? {};
  const read = (typeof seen === "string" || typeof seen === "number") && typeof waits === "number" && typeof now === "number" && typeof shown === "object" && shown !== null;
  if (!read) throw new Error("hands' answer is not a read");
  return { seen, waits, now, shown };
}

// How far hands' clock stood ahead of this page's as its last read answered, so what hands times is timed by its clock,
// never by a phone's that runs fast or slow. Every read writes it and only a read does, each a reading of the one Mac's
// clock, so the newest is the truest; it is 0 only until hands first answers, before which nothing hands times is drawn.
let ahead = 0;

// The time on hands' clock now, in seconds, as hands' reads last said it.
export const handsNow = () => Date.now() / 1000 + ahead;

// How long a page, or its worker, waits to ask hands again after an ask that got no answer.
const AGAIN_MS = 2000;

// Waits `ms`, or until `signal` aborts.
const pause = (ms, signal) => new Promise(done => {
  if (signal.aborted) return done();
  const over = () => { clearTimeout(timer); signal.removeEventListener("abort", over); done(); };
  const timer = setTimeout(over, ms);
  signal.addEventListener("abort", over);
});

// What `ask(signal, ...args)` comes to once asking again cannot change it: one that may pass (`transient`) is asked again
// after a pause, for as long as it takes, with `waiting` told why each time and told null once the wait is over, whatever
// ended it, so every wait told is closed. [LAW:one-source-of-truth] `patiently` makes each ask with the signal its pause
// ends on, so an asker that leaves mid-wait is asked for nothing more: its next ask is `left`, which is final.
export async function patiently(signal, waiting, ask, ...args) {
  let waited = false;
  for (;;) {
    const outcome = await ask(signal, ...args);
    if (outcome.kind === "answered" || !outcome.transient) {
      if (waited) waiting(null);
      return outcome;
    }
    waited = true;
    waiting(unanswered(outcome));
    await pause(AGAIN_MS, signal);
  }
}

// Read `path` until `signal` aborts: each read says what it last saw and waits at hands until what it shows changes from it
// (hands.voice.longpoll), bounded by the wait hands said; a read that has seen nothing is answered at once.
// `draw` is given what hands shows each time it changes, and `unread` why the page cannot show it, until it is drawn again.
// `signal` is the lifetime of the view that reads, or the page's: aborted, it ends the read in flight, the connection to
// hands with it, and starts no other, with nothing said to `unread`, as leaving the view is no failure to read.
// Any other read that asking again cannot change (`transient`) ends the reading, saying why, as every read after it would
// come to the same; one that may pass reads again after a pause, saying nothing was seen, so hands answers it at once and the
// page is drawn as soon as hands is back, whether a new run answers or the one that was there all along.
export async function reading(signal, path, draw, unread) {
  try {
    let last = null;
    for (;;) {
      const outcome = await (last === null ? asked(signal, "GET", path, undefined, ANSWER_MS)
        : asked(signal, "GET", `${path}?seen=${encodeURIComponent(last.seen)}`, undefined, last.waits * 1000 + CROSSING_MS));
      if (outcome.kind === "answered") {
        const read = readOf(outcome.body);
        ahead = read.now - Date.now() / 1000;
        // A read that answers at the end of its wait with nothing changed has nothing new to draw.
        if (read.seen !== last?.seen) draw(read.shown);
        last = read;
      } else if (!outcome.transient) {
        if (outcome.kind !== "left") unread(unanswered(outcome));
        return;
      } else {
        unread(`${unanswered(outcome)}; reading it again…`);
        last = null;
        await pause(AGAIN_MS, signal);
      }
    }
  } catch (error) {
    // [LAW:no-silent-failure] an answer the page cannot read, or cannot draw, ends the reading and says why: the same
    // answer read again would fail the same way. The console keeps where it failed.
    console.error(error);
    unread(`This page stopped reading hands: ${error.message}. Open it again to read again.`);
  }
}

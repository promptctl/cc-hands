import assert from "node:assert/strict";
import {test} from "node:test";
import {Ring, startDetector} from "../src/hands/voice/detector.js";
import {detectorAccess} from "../src/hands/voice/hands.js";

const samples = (length, start = 0) => Float32Array.from({length}, (_, i) => start + i);
const drained = ring => ring.empty().flatMap(block => [...block]);

test("the preroll holds the newest samples across block boundaries", () => {
  for (const sizes of [[10], [4, 4, 2], [2, 3, 5], [1, 7, 1, 1]]) {
    const ring = new Ring(5);
    let start = 0;
    for (const size of sizes) {
      ring.push(samples(size, start));
      start += size;
    }
    assert.deepEqual(drained(ring), [5, 6, 7, 8, 9]);
  }
});

test("draining a partially filled preroll returns its samples once, in order", () => {
  const ring = new Ring(5);
  ring.push(samples(2));
  ring.push(samples(1, 2));
  assert.deepEqual(drained(ring), [0, 1, 2]);
  assert.deepEqual(drained(ring), []);
  ring.push(samples(2, 3));
  assert.deepEqual(drained(ring), [3, 4]);
});

function detector(context) {
  const workers = [];
  class Worker {
    constructor(url, options) {
      this.url = url;
      this.options = options;
      this.messages = [];
      this.terminated = 0;
      workers.push(this);
    }
    postMessage(data, transfer = []) {
      // [LAW:effects-at-boundaries] Let structuredClone detach the actual transferred buffers just as the browser does.
      this.messages.push(structuredClone(data, {transfer}));
    }
    terminate() { this.terminated++; }
    deliver(data) { this.onmessage?.({data}); }
  }
  const previous = Object.getOwnPropertyDescriptor(globalThis, "Worker");
  Object.defineProperty(globalThis, "Worker", {value: Worker, configurable: true});
  const ready = [], heard = [], waiting = [], failed = [];
  detectorAccess("phone.grant");
  const listening = startDetector({
    rate: 16_000, onReady: state => ready.push(state), onFailed: why => failed.push(why),
    onHeard: (...hearing) => heard.push(hearing), onWaiting: why => waiting.push(why),
  });
  context.after(() => {
    listening.stop();
    detectorAccess("");
    if (previous) Object.defineProperty(globalThis, "Worker", previous);
    else delete globalThis.Worker;
  });
  assert.equal(workers.length, 1);
  return {worker: workers[0], listening, ready, heard, waiting, failed};
}

const readyMessage = {kind: "ready", phrase: "hey hands", threshold: 0.75, preRollSeconds: 0.25};

test("the worker receives the grant and its own copy of each audio view after readiness", context => {
  const {worker, listening, ready, heard, waiting, failed} = detector(context);
  assert.equal(worker.url, "/detector-worker.js");
  assert.deepEqual(worker.options, {type: "module"});
  listening.feed(Float32Array.of(0.2));
  assert.deepEqual(worker.messages, [{rate: 16_000, token: "phone.grant"}]);

  worker.deliver({kind: "waiting", why: "loading the models"});
  worker.deliver({kind: "waiting", why: null});
  worker.deliver(readyMessage);
  const callerAudio = Float32Array.of(0.25, -0.5, 0.75, 1);
  listening.feed(callerAudio.subarray(1, 3), 12.5);
  worker.deliver({kind: "heard", score: 0.82, at: 0.15, capturedAt: 12.5});
  assert.deepEqual(ready, [{phrase: "hey hands", threshold: 0.75, preRollSeconds: 0.25}]);
  assert.deepEqual(waiting, ["loading the models", null]);
  assert.deepEqual(heard, [[0.82, 0.15, 12.5]]);
  assert.deepEqual(callerAudio, Float32Array.of(0.25, -0.5, 0.75, 1));
  assert.deepEqual(worker.messages[1], {audio: Float32Array.of(-0.5, 0.75), capturedAt: 12.5, reportProgress: true});
  assert.deepEqual(failed, []);
});

test("processed audio frees the worker's allowance and going over stops it once", context => {
  const {worker, listening, failed, heard} = detector(context);
  worker.deliver(readyMessage);
  listening.feed(new Float32Array(4_000));
  worker.deliver({kind: "processed", samples: 3_998});
  listening.feed(new Float32Array(3_998));
  assert.deepEqual(failed, []);
  const last = Float32Array.of(0.2);
  listening.feed(last);
  assert.deepEqual(failed, ["the wake word detector fell behind the microphone"]);
  assert.equal(last.byteLength, 4);
  assert.deepEqual(worker.messages.slice(1).map(message => message.audio.length), [4_000, 3_998]);
  worker.deliver({kind: "heard", score: 0.9, at: 0.2});
  listening.feed(last);
  listening.stop();
  assert.deepEqual(heard, []);
  assert.equal(worker.terminated, 1);
});

test("a worker failure is reported and retires the worker", context => {
  const {worker, listening, failed} = detector(context);
  worker.onerror({message: "script error"});
  worker.deliver(readyMessage);
  listening.feed(Float32Array.of(0.2));
  assert.deepEqual(failed, ["the wake word detector stopped: script error"]);
  assert.equal(worker.terminated, 1);
  assert.equal(worker.messages.length, 1);
});

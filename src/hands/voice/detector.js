// The wake word on the phone, as a page uses it (hands.voice.phonewake serves it at /detector.js): start the detector, give
// it the microphone's audio as it comes, and be told when it is ready, when it hears the word, and when it cannot listen.
// The models run in a worker (detector-worker.js), so listening never holds up the page; nothing it hears leaves the phone.

import {authorizeDetector} from "./hands.js";

// The last `length` samples of the microphone made while no turn was open, in the blocks the tap gave them: the second a wake
// sends from before the word. A block that goes over is trimmed at its start, so what it holds is exactly the newest samples.
export class Ring {
  constructor(length) { this.length = length; this.blocks = []; this.held = 0; }
  push(block) {
    this.blocks.push(block); this.held += block.length;
    for (let over = this.held - this.length; over > 0; over = this.held - this.length) {
      const oldest = this.blocks[0];
      if (oldest.length <= over) { this.blocks.shift(); this.held -= oldest.length; }
      else { this.blocks[0] = oldest.subarray(over); this.held -= over; }
    }
  }
  // What it holds, in order, and nothing after.
  empty() { const blocks = this.blocks; this.blocks = []; this.held = 0; return blocks; }
}

// startDetector({ rate, onReady, onFailed, onHeard, onWaiting }) answers { feed, stop }. `rate` is the sample rate of all the
// audio the page will feed. `onReady` is told the phrase, the threshold and how many seconds the page keeps before a hearing;
// `onHeard` the score of each hearing and the seconds of audio the detector had been given by it, counted from the first the
// page fed, and the AudioContext time of the block when supplied; `onWaiting` why, each time hands gave no answer and the detector asks it
// again, which goes on until hands answers, and null once it has; `onFailed` why the word cannot be heard, in words. feed(samples) hears `samples`,
// floats of -1 to 1 at `rate`, in the order they are fed; the detector takes a copy, so the caller's buffer stays its own.
export function startDetector({ rate, onReady, onFailed, onHeard, onWaiting }) {
  const worker = new Worker("/detector-worker.js", { type: "module" });
  let pending = 0, allowance = null, stopped = false;

  function stop() {
    if (stopped) return;
    stopped = true;
    worker.onmessage = worker.onerror = null;
    worker.terminate();
  }

  function fail(why) {
    stop();
    onFailed(why);
  }

  worker.onmessage = ({ data }) => {
    switch (data.kind) {
      case "ready":
        allowance = Math.round(rate * data.preRollSeconds);
        return onReady({ phrase: data.phrase, threshold: data.threshold, preRollSeconds: data.preRollSeconds });
      case "processed": pending -= data.samples; return;
      case "heard": return onHeard(data.score, data.at, data.capturedAt);
      case "waiting": return onWaiting(data.why);
      case "failed": return fail(data.why);
      default: return fail(`the wake word detector said something this page does not read: ${JSON.stringify(data)}`);
    }
  };
  // A worker that fails outside its own words, as one whose script is refused or does not parse, has only the browser's.
  worker.onerror = event => fail(`the wake word detector stopped: ${event.message || "its script could not be loaded"}`);
  authorizeDetector(worker, rate);
  return {
    feed: (samples, capturedAt) => {
      if (stopped || allowance === null) return;
      // [LAW:single-enforcer] Count before copying or transferring a block. Once the detector falls more than
      // a pre-roll behind, the microphone audio that would go with its wake is already being overwritten.
      if (pending + samples.length > allowance) return fail("the wake word detector fell behind the microphone");
      pending += samples.length;
      // A transferred buffer is detached whole, and `samples` may be a view on a buffer of the caller's: it sends its own.
      const own = samples.slice();
      worker.postMessage({ audio: own, capturedAt, reportProgress: true }, [own.buffer]);
    },
    stop,
  };
}

// The wake word's models, run on the phone in a worker (hands.voice.phonewake serves it at /detector-worker.js): the Mac's own
// three, on ONNX Runtime Web's WebAssembly build, one thread. detector.js starts it with the rate of the audio it will be
// given; it answers `ready` with the word it listens for, `heard` with a score each time it hears it and how many seconds of
// audio it had been given by then, `waiting` with why each time it asks hands again (and with none once the wait is over), and `failed` with
// why when it cannot listen. Nothing it loads comes from any site but hands.
//
// The first message carries the same access as the page that opened the detector.

import { PAGE_OPEN, asked, detectorAccess, fileAsks, patiently, unanswered, wording } from "/hands.js";
import { BANDS, EMBEDDING_SIZE, MEL_WINDOW, RATE, resampler, wakeStream } from "/wakestream.js";

// The models by the role each plays in wakeStream's steps, which is the name hands serves each by.
const ROLES = ["melspectrogram", "embedding", "word"];

// A path on hands itself, as the page's own address is: never another site's, so nothing this loads is.
const onHands = value => typeof value === "string" && /^\/(?![/\\])/.test(value);

// [LAW:parse-dont-validate] hands' answer as the settings it is, or thrown.
function settingsOf(body) {
  const { phrase, threshold, pre_roll_seconds, runtime, wasm, models } = body ?? {};
  const ok = typeof phrase === "string" && typeof threshold === "number" && typeof pre_roll_seconds === "number" && onHands(runtime) && onHands(wasm);
  if (!ok) throw new Error("hands' answer is not the wake word's settings");
  for (const role of ROLES) {
    if (!onHands(models?.[role])) throw new Error(`hands' answer for the wake word's settings names no model for the ${role}`);
  }
  return { phrase, threshold, preRollSeconds: pre_roll_seconds, runtime, wasm, models };
}

// What may pass is waited for and never given up on (`patiently`), for as long as the worker lives: it asks on PAGE_OPEN,
// and ends only as detector.js terminates it. On a cold first run `/wake/settings` waits on the models' fetch for longer
// than any one request is given, and a fetch that failed is fetched again as hands is next asked, while a `failed` is
// final, so a page that gave up there could only be recovered by reloading it. Each wait is a `waiting` with why, and its
// end a `waiting` with no `why`.
const waitingFor = why => postMessage({ kind: "waiting", why });

// How long a file the detector runs is given to arrive: long enough for the runtime's 15 MB on a slow connection.
const FILE_MS = 180000;

// A file the detector runs, as the bytes hands sent.
async function fileOf(path) {
  const outcome = await patiently(PAGE_OPEN, waitingFor, fileAsks(path, FILE_MS));
  if (outcome.kind !== "answered") throw new Error(unanswered(outcome));
  return outcome.body;
}

async function load() {
  const outcome = await patiently(PAGE_OPEN, waitingFor, asked, "GET", "/wake/settings");
  if (outcome.kind !== "answered") throw new Error(unanswered(outcome));
  const settings = settingsOf(outcome.body);
  // The runtime's script and its WebAssembly are the bytes hands sent, held to their digest, as the models are: the script
  // is imported from them, and one thread, as the page is not cross-origin isolated, with its WebAssembly given, has it
  // find nothing by its own address. No path is set, as one would have it ask for a glue file hands does not have.
  const ort = await import(URL.createObjectURL(new Blob([await fileOf(settings.runtime)], { type: "text/javascript" })));
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = await fileOf(settings.wasm);
  const session = async role => ort.InferenceSession.create(await fileOf(settings.models[role]), { executionProviders: ["wasm"] });
  // [LAW:no-ambient-temporal-coupling] one after another: sessions created together share the one thread's WebAssembly heap,
  // and ORT Web rejects the later of two as it reads the earlier's half-built graph ("invalid data type string 'uint8'").
  const melspectrogram = await session("melspectrogram");
  const embedding = await session("embedding");
  const word = await session("word");
  // The word's model hears `frames` of the embedding model's vectors, and says how many it takes.
  const [, frames, width] = word.inputMetadata[0].shape;
  if (!Number.isInteger(frames) || frames < 1 || width !== EMBEDDING_SIZE) {
    throw new Error(`the wake word's model does not take vectors of ${EMBEDDING_SIZE}, some number at a time: ${JSON.stringify(word.inputMetadata[0].shape)}`);
  }
  const run = async (model, data, dims) => (await model.run({ [model.inputNames[0]]: new ort.Tensor("float32", data, dims) }))[model.outputNames[0]].data;
  // [LAW:parse-dont-validate] a model's answer is the size it is heard as, or thrown where it was given: the desk refuses a
  // model that scores more than one word as this does (hands.voice.wake), and a wrong-width vector is not carried on to fail
  // in the word model's words.
  const sized = (model, answer, size) => {
    if (answer.length !== size) throw new Error(`the ${model} model answered ${answer.length} numbers, and ${size} are heard`);
    return answer;
  };
  const scored = async features => {
    const answer = await run(word, features, [1, frames, EMBEDDING_SIZE]);
    if (answer.length !== 1) throw new Error(`the wake word model scores ${answer.length} words, and a wake word is one`);
    return answer[0];
  };
  // Asked once, before it is heard with, so a model that scores several words is refused here and not at its first hearing.
  await scored(new Float32Array(frames * EMBEDDING_SIZE));
  const stream = await wakeStream({
    melspectrogram: samples => run(melspectrogram, samples, [1, samples.length]),
    embedding: async window => sized("embedding", await run(embedding, window, [1, MEL_WINDOW, BANDS, 1]), EMBEDDING_SIZE),
    word: scored,
    frames,
    threshold: settings.threshold,
  });
  return { settings, stream };
}

// What the page sends, in the order it sent it, each message held until it is read. The page caps audio not yet processed.
function inbox() {
  const held = [];
  let wake = () => {};
  onmessage = ({ data }) => {
    held.push(data);
    wake();
  };
  return (async function* () {
    for (;;) {
      while (held.length > 0) yield held.shift();
      await new Promise(resolve => { wake = resolve; });
    }
  })();
}

// The detector's whole life: the rate of the audio, which is the page's first message; loading; then listening to each
// message of audio in turn. Whatever ends it ends it said, once.
async function run() {
  const messages = inbox();
  const { value: { rate, token } } = await messages.next();
  detectorAccess(token);
  const resample = resampler(rate);
  const { settings, stream } = await load();
  postMessage({ kind: "ready", phrase: settings.phrase, threshold: settings.threshold, preRollSeconds: settings.preRollSeconds });
  // Acknowledge at most about every 20 ms of input, even when the tap sends much smaller blocks.
  const acknowledgeEvery = Math.round(rate / 50);
  let samples = 0, processed = 0;
  for await (const { audio, capturedAt, reportProgress } of messages) {
    const heard16k = resample.push(audio);
    samples += heard16k.length;
    const { heard } = await stream.feed(heard16k);
    if (heard !== null) postMessage({ kind: "heard", score: heard, at: samples / RATE, capturedAt });
    // An already-open page can reconnect to a newer hub and start this worker with its older page script.
    if (reportProgress) {
      processed += audio.length;
      if (processed >= acknowledgeEvery) {
        postMessage({ kind: "processed", samples: processed });
        processed = 0;
      }
    }
  }
}

run().catch(error => {
  onmessage = null;
  postMessage({ kind: "failed", why: wording(error) });
});

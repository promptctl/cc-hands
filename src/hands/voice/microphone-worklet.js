export const TAP_PROCESSOR = "tap";

// Every render quantum of the microphone goes to the page as it is captured; whatever is sent in comes back out after
// every block captured before it, which is how a release is sent only once the words said before it have been.
const TAP = `
registerProcessor("${TAP_PROCESSOR}", class extends AudioWorkletProcessor {
  constructor() { super(); this.port.onmessage = ({data}) => this.port.postMessage(data); }
  process(inputs) { const ch = inputs[0][0]; if (ch) this.port.postMessage({samples: ch.slice(0), capturedAt: currentTime}); return true; }
});`;

export async function loadMicrophoneWorklet(worklet) {
  const url = URL.createObjectURL(new Blob([TAP], {type: "text/javascript"}));
  try {
    await worklet.addModule(url);
  } finally {
    // [LAW:no-ambient-temporal-coupling] Module setup owns the URL until its load settles.
    URL.revokeObjectURL(url);
  }
}

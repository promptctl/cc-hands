import assert from "node:assert/strict";
import {resolveObjectURL} from "node:buffer";
import {test} from "node:test";
import {loadMicrophoneWorklet} from "../src/hands/voice/microphone-worklet.js";

for (const result of ["loads", "rejects"]) {
  test(`the worklet URL stays readable until the module ${result}`, async () => {
    const requested = Promise.withResolvers();
    const finished = Promise.withResolvers();
    const setup = loadMicrophoneWorklet({
      addModule(url) {
        requested.resolve(url);
        return finished.promise;
      },
    });

    // [LAW:effects-at-boundaries] The test controls the load; Node owns the real Blob and URL registry.
    const url = await requested.promise;
    const source = resolveObjectURL(url);
    assert.ok(source instanceof Blob, "the worklet can still read its source");
    assert.equal(source.type, "text/javascript");
    assert.ok(source.size > 0);

    if (result === "rejects") {
      const failure = new Error("worklet setup failed");
      finished.reject(failure);
      await assert.rejects(setup, error => error === failure);
    } else {
      finished.resolve();
      await setup;
    }
    assert.equal(resolveObjectURL(url), undefined, "the worklet URL no longer retains the source");
  });
}

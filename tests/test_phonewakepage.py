"""The phone page listening for its wake word, run as a person has it: the page's own code in the installed Google Chrome, on hands'
real routes, the real runtime and the real models, its microphone a recording of speech (tests/speech.py) that the test plays when
it means the page to hear it. What leaves the phone is read where it leaves, on the call's data channel; what hands made of it,
at hands: the gate the phone moves and the clips a real clip owner cuts from the audio it was sent."""

import asyncio
import base64
import re
from collections.abc import AsyncGenerator
from datetime import timedelta
from functools import partial
from typing import Any

import pytest
from conftest import events
from pagefixtures import PLAYWRIGHTS_OWN_SECONDS, SHOWN_SECONDS, Evaluating, Hands, Opened
from pagerecord import PageRecord, told
from phonehearing import hearing
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, Route, expect
from speech import RATE, silence, spoken
from test_clipowner import Heeding, Scripted
from test_pages import IN_PASSING, PHRASE, not_pinned, paired_button

from hands.clock import SYSTEM
from hands.voice.clips import PRE_ROLL_SECONDS, Clip, Sound
from hands.voice.floorcontrol import Ending
from hands.voice.phone import ReadbackPlayer
from hands.voice.trigger import PHONE_WAKE

# [LAW:no-silent-failure] an error hands logs that a test does not take fails it: a message from the page that hands
# rejects among them.
pytestmark = [pytest.mark.outside, pytest.mark.usefixtures("errors")]

LISTENING = 'Connected. Replies play here. Say "Hey Hands" or hold the button.'
LOADING = "Connected. Replies play here. Hold the button and speak."

# The page's microphone is a recording the test plays when it means the page to hear it, and silence otherwise; and everything the
# page sends on its call's data channel is written down as it goes, audio by its length and its loudest sample. `beep` is a tone
# louder than any speech, for a marker that only what was made in a place can carry.
#
# The microphone is played in the page's own AudioContext, on its audio clock: a stall of that clock, as a loaded machine's
# audio thread can stall, holds up what is being said with it, so the page hears every sample in the order it was said and
# nothing it said reaches the page after it ended. Played in a context of its own and carried to the page's by a MediaStream,
# what plays while the page's context stalls is dropped (promptctl-testing-px1f.1nl). `stall` is that stall.
#
# `record` is what the test keeps of the page, for its asserts and its report (tests/pagerecord.py): when the page opened,
# each thing said into the microphone with the seconds of it that were aloud, what the page fed its detector from then until
# the next was said and before anything was, and each thing the page sent, at the time it sent it, by how it went. `sent` is
# what the page sent, for a test to compare a message by what it says.
SPEECH = """
if (window.isSecureContext) {
  // Milliseconds since the epoch, the clock hands' records are on.
  const now = () => performance.timeOrigin + performance.now();
  const record = window.record = { opened: now(), unsaid: { seconds: 0, loud: 0 }, said: [], sent: [] };
  Object.defineProperty(window, "sent", { get: () => record.sent.map((each) => each.entry) });
  const sendOnChannel = RTCDataChannel.prototype.send;
  RTCDataChannel.prototype.send = function (message) {
    // The page sends audio as samples, each message as a JSON object, and the button's edges and its gestures as bare words
    // (call.js), so a word it adds is recorded with no edit here. Whether hands reads it is `errors`' check: hands logs what
    // it cannot.
    if (typeof message !== "string") {
      const samples = new Int16Array(message);
      let peak = 0;
      for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
      record.sent.push({ at: now(), how: "audio", entry: { audio: samples.length, peak } });
    } else if (message.startsWith("{")) record.sent.push({ at: now(), how: "message", entry: JSON.parse(message) });
    else record.sent.push({ at: now(), how: "button", entry: { button: message } });
    return sendOnChannel.call(this, message);
  };
  // The page asks for the microphone and hears it through its own context (call.js `open`): what it hears is a node of that
  // context, which a source plays silence into for as long as nothing is said, as a microphone's stream does, since a node
  // nothing plays into gives the page's tap no input at all and the page would send hands nothing.
  let context = null, microphone = null;
  navigator.mediaDevices.getUserMedia = async () => new MediaStream();
  AudioContext.prototype.createMediaStreamSource = function () {
    context = this;
    window.rate = context.sampleRate;
    microphone = context.createGain();
    const quiet = context.createConstantSource();
    quiet.offset.value = 0;
    quiet.connect(microphone);
    quiet.start();
    return microphone;
  };
  // A sample louder than this is speech, for the seconds of a thing said that were aloud and of what the detector was fed.
  const LOUD = 0.03;
  const loud = (samples, rate) => samples.reduce((count, sample) => count + (Math.abs(sample) > LOUD), 0) / rate;
  // What the page feeds its detector through its worker (detector.js), counted to the thing said last, or to before anything
  // was. Counted before it goes: the detector hands its samples' buffer over, which leaves them empty here.
  let feeding = record.unsaid;
  const postToWorker = Worker.prototype.postMessage;
  Worker.prototype.postMessage = function (message, ...transfer) {
    if (message.audio instanceof Float32Array) {
      feeding.seconds += message.audio.length / context.sampleRate;
      feeding.loud += loud(message.audio, context.sampleRate);
    }
    return postToWorker.call(this, message, ...transfer);
  };
  window.stall = async (ms) => { await context.suspend(); await new Promise((done) => setTimeout(done, ms)); await context.resume(); };
  // Plays `samples`, at `rate`, into the microphone, kept in the record as `what`, and resolves once they have played.
  const play = (samples, rate, what) => new Promise((done) => {
    const buffer = context.createBuffer(1, samples.length, rate);
    buffer.copyToChannel(samples, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(microphone);
    const saying = { what, began: now(), ended: null, aloud: loud(samples, rate), fed: { seconds: 0, loud: 0 } };
    record.said.push(saying);
    feeding = saying.fed;
    source.onended = () => { saying.ended = now(); done(); };
    source.start();
  });
  // Speech, 16-bit samples at 16 kHz in base64.
  window.say = (encoded) => {
    const heard = new Int16Array(Uint8Array.from(atob(encoded), (each) => each.charCodeAt(0)).buffer);
    return play(Float32Array.from(heard, (each) => each / 32768), 16000, `said ${(heard.length / 16000).toFixed(2)} s of speech`);
  };
  window.beep = (seconds) => {
    const rate = context.sampleRate, tone = new Float32Array(Math.round(seconds * rate));
    for (let at = 0; at < tone.length; at++) tone[at] = 0.99 * Math.sin(2 * Math.PI * 440 * at / rate);
    return play(tone, rate, `played a ${seconds} s tone`);
  };
}
"""

# The screen wake lock the browser gives, counted: `locks` is how many the page holds now. `takeBack()` is the browser letting
# go of the one it gave last, as it does on a low battery, which the lock says as it does: with a `release` event.
WAKE_LOCK = """
if (window.isSecureContext) {
  window.locks = 0;
  let latest = null;
  Object.defineProperty(navigator, "wakeLock", { value: { request: async () => {
    locks += 1;
    latest = new EventTarget();
    latest.release = async () => { locks -= 1; };
    return latest;
  } } });
  window.takeBack = () => { locks -= 1; latest.dispatchEvent(new Event("release")); };
}
"""


async def speak(page: Page, audio: bytes, stall: float = 0.0) -> None:
    """The microphone says `audio`, 16 kHz as the desk hears speech, and this returns once it has been said; with the page's
    own audio stopping for `stall` seconds as `audio` begins and then going on, as a loaded machine's audio thread can stop."""
    await page.evaluate(
        "([encoded, ms]) => Promise.all([say(encoded), ms > 0 ? stall(ms) : null])",
        [base64.b64encode(audio).decode(), stall * 1000],
    )


async def sent(page: Page) -> list[dict[str, Any]]:
    """Everything the page has sent on its call, in the order it sent it."""
    return await page.evaluate("sent")


async def until_sent(page: Page, kind: str, count: int = 1) -> None:
    """Until the page has sent `count` messages of `kind` on its call, from the page's first."""
    await page.wait_for_function(
        "([kind, count]) => sent.filter(each => each.kind === kind).length >= count", arg=[kind, count]
    )


async def record_of(page: Evaluating) -> PageRecord:
    """What SPEECH has kept of the page: each thing said into its microphone, and everything it sent."""
    kept = await page.evaluate("JSON.stringify(record)")
    assert isinstance(kept, str), kept
    return PageRecord.parsed(kept.encode())


@pytest.fixture(autouse=True)
async def said_and_sent(browser: Opened, request: pytest.FixtureRequest) -> AsyncGenerator[None]:
    """On the test's report, beside what its pages showed and what hands recorded: of each page, what was said into its
    microphone and what it sent, in the order it happened, so a wake that never came reads as a word the detector was never
    fed, fed and not heard, or heard and sent. A page that cannot say, its own code wedged or its document gone, is said as
    such: the read is for the report, not the verdict."""
    yield
    said = list[str]()
    try:
        for page in browser.context.pages:
            try:
                async with SYSTEM.timeout(SHOWN_SECONDS):
                    said.append(f"{page.url}\n{told(await record_of(page))}")
            except (PlaywrightError, TimeoutError) as error:
                said.append(f"{page.url}\ncould not be read: {error!r}")
    finally:
        # The pages read before a record that cannot be parsed, which fails the test, are still on its report.
        request.node.add_report_section("teardown", "said and sent", "\n\n".join(said))


async def held_open(held: asyncio.Event, route: Route) -> None:
    """A request kept waiting until `held` is set, and then let through."""
    await held.wait()
    await route.continue_()


async def button_down(page: Page) -> None:
    """The button goes down and stays down."""
    talk = (await page.locator("#talk").bounding_box()) or {}
    await page.mouse.move(talk["x"] + talk["width"] / 2, talk["y"] + talk["height"] / 2)
    await page.mouse.down()


def detector_states(hands: Hands) -> list[object]:
    """What the page told hands of its detector on each call, in order: loaded, waiting, or failed."""
    return [event.facts["state"] for event in events(hands.recorded, "phone.detector")]


def hands_ends_the_turn(hands: Hands, how: Ending) -> None:
    """hands ends the turn the gate has open, as its driver does by Smart Turn's verdict or by dropping what nothing was asked after."""
    hands.phone.took(hands.gate.end(hands.gate.gate.turn, how, PHONE_WAKE))


def opened(heeding: Heeding) -> list[tuple[Clip, Sound]]:
    """The clips the clip owner opened, each with the sound before it, in the order it opened them."""
    return [
        given
        for kind, given in heeding.given
        if kind == "opened" and isinstance(given, tuple) and isinstance(given[0], Clip) and isinstance(given[1], Sound)
    ]


async def connected(browser: Opened, hands: Hands, *init: str) -> Page:
    """The page, opened with the speech microphone (and `init`'s scripts), and Connect pressed."""
    for script in (SPEECH, *init):
        await browser.context.add_init_script(script)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    return page


async def listening(browser: Opened, hands: Hands, *init: str) -> Page:
    """As `connected`, once the detector is ready and says so."""
    page = await connected(browser, hands, *init)
    await expect(page.locator("#state")).to_have_text(LISTENING)
    return page


async def test_a_stalled_wake_worker_releases_its_audio_without_ending_the_call(browser: Opened, hands: Hands) -> None:
    page = await listening(browser, hands, """
        window.wakeFeed = {posted: 0, processed: 0, block: false, stopped: 0};
        window.Worker = class {
            postMessage({rate, audio, reportProgress}) {
                if (rate) {
                    queueMicrotask(() => this.onmessage?.({
                        data: {kind: "ready", phrase: "Hey Hands", threshold: 0.5, preRollSeconds: 1}
                    }));
                } else {
                    wakeFeed.posted += audio.length;
                    if (!wakeFeed.block) queueMicrotask(() => {
                        wakeFeed.processed += audio.length;
                            if (reportProgress) this.onmessage?.({data: {kind: "processed", samples: audio.length}});
                    });
                }
            }
            terminate() { wakeFeed.stopped += 1; }
        };
    """)
    destination = hands.gate.gate.phone_call
    assert destination is not None
    # More than a window of healthy audio can go through; then the worker stops returning credit.
    await page.wait_for_function("wakeFeed.processed > rate")
    await page.evaluate("wakeFeed.block = true")
    await page.wait_for_function("wakeFeed.stopped || wakeFeed.posted - wakeFeed.processed > rate")
    assert await page.evaluate("wakeFeed.stopped") == 1
    assert await page.evaluate("wakeFeed.posted - wakeFeed.processed <= rate")
    await expect(page.locator("#wake-note")).to_contain_text("the wake word detector fell behind")
    await hands.until(lambda: detector_states(hands) == ["loaded", "failed"])
    await button_down(page)
    await hands.until(lambda: hands.gate.gate.turn_open)
    await page.mouse.up()
    await hands.until(lambda: hands.gate.gate.ended == ("sent",))
    assert hands.gate.gate.phone_call == destination


def after(messages: list[dict[str, Any]], mark: dict[str, Any]) -> list[dict[str, Any]]:
    """What the page sent after the last message equal to `mark`."""
    at = max(index for index, each in enumerate(messages) if each == mark)
    return messages[at + 1 :]


def wake_at(messages: list[dict[str, Any]], number: int = 0) -> int:
    """Where in `messages` the page's `number`th wake is."""
    return [index for index, each in enumerate(messages) if each.get("kind") == "wake"][number]


async def test_with_the_wake_word_on_nothing_leaves_the_phone_until_the_word_is_said_and_then_a_turn_opens_with_the_second_before_it(
    browser: Opened, hands: Hands
) -> None:
    async with hearing(hands, SYSTEM, Scripted([None] * 8)) as heard:
        page = await listening(browser, hands)
        rate = await page.evaluate("rate")
        # Speech that does not hold the word: hands is sent a count of what was held back and none of it.
        await speak(page, spoken(IN_PASSING))
        said = await sent(page)
        assert [each for each in said if "audio" in each or each.get("kind") == "wake"] == []
        assert {"kind": "mode", "mode": "wake word"} in said
        # [LAW:no-ambient-temporal-coupling] Separate the sentences in the audio. Splicing the
        # wake onto the previous sentence can drop its score below threshold at some frame offsets.
        await speak(page, silence(1.0) + spoken(PHRASE))
        await until_sent(page, "wake")
        said = await sent(page)
        wake = wake_at(said)
        pre_roll = [each for each in said[:wake] if "audio" in each]
        # The pre-roll goes as audio, just ahead of the wake: the silence comes before it, and nothing else.
        assert said[wake - len(pre_roll) : wake] == pre_roll
        assert all("audio" not in each for each in said[: wake - len(pre_roll)])
        assert 0 < sum(each["audio"] for each in pre_roll) <= PRE_ROLL_SECONDS * rate + 128
        assert any(each["peak"] > 0 for each in pre_roll)
        assert said[wake]["score"] >= 0.5
        # From the wake on, the microphone as it comes: audio and no count.
        await hands.until(lambda: hands.gate.gate.turn_open)
        assert hands.gate.gate.opened == PHONE_WAKE
        await hands.until(lambda: bool(opened(heard.heeding)))
        [(clip, before)] = opened(heard.heeding)
        assert (clip.number, clip.opener) == (1, PHONE_WAKE)
        assert any(before.cancelled)
        await expect(page.locator("#state")).to_have_text("Listening…")
        assert all(each.get("kind") != "silence" for each in (await sent(page))[wake + 1 :])
        # hands says the turn is over: the page sends only a count again, and the next saying is a turn of its own.
        hands_ends_the_turn(hands, "stop")
        await expect(page.locator("#state")).not_to_have_text("Listening…")
        mark = len(await sent(page))
        await page.wait_for_function(
            "mark => sent.slice(mark).filter(each => each.kind === 'silence').length >= 5", arg=mark
        )
        assert [each for each in (await sent(page))[mark:] if "audio" in each] == []
        await speak(page, spoken(PHRASE))
        await until_sent(page, "wake", 2)
        await hands.until(lambda: len(opened(heard.heeding)) == 2)
        # The call's own event names the client it was, as it ends: every clip its wakes opened carries it, so their replies
        # go back to it.
        await hands.phone.stop()
        [up] = events(hands.recorded, "phone.call")
        assert [(clip.number, clip.opener, clip.call) for clip, _ in opened(heard.heeding)] == [
            (1, PHONE_WAKE, up.facts["client"]),
            (2, PHONE_WAKE, up.facts["client"]),
        ]


async def test_the_microphone_holds_up_a_word_said_as_the_pages_audio_stalls_so_the_detector_is_fed_it_whole_and_wakes(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    # The page's audio stops for a second as the word begins, as a loaded machine's audio thread can stop. The test's
    # microphone, played on the page's own audio clock, stops with it; one carried to the page from a clock of its own
    # dropped what it played meanwhile, and the page heard no word (promptctl-testing-px1f.1nl).
    phrase, stall = spoken(PHRASE), 1.0
    await speak(page, phrase, stall=stall)
    await until_sent(page, "wake")
    (word,) = (await record_of(page)).said
    # The stall held the word up: it took its own length and most of the stall to play, where a microphone the stall did
    # not reach plays it in its own length. Not all of the stall, as the page's audio is rendered ahead of the clock it
    # plays on by as much as a device buffer, so a word can end a little before it has been heard.
    assert word.ended is not None
    assert word.ended - word.began > timedelta(seconds=len(phrase) / 2 / RATE + stall / 2)
    assert word.fed.loud > 0.9 * word.aloud


async def test_the_record_says_how_much_of_each_thing_said_the_page_fed_its_detector(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    switch = page.get_by_role("button", name="Phone wake word")
    # Said with the wake word off, the word is fed to no detector; said with it on, to one, which hears it.
    await switch.click()
    await expect(page.locator("#state")).to_have_text(LOADING)
    await speak(page, spoken(PHRASE))
    await switch.click()
    await expect(page.locator("#state")).to_have_text(LISTENING)
    await speak(page, spoken(PHRASE))
    await until_sent(page, "wake")
    record = await record_of(page)
    off, on = record.said
    # Before anything was said the detector was fed quiet, which is told apart from no detector at all.
    assert (record.unsaid.seconds > 0, record.unsaid.loud) == (True, 0)
    assert (off.aloud > 1, off.fed.loud) == (True, 0)
    assert on.fed.loud > 0.9 * on.aloud


async def test_a_browser_that_never_opened_the_page_has_the_wake_word_on_and_the_line_says_so_once_the_detector_is_ready(
    browser: Opened, hands: Hands
) -> None:
    held = asyncio.Event()
    await browser.context.route("**/wake/settings", partial(held_open, held))
    page = await connected(browser, hands)
    await expect(page.get_by_role("button", name="Phone wake word")).to_have_attribute("aria-pressed", "true")
    # While the detector loads, the page says what it says with the wake word off, and hands has been told nothing of the phone listening.
    await expect(page.locator("#state")).to_have_text(LOADING)
    assert hands.gate.gate.phone_mode == "off"
    held.set()
    await expect(page.locator("#state")).to_have_text(LISTENING)
    [loaded] = events(hands.recorded, "phone.detector")
    assert loaded.facts["state"] == "loaded"
    assert "Chrome" in str(loaded.facts["browser"])
    await hands.until(lambda: hands.gate.gate.phone_mode == "wake word")


async def test_a_detector_that_loads_for_longer_than_playwrights_own_deadline_is_waited_on_until_it_listens(
    browser: Opened, hands: Hands
) -> None:
    # A loaded machine, as the page meets it: the word's model comes a second past Playwright's own deadline, counted from
    # when the page asks for it, so the wait for the page to listen outlasts that deadline whenever the page asks.
    async def late(route: Route) -> None:
        await asyncio.sleep(PLAYWRIGHTS_OWN_SECONDS + 1)
        await route.continue_()

    await browser.context.route("**/wake/models/word", late)
    await listening(browser, hands)
    await hands.until(lambda: "loaded" in detector_states(hands))


async def test_turned_off_the_choice_survives_a_reload_and_a_page_off_before_connect_asks_hands_for_none_of_the_detector(
    browser: Opened, hands: Hands
) -> None:
    page = await browser.open(hands.address("/"))
    switch = page.get_by_role("button", name="Phone wake word")
    await switch.click()
    await expect(switch).to_have_attribute("aria-pressed", "false")
    await page.reload()
    await expect(switch).to_have_attribute("aria-pressed", "false")
    asked_before = len(hands.requests)
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text(LOADING)
    # The button works, which hands hears only once the call is up and the page would have asked for the detector by now.
    await holds_and_opens(page, hands)
    assert [path for path in hands.requests[asked_before:] if path.startswith(("/detector", "/wake", "/ort"))] == []
    assert events(hands.recorded, "phone.detector") == []
    assert hands.gate.gate.phone_mode == "off"


async def holds_and_opens(page: Page, hands: Hands) -> None:
    """The button held opens a turn at the phone, which hands says it has, and let go ends it."""
    await button_down(page)
    await hands.until(lambda: hands.gate.gate.turn_open and hands.gate.gate.opened == "phone push-to-talk")
    await page.mouse.up()
    await hands.until(lambda: not hands.gate.gate.turn_open)


async def test_turning_the_wake_word_off_and_on_in_a_call_stops_and_starts_the_detector_and_tells_hands_each(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    await hands.until(lambda: hands.gate.gate.phone_mode == "wake word")
    await page.get_by_role("button", name="Phone wake word").click()
    await expect(page.locator("#state")).to_have_text(LOADING)
    await hands.until(lambda: hands.gate.gate.phone_mode == "off")
    # Off, a word is heard by nothing.
    await speak(page, spoken(PHRASE))
    assert [each for each in await sent(page) if "audio" in each or each.get("kind") == "wake"] == []
    await page.get_by_role("button", name="Phone wake word").click()
    await expect(page.locator("#state")).to_have_text(LISTENING)
    await hands.until(lambda: hands.gate.gate.phone_mode == "wake word")
    assert detector_states(hands) == ["loaded", "loaded"]


async def test_a_wake_just_after_a_button_turn_sends_only_the_audio_since_release(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    # [LAW:no-ambient-temporal-coupling] Stall the page while the marker plays. A second audio clock
    # can finish playback while the page has yet to hear the tone. Count loud samples at the detector.
    await page.evaluate("Promise.all([beep(0.5), stall(1000)])")
    await page.wait_for_function("""
        () => {
            const tone = record.said[0];
            return tone.aloud > 0 && Math.round(tone.fed.loud * rate) === Math.round(tone.aloud * rate);
        }
    """)
    await button_down(page)
    await hands.until(lambda: hands.gate.gate.turn_open)
    # Fire as soon as the first block after release has entered the ring. Waiting for speech
    # recognition could overwrite the entire ring even if the button never cleared it.
    await page.evaluate("""
        () => {
            const post = Worker.prototype.postMessage;
            Worker.prototype.postMessage = function (message, ...transfer) {
                if (message.audio && sent.at(-1)?.button === "release") {
                    Worker.prototype.postMessage = post;
                    window.firstBlock = message.audio.length;
                    const data = {kind: "heard", score: 1, capturedAt: message.capturedAt};
                    queueMicrotask(() => this.dispatchEvent(new MessageEvent("message", {data})));
                }
                return post.call(this, message, ...transfer);
            };
        }
    """)
    await page.mouse.up()
    await until_sent(page, "wake")
    released = after(await sent(page), {"button": "release"})
    pre_roll = [each for each in released[: wake_at(released)] if "audio" in each]
    assert pre_roll == [{"audio": await page.evaluate("firstBlock"), "peak": 0}]


async def test_a_word_said_inside_a_button_turn_opens_nothing_and_is_a_hearing_in_hands_record_with_its_score(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    await button_down(page)
    await hands.until(lambda: hands.gate.gate.turn_open)
    await speak(page, spoken(PHRASE))
    await page.mouse.up()
    await hands.until(lambda: not hands.gate.gate.turn_open)
    assert [each for each in await sent(page) if each.get("kind") == "wake"] == []
    assert events(hands.recorded, "phone.wake") == []
    await hands.until(lambda: bool(events(hands.recorded, "phone.ignored")))
    [ignored] = events(hands.recorded, "phone.ignored")
    assert isinstance(ignored.facts["score"], float)
    assert ignored.facts["score"] >= 0.5


async def test_turned_off_during_a_wakes_turn_the_turn_is_sent(browser: Opened, hands: Hands) -> None:
    async with hearing(hands, SYSTEM, Scripted([None] * 8)):
        page = await listening(browser, hands)
        await speak(page, spoken(PHRASE))
        await hands.until(lambda: hands.gate.gate.turn_open)
        await page.get_by_role("button", name="Phone wake word").click()
        await hands.until(lambda: hands.gate.gate.ended == ("sent",))
        await expect(page.locator("#state")).not_to_have_text("Listening…")
        assert hands.gate.gate.phone_mode == "off"


async def test_holding_the_button_opens_a_turn_while_the_detector_loads(browser: Opened, hands: Hands) -> None:
    held = asyncio.Event()
    await browser.context.route("**/wake/settings", partial(held_open, held))
    page = await connected(browser, hands)
    await expect(page.locator("#state")).to_have_text(LOADING)
    await holds_and_opens(page, hands)
    held.set()


async def test_holding_the_button_during_a_wakes_turn_sends_it_and_opens_the_buttons_own(
    browser: Opened, hands: Hands
) -> None:
    async with hearing(hands, SYSTEM, Scripted([None] * 8)):
        page = await listening(browser, hands)
        await speak(page, spoken(PHRASE))
        await hands.until(lambda: hands.gate.gate.turn_open and hands.gate.gate.opened == PHONE_WAKE)
        await button_down(page)
        await hands.until(lambda: hands.gate.gate.opened == "phone push-to-talk")
        assert hands.gate.gate.ended == ("sent",)
        assert hands.gate.gate.turn_open
        await page.mouse.up()
        await hands.until(lambda: not hands.gate.gate.turn_open)


# Bytes that are not the ones pinned would be the same asked for again (a fetch that fails on its way is waited on:
# tests/test_pages.py).
@pytest.mark.parametrize("wake_models", [not_pinned], indirect=True)
async def test_a_detector_that_cannot_load_is_said_with_why_and_told_to_hands_and_the_button_works(
    browser: Opened, hands: Hands
) -> None:
    page = await connected(browser, hands)
    await expect(page.locator("#wake-note")).to_have_text(
        re.compile(
            r"^The wake word is not listening: hands cannot get openWakeWord v0\.5\.1's melspectrogram\.onnx: melspectrogram\.onnx at openWakeWord v0\.5\.1 is \w+, not the \w+ pinned\.$"
        )
    )
    await expect(page.locator("#state")).to_have_text(LOADING)
    [failed] = events(hands.recorded, "phone.detector")
    assert failed.outcome == "failed"
    assert failed.facts["state"] == "failed"
    assert "melspectrogram.onnx" in str(failed.error)
    assert hands.gate.gate.phone_mode == "off"
    await holds_and_opens(page, hands)


async def test_a_hands_that_does_not_answer_for_the_detector_is_waited_on_and_the_wake_word_listens_once_it_does(
    browser: Opened, hands: Hands
) -> None:
    refused = list[str]()

    async def lose_the_first(route: Route) -> None:
        if refused:
            await route.continue_()
        else:
            refused.append(route.request.url)
            await route.abort()

    models_come_in = asyncio.Event()
    await browser.context.route("**/wake/settings", lose_the_first)
    await browser.context.route("**/wake/models/melspectrogram", partial(held_open, models_come_in))
    page = await connected(browser, hands)
    # Lost, as a request past the page's bound is too, and waited on the same.
    await expect(page.locator("#wake-note")).to_have_text(
        re.compile(r"The wake word is waiting on hands: hands is out of reach: \S")
    )
    # hands answered: the models still coming in is no wait on hands, and the page does not go on saying it is.
    await expect(page.locator("#wake-note")).to_have_text("")
    await expect(page.locator("#state")).to_have_text(LOADING)
    models_come_in.set()
    await expect(page.locator("#state")).to_have_text(LISTENING)
    assert len(refused) == 1
    # hands' record has the wait as its own fact, and its end, ahead of the load: a detector waiting is not one that never ran,
    # and one that hands answered is not waiting still.
    assert detector_states(hands) == ["waiting", "answered", "loaded"]


async def test_a_wake_hands_answers_unopened_at_the_desk_says_so_and_leaves_the_page_waiting_for_the_word(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    await hands.until(lambda: hands.gate.gate.phone_mode == "wake word")
    # A hand at the desk takes hands there; the call and the phone's listening stay as they were.
    hands.gate.move("start", "push-to-talk")
    hands.gate.end(hands.gate.gate.turn, "stop", "push-to-talk")
    assert hands.gate.gate.place == "desk"
    await speak(page, spoken(PHRASE))
    await expect(page.locator("#state")).to_have_text("hands is at the desk. Hold the button to bring it here.")
    [refused] = events(hands.recorded, "phone.wake")
    assert refused.facts["opened"] is False
    assert refused.outcome == "ok"
    # The button brings hands here, as the line says; and the page, waiting for the word, hears it: the next saying is a turn.
    await holds_and_opens(page, hands)
    await speak(page, spoken(PHRASE))
    await hands.until(lambda: hands.gate.gate.turn_open and hands.gate.gate.opened == PHONE_WAKE)


async def test_a_wake_hands_refuses_for_a_phone_not_listening_says_hands_opened_no_turn_and_is_the_pages_mistake_in_hands_record(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    await hands.until(lambda: hands.gate.gate.phone_mode == "wake word")
    # hands has the phone deaf to the wake word, as a page whose detector hears a word it was not to would find it.
    hands.gate.move("deafen", PHONE_WAKE)
    await speak(page, spoken(PHRASE))
    await expect(page.locator("#state")).to_have_text(
        "hands opened no turn for that: the phone is not listening for the wake word."
    )
    [refused] = events(hands.recorded, "phone.wake")
    assert refused.facts["opened"] is False
    assert refused.outcome == "failed"
    assert "not listening for the wake word" in str(refused.error)


@pytest.mark.parametrize("stall", [0.0, 1.0], ids=["said", "said_as_the_pages_audio_stalls"])
async def test_a_wakes_turn_hands_threw_away_says_nothing_was_heard_after_the_phrase_and_leaves_the_page_waiting(
    browser: Opened, hands: Hands, stall: float
) -> None:
    async with hearing(hands, SYSTEM, Scripted([None] * 8)):
        page = await listening(browser, hands)
        await speak(page, spoken(PHRASE))
        await hands.until(lambda: hands.gate.gate.turn_open)
        hands_ends_the_turn(hands, "drop")
        await expect(page.locator("#state")).to_have_text('Heard nothing after "Hey Hands".')
        # Said again, and said as the page's audio stops for a second as the word begins, as a loaded machine's audio thread
        # can stop: the page, back to waiting, hears it either way (promptctl-testing-px1f.1nl).
        await speak(page, spoken(PHRASE), stall)
        await hands.until(lambda: hands.gate.gate.turn_open)
        assert hands.gate.gate.ended == ("dropped",)


async def test_a_call_that_drops_and_is_made_again_by_the_page_listens_for_the_wake_word_again_without_a_tap(
    browser: Opened, hands: Hands
) -> None:
    page = await listening(browser, hands)
    await hands.until(lambda: hands.gate.gate.phone_mode == "wake word")
    await hands.phone.stop()
    await expect(page.locator("#state")).to_contain_text("Calling again")
    await expect(page.locator("#state")).to_have_text(LISTENING)
    await hands.until(lambda: hands.gate.gate.phone_mode == "wake word")
    assert detector_states(hands) == ["loaded", "loaded"]


async def test_a_call_that_ends_while_the_detectors_script_comes_in_starts_no_detector(
    browser: Opened, hands: Hands
) -> None:
    held = asyncio.Event()
    arrived = asyncio.Event()

    async def hold_the_script(route: Route) -> None:
        arrived.set()
        await held_open(held, route)

    await browser.context.route("**/detector.js", hold_the_script)
    page = await connected(browser, hands)
    await arrived.wait()
    await hands.phone.stop()
    await expect(page.locator("#state")).to_contain_text("Calling again")
    await expect(page.locator("#state")).to_have_text(LOADING)
    held.set()
    await expect(page.locator("#state")).to_have_text(LISTENING)
    # One detector asked hands for its settings: the first call's script arrived to a call that was over, and started none.
    assert [path for path in hands.requests if path.startswith("/wake/settings")] == ["/wake/settings"]
    assert detector_states(hands) == ["loaded"]


async def test_a_browser_that_will_not_keep_the_choice_says_so_beside_the_button(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(
        'if (window.isSecureContext) Object.defineProperty(window, "localStorage", { get() { throw new Error("storage is off"); } })'
    )
    page = await browser.open(hands.address("/"))
    await expect(page.locator("#wake-note")).to_have_text(
        "This browser will not keep the wake word's choice: storage is off."
    )
    await expect(page.get_by_role("button", name="Phone wake word")).to_have_attribute("aria-pressed", "true")


async def test_the_page_holds_a_screen_wake_lock_while_the_wake_word_is_on_and_the_call_is_up_and_none_otherwise(
    browser: Opened, hands: Hands
) -> None:
    for script in (SPEECH, WAKE_LOCK):
        await browser.context.add_init_script(script)
    page = await browser.open(hands.address("/"))
    assert await page.evaluate("locks") == 0
    await page.get_by_role("button", name="Connect").click()
    await page.wait_for_function("locks === 1")
    switch = page.get_by_role("button", name="Phone wake word")
    await switch.click()
    await page.wait_for_function("locks === 0")
    await switch.click()
    await page.wait_for_function("locks === 1")
    # The call drops: no lock while it is down, and one again when the page has called again.
    await hands.phone.stop()
    await page.wait_for_function("locks === 0")
    await page.wait_for_function("locks === 1")
    # Each lock the page got is in hands' record.
    assert {event.facts["state"] for event in events(hands.recorded, "phone.screen")} == {"kept"}


async def test_a_screen_lock_the_browser_takes_back_is_said_and_told_to_hands(browser: Opened, hands: Hands) -> None:
    for script in (SPEECH, WAKE_LOCK):
        await browser.context.add_init_script(script)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    await page.wait_for_function("locks === 1")
    await hands.until(lambda: len(events(hands.recorded, "phone.screen")) == 1)
    await page.evaluate("takeBack()")
    await expect(page.locator("#wake-note")).to_have_text(
        "The screen may go to sleep, which stops the wake word: the browser let go of it."
    )
    await hands.until(lambda: len(events(hands.recorded, "phone.screen")) == 2)
    kept, unkept = events(hands.recorded, "phone.screen")
    assert (kept.facts["state"], unkept.facts["state"], unkept.error) == ("kept", "unkept", "the browser let go of it")


async def test_a_browser_with_no_screen_wake_lock_says_the_screen_may_sleep_and_tells_hands(
    browser: Opened, hands: Hands
) -> None:
    await browser.context.add_init_script(
        'if (window.isSecureContext) Object.defineProperty(navigator, "wakeLock", { value: undefined })'
    )
    page = await connected(browser, hands)
    await expect(page.locator("#wake-note")).to_have_text(
        "The screen may go to sleep, which stops the wake word: this browser has no screen wake lock."
    )
    await hands.until(lambda: bool(events(hands.recorded, "phone.screen")))
    [unkept] = events(hands.recorded, "phone.screen")
    assert unkept.outcome == "failed"
    assert unkept.facts["state"] == "unkept"
    assert unkept.error == "this browser has no screen wake lock"


async def test_paired_call_resumes_with_wake_off_without_replaying_the_first_clip(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(SPEECH)
    await browser.context.add_init_script("""
        if (window.isSecureContext) {
          window.RTCPeerConnection = class extends RTCPeerConnection {
            createDataChannel(...args) { return window.currentTestChannel = super.createDataChannel(...args); }
          };
        }
    """)
    page = await paired_button(browser, hands)
    await page.locator("#talk").click()
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    first = hands.gate.gate.phone_call
    assert first is not None
    await button_down(page)
    await hands.until(lambda: hands.gate.gate.turn_open)
    await speak(page, spoken(IN_PASSING))
    await page.evaluate("window.currentTestChannel.close()")
    await page.mouse.up()
    await expect(page.locator("#state")).to_contain_text("Calling again")
    await expect(page.locator("#state")).to_have_text("Connected. Replies play here. Hold the button and speak.")
    assert hands.gate.gate.phone_call not in (None, first)
    assert hands.gate.gate.at_phone == "off"
    await speak(page, spoken(PHRASE))
    assert hands.gate.gate.ended == ("sent",)
    assert not hands.gate.gate.turn_open
    assert detector_states(hands) == []
    await button_down(page)
    await hands.until(lambda: hands.gate.gate.turn_open)
    await speak(page, spoken(IN_PASSING))
    await page.mouse.up()
    await hands.until(lambda: hands.gate.gate.ended == ("sent", "sent"))
    assert [each["button"] for each in await sent(page) if "button" in each] == [
        "arm", "press", "arm", "press", "release",
    ]


async def test_a_wake_waiting_in_the_worker_does_not_inherit_a_later_readback(browser: Opened, hands: Hands) -> None:
    page = await listening(browser, hands, """
        const WorkerThread = window.Worker;
        window.Worker = class extends WorkerThread {
            constructor(...args) {
                super(...args);
                this.addEventListener("message", event => {
                    if (event.data.kind !== "heard") return;
                    event.stopImmediatePropagation();
                    window.wake = () => this.onmessage(event);
                });
            }
        };
    """)
    destination = hands.gate.gate.phone_call
    assert destination is not None
    accepted: list[int] = []
    hands.phone.on_physical_press(lambda _: accepted.append)
    await speak(page, spoken(PHRASE))
    await page.wait_for_function("typeof window.wake === 'function'")
    speaker: ReadbackPlayer = hands.phone
    assert await speaker.play_readback(destination, bytes(4800), 24000)
    await page.evaluate("wake()")
    await hands.until(lambda: hands.gate.gate.turn_open)
    assert accepted == []
    hands_ends_the_turn(hands, "stop")

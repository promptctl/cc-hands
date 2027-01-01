"""The phone's pages, each its own code run in the installed Google Chrome against the routes hands serves the phone, on
the route tests' fakes: a choice made on each page as a person makes it, and what the page shows of it."""

import asyncio
import base64
import hashlib
import subprocess
import threading
import urllib.error
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest
from aiohttp import web
from conftest import captured_under, events, patiently
from pagefixtures import ERROR_MARK, Fault, Hands, Opened
from playwright.async_api import (
    APIResponse,
    Browser,
    ElementHandle,
    FloatRect,
    Locator,
    Page,
    Route,
    ViewportSize,
    expect,
)
from speech import RATE, silence, spoken
from test_backlogpage import LIT, Workspace, epic, real_lit
from test_backlogpage import workspace as workspace  # a fixture, found by its name
from test_brainpage import SLEEPING
from test_conversationpage import set_trigger
from test_recall import SPAN, refusal, reviewed_send

from hands.clock import SYSTEM
from hands.core import playback
from hands.sessions.audit import Replied, Transcribed, Typing, TypingConfirmed, TypingUnconfirmed
from hands.voice import ortweb
from hands.voice.bearerroute import NO_TOKEN
from hands.voice.clips import PRE_ROLL_SECONDS, Clip
from hands.voice.floorcontrol import GatedAudio, GateWritten
from hands.voice.milestone import ClipDiscarded, ClipOpened, ClipReleased, TurnUnopened
from hands.voice.pairing import Invitation
from hands.voice.phone import CallLeft, ReadbackPlayer
from hands.voice.phoneaddress import address_with_token
from hands.voice.phonepage import APP_PATHS, ROW, Calls
from hands.voice.pinnedfile import Pin, contents_of
from hands.voice.tool import audited, tool
from hands.voice.transcript import Heard
from hands.voice.voicechoice import VOICES, Voice
from hands.voice.wake import WakeWord
from hands.voice.wakemodels import ROLES, Files, WakeModels
from hands.voice.wakeword import HEY_HANDS, THRESHOLD, Word

# [LAW:no-silent-failure] an error hands logs that a test does not take fails it: a message from the page that hands
# rejects among them.
pytestmark = [pytest.mark.outside, pytest.mark.usefixtures("errors")]

# A model of two words, as openWakeWord scores them, which no wake word is: tests/test_trigger.py has it too.
TWO_WORDS = Path(__file__).parent / "fixtures" / "two_words.onnx"


# The choice of a person who turned the phone wake word off, as the page keeps it: a page of the button alone, which the tests of the
# button run on.
WAKE_OFF = 'if (location.protocol.startsWith("http")) localStorage.setItem("wake word", "off")'


async def test_a_fault_in_a_pages_own_code_is_caught_by_the_check(chrome: Browser, hands: Hands) -> None:
    # The check's own pages, not the fixture's, so the errors made here are this test's to assert.
    opened = await Opened.made(chrome)
    page = await opened.open(hands.address("/"))
    # A console.error with nothing to say is still the page's.
    async with page.expect_console_message(lambda message: message.text.startswith(ERROR_MARK)):
        await page.evaluate("console.error()")
    # And an error nothing catches.
    async with page.expect_event("pageerror"):
        await page.evaluate("setTimeout(() => { throw new Error('a error of the page') })")
    errors = await opened.closed()
    assert any("console.error" in error for error in errors)
    assert any("uncaught" in error and "a error of the page" in error for error in errors)


async def test_connect_calls_hands_and_the_page_says_it_is_on_the_call(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text("Connected. Replies play here. Hold the button and speak.")
    await expect(page.locator("#talk")).to_have_text("Hold to talk")


async def test_an_open_browser_call_stays_connected_without_inbound_audio(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    await browser.context.add_init_script("""
        if (window.isSecureContext) {
          RTCPeerConnection.prototype.getStats = async () => new Map();
        }
    """)
    page = await browser.open(hands.address("/"))
    await page.clock.install()
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text(CONNECTED)
    call = hands.gate.gate.phone_call
    assert call is not None
    await page.clock.run_for(12000)
    await expect(page.locator("#state")).to_have_text(CONNECTED)
    assert hands.gate.gate.phone_call == call
    assert hands.requests.count("/offer") == 1


class ContinuingRoute(Protocol):
    def continue_(self) -> Awaitable[None]: ...


async def test_a_second_page_takes_the_phone_and_the_first_says_so(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    first = await browser.open(hands.address("/"))
    await first.get_by_role("button", name="Connect").click()
    await expect(first.locator("#state")).to_have_text("Connected. Replies play here. Hold the button and speak.")
    retrying = asyncio.Event()
    released = asyncio.Event()

    async def hold_retry(route: ContinuingRoute) -> None:
        retrying.set()
        await released.wait()
        await route.continue_()

    await first.route("**/offer", hold_retry)
    second = await browser.open(hands.address("/"))
    button: ConnectButton = second.get_by_role("button", name="Connect")
    observed: ObservedGate = hands
    try:
        await button.click()
        await retrying.wait()
        # The second page leaves while the first page's retry is still in flight.
        await second.evaluate("dispatchEvent(new Event('pagehide'))")
        await observed.until(lambda: hands.gate.gate.place == "desk")
    finally:
        released.set()
    await expect(first.locator("#state")).to_have_text("A newer call took the phone. Press Connect to call from this page.")
    await expect(first.locator("#talk")).to_have_text("Connect")
    assert hands.gate.gate.place == "desk"


# A microphone that is never silent, and a record, in the order the page lived it, of the buttons it sent and the messages
# of its microphone. Each block the tap posts reaches the page as one number, its own, so a message of audio says which
# blocks it holds, and a mark says how many the tap had posted before it. While `holding`, what the tap posts waits in the
# order it came, as it does for a main thread that is busy, until `drain` hands it to the page.
NEVER_SILENT = """
if (window.isSecureContext) {
  window.timeline = [];
  window.arrived = 0;
  window.holding = false;
  const backlog = [];
  let deliver = null;
  window.drain = () => { holding = false; while (backlog.length) deliver(backlog.shift()); };
  navigator.mediaDevices.getUserMedia = async () => {
    const context = new AudioContext();
    await context.resume();
    const tone = context.createOscillator(), level = context.createGain(), out = context.createMediaStreamDestination();
    level.gain.value = 0.5;
    tone.connect(level).connect(out);
    tone.start();
    return out.stream;
  };
  const NativeNode = AudioWorkletNode;
  window.AudioWorkletNode = class extends NativeNode {
    constructor(...made) {
      super(...made);
      let handler = null;
      deliver = (data) => handler({ data });
      Object.defineProperty(this.port, "onmessage", { set(each) { handler = each; } });
      this.port.addEventListener("message", ({ data }) => {
        if (typeof data === "number") timeline.push({ mark: data, after: arrived });
        else data.samples = new Float32Array(data.samples.length).fill(++arrived / 32767);
        if (holding || backlog.length) backlog.push(data); else deliver(data);
      });
      this.port.start();
    }
  };
  const sendOnChannel = RTCDataChannel.prototype.send;
  RTCDataChannel.prototype.send = function (message) {
    if (typeof message !== "string") {
      const blocks = new Int16Array(message);
      timeline.push({ audio: blocks.length, first: blocks[0], last: blocks[blocks.length - 1] });
    // The page sends each message as a JSON object and the button's edges and its gestures as bare words (call.js), so a
    // word it adds is recorded with no edit here. Whether hands reads it is `errors`' check: hands logs what it cannot.
    } else if (message.startsWith("{")) { const { kind, samples } = JSON.parse(message); timeline.push({ [kind]: samples }); }
    else timeline.push({ button: message });
    return sendOnChannel.call(this, message);
  };
}
"""


async def until_sent(page: Page, kind: str, more: int) -> None:
    """Until the page has sent `more` messages of `kind` beyond those it had when this was called."""
    seen = await page.evaluate("timeline.length")
    await page.wait_for_function(
        "([seen, kind, more]) => timeline.slice(seen).filter(each => kind in each).length >= more",
        arg=[seen, kind, more],
    )


async def test_connect_releases_the_microphone_worklet_url_after_success_and_failure(
    browser: Opened, hands: Hands
) -> None:
    for script in (WAKE_OFF, NEVER_SILENT):
        await browser.context.add_init_script(script)
    await browser.context.add_init_script("""
        if (location.protocol.startsWith("http")) {
            window.workletLoads = [];
            const addModule = AudioWorklet.prototype.addModule;
            AudioWorklet.prototype.addModule = async function (url, ...options) {
                const module = await (await fetch(url)).blob();
                workletLoads.push({url, size: module.size});
                if (workletLoads.length === 1) throw new Error("worklet setup failed");
                return addModule.call(this, url, ...options);
            };
        }
    """)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text("Could not connect: worklet setup failed")
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    assert await page.evaluate("workletLoads.length") == 2
    assert await page.evaluate("workletLoads.every(({size}) => size > 0)")
    assert await page.evaluate("""
        Promise.all(workletLoads.map(({url}) => fetch(url).then(response => response.ok, () => false)))
    """) == [False, False]

    talk = await page.locator("#talk").bounding_box()
    assert talk is not None
    await page.mouse.move(talk["x"] + talk["width"] / 2, talk["y"] + talk["height"] / 2)
    await page.mouse.down()
    await until_sent(page, "audio", 1)
    await page.mouse.up()
    await hands.until(lambda: hands.gate.gate.ended == ("sent",))


async def at_the_edge(page: Page, act: Callable[[], Awaitable[None]]) -> None:
    """`act`, a press or a release at the button, while the page's main thread is busy: blocks the tap posted before it are
    still on their way, and the mark the edge posts comes behind them."""
    await page.evaluate("holding = true")
    posted = await page.evaluate("arrived")
    await page.wait_for_function("posted => arrived >= posted + 3", arg=posted)
    seen = await page.evaluate("timeline.length")
    await act()
    await page.wait_for_function("seen => timeline.slice(seen).some(each => 'mark' in each)", arg=seen)
    await page.evaluate("drain()")


async def test_the_page_sends_its_microphone_only_inside_a_turn_and_counts_what_it_held_back_outside_one(
    browser: Opened, hands: Hands
) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    await browser.context.add_init_script(NEVER_SILENT)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text("Connected. Replies play here. Hold the button and speak.")
    talk = (await page.locator("#talk").bounding_box()) or {}
    await page.mouse.move(talk["x"] + talk["width"] / 2, talk["y"] + talk["height"] / 2)
    for _ in range(2):
        await until_sent(page, "silence", 3)
        await at_the_edge(page, page.mouse.down)
        await until_sent(page, "audio", 3)
        await at_the_edge(page, page.mouse.up)
    await until_sent(page, "silence", 3)
    timeline: list[dict[str, int | str]] = await page.evaluate("timeline")
    # Each button's mark says how many blocks the tap had posted when the button moved. A turn holds exactly the blocks after
    # its press's mark, through its release's: none posted before the press rides in it, and none after the release.
    after_mark, opened, carried = 0, 0, list[dict[str, int | str]]()
    inside = False
    for each in timeline:
        match each:
            case {"mark": _, "after": int(after)}:
                after_mark = after
            case {"button": "arm"}:
                assert not inside
            case {"button": "press"}:
                opened, carried, inside = after_mark, [], True
            case {"button": "release"}:
                assert carried, "a block posted before the press went in the turn"
                assert all(int(sent["first"]) > opened for sent in carried), (
                    "a block posted before the press went in the turn"
                )
                assert max(int(sent["last"]) for sent in carried) == after_mark, (
                    "a block posted before the release was held back from the turn"
                )
                inside = False
            case {"silence": _}:
                assert not inside, "a count was sent inside a turn"
            case {"audio": _}:
                assert inside, "microphone audio was sent outside a turn"
                carried.append(each)
            case unknown:
                pytest.fail(f"the page sent what this test does not know: {unknown}")
    assert [each["button"] for each in timeline if "button" in each] == ["arm", "press", "release"] * 2
    # What the pipeline received: the tone inside the turns, and the second clip ended by the silence that follows it.
    received: list[GateWritten | GatedAudio] = []
    while not any(isinstance(each, GateWritten) and len(each.gate.ended) == 2 for each in received):
        received.append(await hands.received.get())
    assert any(any(frame.audio) for gate, frame in captured_under(received) if gate.state == "down")
    # And hands counted what the page held back.
    await hands.phone.stop()
    [event] = events(hands.recorded, "phone.call")
    ended = event.facts["ended"]
    assert isinstance(ended, CallLeft)
    assert ended.held_back > 0


async def test_the_page_says_it_heard_nothing_from_a_press_hands_opened_no_clip_for_and_from_a_clip_hands_threw_away(
    browser: Opened, hands: Hands
) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text("Connected. Replies play here. Hold the button and speak.")
    talk = (await page.locator("#talk").bounding_box()) or {}
    await page.mouse.move(talk["x"] + talk["width"] / 2, talk["y"] + talk["height"] / 2)

    async def until_moved(count: int) -> None:
        """Until hands has taken `count` moves of the page's button, so what it tells of a press finds the press."""
        await patiently(lambda: hands.phone.moves.qsize() >= count, lambda: hands.phone.moves.qsize())

    # hands numbers the call's presses as the page does: the first press opened the gate's turn 0, and says no clip came of it.
    await page.mouse.down()
    await until_moved(1)
    hands.phone.tell(TurnUnopened(0))
    await expect(page.locator("#state")).to_have_text("Heard nothing from that press.")
    await page.mouse.up()
    await until_moved(2)
    # The page keeps what hands said of the press once the button is let go.
    await expect(page.locator("#state")).to_have_text("Heard nothing from that press.")
    # The second press opened turn 1 and a clip of its own, which hands then threw away.
    await page.mouse.down()
    await until_moved(3)
    thrown = Clip(9, "phone push-to-talk")
    hands.phone.tell(ClipOpened(thrown, 1))
    await expect(page.locator("#state")).to_have_text("Listening…")
    hands.phone.tell(ClipDiscarded(thrown))
    await expect(page.locator("#state")).to_have_text("Heard nothing from that press.")
    await page.mouse.up()


async def test_a_held_button_release_reports_the_place_hands_hears_from(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    talk = page.locator("#talk")
    await expect(talk).to_have_text("Hold to talk")
    await talk.hover()
    changes: ObservedGate = hands

    for at_desk, text in (
        (False, "Received. Transcribing…"),
        (True, "Sent: hands went to the desk, and hears you there now."),
    ):
        await page.mouse.down()
        await changes.until(lambda: hands.gate.gate.turn_open and hands.gate.gate.place == "phone")
        turn = hands.gate.gate.turn
        clip = Clip(turn + 1, "phone push-to-talk")
        hands.phone.tell(ClipOpened(clip, turn))
        if at_desk:
            _ = hands.gate.move("start", "push-to-talk")
        else:
            _ = hands.gate.end(turn, "timeout", "phone push-to-talk")
        hands.phone.tell(ClipReleased(clip))
        await expect(page.locator("#state")).to_have_text(text)
        await page.mouse.up()


async def test_stop_stops_the_turn_the_page_shows_and_says_what_came_of_it(browser: Opened, hands: Hands) -> None:
    hands.brain.work_now = SLEEPING
    page = await browser.open(hands.address("/"))
    await expect(page.locator("#doing")).to_contain_text("Running Bash")
    await expect(page.locator("#calls")).to_contain_text("sleep 30")
    await page.get_by_role("button", name="Stop").click()
    await expect(page.locator("#brain-said")).to_have_text("Stopping the brain's turn.")
    assert hands.brain.stopped == ["turn-1"]


async def test_words_typed_on_the_conversation_page_are_sent_to_hands(browser: Opened, hands: Hands) -> None:
    phone = await browser.open(hands.address("/"))
    page = await browser.followed(phone, "Conversation")
    # [LAW:no-ambient-temporal-coupling] the page's script has attached its Return key before it first reads hands: until
    # then Return is a new line in the box.
    await patiently(lambda: "/conversation/moments" in hands.requests, lambda: len(hands.requests))
    await page.get_by_label("Type to hands").fill("what is on the backlog")
    await page.get_by_label("Type to hands").press("Enter")
    # Emptied once hands has the words.
    await expect(page.get_by_label("Type to hands")).to_have_value("")
    await expect(page.locator("#state")).to_have_text("")
    assert hands.typed == ["what is on the backlog"]


class ConversationSend(Protocol):
    def fetch(self) -> Awaitable[APIResponse]: ...
    def fulfill(self, *, response: APIResponse) -> Awaitable[None]: ...


@pytest.mark.parametrize("second_draft", ["what changed", "what is on the backlog"], ids=["new text", "same text retyped"])
async def test_a_conversation_send_leaves_the_next_edit_available_to_send(
    browser: Opened, hands: Hands, second_draft: str,
) -> None:
    page = await browser.open(hands.address("/conversation"))
    first_answer, release = asyncio.Event(), asyncio.Event()

    async def hold_first_answer(route: ConversationSend) -> None:
        response = await route.fetch()
        if not first_answer.is_set():
            first_answer.set()
            await release.wait()
        await route.fulfill(response=response)

    await page.route("**/conversation/typed", hold_first_answer)
    editor = page.get_by_label("Type to hands")
    send = page.get_by_role("button", name="Send")
    question = "what is on the backlog"
    try:
        await editor.fill(question)
        await editor.press("Enter")
        await first_answer.wait()
        assert hands.typed == [question]
        await expect(send).to_be_disabled()

        await editor.fill("")
        await editor.fill(second_draft)
        await editor.press("Enter")
        await page.locator("#typing").dispatch_event("submit", {"cancelable": True})
    finally:
        release.set()

    await expect(send).to_be_enabled()
    await expect(editor).to_have_value(second_draft)
    assert hands.typed == [question]
    await page.get_by_role("button", name="Send").click()
    await expect(editor).to_have_value("")
    assert hands.typed == [question, second_draft]


async def test_a_tool_call_opened_on_the_conversation_page_stays_open_as_the_conversation_is_drawn_again(
    browser: Opened, hands: Hands
) -> None:
    hands.log.record(Transcribed("switch to the wake word"))
    await audited(SYSTEM, tool(set_trigger), hands.log.record).body(trigger="wake word")
    page = await browser.open(hands.address("/conversation"))
    await page.get_by_text("called set_trigger").click()
    hands.log.record(Replied("Okay. Say Hey Hands, then what you want.", False))
    await expect(page.locator("#moments")).to_contain_text("Okay. Say Hey Hands")
    await expect(page.locator("details")).to_have_attribute("open", "")


async def test_use_on_the_gallery_makes_hands_speak_in_that_voice_and_the_page_says_so(
    browser: Opened, hands: Hands
) -> None:
    voice = VOICES[1]
    shown = voice.replace("_", " ").title()
    phone = await browser.open(hands.address("/"))
    page = await browser.followed(phone, "Voices and options")
    await page.locator("#voices li", has_text=shown).get_by_role("button", name="Use").click()
    await expect(page.locator("#status")).to_have_text(f"Speaking in {shown} from now on.")
    await expect(page.locator("#speaking")).to_have_text(f"hands speaks in {shown}.")
    assert hands.voices.used_asked == [Voice(voice)]


@real_lit
async def test_a_note_saved_on_the_backlog_page_is_kept_by_lit_on_its_ticket(
    browser: Opened, hands: Hands, workspace: Workspace
) -> None:
    _, ticket = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    page = await browser.open(hands.address("/backlog", project=str(workspace.root)))
    await page.get_by_text("Train a new wake word").click()
    await page.get_by_label(f"Note on {ticket}").fill("Say which word wakes it")
    await page.locator(f'li[data-id="{ticket}"] > .card').get_by_role("button", name="Save").click()
    await expect(page.get_by_label(f"Note on {ticket}")).to_have_attribute(
        "placeholder", "Noted: Say which word wakes it"
    )
    shown = (
        await asyncio.to_thread(
            subprocess.run, [str(LIT), "show", ticket], cwd=workspace.root, check=True, capture_output=True, text=True
        )
    ).stdout
    assert "Say which word wakes it" in shown


# The wake word on the phone: a page's own code runs the Mac's models on the audio it is given. What it is given is
# recordings of speech, as a phone's microphone would give them, at 48 kHz in pieces of 20 ms.
PHRASE = "Hey Hands. What is the status of the build?"
IN_PASSING = "I was washing my hands earlier, and the build was fine."
PHONE_RATE = 48_000
PIECE = PHONE_RATE // 50

START_DETECTOR = """
async rate => {
  const { startDetector } = await import("/detector.js");
  window.events = [];
  window.detector = startDetector({
    rate,
    onReady: ready => events.push({ kind: "ready", ...ready }),
    onFailed: why => events.push({ kind: "failed", why }),
    onHeard: (score, at) => events.push({ kind: "heard", score, at }),
    onWaiting: why => events.push({ kind: "waiting", why }),
  });
}
"""

FEED = """
async ({ encoded, piece }) => {
  const bytes = Uint8Array.from(atob(encoded), each => each.charCodeAt(0));
  const heard = new Int16Array(bytes.buffer);
  for (let at = 0; at < heard.length; at += piece) {
    const samples = Float32Array.from(heard.subarray(at, at + piece), each => each / 32768);
    if (samples.length < piece) {
      detector.feed(samples);
      break;
    }
    const processed = new Promise(done => {
      function heardBlock({ data }) {
        if (data.kind !== "processed") return;
        detectorWorker.removeEventListener("message", heardBlock);
        done();
      }
      detectorWorker.addEventListener("message", heardBlock);
    });
    detector.feed(samples);
    await processed;
  }
}
"""


def at_the_phones_rate(audio: bytes) -> str:
    """`audio`, 16 kHz as the desk hears it, as a phone's microphone would give it: 48 kHz, as base64 for the page."""
    heard = np.frombuffer(audio, np.int16)
    upsampled = np.interp(np.arange(len(heard) * 3) / 3, np.arange(len(heard)), heard).astype(np.int16)
    return base64.b64encode(upsampled.tobytes()).decode()


async def detecting(page: Page, rate: float = PHONE_RATE) -> None:
    """The detector started on `page` for audio at `rate`, and said whether it can listen."""
    await page.evaluate(START_DETECTOR, rate)
    await page.wait_for_function("events.length > 0")


def mac_hears_at(files: Files, audio: bytes) -> float:
    """The seconds of `audio` the Mac's own detector has been given when it first hears the wake word, as the desk gives it audio, 20 ms at a time."""
    word = WakeWord(files)
    step = 640
    for start in range(0, len(audio), step):
        if word.score(audio[start : start + step]) >= THRESHOLD:
            return (start + step) / (RATE * 2)
    raise AssertionError("the Mac's detector never heard the wake word in this audio")


async def test_the_phone_hears_the_wake_word_where_the_mac_does_and_asks_nothing_of_any_site_but_hands(
    browser: Opened, hands: Hands, models: Path
) -> None:
    asked_of = list[str]()
    browser.context.on("request", lambda request: asked_of.append(request.url))
    await browser.context.add_init_script("""
        const NativeWorker = window.Worker;
        window.Worker = class extends NativeWorker {
            constructor(...args) {
                super(...args);
                window.detectorWorker = this;
            }
        };
    """)
    page = await browser.open(hands.address("/"))
    # Hands said in passing comes first, with a second of silence either side: the word is in what comes after it.
    before = silence(1.0) + spoken(IN_PASSING) + silence(1.0)
    said = silence(1.0) + spoken(PHRASE) + silence(1.0)
    # Feed after readiness as the call does, stepping through working audio by the worker's acknowledgments.
    await detecting(page)
    await page.wait_for_function("events.some(each => each.kind === 'ready')")
    await page.evaluate(FEED, {"encoded": at_the_phones_rate(before + said), "piece": PIECE})
    await page.wait_for_function("events.some(each => each.kind === 'heard')")
    [ready, *_, heard] = await page.evaluate("events")
    assert ready == {
        "kind": "ready",
        "phrase": "Hey Hands",
        "threshold": THRESHOLD,
        "preRollSeconds": PRE_ROLL_SECONDS,
    }
    assert heard["kind"] == "heard"
    assert heard["score"] >= THRESHOLD
    # Not in the sentence that says hands in passing, but in the one that says the word: and where the Mac hears it, to
    # within what the phone's chunks and its own resampling move it by.
    assert len(before) / (RATE * 2) < heard["at"]
    assert (
        abs(heard["at"] - mac_hears_at((await WakeModels(models, SYSTEM).ensured(HEY_HANDS)).files, before + said))
        < 0.5
    )
    # Everything the page and its worker loaded came from hands, the runtime and the models among it: the runtime's script is
    # imported from a blob of the bytes hands sent, and a blob's address names the origin that made it.
    origin = str(hands.origin)
    assert [url for url in asked_of if not url.removeprefix("blob:").startswith(origin)] == []
    wanted = {
        "/detector.js",
        "/detector-worker.js",
        "/wakestream.js",
        "/hands.js",
        "/wake/settings",
        "/ort/1.31.1/ort.wasm.bundle.min.mjs",
        "/ort/1.31.1/ort-wasm-simd-threaded.wasm",
        *(f"/wake/models/{role}" for role in ROLES),
    }
    assert wanted <= set(hands.requests)


async def test_a_second_page_runs_the_runtime_from_the_browsers_copy(keeping_browser: Opened, hands: Hands) -> None:
    def runtime() -> list[str]:
        return [path for path in hands.requests if path.startswith("/ort/")]

    await detecting(await keeping_browser.open(hands.address("/")))
    assert len(runtime()) == 2
    await detecting(await keeping_browser.open(hands.address("/")))
    assert len(runtime()) == 2


READY = {"kind": "ready", "phrase": "Hey Hands", "threshold": THRESHOLD, "preRollSeconds": PRE_ROLL_SECONDS}
WASM = f"{ortweb.PREFIX}{ortweb.WASM.pin.name}"
WORD = "/wake/models/word"


def rebodied(change: Callable[[bytes], bytes]) -> Fault:
    """An answer whose bytes arrive as `change` makes them."""

    def fault(response: web.Response) -> None:
        assert isinstance(response.body, bytes)
        response.body = change(response.body)

    return fault


def unsigned(response: web.Response) -> None:
    """An answer with no sha-256, as a copy a browser kept from before hands sent one is."""
    del response.headers["Repr-Digest"]


def unavailable(response: web.Response) -> None:
    """An answer of hands' that the file cannot be had now, but may be."""
    response.set_status(503)
    response.body = b"hands is fetching it"


def arrived_as(path: str, arrived: bytes, sent: str) -> str:
    """What the page says of `path` reaching it as `arrived`, when hands sent bytes of sha-256 `sent`."""
    return f"{path} arrived as {len(arrived)} bytes of sha-256 {hashlib.sha256(arrived).hexdigest()}, not the {sent} hands sent"


async def until_said(page: Page) -> None:
    """Until the detector on `page` has said more than that it waits."""
    await page.wait_for_function("events.some(each => each.kind !== 'waiting')")


async def test_a_file_that_reaches_the_detector_as_other_bytes_than_hands_sent_is_asked_of_hands_past_the_browsers_copy(
    keeping_browser: Opened, hands: Hands, onnx_runtime: Path
) -> None:
    # The runtime once reached a page without 49,152 of its bytes, on both of its asks, and the detector could not start
    # (promptctl-testing-c3u.sm9): dropped at byte 10,436,608 of this pin's file, V8 says the run's error to the byte,
    # `size 83886080 > maximum function size 7654321 @+10440866`. A browser that keeps what it fetched, as a phone's does,
    # keeps those bytes a year. The page says so, with both digests, each time, and is answered by hands itself.
    def dropped(body: bytes) -> bytes:
        return body[:10_436_608] + body[10_436_608 + 49_152 :]

    why = arrived_as(WASM, dropped((onnx_runtime / ortweb.WASM.pin.name).read_bytes()), ortweb.WASM.pin.digest)
    hands.faults[WASM] = [rebodied(dropped), rebodied(dropped)]
    page = await keeping_browser.open(hands.address("/"))
    await detecting(page)
    await until_said(page)
    assert await page.evaluate("events") == [
        {"kind": "waiting", "why": why},
        {"kind": "waiting", "why": why},
        {"kind": "waiting", "why": None},
        READY,
    ]
    assert hands.requests.count(WASM) == 3


async def test_a_runtime_the_browser_kept_without_a_sha256_is_asked_of_hands_and_its_answer_is_the_copy_kept_after(
    keeping_browser: Opened, hands: Hands
) -> None:
    # A phone's browser keeps the runtime a year, and one kept before hands sent its sha-256 has none to be held to.
    hands.faults[WASM] = [unsigned]
    first = await keeping_browser.open(hands.address("/"))
    await detecting(first)
    await until_said(first)
    assert await first.evaluate("events") == [
        {"kind": "waiting", "why": f"{WASM} arrived with no sha-256 to hold it to"},
        {"kind": "waiting", "why": None},
        READY,
    ]
    # hands' answer is the copy the browser keeps now, so the next page runs it and asks hands for none.
    second = await keeping_browser.open(hands.address("/"))
    await detecting(second)
    await until_said(second)
    assert (await second.evaluate("events"), hands.requests.count(WASM)) == ([READY], 2)


async def test_a_file_that_arrives_as_other_bytes_each_time_the_page_asks_fails_the_detector_saying_why(
    browser: Opened, hands: Hands
) -> None:
    other = b"not the model"
    hands.faults[WORD] = [rebodied(lambda _: other)] * 3
    page = await browser.open(hands.address("/"))
    await detecting(page)
    why = arrived_as(WORD, other, contents_of(HEY_HANDS.model).digest)
    await until_said(page)
    assert await page.evaluate("events") == [
        {"kind": "waiting", "why": why},
        {"kind": "waiting", "why": why},
        {"kind": "waiting", "why": None},
        {"kind": "failed", "why": why},
    ]
    assert hands.requests.count(WORD) == 3


async def test_asks_that_failed_on_their_way_count_none_against_the_answers_of_other_bytes_a_file_may_pass(
    browser: Opened, hands: Hands
) -> None:
    # Two asks hands answered with a 503 brought no bytes, so two answers of other bytes after them are two of the three a
    # file may pass, and the next is the model.
    other = b"not the model"
    hands.faults[WORD] = [unavailable, unavailable, rebodied(lambda _: other), rebodied(lambda _: other)]
    page = await browser.open(hands.address("/"))
    await detecting(page)
    why = arrived_as(WORD, other, contents_of(HEY_HANDS.model).digest)
    await until_said(page)
    assert await page.evaluate("events") == [
        {"kind": "waiting", "why": "hands is fetching it"},
        {"kind": "waiting", "why": "hands is fetching it"},
        {"kind": "waiting", "why": why},
        {"kind": "waiting", "why": why},
        {"kind": "waiting", "why": None},
        READY,
    ]
    assert hands.requests.count(WORD) == 5


async def test_hands_is_told_each_new_way_a_file_reached_the_detector_on_the_call_as_other_bytes(
    browser: Opened, hands: Hands
) -> None:
    cut, other = b"a model cut short", b"another model"
    hands.faults[WORD] = [rebodied(lambda _: cut), rebodied(lambda _: other)]
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()

    def told() -> list[tuple[object, object]]:
        return [(event.facts["state"], event.facts.get("why")) for event in events(hands.recorded, "phone.detector")]

    await hands.until(lambda: ("loaded", None) in told())
    sent = contents_of(HEY_HANDS.model).digest
    assert told() == [
        ("waiting", arrived_as(WORD, cut, sent)),
        ("waiting", arrived_as(WORD, other, sent)),
        ("answered", None),
        ("loaded", None),
    ]


def unreachable(_pin: Pin, _stop: threading.Event) -> bytes:
    """A download that cannot reach the release."""
    raise urllib.error.URLError("the network is down")


def not_pinned(_pin: Pin, _stop: threading.Event) -> bytes:
    """A download whose bytes are not the ones pinned."""
    return b"not a model"


@pytest.mark.parametrize("wake_models", [unreachable], indirect=True)
async def test_models_hands_cannot_fetch_reach_the_page_as_why_it_waits_in_hands_words(
    browser: Opened, hands: Hands
) -> None:
    page = await browser.open(hands.address("/"))
    await detecting(page)
    # Waited on, not given up: hands fetches again as it is next asked.
    assert await page.evaluate("events") == [
        {
            "kind": "waiting",
            "why": "hands cannot get openWakeWord v0.5.1's melspectrogram.onnx: <urlopen error the network is down>",
        }
    ]


# A word the user trained is theirs, held to no pin, as a model that scores two words would be.
@pytest.mark.parametrize("wake_word", [Word("Hey Two Words", TWO_WORDS)], indirect=True)
async def test_a_model_that_scores_two_words_is_refused_by_the_phone_as_the_desk_refuses_it(
    browser: Opened, hands: Hands
) -> None:
    page = await browser.open(hands.address("/"))
    await detecting(page)
    assert await page.evaluate("events") == [
        {"kind": "failed", "why": "the wake word model scores 2 words, and a wake word is one"}
    ]


async def test_a_rate_that_is_not_a_rate_is_refused_by_the_detector_in_words(browser: Opened, hands: Hands) -> None:
    page = await browser.open(hands.address("/"))
    await detecting(page, rate=0)
    assert await page.evaluate("events") == [
        {"kind": "failed", "why": "a stream's rate is a number of samples a second above zero, not 0"}
    ]


async def test_a_page_opened_without_the_phones_token_is_told_so_by_hands_and_says_it_cannot_listen(
    browser: Opened, hands: Hands
) -> None:
    page = await browser.open(address_with_token(str(hands.origin), "not-the-phones-token"))
    await detecting(page)
    assert await page.evaluate("events") == [{"kind": "failed", "why": NO_TOKEN}]


# The phone as one app: a tap on a view, or the back gesture, moves between the app's views and never unloads the document
# that holds the call; a reload does, and ends the call; a view's read of hands ends as the view is left.
CONNECTED = "Connected. Replies play here. Hold the button and speak."


async def on_the_call(browser: Opened, hands: Hands, path: str = "/", screen: ViewportSize | None = None) -> Page:
    """The app opened at `path`, on a screen of the given size when one is given, and Connect pressed: with the call up."""
    await browser.context.add_init_script(WAKE_OFF)
    page = await browser.open(hands.address(path))
    if screen is not None:
        await page.set_viewport_size(screen)
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text(CONNECTED)
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    return page


async def the_hero_and_the_row_are_there(page: Page) -> None:
    """The talk button, the state line and the count are on screen, with the row of views beneath them."""
    for each in ("#talk", "#views"):
        await expect(page.locator(each)).to_be_visible()
    # The lines under the button take the room of what they say, which is nothing until the call says something.
    for each in ("#state", "#count"):
        await expect(page.locator(each)).to_be_attached()
    told, views = await page.locator("#told").bounding_box(), await page.locator("#views").bounding_box()
    assert told is not None
    assert views is not None
    assert views["y"] >= told["y"] + told["height"]
    assert await page.locator("#views a").all_inner_texts() == [entry.label for entry in ROW]


async def test_a_tap_on_a_view_and_the_back_gesture_move_between_the_views_with_the_call_still_up(
    browser: Opened, hands: Hands
) -> None:
    page = await on_the_call(browser, hands)
    # Only the document that holds the call keeps this.
    await page.evaluate("window.theDocument = 'the same one'")
    await the_hero_and_the_row_are_there(page)

    await page.get_by_role("link", name="Sessions").click()
    await expect(page).to_have_url(hands.address("/sessions"))
    await expect(page.locator("#sessions-note")).to_be_visible()
    await expect(page.locator("#views a[aria-current=page]")).to_have_text("Sessions")
    # The Call view's own are the document's, shown while it is: nothing of them is on screen here.
    await expect(page.locator("#brain")).to_be_hidden()
    await the_hero_and_the_row_are_there(page)
    await expect(page.locator("#state")).to_be_visible()
    # What hands tells the call while another view is shown reaches the Call view, which is shown again.
    hands.phone.tell(Heard("said while the Call view was away"))

    await page.get_by_role("link", name="Call").click()
    await expect(page).to_have_url(hands.address("/"))
    await expect(page.locator("#views a[aria-current=page]")).to_have_text("Call")
    await expect(page.locator("#brain")).to_be_visible()
    await page.get_by_role("button", name="Show transcript").click()
    await expect(page.locator("#transcript")).to_contain_text("said while the Call view was away")
    await the_hero_and_the_row_are_there(page)

    # The back gesture moves back along the views visited: Sessions, then the Call as it opened.
    await page.go_back()
    await expect(page).to_have_url(hands.address("/sessions"))
    await expect(page.locator("#sessions-note")).to_be_visible()
    await page.go_back()
    await expect(page).to_have_url(hands.address("/"))
    await expect(page.locator("#transcript")).to_contain_text("said while the Call view was away")
    await page.go_forward()
    await expect(page).to_have_url(hands.address("/sessions"))

    # The call was never made again, and never dropped: the one document, one offer, the line it was on.
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    await expect(page.locator("#state")).to_have_text(CONNECTED)
    assert await page.evaluate("window.theDocument") == "the same one"
    assert hands.requests.count("/offer") == 1
    hands.phone.tell(Heard("said at the end"))
    await page.go_back()
    await expect(page.locator("#transcript")).to_contain_text("said at the end")


async def test_a_conversation_tab_opened_from_a_call_cannot_submit_on_its_replacement(
    browser: Opened, hands: Hands
) -> None:
    caller = await on_the_call(browser, hands)
    tab = await browser.followed(caller, "Conversation")
    await patiently(lambda: "/conversation/moments" in hands.requests, lambda: len(hands.requests))
    text = tab.get_by_label("Type to hands")
    await text.fill("the first question")
    await text.press("Enter")
    await expect(text).to_have_value("")
    assert hands.typed == ["the first question"]
    await hands.phone.stop()
    await text.fill("late")
    await text.press("Enter")
    await expect(tab.locator("#state")).to_contain_text("the originating call has ended")
    assert hands.typed == ["the first question"]


async def test_a_page_not_yet_moved_into_the_app_opens_in_a_tab_with_the_token_and_the_call_goes_on(
    browser: Opened, hands: Hands
) -> None:
    page = await on_the_call(browser, hands)
    for name, path in (("Conversation", "/conversation"), ("Voices and options", "/gallery")):
        tab = await browser.followed(page, name)
        if path == "/conversation":
            call = hands.gate.gate.phone_call
            assert call is not None
            assert tab.url == hands.address("/conversation", call=call.call)
        else:
            assert tab.url == hands.address(path)
        assert page.url == hands.address("/")
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    assert hands.requests.count("/offer") == 1


@pytest.mark.parametrize("path", APP_PATHS)
async def test_every_path_of_the_app_opened_is_the_app_and_a_reload_ends_the_call_and_comes_back_to_the_same_view(
    browser: Opened, hands: Hands, path: str
) -> None:
    page = await on_the_call(browser, hands, path)
    await the_hero_and_the_row_are_there(page)
    await page.reload()
    await expect(page).to_have_url(hands.address(path))
    await expect(page.locator("#talk")).to_have_text("Connect")
    await the_hero_and_the_row_are_there(page)
    await expect(page.locator("#views a[aria-current=page]")).to_have_text(
        next(entry.label for entry in ROW if entry.path == path)
    )
    # hands saw the page hang up as it unloaded.
    await patiently(lambda: any(events(hands.recorded, "phone.call")), lambda: len(hands.recorded))
    [event] = events(hands.recorded, "phone.call")
    ended = event.facts["ended"]
    assert isinstance(ended, CallLeft)
    assert ended.reason == "hung up"


async def test_the_brain_read_waiting_at_hands_ends_as_the_call_view_is_left_and_is_started_again_as_it_is_shown(
    browser: Opened, hands: Hands
) -> None:
    def reads() -> tuple[list[bool], int]:
        # Of each read of the brain hands ended, whether the page had seen nothing yet; and how many reads hands holds,
        # those it took and has recorded no end of.
        ended = [event.facts["seen"] is None for event in events(hands.recorded, "brain.read")]
        return ended, hands.requests.count("/brain") - len(ended)

    page = await browser.open(hands.address("/"))
    # [LAW:no-ambient-temporal-coupling] each wait is for the reads a view rests on, not for a count of requests, which a
    # view passes through unseen as it reads twice at once: the read of a page that has seen nothing, answered at once,
    # and the next, held at hands until the brain moves, the page closes it, or longpoll's WAIT_SECONDS pass, which the
    # steps between these waits stay far inside.
    await patiently(lambda: reads() == ([True], 1), reads)
    await page.get_by_role("link", name="Sessions").click()
    await expect(page.locator("#sessions-note")).to_be_visible()
    # Left, the view closes the read hands holds, and the read ends at hands saying the page left, not cut off under it.
    await patiently(lambda: reads() == ([True, False], 0), reads)
    assert [(event.outcome, event.facts.get("page_left")) for event in events(hands.recorded, "brain.read")] == [
        ("ok", False),
        ("ok", True),
    ]
    await page.get_by_role("link", name="Call").click()
    # Shown again, the view reads as it did when first shown.
    await patiently(lambda: reads() == ([True, False, True], 1), reads)


# The button's shape as the Call view draws it from the scroll (views/call.js, "The button that melts into the bar" in
# design-docs/phone-sessions/design.md): the circle, and past MELT, a bar. MELT is the view's own number, 160 px.
MELT = 160
# A scroll well past MELT, and past where the browser's snap goes back to the top from (a third of the screen).
PAST_MELT = 250
# A phone's screen, short enough that the Call view has the room to scroll past MELT.
PHONE_SCREEN: ViewportSize = {"width": 390, "height": 360}
CIRCLE = min(PHONE_SCREEN["width"] * 0.68, 300)
# What the button is in each frame the page draws, from its first: the frame's own height of it, once the call is shown at all.
# A frame the call is not shown in is not a frame of it.
FRAMES_OF_THE_BUTTON = """
window.drawn = [];
(function sample() {
  const hero = document.getElementById("hero"), talk = document.getElementById("talk");
  if (hero && talk && getComputedStyle(hero).visibility !== "hidden") drawn.push(talk.getBoundingClientRect().height);
  requestAnimationFrame(sample);
})();
"""


async def scrolled_to(page: Page, y: int) -> None:
    """The document scrolled to `y`, and the frames the page draws after it drawn."""
    await page.evaluate(
        "y => { scrollTo(0, y); return new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))); }",
        y,
    )


async def without_the_snap(page: Page) -> None:
    """The document without its snap, so a scroll position the snap would go back from can be looked at."""
    await page.evaluate("document.documentElement.style.scrollSnapType = 'none'")


async def box_of(shown: ElementHandle | Locator) -> FloatRect:
    box = await shown.bounding_box()
    assert box is not None, "the element is not on screen"
    return box


def a_circle(box: FloatRect) -> bool:
    """The box is the large round button, centred: `min(68vw, 300px)` across and as tall."""
    return (
        box["width"] == pytest.approx(CIRCLE, rel=0.005)
        and box["height"] == pytest.approx(CIRCLE, rel=0.005)
        and box["x"] + box["width"] / 2 == pytest.approx(PHONE_SCREEN["width"] / 2, abs=0.5)
    )


def a_bar(box: FloatRect) -> bool:
    """The box is the bar's button: 64 px tall, three fifths of the screen or more across, at the top below the bar's padding."""
    return box["height"] == 64 and box["width"] >= PHONE_SCREEN["width"] * 3 / 5 and box["y"] == 8


async def test_the_call_view_opens_on_the_large_circle_which_holds_near_the_top_melts_into_a_bar_past_melt_and_is_the_circle_again_at_the_top(
    browser: Opened, hands: Hands
) -> None:
    await browser.context.add_init_script(FRAMES_OF_THE_BUTTON)
    page = await on_the_call(browser, hands, screen=PHONE_SCREEN)
    assert await page.evaluate("scrollY") == 0
    # The call is drawn first as the circle: no frame of it was the bar.
    # [LAW:no-ambient-temporal-coupling] the sampler records a frame once the page draws one with the call shown: wait for the first.
    await page.wait_for_function("drawn.length > 0")
    drawn: list[float] = await page.evaluate("drawn")
    assert drawn
    assert 64 not in drawn
    length = await page.evaluate("document.documentElement.scrollHeight")
    assert length - PHONE_SCREEN["height"] >= PAST_MELT, "the screen leaves the view the room to scroll past MELT"
    # The one element, followed through every shape it takes.
    button = await page.locator("#talk").element_handle()
    assert button is not None
    hero = page.locator("#hero")
    assert a_circle(await box_of(button))
    await expect(hero).not_to_have_class("bar")

    # Scrolled a little, the circle holds: the browser's snap takes the scroll back to the top.
    await scrolled_to(page, 20)
    await page.wait_for_function("scrollY === 0")
    assert a_circle(await box_of(button))

    # Past MELT: a bar at the top of the screen, with the state line and count at its right and the wake word's button at the
    # far right; and still the one element.
    await scrolled_to(page, PAST_MELT)
    assert await page.evaluate("scrollY") == PAST_MELT
    await expect(hero).to_have_class("bar")
    assert await button.evaluate("el => el === document.getElementById('talk') && el.isConnected")
    talk = await box_of(button)
    assert a_bar(talk), talk
    assert (await box_of(hero))["y"] == 0, "the bar stays at the top as the view scrolls under it"
    assert await page.evaluate("document.documentElement.scrollHeight") == length, (
        "the document is as long as the bar as it was as the circle"
    )
    told, wake = await box_of(page.locator("#told")), await box_of(page.locator("#wake"))
    assert told["x"] >= talk["x"] + talk["width"]
    assert wake["x"] >= told["x"] + told["width"]
    assert wake["x"] + wake["width"] == pytest.approx(PHONE_SCREEN["width"] - 8, abs=0.5)
    assert wake["y"] + wake["height"] / 2 == pytest.approx(talk["y"] + talk["height"] / 2, abs=0.5), (
        "the wake word's button is level with the bar's button"
    )
    await expect(page.locator("#state")).to_be_visible()
    await expect(page.get_by_role("button", name="Phone wake word")).to_be_visible()

    # Back at the top: the circle again.
    await scrolled_to(page, 0)
    await expect(hero).not_to_have_class("bar")
    assert a_circle(await box_of(button))
    assert await button.evaluate("el => el === document.getElementById('talk')")


async def test_the_buttons_shape_between_the_circle_and_the_bar_is_the_scroll_positions_alone(
    browser: Opened, hands: Hands
) -> None:
    page = await on_the_call(browser, hands, screen=PHONE_SCREEN)
    await without_the_snap(page)
    # The button as far along as the scroll is, however the scroll got there: the same height each time a position is come to.
    for y in (MELT // 3, 2 * MELT // 3, MELT // 3, MELT - 30, 2 * MELT // 3):
        await scrolled_to(page, y)
        height = (await box_of(page.locator("#talk")))["height"]
        assert height == pytest.approx(CIRCLE + (64 - CIRCLE) * y / MELT, rel=0.005)


async def test_a_press_begun_on_the_circle_and_held_as_the_view_scrolls_past_melt_is_one_press_and_its_release_one_release_and_one_clip_at_hands(
    browser: Opened, hands: Hands
) -> None:
    await browser.context.add_init_script(NEVER_SILENT)
    page = await on_the_call(browser, hands, screen=PHONE_SCREEN)
    held = await page.locator("#talk").element_handle()
    assert held is not None
    circle = await box_of(held)
    assert a_circle(circle)
    await page.mouse.move(circle["x"] + circle["width"] / 2, circle["y"] + circle["height"] / 2)
    await page.mouse.down()
    await expect(page.locator("#talk")).to_have_class("held")
    # The view scrolls under the held press, past MELT, and the button is the bar where the press is not.
    await page.mouse.wheel(0, PAST_MELT)
    await expect(page.locator("#hero")).to_have_class("bar")
    assert await page.evaluate("scrollY") >= MELT
    # Its layout, not its box, which the held button's scale(.96) changes: 64 px tall and three fifths of the screen across or more.
    across, tall = await held.evaluate("el => [el.offsetWidth, el.offsetHeight]")
    assert tall == 64
    assert across >= PHONE_SCREEN["width"] * 3 / 5
    bar = await box_of(held)
    assert bar["y"] + bar["height"] < circle["y"] + circle["height"] / 2, (
        "the press is no longer on the button, which is where the release goes"
    )
    await expect(page.locator("#talk")).to_have_class("held")
    await page.mouse.up()
    await expect(page.locator("#talk")).not_to_have_class("held")
    # hands took one clip: opened by the press, sent by the release.
    taken = list[str]()
    while "stop" not in taken:
        taken.append(await hands.phone.moves.get())
    assert [move for move in taken if move in ("start", "stop")] == ["start", "stop"]
    assert hands.phone.moves.empty()
    # And the page sent one press and one release, whatever went with them.
    timeline: list[dict[str, int | str]] = await page.evaluate("timeline")
    assert [each["button"] for each in timeline if each.get("button") in ("press", "release")] == ["press", "release"]


async def test_every_view_but_the_call_shows_the_bar_from_its_first_frame_and_the_call_view_shows_the_circle_each_time_it_is_opened(
    browser: Opened, hands: Hands
) -> None:
    await browser.context.add_init_script(FRAMES_OF_THE_BUTTON)
    await browser.context.add_init_script(WAKE_OFF)
    page = await browser.open(hands.address("/sessions"))
    await page.set_viewport_size(PHONE_SCREEN)
    await expect(page.locator("#sessions-note")).to_be_visible()
    # Every frame the call was drawn in, from the first, had the bar's button: none had the circle first.
    # [LAW:no-ambient-temporal-coupling] the sampler records a frame once the page draws one with the call shown: wait for the first.
    await page.wait_for_function("drawn.length > 0")
    drawn: list[float] = await page.evaluate("drawn")
    assert drawn
    assert set(drawn) == {64}
    assert a_bar(await box_of(page.locator("#talk")))
    # The document does not scroll under it: the view is the room the bar and the row leave, scrolling by itself.
    await scrolled_to(page, 200)
    assert await page.evaluate("scrollY") == 0
    assert await page.locator("#view").evaluate("el => getComputedStyle(el).overflowY") == "auto"

    # The Call view is the circle at the top of its scroll; scrolled to a bar, then left and opened again, it is the circle again.
    await page.get_by_role("link", name="Call").click()
    await expect(page.locator("#brain")).to_be_visible()
    assert a_circle(await box_of(page.locator("#talk")))
    await scrolled_to(page, PAST_MELT)
    assert a_bar(await box_of(page.locator("#talk")))
    await page.get_by_role("link", name="Sessions").click()
    await expect(page.locator("#sessions-note")).to_be_visible()
    assert await page.evaluate("scrollY") == 0
    assert a_bar(await box_of(page.locator("#talk")))
    await page.get_by_role("link", name="Call").click()
    await expect(page.locator("#brain")).to_be_visible()
    assert await page.evaluate("scrollY") == 0
    assert a_circle(await box_of(page.locator("#talk")))
    # The back gesture opens the Call view as a tap on it does.
    await scrolled_to(page, PAST_MELT)
    await page.get_by_role("link", name="Sessions").click()
    await page.go_back()
    await expect(page.locator("#brain")).to_be_visible()
    assert await page.evaluate("scrollY") == 0
    assert a_circle(await box_of(page.locator("#talk")))


async def test_with_reduced_motion_the_button_is_the_circle_or_the_bar_and_nothing_between(
    browser: Opened, hands: Hands
) -> None:
    page = await on_the_call(browser, hands, screen=PHONE_SCREEN)
    await page.emulate_media(reduced_motion="reduce")
    await without_the_snap(page)
    for y, expected in (
        (0, a_circle),
        (MELT // 4, a_circle),
        (MELT // 2 - 1, a_circle),
        (MELT // 2, a_bar),
        (MELT - 1, a_bar),
        (PAST_MELT, a_bar),
        (MELT // 2 - 1, a_circle),
    ):
        await scrolled_to(page, y)
        box = await box_of(page.locator("#talk"))
        assert expected(box), f"at {y}: {box}"
        assert await page.locator("#hero").evaluate("el => el.style.getPropertyValue('--melt')") == (
            "1" if expected is a_bar else "0"
        )


async def test_a_position_outside_the_melt_is_the_nearest_end_of_it(browser: Opened, hands: Hands) -> None:
    page = await on_the_call(browser, hands, screen=PHONE_SCREEN)
    # A rubber-band at the top of the scroll reports a position below zero.
    for reach, melt in ((-0.25, "0"), (1.7, "1")):
        await page.evaluate("async reach => (await import('/hero.js')).shape(reach)", reach)
        assert await page.locator("#hero").evaluate("el => el.style.getPropertyValue('--melt')") == melt
        assert (a_circle if melt == "0" else a_bar)(await box_of(page.locator("#talk")))


async def test_reduced_motion_turned_on_or_off_part_way_along_the_melt_changes_the_button_at_once(
    browser: Opened, hands: Hands
) -> None:
    page = await on_the_call(browser, hands, screen=PHONE_SCREEN)
    await without_the_snap(page)
    await scrolled_to(page, MELT * 3 // 8)
    between = await box_of(page.locator("#talk"))
    assert not a_circle(between)
    assert not a_bar(between)
    # The scroll does not move; the preference does.
    await page.emulate_media(reduced_motion="reduce")
    await page.wait_for_function("document.getElementById('hero').style.getPropertyValue('--melt') === '0'")
    assert a_circle(await box_of(page.locator("#talk")))
    await page.emulate_media(reduced_motion="no-preference")
    await page.wait_for_function("document.getElementById('hero').style.getPropertyValue('--melt') === '0.375'")


async def test_the_call_button_is_there_when_a_view_of_the_app_fails_to_load(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    await browser.context.route("**/views/sessions.js", lambda route: route.fulfill(status=500))
    page = await browser.open(hands.address("/"))
    await expect(page.locator("#view")).to_contain_text("The app could not load its views")
    # The app says on its face that it has no views, and the call is still there to be made.
    await expect(page.locator("#views")).to_be_hidden()
    await expect(page.get_by_role("button", name="Connect")).to_be_visible()
    assert len(browser.errors) == 1
    assert "uncaught" in browser.errors[0]
    browser.errors.clear()


async def test_the_melt_can_finish_on_a_screen_as_tall_as_a_phones_whatever_the_call_view_holds(
    browser: Opened, hands: Hands
) -> None:
    page = await on_the_call(browser, hands, screen={"width": 390, "height": 664})
    # The view holds little: the brain idle, the transcript hidden. The document is still the screen and MELT long.
    assert await page.evaluate("document.documentElement.scrollHeight") >= 664 + MELT
    await scrolled_to(page, 1000)
    assert await page.evaluate("scrollY") >= MELT
    await expect(page.locator("#hero")).to_have_class("bar")
    assert a_bar(await box_of(page.locator("#talk")))


async def test_call_acknowledges_a_readback_at_the_speaker_and_arms_before_the_microphone_mark(
    browser: Opened, hands: Hands,
) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    await browser.context.add_init_script(NEVER_SILENT)
    # Drive the two edges independently. Even an ended audio source can still
    # have samples between the browser and the output device.
    await browser.context.add_init_script("""
        window.rendered = false;
        window.drained = false;
        const start = AudioBufferSourceNode.prototype.start;
        AudioBufferSourceNode.prototype.start = function (...args) {
            window.samples = Array.from(this.buffer.getChannelData(0), sample => sample * 32768);
            this.addEventListener("ended", () => { rendered = true; });
            return start.apply(this, args);
        };
        AudioContext.prototype.getOutputTimestamp = () => ({contextTime: drained ? 1000 : 0});
    """)
    page = await browser.open(hands.address("/"))
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_have_text("Connected. Replies play here. Hold the button and speak.")
    call_id: str = await page.evaluate("async () => (await import('/call.js')).activeCall()")
    destination = hands.phone.call_for(call_id)
    assert destination is not None
    assert hands.phone.drains_readback(destination)
    speaker: ReadbackPlayer = hands.phone
    samples = np.tile(np.array([0, 2048, 0, -2048], dtype="<i2"), 1125)
    played = asyncio.ensure_future(speaker.play_readback(destination, samples.tobytes(), 24000))
    await page.wait_for_function("rendered")
    assert await page.evaluate("samples") == samples.tolist()
    await until_sent(page, "silence", 1)
    assert not played.done()
    talk = (await page.locator("#talk").bounding_box()) or {}
    await page.mouse.move(talk["x"] + talk["width"] / 2, talk["y"] + talk["height"] / 2)
    await page.evaluate("holding = true")
    await page.mouse.down()
    await page.wait_for_function("timeline.some(each => 'mark' in each)")
    assert await page.evaluate("timeline.filter(each => each.button).map(each => each.button)") == ["arm"]
    await page.evaluate("drained = true")
    assert await played
    await page.evaluate("drain()")
    await page.mouse.up()


async def test_unreachable_mac_leaves_a_way_to_call_again(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script(WAKE_OFF)
    page = await browser.open(hands.address("/"))
    def isolated(route: Route) -> Awaitable[None]:
        return route.abort("addressunreachable")

    await page.route("**/offer", isolated)
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#state")).to_contain_text("same Wi-Fi")
    await expect(page.locator("#state")).to_contain_text("scan a new code")
    await expect(page.locator("#talk")).to_have_text("Connect")
    assert "/offer" not in hands.requests
    await page.unroute("**/offer")
    await page.get_by_role("button", name="Connect").click()
    await expect(page.locator("#talk")).to_have_text("Hold to talk")


async def test_scan_then_connect_and_disconnect_a_private_tab(browser: Opened, hands: Hands, chrome: Browser) -> None:
    invitation = hands.pairing.invite(str(hands.origin).rstrip("/"))
    assert isinstance(invitation, Invitation)
    await check_scan(browser, hands, chrome, invitation)


class ConnectButton(Protocol):
    def click(self) -> Awaitable[None]: ...


async def check_scan(browser: Opened, hands: Hands, chrome: Browser, invitation: Invitation) -> None:
    visits = list[str]()
    browser.context.on("request", lambda request: visits.append(request.url))
    await browser.context.add_init_script("""
        if (location.protocol.startsWith("http")) {
            window.tracks = [];
            window.requestsForAudio = 0;
            const ask = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            navigator.mediaDevices.getUserMedia = async (...args) => {
                window.requestsForAudio++;
                const stream = await ask(...args);
                tracks.push(...stream.getAudioTracks());
                return stream;
            };
        }
    """)
    page = await browser.open(invitation.link)
    await expect(page.get_by_role("button", name="Phone wake word")).to_be_visible()
    await expect(page.get_by_role("button", name="Connect")).to_be_enabled()
    assert await page.evaluate("requestsForAudio") == 0
    assert page.url.endswith("#paired")
    grant = hands.pairing.grant
    assert grant is not None
    replay = await Opened.made(chrome)
    try:
        other = await replay.open(invitation.link)
        await expect(other.locator("#state")).to_contain_text("fresh code")
        await expect(other.locator("#talk")).to_be_disabled()
        assert await other.evaluate("fetch('/sessions/list').then(r => r.status)") == 401
        await page.locator("#talk").click()
        await expect(page.locator("#talk")).to_have_text("Hold to talk")
        await expect(page.locator("#state")).to_contain_text("Hey Hands")
        companion = await browser.followed(page, "Conversation")
        assert await companion.evaluate("""async () => {
            const {asked, PAGE_OPEN} = await import('/hands.js');
            return (await asked(PAGE_OPEN, "GET", "/sessions/list")).kind;
        }""") == "answered"
        assert hands.gate.gate.at_phone
        calls: Calls = hands.phone
        assert hands.pairing.revoke(invitation.reference) is grant
        await calls.disconnect(grant)
        await expect(page.locator("#state")).to_contain_text("disconnected")
        assert not hands.gate.gate.at_phone
        assert await page.evaluate("tracks.length > 0 && tracks.every(t => t.readyState === 'ended')")
        await expect(page.locator("#talk")).to_be_disabled()
        _ = await page.reload()
        await expect(page.locator("#talk")).to_be_disabled()
        assert await page.evaluate("requestsForAudio") == 0
        assert await companion.evaluate("""async () => {
            const {asked, PAGE_OPEN} = await import('/hands.js');
            return (await asked(PAGE_OPEN, "GET", "/conversation/moments")).status;
        }""") == 401
        waiting = hands.pairing.invite(str(hands.origin).rstrip("/"))
        assert isinstance(waiting, Invitation)
        idle = await browser.open(waiting.link)
        await expect(idle.locator("#views")).to_be_visible()
        idle_grant = hands.pairing.revoke(waiting.reference)
        assert idle_grant is not None
        await calls.disconnect(idle_grant)
        _ = await idle.evaluate("document.querySelector('#talk').dispatchEvent(new PointerEvent('pointerdown'))")
        await expect(idle.locator("#talk")).to_be_disabled()
        await expect(idle.locator("#state")).to_contain_text("disconnected")
        assert await idle.evaluate("requestsForAudio") == 0
        replacement = hands.pairing.invite(str(hands.origin).rstrip("/"))
        assert isinstance(replacement, Invitation)
        other = await replay.open(replacement.link)
        button: ConnectButton = other.locator("#talk")
        await button.click()
        await expect(other.locator("#talk")).to_have_text("Hold to talk")
        assert hands.gate.gate.at_phone
        latest = hands.pairing.revoke(replacement.reference)
        assert latest is not None
        await calls.disconnect(latest)
        await expect(other.locator("#state")).to_contain_text("disconnected")
        assert all(secret not in str((visits, hands.recorded, page.url, companion.url)) for secret in (
            grant.token, invitation.code, hands.token,
        ))
    finally:
        assert await replay.closed() == []


class ObservedGate(Protocol):
    def until(self, check: Callable[[], bool]) -> Awaitable[None]: ...


async def paired_button(browser: Opened, hands: Hands) -> Page:
    invitation = hands.pairing.invite(str(hands.origin).rstrip("/"))
    assert isinstance(invitation, Invitation)
    await browser.context.add_init_script(WAKE_OFF)
    page = await browser.open(invitation.link)
    await expect(page.locator("#talk")).to_be_enabled()
    return page


async def test_recover_the_microphone_and_release_a_press_even_outside_the_button(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script("""
        if (navigator.mediaDevices) {
            const ask = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            let denied = true;
            window.tracks = [];
            navigator.mediaDevices.getUserMedia = async (...args) => {
                if (denied) { denied = false; throw new DOMException("Denied", "NotAllowedError"); }
                const stream = await ask(...args);
                tracks.push(...stream.getAudioTracks());
                return stream;
            };
            const add = AudioWorklet.prototype.addModule;
            AudioWorklet.prototype.addModule = function () {
                AudioWorklet.prototype.addModule = add;
                return Promise.reject(new Error("Tap unavailable"));
            };
        }
    """)
    page = await paired_button(browser, hands)
    talk = page.locator("#talk")
    connect: ConnectButton = talk
    await connect.click()
    await expect(page.locator("#state")).to_contain_text("Allow Microphone")
    await connect.click()
    await expect(page.locator("#state")).to_contain_text("Tap unavailable")
    assert await page.evaluate("tracks.length === 1 && tracks[0].readyState === 'ended'")
    assert hands.gate.gate.listener == "desk"
    await connect.click()
    await expect(talk).to_have_text("Hold to talk")
    changes: ObservedGate = hands
    for count, action in enumerate(("outside", "pointercancel", "lostpointercapture", "hidden"), 1):
        await talk.hover()
        await page.mouse.down()
        await changes.until(lambda: hands.gate.gate.turn_open)
        if action == "outside":
            await page.mouse.move(1, 1)
        elif action == "hidden":
            await page.evaluate("""() => {
                Object.defineProperty(document, 'hidden', {value: true, configurable: true});
                document.dispatchEvent(new Event('visibilitychange'));
                delete document.hidden;
            }""")
        else:
            await talk.dispatch_event(action)
        await page.mouse.up()
        await changes.until(lambda: not hands.gate.gate.turn_open)
        assert len(hands.gate.gate.ended) == count
    await talk.hover()
    await page.mouse.down()
    await hands.until(lambda: hands.gate.gate.turn_open)
    await page.close()
    await hands.until(lambda: hands.gate.gate.listener == "desk")
    assert not hands.gate.gate.turn_open
    assert hands.pairing.grant is not None
    _ = hands.gate.move("start", "push-to-talk")
    assert hands.gate.gate.turn_open
    _ = hands.gate.end(hands.gate.gate.turn, "stop", "push-to-talk")


async def test_permission_arriving_after_leaving_the_page_releases_the_stream(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script("""
        if (navigator.mediaDevices) {
            const ask = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            navigator.mediaDevices.getUserMedia = async (...args) => {
                const stream = await ask(...args);
                window.late = stream.getAudioTracks()[0];
                await new Promise(resolve => { window.allow = resolve; });
                return stream;
            };
        }
    """)
    page = await paired_button(browser, hands)
    await page.locator("#talk").click()
    await page.wait_for_function("typeof window.allow === 'function'")
    await page.evaluate("() => { dispatchEvent(new Event('pagehide')); allow(); }")
    await page.wait_for_function("late.readyState === 'ended'")
    assert hands.gate.gate.listener == "desk"
    assert "/offer" not in hands.requests


async def test_resume_from_the_first_unfinished_sentence_on_a_paired_speaker(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script("""
        window.started = [];
        window.stopped = [];
        const start = AudioBufferSourceNode.prototype.start;
        const stop = AudioBufferSourceNode.prototype.stop;
        AudioBufferSourceNode.prototype.start = function (...args) {
            this.marker = this.buffer.getChannelData(0)[0] * 32768;
            started.push(this.marker);
            return start.apply(this, args);
        };
        AudioBufferSourceNode.prototype.stop = function (...args) {
            stopped.push(this.marker);
            return stop.apply(this, args);
        };
        AudioContext.prototype.getOutputTimestamp = () => ({contextTime: started.length === 2 ? 0 : 1000});
    """)
    page = await paired_button(browser, hands)
    await page.locator("#talk").click()
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    destination = hands.gate.gate.phone_call
    assert destination is not None
    speaker: ReadbackPlayer = hands.phone
    answer = ("The parser changed.", "The tests passed.", "The build passed.")
    aside = "Shop is open."
    reading = playback.Playback()
    for sentence in answer:
        reading = playback.streamed(reading, sentence)

    def play(words: str) -> Awaitable[bool]:
        marker = (*answer, aside).index(words) + 1
        pcm = np.tile(np.array([marker, -marker], dtype="<i2"), 1200).tobytes()
        return speaker.play_readback(destination, pcm, 24000)

    assert await play(answer[0])
    reading = playback.finished(reading)
    unfinished = asyncio.ensure_future(play(answer[1]))
    await page.wait_for_function("started.length === 2")
    assert not unfinished.done()
    hands.phone.stop_playback(destination)
    assert not await unfinished
    await page.wait_for_function("stopped.includes(2)")
    reading = playback.streamed(playback.barge_in(reading), aside)
    assert await play(aside)
    _, resumed = playback.resume(playback.barge_in(playback.finished(reading)))
    assert isinstance(resumed, playback.Replay)
    for line in resumed.lines:
        assert await play(line.text)
    assert await page.evaluate("started") == [1, 2, 4, 2, 3]


async def test_paired_conversation_shows_the_review_separately_from_each_delivery_result(
    browser: Opened, hands: Hands,
) -> None:
    confirmed, lost = reviewed_send("confirmed"), reviewed_send("lost")
    hands.log.record(Replied("Draft for Shop. Only check the unit tests.", False))
    hands.log.record(refusal("early"))
    hands.log.record(Typing(confirmed, SPAN))
    hands.log.record(TypingConfirmed(confirmed))
    hands.log.record(Typing(lost, SPAN))
    hands.log.record(TypingUnconfirmed(lost, "Lost response"))
    phone = await paired_button(browser, hands)
    page = await browser.followed(phone, "Conversation")
    await expect(page.locator("#moments .said")).to_contain_text("Draft for Shop.")
    deliveries = page.locator("#moments .sent")
    await expect(deliveries).to_have_count(3)
    assert await deliveries.evaluate_all("rows => rows.map(row => row.lastChild.textContent.split(':')[0])") == [
        "not sent to Shop, draft 2", "sent to Shop, draft 2", "maybe sent to Shop, draft 2",
    ]


async def test_a_tab_closed_while_waiting_for_the_device_cannot_reserve_the_next_call(browser: Opened, hands: Hands) -> None:
    page = await paired_button(browser, hands)
    await page.evaluate("""() => {
        const lock = navigator.locks.request.bind(navigator.locks);
        navigator.locks.request = async (key, action) => {
            if (key !== 'hands voice device') return lock(key, action);
            await new Promise(done => { window.resumeLookup = done; });
            return action();
        };
        const fetch = window.fetch;
        window.offers = 0;
        window.fetch = (...args) => {
            if (String(args[0]).endsWith('/offer')) offers++;
            return fetch(...args);
        };
    }""")
    await page.locator("#talk").click()
    await page.wait_for_function("typeof window.resumeLookup === 'function'")
    await page.evaluate("() => { dispatchEvent(new Event('pagehide')); resumeLookup(); }")
    assert await page.evaluate("offers") == 0
    assert "/offer" not in hands.requests
    _ = await page.reload()
    await page.locator("#talk").click()
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    assert hands.requests.count("/offer") == 1


async def test_quit_releases_the_paired_microphone_instead_of_retrying(browser: Opened, hands: Hands) -> None:
    await browser.context.add_init_script("""
        if (navigator.mediaDevices) {
            const ask = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            navigator.mediaDevices.getUserMedia = async (...args) => {
                const stream = await ask(...args);
                window.mic = stream.getAudioTracks()[0];
                return stream;
            };
        }
    """)
    page = await paired_button(browser, hands)
    await page.locator("#talk").click()
    await expect(page.locator("#talk")).to_have_text("Hold to talk")
    assert await page.evaluate("mic.readyState === 'live'")
    def reading() -> tuple[int, int]:
        return hands.requests.count("/brain"), len(events(hands.recorded, "brain.read"))

    # One initial answer and one request parked on that answer's version.
    await patiently(lambda: reading() == (2, 1), reading)
    await hands.quit()
    assert events(hands.recorded, "brain.read")[-1].facts["page_left"]
    assert hands.pairing.grant is None
    await expect(page.locator("#state")).to_contain_text("disconnected")
    assert await page.evaluate("mic.readyState === 'ended'")
    await page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    await expect(page.locator("#talk")).to_be_disabled()
    assert hands.gate.gate.listener == "desk"
    assert hands.requests.count("/offer") == 1

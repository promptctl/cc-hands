"""The phone's pages' fixtures, which more than one test module of the pages runs on: hands as its pages reach it, the installed
Google Chrome, and the pages a test opens, which fail the test for any error their own code made. tests/conftest.py registers this."""

import asyncio
import os
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pytest
from aiohttp import web
from conftest import consuming, spawned_on
from doorbell import Doorbell
from playwright.async_api import Browser, BrowserContext, ConsoleMessage, Page, async_playwright, expect
from playwright.async_api import Error as PlaywrightError
from served import no_session_detail
from test_brainpage import Brain
from test_conversationpage import a_log
from test_gallerypage import Desk, Listening, Own, Speaker, Voicing
from yarl import URL

from hands.clock import SYSTEM
from hands.sessions.audit import AuditLog, Entry, forwards
from hands.sessions.connect import host_port
from hands.sessions.home import Home
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.onloopback import on_loopback
from hands.sessions.summaries import Summaries
from hands.virtualclock import VirtualClock
from hands.voice.bearerroute import Handler
from hands.voice.floorcontrol import FloorControl, GatedAudio, GateWritten
from hands.voice.gallerypage import Gallery
from hands.voice.modelswitch import Switches
from hands.voice.pairing import Pairing
from hands.voice.phone import Phone
from hands.voice.phoneaddress import address_with_token, phone_token
from hands.voice.phonepage import phone_pages, phone_runner
from hands.voice.pinnedfile import Download, PinnedCache
from hands.voice.summaries import SummaryStore
from hands.voice.turnstop import Typed
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import HEY_HANDS, Word
from hands.voice.wifi import Wifi

# The deadline Playwright gives an `expect` of its own accord (`self._timeout or 5_000` in playwright/_impl/assertions.py),
# which no page test's wait has.
PLAYWRIGHTS_OWN_SECONDS = 5.0

# How long a page has to say what it shows as its test ends: a read of the page's own, for the report alone.
SHOWN_SECONDS = 1.0


def pytest_configure() -> None:
    """[LAW:single-enforcer] a page wait has no deadline of its own: pytest-timeout ends one that never ends
    (docs/testing.md), and what the pages showed is on the test's report beside it (`shown`). Playwright reads an
    `expect` timeout of 0 as none given and waits PLAYWRIGHTS_OWN_SECONDS, so `expect` is given the longest a timer in
    Playwright's Node.js can hold, 2**31 - 1 ms; a longer one fires at once. A context's own waits are given none as it
    is opened (`Opened.watching`)."""
    expect.set_options(timeout=2**31 - 1)


# What the way from hands to the page does to one of hands' answers, as it goes.
type Fault = Callable[[web.Response], None]

# A microphone Chrome makes up, granted without asking: the phone's call takes one, and no test has a person to allow it.
FAKE_MICROPHONE = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]

# What starts every line a page's own code says with console.error, set before any of the page's code runs: Chrome
# says its own lines, a failed fetch's among them, on the same console.
ERROR_MARK = "page error:"
MARKED = f"const said = console.error; console.error = (...args) => said({ERROR_MARK!r}, ...args);"


class Evaluating(Protocol):
    """A page as a test asks it what an expression comes to, which is unknown until the test narrows it: Playwright types
    the answer Any (docs/typechecking.md). A Page is one."""

    def evaluate(self, expression: str, arg: object = None) -> Awaitable[object]: ...


@dataclass
class Hands:
    """hands as its pages reach it: the routes it serves the phone, run as hands runs them, on a port of the test's own,
    and the fakes behind them."""

    origin: URL
    token: str
    pairing: Pairing
    phone: Phone
    brain: Brain
    typed: list[str]
    log: AuditLog
    voices: Voicing
    # The path of every request hands took, in the order it took them.
    requests: list[str]
    # What the way from hands to the page does to each of a path's next answers, in order, as a page once compiled a
    # runtime that reached it as other bytes than hands' file (promptctl-testing-c3u.sm9).
    faults: dict[str, list[Fault]]
    # Everything hands recorded, in the one record it keeps: the phone's entries, and the event of each page route that
    # records one.
    recorded: list[Entry]
    # The gate the phone moves, which a test moves as the desk's key or the pipeline would.
    gate: FloorControl
    # The pipeline's input, from the gate's first write on: each write and each frame, in order.
    received: asyncio.Queue[GateWritten | GatedAudio]
    # Rung by everything a test waits on: what hands records and types, and what the pipeline receives.
    bell: Doorbell
    quit: Callable[[], Awaitable[None]]

    async def until(self, check: Callable[[], bool]) -> None:
        """Until `check` holds of hands, looked at again as hands records, types or receives: one that never does is
        ended by the suite's timeout."""
        await self.bell.until(check)

    def address(self, path: str, **query: str) -> str:
        """`path` on this server, carrying the phone's token as `hands phone` prints it."""
        return address_with_token(str(self.origin.join(URL(path)).with_query(query)), self.token)


@pytest.fixture
def wake_models(request: pytest.FixtureRequest, models: Path, tmp_path: Path) -> WakeModels:
    """The models hands serves the wake word's page: the run's own, already fetched, unless a test parametrizes this with
    the download it wants, which then fetches into a directory that holds none."""
    download: Download | None = getattr(request, "param", None)
    return (
        WakeModels(models, SYSTEM)
        if download is None
        else WakeModels(tmp_path / "unfetched", SYSTEM, download=download)
    )


@pytest.fixture
def wake_word(request: pytest.FixtureRequest) -> Word:
    """The word the page hears: Hey Hands, the one hands ships, unless a test parametrizes this with another."""
    return getattr(request, "param", HEY_HANDS)


@pytest.fixture
async def hands(
    tmp_path: Path, wake_models: WakeModels, wake_word: Word, onnx_runtime: Path, request: pytest.FixtureRequest
) -> AsyncGenerator[Hands]:
    home = Home(tmp_path / "hands")
    token = phone_token(SYSTEM, home)
    bell, recorded = Doorbell(), list[Entry]()
    # Each entry kept for the test's asserts, and written to an audit log as hands writes its own, each at its time, for the
    # test's report: a log of the test's own, so the history the pages read from `home` holds only what the test wrote there.
    audited = tmp_path / "audit"
    log = AuditLog(audited, SYSTEM.wall)

    def recording(entry: Entry) -> None:
        recorded.append(entry)
        log.record(entry)

    record = bell.after(recording)
    gate = FloorControl(SYSTEM, lambda _: None)
    phone = Phone(
        SYSTEM, gate, audio_in_sample_rate=16000, audio_out_sample_rate=24000, record=record, speaking=lambda: False
    )
    brain, typed, voices = Brain(), list[str](), Voicing()

    async def typing(submission: Typed) -> None:
        typed.append(submission.text)
        bell.ring()

    gallery = Gallery(
        voices=voices,
        modes=Listening(),
        desk=Desk(),
        own=Own(),
        switches=Switches(Speaker(VirtualClock())),
        wake=wake_word,
    )
    # The environment hands was started in, as it stood: one a test changes after does not reach the page's writes.
    wifi = Wifi(SYSTEM, home.phone, 'connect.hands.test', addresses=lambda: [])
    pages = phone_pages(
        SYSTEM,
        HostRegistry(),
        spawned_on(SYSTEM),
        phone,
        brain,
        typing,
        SummaryStore(Summaries(home.summaries)),
        home.audit,
        token,
        record,
        dict(os.environ),
        gallery,
        wake_models,
        PinnedCache(onnx_runtime, SYSTEM),
        read_detail=no_session_detail, wifi=wifi,
    )
    requests = list[str]()

    @web.middleware
    async def taken(request: web.Request, handler: Handler) -> web.StreamResponse:
        requests.append(request.path)
        return await handler(request)

    faults = dict[str, list[Fault]]()

    @web.middleware
    async def crossing(request: web.Request, handler: Handler) -> web.StreamResponse:
        """The way from hands to the page, which does to an answer what `faults` holds next for its path."""
        response = await handler(request)
        if ways := faults.get(request.path):
            assert isinstance(response, web.Response)
            ways.pop(0)(response)
        return response

    pages.middlewares.extend([taken, crossing])
    received: asyncio.Queue[GateWritten | GatedAudio] = asyncio.Queue()

    async def kept(item: GateWritten | GatedAudio) -> None:
        await received.put(item)
        bell.ring()

    async with consuming(gate, kept):
        runner = phone_runner(pages)
        host, port = await on_loopback(runner)

        def quit_service() -> Awaitable[None]:
            return runner.cleanup()

        try:
            yield Hands(
                URL(f"http://{host_port(host, port)}/"),
                token,
                wifi.pairing,
                phone,
                brain,
                typed,
                a_log(home.audit),
                voices,
                requests,
                faults,
                recorded,
                gate,
                received,
                bell,
                quit_service,
            )
        finally:
            try:
                # Waits on every handler still running, as hands' server does as it stops (promptctl-phone-app-9d9y.hnz): a
                # fixture that opens pages takes `hands`, so they have closed by now and hold no read.
                await runner.cleanup()
            finally:
                # Everything hands recorded, its calls' ends among it, on the test's report beside what the pages showed,
                # however the server stopped: a wait the suite's timeout ends says where the test waited, and not what hands
                # did meanwhile, such as a wake it refused or a call that ended.
                lost = (
                    ["the log lost lines it could not encode or write: its errors say which"] if log.incomplete else []
                )
                request.node.add_report_section("teardown", "hands", "\n".join([*forwards(audited), *lost]))


@dataclass
class Opened:
    """The pages a test opened, and every error their own code made: an error it never caught, or one it said with
    console.error."""

    context: BrowserContext
    errors: list[str] = field(default_factory=list[str])

    @classmethod
    async def made(cls, chrome: Browser) -> "Opened":
        return await cls.watching(await chrome.new_context())

    @classmethod
    async def watching(cls, context: BrowserContext) -> "Opened":
        opened = cls(context)
        # No deadline of its own on a wait, a navigation or an action (pytest_configure).
        context.set_default_timeout(0)
        await opened.context.add_init_script(MARKED)
        # Every page the context opens, those a page's link opens among them.
        opened.context.on("page", opened._watched)
        return opened

    def _watched(self, page: Page) -> None:
        page.on("pageerror", lambda error: self.errors.append(f"{page.url}: uncaught {error}"))

        def said(message: ConsoleMessage) -> None:
            if message.text.startswith(ERROR_MARK):
                self.errors.append(f"{page.url}: console.error {message.text.removeprefix(ERROR_MARK)}")

        page.on("console", said)

    async def open(self, address: str) -> Page:
        page = await self.context.new_page()
        await page.goto(address)
        return page

    async def followed(self, page: Page, link: str) -> Page:
        """The page `page`'s link named `link` opens beside it."""
        async with page.expect_popup() as popup:
            await page.get_by_role("link", name=link).click()
        return await popup.value

    async def shown(self) -> str:
        """[LAW:nothing-unseen] what each open page shows, by its address: a wait that never ends is ended by the suite's
        timeout, whose report says where the test waited and not what the page showed. A page that cannot say, its own
        code wedged or its document gone, is said as such, never raised: the read is for the report, not the verdict."""
        said = list[str]()
        for page in self.context.pages:
            try:
                said.append(f"{page.url}\n{await page.locator('body').inner_text(timeout=SHOWN_SECONDS * 1000)}")
            except PlaywrightError as error:
                said.append(f"{page.url}\ncould not be read: {error.message}")
        return "\n\n".join(said)

    async def closed(self) -> list[str]:
        """Every error the pages made, once each is closed: [LAW:no-ambient-temporal-coupling] Playwright delivers a page's
        events before its close resolves, so none is still on its way."""
        for page in self.context.pages:
            await page.close()
        return self.errors


@pytest.fixture
async def chrome(hands: Hands) -> AsyncGenerator[Browser]:
    """The installed Google Chrome. [LAW:no-ambient-temporal-coupling] it takes `hands` so it ends first, its pages with
    it: a page still reading hands would hold hands' server open as it closes."""
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="chrome", args=FAKE_MICROPHONE)
        yield browser
        await browser.close()


@pytest.fixture
async def browser(chrome: Browser, request: pytest.FixtureRequest) -> AsyncGenerator[Opened]:
    """The pages a test opens, checked once it is over, passed or failed: a page error fails it."""
    opened = await Opened.made(chrome)
    yield opened
    request.node.add_report_section("teardown", "pages", await opened.shown())
    assert await opened.closed() == []


@pytest.fixture
async def keeping_browser(hands: Hands, tmp_path: Path, request: pytest.FixtureRequest) -> AsyncGenerator[Opened]:
    """As `browser`, with a profile on disk, as a phone's browser has: a throwaway profile keeps its cache in memory, which
    holds no file of 15 MB. It takes `hands` so it ends first, as `chrome` does."""
    async with async_playwright() as playwright:
        opened = await Opened.watching(
            await playwright.chromium.launch_persistent_context(
                tmp_path / "profile", channel="chrome", args=FAKE_MICROPHONE
            )
        )
        yield opened
        request.node.add_report_section("teardown", "pages", await opened.shown())
        errors = await opened.closed()
        await opened.context.close()
    assert errors == []

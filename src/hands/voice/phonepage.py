"""The phone's app: served over HTTPS to the LAN and the tailnet, where a phone's browser opens it and calls hands, and
sees what the brain is doing and stops it (`hands.voice.brainpage`); and the conversation page and the backlog page beside it
(`hands.voice.conversationpage`, `hands.voice.backlogpage`), each served at its own path.

The app is one document, `app.html`, that holds the call and mounts the app's views under it, so no move between views is a
move of the call (design-docs/phone-sessions/design.md, "The one app"). `ROW` says which views there are.

Where it is reached, and the certificate and key it is reached with, are `hands.voice.phoneaddress`'s.

The page is open to anyone who can reach the port; a call is not. The page sends the phone's token with its offer, and
an offer without it is refused.
"""

import asyncio
import datetime
import errno
import html
import json
import ssl
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Never, Protocol

from aiohttp import web
from aiortc import RTCSessionDescription

from hands.clock import Clock
from hands.sessions.audit import Record
from hands.sessions.backlog import Lit
from hands.sessions.bound import PortBusy, bound
from hands.sessions.child import Children
from hands.sessions.home import Home
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.overview import Overview, ReadDetail, overview, session_ref
from hands.sessions.payload import Rejected
from hands.sessions.wide import Begun, annotate, begun, continuing, fail, unit
from hands.voice.backlogpage import backlog_routes
from hands.voice.bearerroute import PAIRING, REFUSED, Handler, bearer_only, paired, refusal
from hands.voice.brainpage import Watched, brain_routes
from hands.voice.conversationpage import Conversation, conversation_routes
from hands.voice.gallerypage import Gallery, gallery_routes
from hands.voice.longpoll import STOPPING, page_left, version_of, waited
from hands.voice.pagescript import script_route
from hands.voice.pairing import Grant
from hands.voice.phone import PAGE_RATES, Asked, CallDeclined, CallRefused, Offer, Phone, call_ended
from hands.voice.phoneaddress import PHONE_HOST, Tailnet, Untailed, own_certificate, server_context
from hands.voice.phonewake import wake_routes
from hands.voice.pinnedfile import PinnedCache
from hands.voice.playerpage import PlayerControls
from hands.voice.summaries import SummaryStore
from hands.voice.turnstop import Typed
from hands.voice.wakemodels import WakeModels
from hands.voice.wifi import Wifi
from hands.voice.wifi import routes as wifi_routes

WIFI = web.AppKey("wifi", Wifi)


@dataclass(frozen=True)
class InApp:
    """A view of the app: shown in the app's document at `path`, mounted from `views/<view>.js`."""

    label: str
    path: str
    view: str


@dataclass(frozen=True)
class InTab:
    """A page served at its own `path`, opened from the app in a tab of its own."""

    label: str
    path: str


# [LAW:one-source-of-truth] the row of views, in the order it is drawn: the one place that says which views there are, what
# the row draws, which paths are answered with the app's document and which view scripts hands serves. A page's move into
# the app is its entry becoming an `InApp`.
ROW: tuple[InApp | InTab, ...] = (
    InApp("Call", "/", "call"),
    InTab("Conversation", "/conversation"),
    InApp("Sessions", "/sessions", "sessions"),
    InTab("Voices and options", "/gallery"),
)
APP_PATHS = tuple(entry.path for entry in ROW if isinstance(entry, InApp))
# The app's shared requests, router, call and microphone worklet, hero's shape, and views.
APP_SCRIPTS = (
    "hands.js",
    "app.js",
    "call.js",
    "microphone-worklet.js",
    "hero.js",
    *(f"views/{entry.view}.js" for entry in ROW if isinstance(entry, InApp)),
)

_ROW_MARKER = "<!--row-->"

# How often the page asks Tailscale for the tailnet's certificate again: Tailscale renews one a month before its 90
# days are out, so a day is far inside the time a renewed one has before the old one ends.
RENEW_SECONDS = 24 * 60 * 60.0
# How soon Tailscale is asked again once it has given no certificate and none is served: it is still starting at login,
# and connects within a minute or so. Each refusal after backs off exponentially, up to RENEW_SECONDS.
ASK_AGAIN_SECONDS = 60.0


def parse_offer(body: object) -> Offer:
    """A page's offer as hands takes it; raises Rejected naming what is wrong with it."""
    match body:
        case {"sdp": str(sdp), "type": "offer", "rate": int(rate), "page": str(page), "claim": str(claim)} if (
            rate in PAGE_RATES and page and claim in ("take", "resume")
        ):
            device = body.get("device", page)
            if not isinstance(device, str) or not device.strip() or ("device" in body and len(device) > 128):
                raise Rejected("an offer's device must be a nonempty identifier of at most 128 characters")
            synthesis = body.get("synthesis", "hub")
            if synthesis not in ("client", "hub"):
                raise Rejected("an offer's synthesis must be client or hub")
            recognition = body.get("recognition", "hub")
            if recognition not in ("client", "hub"):
                raise Rejected("an offer's recognition must be client or hub")
            retires = body.get("playback") == "retirable"
            resume_from = body.get("resume_from")
            if resume_from is not None and (not isinstance(resume_from, str) or not resume_from.strip()):
                raise Rejected("an offer's resume_from must name its previous call")
            return Offer(
                sdp, "offer", rate, Asked(page, claim, device if "device" in body else None,
                    synthesis == "client" or retires, recognition == "client", retires, body.get("gesture") == "arm", body.get("readback") == "pcm"),
                resume_from,
            )
        case _:
            raise Rejected(
                f"an offer is {{sdp, type: offer, rate: a whole number from {PAGE_RATES.start} to {PAGE_RATES.stop - 1}, page, claim: take or resume}}"
            )


def app_page() -> str:
    """The app's one document, with the row of views drawn into it as `ROW` says."""
    document = resources.files("hands.voice").joinpath("app.html").read_text()
    before, marker, after = document.partition(_ROW_MARKER)
    if not marker:
        raise LookupError(f"app.html has no {_ROW_MARKER} to draw the row of views at")
    links = "".join(
        f'<a href="{entry.path}" data-view="{entry.view}">{html.escape(entry.label)}</a>'
        if isinstance(entry, InApp)
        else f'<a href="{entry.path}" target="_blank" rel="noopener">{html.escape(entry.label)}</a>'
        for entry in ROW
    )
    return f"{before}{links}{after}"


class Calls(Protocol):
    def stop(self) -> Awaitable[None]: ...
    def answer(
        self, offer: Offer, remote: str, began: Begun, *, grant: Grant | None = None,
    ) -> Awaitable[RTCSessionDescription | CallDeclined]: ...

    def disconnect(self, grant: Grant) -> Awaitable[None]: ...


def phone_routes(clock: Clock, phone: Calls, token: str, record: Record) -> list[web.RouteDef]:
    """The app at every path of its views, the scripts it is made of, and the one route that takes its calls."""
    page = app_page()

    async def shown(_request: web.Request) -> web.Response:
        return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def offered(request: web.Request) -> web.Response:
        remote = request.remote or "unknown"
        began = begun(clock)
        if (refused := refusal(request, token)) is not None:
            call_ended(record, began, remote, None, CallRefused(REFUSED))
            return refused
        grant = paired(request)
        try:
            offer = parse_offer(await request.json())
        except (Rejected, json.JSONDecodeError) as error:
            call_ended(record, began, remote, None, CallRefused(str(error)))
            return web.Response(status=400, text=str(error))
        except BaseException as error:
            # The body could not be read at all, or the request went as it was.
            call_ended(record, began, remote, None, error)
            raise
        result = await phone.answer(offer, remote, began, grant=grant)
        if (denied := refusal(request, token)) is not None:
            return denied
        match result:
            case CallDeclined(reason="replaced"):
                return web.Response(status=409, text="A newer call took the phone. Press Connect to call from this page.")
            case CallDeclined(reason="unavailable"):
                return web.Response(status=503, text="The call ended before it could connect.")
            case CallDeclined() if grant:
                return web.Response(status=409, text="Close the call on the other page before connecting here.")
            case CallDeclined():
                return web.Response(status=409, text="Another page has hands' phone. Press Connect to take it here.")
            case answer:
                return web.json_response(
                    {"sdp": answer.sdp, "type": answer.type, "call": offer.asked.on_call(began).call,
                     **({"readback": "pcm"} if offer.asked.drains else {}),
                     **({"gesture": "arm"} if offer.asked.arms else {}),
                     **({"recognition": "client"} if offer.asked.recognizes else {}),
                     **({"playback": "retirable"} if offer.asked.retires else {})}
                )

    return [
        *(web.get(path, shown) for path in APP_PATHS),
        *(script_route(name) for name in APP_SCRIPTS),
        web.post("/offer", offered),
    ]


def sessions_route(clock: Clock, hosts: HostRegistry, token: str, record: Record) -> web.RouteDef:
    previous: int | None = None
    cached: tuple[str, Overview] | None = None

    async def look() -> tuple[str, Overview]:
        nonlocal previous, cached
        if previous != hosts.revision or cached is None:
            shown = overview(hosts.snapshot(), include_quiet=True)
            cached = version_of(shown), shown
            previous = hosts.revision
        return cached

    read: Callable[[], Awaitable[tuple[str, Overview]]] = look

    async def listed(request: web.Request) -> web.Response:
        return web.json_response(await waited(clock, read, request.query.get("seen"), lambda: page_left(request)))

    handler: Handler = listed
    return web.get("/sessions/list", bearer_only(clock, "sessions.list", record, token)(handler))


def detail_route(clock: Clock, read: ReadDetail, token: str, record: Record) -> web.RouteDef:
    async def selected(request: web.Request) -> web.Response:
        try:
            ref = session_ref(request.query.get("host", ""), request.query.get("session_id", ""))
        except Rejected as error:
            fail(str(error))
            return web.Response(status=400, text=str(error))
        detail = await read(ref)
        annotate(host=ref["host"], session=ref["session_id"], outcome=str(detail["kind"]))
        return web.json_response(detail, headers={"Cache-Control": "no-store"})

    handler: Handler = selected
    return web.get("/sessions/detail", bearer_only(clock, "sessions.detail", record, token)(handler))


def phone_pages(
    clock: Clock,
    hosts: HostRegistry,
    children: Children,
    phone: Phone,
    brain: Watched,
    typed: Callable[[Typed], Awaitable[None]],
    store: SummaryStore,
    audit: Path,
    token: str,
    record: Record,
    environment: Mapping[str, str],
    gallery: Gallery,
    models: WakeModels,
    runtime: PinnedCache,
    *,
    read_detail: ReadDetail,
    wifi: Wifi | None = None,
    mini: PlayerControls | None = None,
) -> web.Application:
    """Every page the phone opens, under the phone's `token`. The phone's page reads and stops `brain`. The conversation
    page reads the audit log at `audit` and hands `typed` what is typed into it; the backlog page reads its summaries
    from `store` and runs its writes through `children` in `environment`, the one hands was started in; the gallery page sets hands'
    voices, listening mode, modality, and model through `gallery`; the wake word page's detector runs the word `gallery` names, on the
    models `models` fetches and the runtime `runtime` serves (`hands.voice.phonewake`).

    [LAW:one-source-of-truth] the one composition of the phone's routes: hands serves it, and so do the tests of the phone's
    route and of the pages in a browser.
    """
    app = web.Application()
    calls: Calls = phone
    stopping = app[STOPPING] = asyncio.Event()

    async def shutdown(_app: web.Application) -> None:
        # [LAW:no-ambient-temporal-coupling] aiohttp drains long polls after
        # shutdown. A full poll can outlast the service's entire quit allowance.
        stopping.set()
        if wifi is not None:
            wifi.stop()
        await calls.stop()

    app.on_shutdown.append(shutdown)
    if wifi is not None:
        app[WIFI] = wifi
        app[PAIRING] = wifi.pairing
        _ = app.add_routes(wifi_routes(wifi, token, record, calls.disconnect))
        if mini is not None and wifi.started is not None:
            _ = app.add_routes(mini.routes(clock, token, record, wifi.started))
    app.add_routes([sessions_route(clock, hosts, token, record), detail_route(clock, read_detail, token, record)])
    app.add_routes(phone_routes(clock, phone, token, record))
    app.add_routes(brain_routes(clock, brain, token, record))
    app.add_routes(conversation_routes(clock, Conversation(audit), typed, token, record, phone.call_for))
    app.add_routes(backlog_routes(Lit(children, environment), store, token, record))
    app.add_routes(gallery_routes(clock, gallery, token, record))
    app.add_routes(wake_routes(clock, gallery.wake, models, runtime, token, record))
    return app


def phone_runner(pages: web.Application) -> web.AppRunner:
    """The runner of `pages`: [LAW:one-source-of-truth] the one statement of how hands answers a page that hangs up.

    [LAW:no-ambient-temporal-coupling] a page that gives up on an answer does not cancel the work it asked for: a
    `/wake/settings` the page stopped waiting on goes on fetching the models, so the page's next ask finds them kept, and
    a read held for a page that has gone ends there through longpoll's `page_left`.
    """
    return web.AppRunner(pages, access_log=None, handler_cancellation=False)


async def serve_phone(
    clock: Clock,
    pages: web.Application,
    home: Home,
    asked: Callable[[], Awaitable[Tailnet | Untailed]],
    record: Record,
    *,
    listening: Callable[[], None] | None = None,
) -> Never:
    """Serve `pages` on every address this machine has, until cancelled; under the tailnet's name, with the certificate
    Tailscale gives `asked`, asked for again when `_Served` says.

    [LAW:nothing-unseen] Binding the listener and obtaining a tailnet name are separate outcomes.
    Voice and local addresses are available while Tailscale answers.
    """
    runner = phone_runner(pages)
    await runner.setup()
    try:
        with unit("phone.served", record, begun(clock)):
            served = _Served(own_certificate(clock, home))
            if wifi := pages.get(WIFI):
                wifi.served = served.tailnet
            # Every request the site takes is work for no unit open here: the server's tasks copy the context it is
            # started in, and `phone.served` ends as the page comes up.
            with continuing(None):
                await _site(runner, served.context, home.phone_port)
            # The port the page was bound on, which a phone's address names.
            [(_host, port)] = bound(runner)
            annotate(port=port)
            if listening is not None:
                listening()
        # No renewal is part of whatever unit is open where the page is served.
        with continuing(None):
            while True:
                with unit("phone.tailnet", record, begun(clock)):
                    try:
                        answer = await asked()
                    except OSError as error:
                        answer = Untailed(str(error))
                    wait = served.answered(answer)
                await clock.sleep(wait)
    finally:
        await runner.cleanup()


class _Served:
    """The certificate a phone's handshake is answered with: hands' own, and the tailnet's under its name once Tailscale
    has issued one.

    [LAW:one-source-of-truth] the one holder of the tailnet chain served, and its one writer: the handshake reads it, and
    an answer of Tailscale's replaces it whole with a context that has already loaded, so the name and the chain served
    never part.
    """

    def __init__(self, own: tuple[Path, Path]) -> None:
        self.context = server_context(*own)
        self._tailnet: Tailnet | None = None
        # The wait after the next refusal with nothing served: exponential backoff, up to a day.
        self._backoff = ASK_AGAIN_SECONDS
        self.context.sni_callback = self._chosen  # (typeshed types the callback for SSLSocket alone)

    def tailnet(self) -> Tailnet | None:
        return self._tailnet

    def answered(self, answer: Tailnet | Untailed) -> float:
        """Serve what Tailscale answered: a chain it issued replaces the one served, and a failed renewal keeps it. The seconds
        until it is asked again: a day while a chain is served, and while none is, exponential backoff from ASK_AGAIN_SECONDS.

        [LAW:nothing-unseen] said on the unit open here: failed in Tailscale's words when it refused, the tailnet name
        served and when its certificate ends, if one is, and when Tailscale is asked again.
        """
        match answer:
            case Tailnet():
                self._tailnet = answer
            case Untailed(reason=reason, disconnected=disconnected):
                # A failed renewal leaves the last certificate usable. A stopped tailnet has no route.
                if disconnected:
                    self._tailnet = None
                fail(reason)
        match self._tailnet:
            case Tailnet(name=name, not_after=ends):
                annotate(tailnet=name, tailnet_not_after=ends)
                wait, self._backoff = RENEW_SECONDS, ASK_AGAIN_SECONDS
            case None:
                wait, self._backoff = self._backoff, min(self._backoff * 2, RENEW_SECONDS)
        annotate(asked_again_in=datetime.timedelta(seconds=wait))
        return wait

    def _chosen(self, connection: ssl.SSLObject, server_name: str | None, _context: ssl.SSLContext) -> None:
        # [LAW:single-enforcer] the one place a name picks its certificate: the name the phone asked for.
        match self._tailnet:
            case Tailnet(name=name, context=context) if server_name == name:
                connection.context = context
            case _:
                connection.context = self.context


async def _site(runner: web.AppRunner, context: ssl.SSLContext, phone_port: int) -> None:
    try:
        await web.TCPSite(runner, PHONE_HOST, phone_port, ssl_context=context).start()
    except OSError as error:
        message = f"cannot serve the phone's page on port {phone_port}: {error}"
        if error.errno == errno.EADDRINUSE:
            raise PortBusy(message) from error
        raise RuntimeError(message) from error

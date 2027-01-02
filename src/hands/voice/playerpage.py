"""The running Mac voice service's view of the Mini Player and the controls that change it."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Protocol, get_args

from aiohttp import web

from hands.clock import Clock
from hands.sessions.audit import Record
from hands.sessions.payload import Payload, Rejected, one_of
from hands.sessions.wide import annotate, fail
from hands.voice.bearerroute import Body, Handler, bearer_only
from hands.voice.longpoll import page_left, version_of, waited
from hands.voice.miniplayer import Choice, MiniPlayer

PATH = "/mini-player"
VERSION = "Hands-View"
CHOICES: tuple[Choice, ...] = get_args(Choice)


class Audio(Protocol):
    @property
    def mic_muted(self) -> bool: ...
    @property
    def output_muted(self) -> bool: ...
    @property
    def mic_available(self) -> bool: ...
    @property
    def output_available(self) -> bool: ...
    def mute_mic(self, muted: bool) -> None: ...
    def mute_output(self, muted: bool) -> None: ...


@dataclass(frozen=True)
class PlayerControls:
    player: MiniPlayer
    audio: Audio

    def choose(self, action: str) -> None:
        match action:
            case "mic":
                self.audio.mute_mic(not self.audio.mic_muted)
            case "output":
                self.audio.mute_output(not self.audio.output_muted)
            case _:
                self.player.choose(one_of(action, CHOICES, "Choose"))

    def routes(self, clock: Clock, token: str, record: Record, started: str) -> list[web.RouteDef]:
        async def look() -> tuple[str, dict[str, object]]:
            # [LAW:one-source-of-truth] Report the applied mute even when a device goes away.
            shown: dict[str, object] = {
                **self.player.view(), "mic": self.audio.mic_muted, "output": self.audio.output_muted,
                "mic_available": self.audio.mic_available, "output_available": self.audio.output_available,
            }
            return version_of(shown), shown

        snapshot: Callable[[], Awaitable[tuple[str, dict[str, object]]]] = look

        async def respond(request: web.Request) -> web.Response:
            if request.remote != "127.0.0.1":
                return web.Response(status=403)
            if request.headers.get("Hands-Run") != started:
                return web.Response(status=409)
            if request.method == "POST":
                body: Body = request
                try:
                    action = Payload.parse(await body.read()).text("action")
                    self.choose(action)
                except Rejected as error:
                    fail("unknown Mini Player action")
                    return web.Response(status=400, text=str(error))
                annotate(action=action)
                version, shown = await look()
            else:
                read = await waited(clock, snapshot, request.query.get("seen"), partial(page_left, request))
                version, shown = read["seen"], read["shown"]
            return web.json_response(shown, headers={VERSION: version, "Cache-Control": "no-store"})

        handler: Handler = respond
        return [
            web.get(PATH, bearer_only(clock, "player.read", record, token, local=True)(handler)),
            web.post(PATH, bearer_only(clock, "player.change", record, token, local=True)(handler)),
        ]

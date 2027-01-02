"""hands' tools as a test reads them: every act there is, and the tools a voice turn serves the brain."""

from collections.abc import Callable, Sequence
from dataclasses import replace

from fakechildren import FakeChildren
from fakeprocesses import processes
from faketerminals import FakeTerminals
from fixtures.fakemachine import UNMANAGED

from hands.brain import pinned
from hands.brain.usage import Usage
from hands.core.session import SessionId
from hands.daemon.config import Config, OwnModel, SampleLines, Settings
from hands.sessions.home import Home
from hands.sessions.hostreport import HostName
from hands.sessions.overview import ReadDetail, ReadHosts, SessionRef
from hands.sessions.registry import Sessions
from hands.sessions.summaries import Summaries
from hands.spotify import Catalogue, Missing
from hands.voice.braindoor import BrainDoor, ServedTool
from hands.voice.directed import ActionTools
from hands.voice.floorcontrol import FloorControl
from hands.voice.library import Library
from hands.voice.listening import ListeningModes
from hands.voice.miniplayer import MiniPlayer
from hands.voice.narrator import HeldSummaries
from hands.voice.player import Player
from hands.voice.selection import Selection
from hands.voice.summaries import SummaryStore
from hands.voice.tool import Answer, Tool
from hands.voice.tools import acts, usage_tool
from hands.voice.voicechoice import DEFAULT
from hands.voice.voices import Voices
from hands.voice.wakeword import HEY_HANDS

DESK = HostName("desk")


async def no_session_detail(ref: SessionRef) -> dict[str, object]:
    return {"ref": ref, "kind": "absent", "text": "This session is unavailable on this host."}


def every_act(
    sessions: Sessions,
    home: Home,
    hosts: ReadHosts = tuple,
    read_detail: ReadDetail = no_session_detail,
    current_selection: Callable[[], Selection | None] = lambda: None,
    *,
    held_summaries: HeldSummaries | None = None,
    children: FakeChildren | None = None,
    local_sessions: bool = True,
    local_host: HostName = DESK,
    directed: ActionTools | None = None,
    player: Player | None = None,
    mini: MiniPlayer | None = None,
) -> list[Tool[Answer]]:
    """Every act a voice turn is served, as the daemon builds them, on `home` and with no Spotify credentials."""
    settings = Settings(None, Config())
    given = acts(
        sessions, hosts, read_detail, current_selection, FakeTerminals(), processes(), children or FakeChildren(sessions.clock), SummaryStore(Summaries(home.root / "summaries.db")), home, held_summaries or HeldSummaries(), FloorControl(sessions.clock, lambda _entry: None).switch, ListeningModes("off") if local_sessions else None, lambda: None, HEY_HANDS, OwnModel(home, pinned.PIN, UNMANAGED, {}, settings),
        Voices(home, player or Player(lambda _entry: None), lambda _voice: sessions.clock.sleep(0), Library(sessions.clock, lambda: []), DEFAULT, SampleLines(home, settings)), Catalogue(Missing("no credentials in tests"), sessions.clock), {"TMUX_TMPDIR": str(home.root)},
        lambda _entry: None, directed, local_host=local_host, local_sessions=local_sessions, mini=mini,
    )  # fmt: skip
    return [*given, usage_tool(Usage(lambda: SessionId("brain")))]


def served_tools(turn: BrainDoor, acts: Sequence[Tool[Answer]]) -> dict[str, ServedTool]:
    """Some of the acts as the voice turn serves the brain them, and the voice's own tools, by name: the turn's parts for
    the acts given, since a part for an act not served is refused."""
    names = {act.name for act in acts}
    narrowed = replace(turn, parts={name: part for name, part in turn.parts.items() if name in names})
    return {served.tool.name: served for served in narrowed.serve(acts)}

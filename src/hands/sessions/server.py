"""The unix socket the shims post to, and the loopback route Claude Code posts the text it displays to."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from aiohttp import web

from hands.core import loopback
from hands.core.events import Prompted, Stopped
from hands.core.session import Membership, RequestId
from hands.sessions.audit import Record
from hands.sessions.home import Home
from hands.sessions.hooks import PermissionHook, hook_output, name_output, parse_display, parse_hook
from hands.sessions.names import Due, Finished, NameGiven, NameUnread, NameWithheld, Naming
from hands.sessions.onloopback import on_loopback
from hands.sessions.payload import Rejected
from hands.sessions.reader import Reader
from hands.sessions.registry import Sessions
from hands.sessions.transcript import session_name
from hands.sessions.wide import annotate, begun, fail, unit

# The body Claude Code posted with a hook, read once the hook's event is open, so a hook cancelled as it posts is one.
type Posted = Callable[[], Awaitable[bytes]]
# A hook's whole answer, from the body Claude Code posted to the response it reads.
type HookAnswers = Callable[[Posted], Awaitable[web.Response]]


def hook_answers(
    home: Home, sessions: Sessions, names: Naming, record: Record, reader: Reader, undelivered: Callable[[], str | None]
) -> HookAnswers:
    """How each hook posted to the home's socket is answered, with no socket bound: what `serve_hooks` serves.

    A finished turn has its session's name judged again, and a prompt is answered with the name decided since the last.
    Each is applied to the model by `reader` (Reader.hooked), and answered here. While `undelivered` says why what is
    posted here goes no further, a hook answered with nothing for Claude Code to read is answered 503 with why, which
    the shim prints in the session.
    """

    async def hook(posted: Posted) -> web.Response:
        # [LAW:nothing-unseen] one event for each hook posted, held open as long as the hook holds its session: the
        # event's duration is how long Claude Code waited on hands, and its facts say which branch it was answered by.
        with unit("hook", record, begun(sessions.clock)):
            return await answer(await posted())

    def unanswered() -> web.Response:
        match undelivered():
            case None:
                return web.Response(status=204)
            case why:
                # [LAW:dataflow-not-control-flow] applied all the same: the host's registry holds it, and the hub reads
                # it in the next snapshot once it is reached again.
                annotate(undelivered=why)
                return web.Response(status=503, text=why)

    async def answer(body: bytes) -> web.Response:
        try:
            said = parse_hook(
                body, home=home, at=sessions.now(), heard=sessions.stamp(), request=RequestId(sessions.clock.uuid())
            )
        except Rejected as error:
            # The shim prints this reply, so the session that sent the hook shows why.
            fail(f"rejected hook: {error}")
            return web.Response(status=400, text=str(error))
        annotate(hook=said.name, session=said.session)
        if isinstance(said, PermissionHook):
            # The one hook answered: the response body is the answer Claude Code reads. Held as it arrives, before any
            # read of Claude Code through now (Reader.asked).
            reply = await sessions.waited(said.asked, reader.asked(said))
            annotate(reply=reply)
            output = hook_output(reply)
            return unanswered() if output is None else web.json_response(output)
        held = await reader.hooked(said)
        match said.happened:
            case Stopped() as stopped:
                annotate(stop=held)
                match (stopped.closing, sessions.membership(stopped.session)):
                    case (str() as closing, Membership() as membership):
                        names.finished(Finished(membership, closing))
                    case _:
                        # A turn that closed on no reply has nothing to name it by, and a session that never joined
                        # has no transcript to read its name from; either keeps the name it has.
                        pass
                return unanswered()
            case Prompted() as prompted:
                # [LAW:no-ambient-temporal-coupling] a hook is the only way to hand Claude Code a title, and a prompt
                # the soonest one after a name is decided: the name waits here for it.
                match (names.due(prompted.session), sessions.membership(prompted.session)):
                    case (None, _):
                        annotate(name=None)
                        return unanswered()
                    case (Due() as due, Membership(transcript=transcript)):
                        try:
                            held = await asyncio.to_thread(session_name, transcript)
                        except Rejected as error:
                            # [LAW:no-silent-failure] a title hands cannot read may be one the user set: the name is
                            # not given over it, and the event says why.
                            annotate(name=NameUnread(due.name, due.against))
                            fail(
                                f"cannot read the name of session {prompted.session} from {transcript}, so {due.name!r} is not given: {error}"
                            )
                            return unanswered()
                        if held != due.against:
                            # The latest name set wins: one set since this was decided is newer than the decision.
                            annotate(name=NameWithheld(due.name, due.against, held))
                            return unanswered()
                        annotate(name=NameGiven(due.name))
                        return web.json_response(name_output(due.name))
                    case (Due(), None):
                        # Unreachable while a name is only decided for a session whose Stop found it joined.
                        raise AssertionError(f"a name is due for session {prompted.session}, which never joined")
            case _:
                return unanswered()

    return hook


async def serve_hooks(home: Home, sessions: Sessions, answers: HookAnswers) -> web.AppRunner:
    """Listen on the home's socket, answering each hook posted as `answers` does, until the returned runner is cleaned
    up."""

    async def hook(request: web.Request) -> web.Response:
        return await answers(request.read)

    app = web.Application()
    app.router.add_post("/hook", hook)

    async def let_go(_app: web.Application) -> None:
        sessions.release_waiting()

    # Cleanup waits for every handler to return, and a permission hook would wait out its day; runs before that wait.
    app.on_shutdown.append(let_go)
    # A hook Claude Code killed closes its connection; cancelling the handler lets go of its wait,
    # so a reply decided afterwards is logged as unheard instead of as delivered.
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
    await runner.setup()
    claim_socket(home.socket)
    await web.UnixSite(runner, str(home.socket)).start()
    return runner


async def serve_display(sessions: Sessions, port: int, path: str, record: Record) -> web.AppRunner:
    """Listen on loopback's `port` for MessageDisplay alone, until the returned runner is cleaned up.

    Raises RuntimeError when the port is taken: a daemon that cannot hear what Claude writes does not start as though it
    could, and the plugin's hooks name this port alone.
    """

    async def displayed(request: web.Request) -> web.Response:
        # One event for each post, as each hook on the socket is: this route takes MessageDisplay alone.
        with unit("hook", record, begun(sessions.clock)):
            try:
                said = parse_display(await request.read(), at=sessions.now())
            except Rejected as error:
                # Claude Code logs a hook's failure in its debug log; the event says what was refused, and why.
                fail(f"rejected display: {error}")
                return web.Response(status=400, text=str(error))
            annotate(hook="MessageDisplay", session=said.session)
            await sessions.apply(said)
            return web.Response(status=204)

    app = web.Application()
    app.router.add_post(path, displayed)
    runner = web.AppRunner(app, access_log=None)
    try:
        await on_loopback(runner, port)
    except OSError as error:
        raise RuntimeError(
            f"cannot listen for the text Claude Code displays on {loopback.HOST}:{port}: {error}"
        ) from error
    return runner


def claim_socket(path: Path) -> None:
    """Clear a socket an earlier daemon left in the home, so this one can listen there.

    [LAW:single-enforcer] the daemon holds the home's lock before it listens (hands.daemon.cli.hold), so any socket here
    is an earlier run's, never a live daemon's.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)

"""What the phone's page needs to hear the wake word on the phone (design-docs/phone-wake-word/design.md): the Mac's own
wake word models and the runtime that runs them in a browser, served by hands, and the scripts that run them.

The models are the Mac's: the same three openWakeWord files `hands.voice.wake` runs, the word's phrase and the threshold
it is held to, so the phrase that wakes the phone is the phrase that wakes the desk. The runtime is `hands.voice.ortweb`'s.
The page and the worker that runs the models ask nothing of any site but hands.
"""

import base64

from aiohttp import web

from hands.clock import Clock
from hands.sessions.audit import Record
from hands.sessions.wide import annotate, begun, fail, unit
from hands.voice import ortweb
from hands.voice.bearerroute import bearer_only
from hands.voice.clips import PRE_ROLL_SECONDS
from hands.voice.ortweb import BUILD, Build, File
from hands.voice.pagescript import script_route
from hands.voice.pinnedfile import Contents, PinnedCache, Unserved
from hands.voice.wakemodels import ROLES, Role, WakeModels
from hands.voice.wakeword import THRESHOLD, Word

# The scripts the page runs the detector with.
SCRIPTS = ("wakestream.js", "detector.js", "detector-worker.js")

# A file named by its version is the same file for as long as that version is what hands serves.
KEPT_A_YEAR = "public, max-age=31536000, immutable"

# The three models, each by the role it plays: the word's is one role whichever word it is, so no path the user chose is in
# a URL.
MODEL_PREFIX = "/wake/models/"
# What a model is served as: bytes the page reads whole.
MODEL_TYPE = "application/octet-stream"


def file_response(contents: Contents, content_type: str, cache_control: str) -> web.Response:
    """A file's contents as the body of a response, with the sha-256 they were sent as (Repr-Digest, RFC 9530), which the
    page holds them to (hands.js, `askedForBytes`): so what the page runs is what hands sent. That they are what hands should
    send is the caller's: the runtime's and openWakeWord's are a `Kept`, which holds only its pin's bytes, and a word the
    user trained is their own file.

    [LAW:single-enforcer] the one place a file the detector runs, the runtime or a model, is given its digest; the
    detector's own scripts are the page's (`script_route`), and carry none. There are no range or conditional replies: the
    runtime is kept a year unasked, and the models are kept by no browser."""
    # [LAW:nothing-unseen] what hands sent, to set beside what the page says arrived.
    annotate(bytes=len(contents.data), sha256=contents.digest)
    digest = base64.b64encode(bytes.fromhex(contents.digest)).decode()
    return web.Response(
        body=contents.data,
        content_type=content_type,
        headers={"Cache-Control": cache_control, "Repr-Digest": f"sha-256=:{digest}:"},
    )


def unavailable(error: Unserved) -> web.Response:
    """What cannot be had, said to the page that asked for it in hands' words, and recorded as the unit's failure.

    [LAW:one-source-of-truth] whether asking again may change it is hands' to say, and a page reads it as the status alone
    (hands.js, `transient`): a 503 is a transient failure, and a 500 one that would fail the same way again."""
    fail(str(error))
    annotate(transient=error.transient)
    return web.Response(status=503 if error.transient else 500, text=str(error))


def wake_routes(
    clock: Clock,
    word: Word,
    models: WakeModels,
    runtime: PinnedCache,
    token: str,
    record: Record,
    build: Build = BUILD,
) -> list[web.RouteDef]:
    """The detector's scripts and the runtime it runs on, `build`'s files kept in `runtime`, open as the phone's page is; and
    the word's settings and its models, under the phone's `token`, because the phone's own models are the user's.

    [LAW:one-source-of-truth] the word is the one `phone_pages` is given for the gallery, so the phrase the page is told
    and the phrase the gallery shows are one.
    """

    def ran(file: File) -> web.RouteDef:
        async def serve(_request: web.Request) -> web.StreamResponse:
            with unit("phone.wake.runtime", record, begun(clock)):
                try:
                    kept = await runtime.path(file.pin)
                except Unserved as error:
                    return unavailable(error)
                # [LAW:nothing-unseen] a request that made hands fetch the file, or write over one with other bytes, says so.
                annotate(file=file.pin.name, source=kept.how)
                return file_response(kept.contents, file.content_type, KEPT_A_YEAR)

        return web.get(f"{ortweb.PREFIX}{file.pin.name}", serve)

    @bearer_only(clock, "phone.wake.settings", record, token)
    async def settings(_request: web.Request) -> web.StreamResponse:
        try:
            ensured = await models.ensured(word)
        except Unserved as error:
            return unavailable(error)
        annotate(phrase=word.phrase, **ensured.facts())
        # No-store, as the models are: the phone runs the word the Mac names now, never the one a browser kept.
        return web.json_response(
            {
                "phrase": word.phrase,
                "threshold": THRESHOLD,
                "pre_roll_seconds": PRE_ROLL_SECONDS,
                "runtime": f"{ortweb.PREFIX}{build.script.pin.name}",
                "wasm": f"{ortweb.PREFIX}{build.wasm.pin.name}",
                "models": {role: f"{MODEL_PREFIX}{role}" for role in ROLES},
            },
            headers={"Cache-Control": "no-store"},
        )

    def model(role: Role) -> web.RouteDef:
        @bearer_only(clock, "phone.wake.model", record, token)
        async def serve(_request: web.Request) -> web.StreamResponse:
            annotate(model=role)
            try:
                served = await models.model(word, role)
            except Unserved as error:
                return unavailable(error)
            annotate(**served.facts())
            return file_response(served.contents, MODEL_TYPE, "no-store")

        return web.get(f"{MODEL_PREFIX}{role}", serve)

    return [
        *(script_route(name) for name in SCRIPTS),
        *(ran(file) for file in build.files),
        web.get("/wake/settings", settings),
        *(model(role) for role in ROLES),
    ]

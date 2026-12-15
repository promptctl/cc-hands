"""The wire: what one Claude Code process asks the API and what the API says back, as values.

Bytes and parsed JSON in, typed values out. The proxy in `hands.sessions.proxy` moves the bytes and times them; this
module only reads them. Ported in shape from cc-dump's `pipeline/event_types.py` and `response_assembler.py`, with
one change of rule: nothing it cannot read is defaulted into something it can. A frame it does not know is kept as
`Unparsed`, and a reply built from one is `Garbled`, never a message missing a part.
"""

import base64
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, cast, get_args

from hands.core.session import PromptId, SessionId
from hands.core.trace import Span

# The host Claude Code reaches the API at when nothing says otherwise, and where.
API_HOST = "api.anthropic.com"
UPSTREAM = f"https://{API_HOST}"


# The user of the credential a client of hands' proxy is given in its url.
PROXY_USER = "hands"


def proxy_authorization(password: str) -> str:
    """[LAW:one-source-of-truth] the run's credential of `password` as a Proxy-Authorization carries it: Basic
    credentials of PROXY_USER (RFC 7617), as a client writes them from its proxy url's userinfo."""
    return "Basic " + base64.b64encode(f"{PROXY_USER}:{password}".encode()).decode()


@dataclass(frozen=True)
class ThroughProxy:
    """How a client reaches the API with hands' proxy as its HTTPS proxy: the proxy's address, its host and port as a
    URL's authority writes them; the run's credential, the password the client's proxy url carries, which it sends as
    its Proxy-Authorization; and the file of the certificates it is to trust, the proxy's authority and those hands'
    own environment trusts."""

    address: str
    # Kept out of the repr: the credential is what keeps any other process on the machine from the proxy's tunnels.
    password: str = field(repr=False)
    trust: Path

    @property
    def origin(self) -> str:
        """The proxy's own origin, which a request posted to in origin form is the API's, as hands' side questions are."""
        return f"http://{self.address}"

    @property
    def url(self) -> str:
        """The url a client is given as its HTTPS proxy, the credential in its userinfo (RFC 3986 §3.2.1)."""
        return f"http://{PROXY_USER}:{self.password}@{self.address}"

    @property
    def authorization(self) -> str:
        """The Proxy-Authorization a request posted to `origin` presents the run's credential in, as a client given
        `url` as its proxy sends it."""
        return proxy_authorization(self.password)


@dataclass(frozen=True)
class Direct:
    """How a client reaches the API with no proxy of hands' between, in the environment it was started in."""


# [LAW:types-are-the-program] how a Claude Code of hands' own reaches the API, which whoever starts it says.
ApiRoute = ThroughProxy | Direct

# ── What a request is ────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class MainTurn:
    """The session's own loop asking the model for its next step: the one kind of request whose reply is the session speaking.

    `prompt` is the turn it asks for, the id its hooks carry as prompt_id, sent as `cc_prompt_id`; None when the request
    names none. Claude Code names it only when it takes itself to be reaching Anthropic's own API: a session given a
    gateway in ANTHROPIC_BASE_URL names none. The brain names it: it reaches https://api.anthropic.com with hands' proxy
    as its HTTPS proxy, which ends its TLS (`hands.sessions.connect`).
    """

    prompt: PromptId | None


@dataclass(frozen=True)
class Subagent:
    """A subagent's loop asking for its next step: under its session's header, and never the session speaking."""


@dataclass(frozen=True)
class Fork:
    """A side question: a request sharing the session's prefix, as /btw's does, whose reply never enters its history."""


@dataclass(frozen=True)
class Compaction:
    """The fork that summarises the session's history so the summary can replace it."""


@dataclass(frozen=True)
class CountTokens:
    """A count of what some content would cost in context: a round trip, not a model call."""


@dataclass(frozen=True)
class Elsewhere:
    """A request to an endpoint other than the model's - a starting Claude Code's hello, its account and settings, Remote
    Control's worker - at `path`: a round trip, not a model call, and nothing in it is ever spoken."""

    path: str


@dataclass(frozen=True)
class Auxiliary:
    """A call Claude Code makes for itself beside its loop, to `model`: the auto-mode permission classifier, a session's
    title, a fetched page's summary, a quota probe. Claude Code's own name for the class; never the session speaking."""

    model: str


@dataclass(frozen=True)
class Unknown:
    """A request to the model's endpoint hands cannot read as any kind, and what about it could not be read. Its reply is
    never spoken."""

    shape: str


Kind = MainTurn | Subagent | Fork | Compaction | CountTokens | Auxiliary | Elsewhere | Unknown

# The first words of every compaction request's last message, in Claude Code's services/compact/prompt.ts.
COMPACTION_OPENING = "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools."
# The first words Claude Code wraps every side question in, in its utils/sideQuestion.ts.
SIDE_QUESTION_OPENING = "<system-reminder>This is a side question from the user."
# The first and last words of the refusal continuation, the ephemeral message Claude Code asks its fallback model to
# continue a refused reply's salvaged text with (docs/claude-code-behavior.md, "cache marker carriers").
CONTINUATION_OPENING = "The previous attempt at this response was interrupted before it could complete."
CONTINUATION_CLOSING = "Do not repeat any of the quoted text, do not apologize or recap, and do not mention the interruption in this or any future turn."
# The line Claude Code opens its system prompt with, in its attribution header builder: `key=value;` pairs after it.
BILLING_OPENING = "x-anthropic-billing-header:"
# The header Claude Code names a request's class in, whenever CLAUDE_CODE_GATEWAY_HINT_HEADERS is on, as hands turns it on
# for its brain: derived from the request's querySource in its services/api/client.ts.
CLASS_HEADER = "x-claude-code-request-class"
# The headers Claude Code carries its login in: the OAuth token of a Claude plan, which it renews before each request it
# builds, or the key of an Anthropic Console account. It sends one of them, never both.
AUTHORIZATION_HEADER = "authorization"
API_KEY_HEADER = "x-api-key"
LOGIN_HEADERS = (AUTHORIZATION_HEADER, API_KEY_HEADER)


_ENDPOINTS = ("/v1/messages/count_tokens", "/v1/messages")


def classify(path: str, body: object, headers: Mapping[str, str] = {}) -> Kind:
    """Which kind of request this is, from its path, its parsed body, and its headers, decided before any reply exists.

    Claude Code names the class itself in CLASS_HEADER, and a class that is one kind decides it. A request it names
    auxiliary is told by its body, since it names its forks so too; so is one without the header, from a Claude Code
    started before hands turned the header on. Claude Code's own loop puts its newest message-level cache marker on its
    last carrier or on a closing system message (docs/claude-code-behavior.md, "loop markers"); a fire-and-forget fork
    (skipCacheWrite in services/api/claude.ts) puts it on its fork point, the carrier before the last (`fork_point`).
    Compaction and side questions are told by the words Claude Code opens their prompts with, not by where their marker
    lands: a side question asked during a turn is merged into the turn's prompt and followed by another message, and one
    asked before any turn has finished carries no marker at all (hands-wire-6ic.l2o).
    """
    # [LAW:dataflow-not-control-flow] every rule is a value test on the request; a request no rule can read is Unknown,
    # and says what about it could not be read.
    path = path.split("?", 1)[0]
    # The endpoint ends the path: a gateway named in ANTHROPIC_BASE_URL puts its own path before it.
    match next((endpoint for endpoint in _ENDPOINTS if path.endswith(endpoint)), path):
        case "/v1/messages/count_tokens":
            return CountTokens()
        case "/v1/messages":
            return _classify_messages(body, named_class(headers))
        case other if "/v1/messages" in other:
            # [LAW:no-silent-failure] a path of the model's own that is neither endpoint is heard, never passed over.
            return Unknown(f"a request to {other}")
        case other:
            # A session whose API is Anthropic's reaches many of them, Remote Control's every few seconds; only the model's
            # endpoint has shapes still being learned.
            return Elsewhere(other)


def _classify_messages(body: object, named: str | None) -> Kind:
    try:
        request = read_request(body)
    except UnreadableRequest as unread:
        return Unknown(f"a messages request hands cannot read: {unread}")
    model = request.model
    billing = _billing(request.system)
    # A class Claude Code names that is one kind outranks every reading of the body's markers and words: it is Claude
    # Code's own. A body hands cannot read at all is Unknown whatever its class, above.
    match named:
        case "main":
            return _turn(billing)
        case "subagent" | "workflow":
            return Subagent()
        case "compaction":
            return Compaction()
        case "side_reply":
            return Fork()
        case "auxiliary":
            # Not one kind: Claude Code's es() names every request that is neither its loop's nor a subagent's auxiliary, its
            # side questions and prompt suggestions among them. The body tells which, all but the loop's kinds it rules out:
            # marked where the loop marks, it is a call beside the loop.
            return _by_body(request, Auxiliary(model))
        case str() as other:
            return Unknown(f"a messages request to {model!r} Claude Code names {other!r}, a class hands does not know")
        case None:
            # A subagent's requests carry its parent's session header and shape; only its billing line tells them apart.
            return _by_body(request, Subagent() if billing.get("cc_is_subagent") == "true" else _turn(billing))


def _by_body(request: "Request", looped: Kind) -> Kind:
    """The kind a request's body reads as: by the words Claude Code opens a prompt of its own with, else by its markers,
    `looped` when they sit where the loop marks."""
    messages = request.messages
    # Any block of any message since the last reply: Claude Code merges adjacent user messages, so a prompt of its own
    # can follow a prompt just typed or a tool's result, and a message of its own can follow it.
    texts = asked(messages)
    if any(text.startswith(COMPACTION_OPENING) for text in texts):
        return Compaction()
    if any(text.startswith(SIDE_QUESTION_OPENING) for text in texts):
        return Fork()
    # By the newest marker, whatever tools the request carries or leaves out: a working session also marks an earlier
    # message of a long history, and offers no tools in the body.
    newest = next((index for index in reversed(range(len(messages))) if cache_marked(messages[index])), None)
    # A request does not say whether its sender runs under stellar drift: it reads as what it reads as under each.
    readings = {
        kind
        for stellar_drift in (False, True)
        if (kind := _marked_by(messages, newest, stellar_drift, looped)) is not None
    }
    match tuple(readings):
        case ():
            # Marked nowhere a loop or a fork marks: a call beside the loop.
            return Auxiliary(request.model)
        case (kind,):
            return kind
        case _:
            # [LAW:no-silent-failure] a marker beside a reply of whitespace text, where the loop marks under one drift and
            # a fork under the other: one reading is Claude Code's, and the request does not say which.
            return Unknown(
                f"a messages request to {request.model!r} that reads as {' or '.join(sorted(type(kind).__name__ for kind in readings))} by its sender's stellar drift"
            )


def _marked_by(
    messages: Sequence["MessageParam"], newest: int | None, stellar_drift: bool, looped: Kind
) -> Kind | None:
    """Which request marks its newest marker where this one does, under a stellar drift: the loop, on its last carrier or
    on the system message closing its turn, the one it may mark (docs/claude-code-behavior.md, "loop markers"); a fork, on
    its fork point; None when neither does, which rules that drift out."""
    closing = len(messages) - 1 if messages[-1].role == "system" else None
    match newest:
        case int() if newest == closing or _carriers(messages, stellar_drift)[-1:] == [newest]:
            return looped
        case int() if newest == fork_point(messages, stellar_drift):
            return Fork()
        case _:
            return None


def _turn(billing: Mapping[str, str]) -> MainTurn:
    """The loop's own turn, named by the prompt its billing line says it answers, when it says one."""
    prompt = billing.get("cc_prompt_id")
    return MainTurn(None if prompt is None else PromptId(prompt))


def _billing(system: "Content | None") -> Mapping[str, str]:
    """The pairs of the billing line Claude Code opens its system prompt with; none when it has no such line."""
    line = (
        next((text for text in content_texts(system or ()) if text.startswith(BILLING_OPENING)), "")
        .partition("\n")[0]
        .removeprefix(BILLING_OPENING)
    )
    pairs = (pair.strip().partition("=") for pair in line.split(";"))
    return {name: value for name, sep, value in pairs if sep}


def asked(messages: Sequence["MessageParam"]) -> tuple[str, ...]:
    """The text of a messages request after the model's last reply: what the request is asking now."""
    replies = [index for index, message in enumerate(messages) if message.role == "assistant"]
    since = replies[-1] + 1 if replies else 0
    return tuple(text for message in messages[since:] for text in content_texts(message.content))


def tool_names(body: object) -> tuple[str, ...]:
    """The names of the tools a messages request offers the model."""
    tools = _list(cast(Mapping[str, object], body).get("tools")) if isinstance(body, Mapping) else []
    return tuple(name for tool in _mappings(tools) if isinstance(name := tool.get("name"), str))


def streams(body: object) -> bool:
    """Whether a messages request asks for its reply as a stream: Claude Code's main turns do, all but the one it asks
    again whole after a stream that broke before any block of it finished."""
    return isinstance(body, Mapping) and cast(Mapping[str, object], body).get("stream") is True


def refused_message(body: object, said: str) -> str | None:
    """The message of a request a refusal names, by its index and role, if it names one of this body's."""
    found = re.search(r"messages\.(\d+)", said)
    messages = _list(cast(Mapping[str, object], body).get("messages")) if isinstance(body, Mapping) else []
    if found is None or int(found[1]) >= len(messages):
        return None
    return f"messages.{found[1]} is role {_role(messages[int(found[1])])!r}"


def _since_reply(messages: Sequence[object]) -> int:
    """Where the messages after the model's last reply begin."""
    replies = [index for index, message in enumerate(messages) if _role(message) == "assistant"]
    return replies[-1] + 1 if replies else 0


def _role(message: object) -> object:
    return cast(Mapping[str, object], message).get("role") if isinstance(message, Mapping) else None


def _mappings(values: Sequence[object]) -> list[Mapping[str, object]]:
    """The JSON objects among some values."""
    return [cast(Mapping[str, object], value) for value in values if isinstance(value, Mapping)]


def _list(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _content(message: object) -> object:
    return cast(Mapping[str, object], message).get("content") if isinstance(message, Mapping) else None


def _blocks(message: object) -> list[object]:
    return _list(_content(message))


# The roles a request's message has: the API's two, and the system message Claude Code sends between them.
Role = Literal["user", "assistant", "system"]
_ROLES: Mapping[str, Role] = {role: role for role in get_args(Role)}
Content = str | tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class MessageParam:
    """One message of a messages request, as the API names it beside the Message a reply is: its role, its content as
    sent, a string or a run of blocks, which only a system message's directive leaves empty, and the rest of its fields
    as sent, a directive's output_config among them."""

    role: Role
    content: Content
    rest: Mapping[str, object] = field(default_factory=dict[str, object])


@dataclass(frozen=True)
class Request:
    """A messages request, read: the model it asks, its system prompt (None when it sends none), its messages, at least
    one, its own cache marker (None when it carries none), and the rest of its fields as sent. Every cache marker on it is
    an object."""

    model: str
    system: Content | None
    messages: tuple[MessageParam, ...]
    marker: Mapping[str, object] | None
    rest: Mapping[str, object]


def content_blocks(content: Content) -> tuple[Mapping[str, object], ...]:
    """A message's content as blocks, a string as the one text block Claude Code sends it as."""
    return ({"type": "text", "text": content},) if isinstance(content, str) else content


def content_texts(content: Content) -> tuple[str, ...]:
    """The text of a message's content, block by block."""
    return tuple(text for block in content_blocks(content) if isinstance(text := block.get("text"), str))


class UnreadableRequest(ValueError):
    """A body that is no messages request hands can read, and what in it is not."""


def read_request(body: object) -> Request:
    """A messages request's body, read, or UnreadableRequest naming what in it could not be: a message is a role and its
    content, a string or a list of blocks, which only a system message's directive leaves empty; the request names its
    model and sends at least one message; a system prompt, if it sends one, is a string or a list of blocks; a cache
    marker, wherever it is, is an object."""
    # [LAW:parse-dont-validate] the reader of a request's messages and system prompt for the classifier, the rewrite's
    # compaction steer and the side question: past it, every message is a role and its content.
    if not isinstance(body, Mapping):
        raise UnreadableRequest("its body is not a JSON object")
    fields = cast(Mapping[str, object], body)
    model = fields.get("model")
    if not isinstance(model, str):
        raise UnreadableRequest(f"its model is not a name but {type(model).__name__}")
    messages = fields.get("messages")
    if not isinstance(messages, list):
        raise UnreadableRequest(f"its messages are not a list but {type(messages).__name__}")
    if not messages:
        raise UnreadableRequest("it sends no messages")
    system = _system(fields.get("system"))
    parsed = tuple(_message_param(index, message) for index, message in enumerate(cast(list[object], messages)))
    marker = fields.get("cache_control")
    blocks = (
        *content_blocks(system or ()),
        *(block for message in parsed for block in content_blocks(message.content)),
    )
    if any(not isinstance(marked.get("cache_control", {}), Mapping) for marked in (fields, *blocks)):
        raise UnreadableRequest("a cache marker on it, its system prompt or a message is not an object")
    rest = {
        term: value for term, value in fields.items() if term not in ("model", "system", "messages", "cache_control")
    }
    return Request(model, system, parsed, None if marker is None else cast(Mapping[str, object], marker), rest)


def _system(system: object) -> Content | None:
    match system, _text_or_blocks(system):
        case None, _:
            return None
        case _, None:
            raise UnreadableRequest(f"its system prompt is neither text nor blocks but {type(system).__name__}")
        case _, read:
            return read


def _message_param(index: int, message: object) -> MessageParam:
    fields: Mapping[str, object] = cast(Mapping[str, object], message) if isinstance(message, Mapping) else {}
    role = fields.get("role")
    match _ROLES.get(role) if isinstance(role, str) else None, _text_or_blocks(fields.get("content")):
        case str() as role, str() | tuple() as content if content != () or role == "system":
            return MessageParam(
                role, content, {term: value for term, value in fields.items() if term not in ("role", "content")}
            )
        case _:
            # Never the message itself: it is the conversation, and this is said in a log.
            raise UnreadableRequest(
                f"its messages.{index} is not a user, assistant or system message of text or blocks"
            )


def _text_or_blocks(content: object) -> Content | None:
    match content:
        case str():
            return content
        case list() if all(isinstance(block, Mapping) for block in cast(list[object], content)):
            return tuple(cast(list[Mapping[str, object]], content))
        case _:
            return None


def cache_marked(message: MessageParam) -> bool:
    """Whether a message carries a cache marker on any of its blocks."""
    return not isinstance(message.content, str) and any("cache_control" in block for block in message.content)


def _carries(message: MessageParam, stellar_drift: bool) -> bool:
    """Whether a message carries a cache marker: a system message never, a user message unless it holds the refusal
    continuation, and a reply when its content is a string or its last block can (docs/claude-code-behavior.md, "cache
    marker carriers")."""
    match message.role:
        case "system":
            return False
        case "user":
            # Ephemeral is no field on the wire: the continuation is told by its words, a block of its own that a merge keeps.
            return not any(
                text.startswith(CONTINUATION_OPENING) and text.rstrip().endswith(CONTINUATION_CLOSING)
                for text in content_texts(message.content)
            )
        case "assistant":
            return isinstance(message.content, str) or _markable_block(message.content[-1], stellar_drift)


def _markable_block(block: Mapping[str, object], stellar_drift: bool) -> bool:
    """Whether a block can carry a cache marker: text when it says something, which under stellar drift whitespace alone
    does not, and any other block but thinking and a fallback, as Claude Code judges one."""
    match block.get("type"):
        case "text":
            text = block.get("text")
            return isinstance(text, str) and text != "" and not (stellar_drift and text.strip() == "")
        case "thinking" | "redacted_thinking" | "fallback":
            return False
        case _:
            return True


def fork_point(messages: Sequence[MessageParam], stellar_drift: bool) -> int | None:
    """Where a fork that skips the cache write puts its marker: on the last message that can carry one before the last
    that can, so the fork reads the loop's cached prefix and writes none of its own; None when fewer than two can
    (docs/claude-code-behavior.md, "side question markers")."""
    found = _carriers(messages, stellar_drift)
    return found[-2] if len(found) > 1 else None


def _carriers(messages: Sequence[MessageParam], stellar_drift: bool) -> list[int]:
    return [index for index, message in enumerate(messages) if _carries(message, stellar_drift)]


def _texts(message: object) -> list[str]:
    """A message's text, whether its content is a string or a list of blocks."""
    content = _content(message)
    if isinstance(content, str):
        return [content]
    texts = [cast(Mapping[str, object], block).get("text") for block in _blocks(message) if isinstance(block, Mapping)]
    return [text for text in texts if isinstance(text, str)]


@dataclass(frozen=True)
class ToolAnswer:
    """A tool call's result as a request hands it to the model: the id of the call it answers, its text, whether it
    failed, and the turn it was made in, counted from 0 at the first prompt the request carries."""

    call: str
    text: str
    is_error: bool
    turn: int


def tool_answers(body: object) -> tuple[ToolAnswer, ...]:
    """Every tool result a messages request carries, each by the id of the call it answers.

    A request carries its whole history, so which of these answer the model's last reply is known only to whoever heard
    that reply's calls.
    """
    answers: list[ToolAnswer] = []
    for turn, message in _turned(body):
        results = [item for item in _mappings(_blocks(message)) if item.get("type") == "tool_result"]
        answers.extend(
            ToolAnswer(call, "".join(_texts(result)), result.get("is_error") is True, turn)
            for result in results
            if isinstance(call := result.get("tool_use_id"), str)
        )
    return tuple(answers)


def turns(body: object) -> int:
    """How many turns a messages request's history holds, the one in flight included."""
    return max((turn + 1 for turn, _ in _turned(body)), default=0)


def _turned(body: object) -> list[tuple[int, object]]:
    """Each message of a request with the turn it belongs to, counted from 0 at the first prompt."""
    messages = _list(cast(Mapping[str, object], body).get("messages")) if isinstance(body, Mapping) else []
    turned: list[tuple[int, object]] = []
    turn = -1
    for message in messages:
        # A turn opens with a prompt: a message from the user that answers no call.
        turn += _role(message) == "user" and not any(
            item.get("type") == "tool_result" for item in _mappings(_blocks(message))
        )
        turned.append((turn, message))
    return turned


def tool_calls(body: object) -> Mapping[str, "ToolUse"]:
    """Every tool call the model made in a request's history, by its id."""
    messages = _list(cast(Mapping[str, object], body).get("messages")) if isinstance(body, Mapping) else []
    uses = [item for message in messages for item in _mappings(_blocks(message)) if item.get("type") == "tool_use"]
    return {
        call: ToolUse(call, name, cast(Mapping[str, object], given))
        for use in uses
        if isinstance(call := use.get("id"), str)
        and isinstance(name := use.get("name"), str)
        and isinstance(given := use.get("input"), Mapping)
    }


SESSION_HEADER = "x-claude-code-session-id"


def session_of(headers: Mapping[str, str]) -> SessionId | None:
    """The Claude Code session a request came from, which its client names on every request, count_tokens included.

    Not metadata.user_id: count_tokens requests carry no metadata, and since Claude Code 2.x that field is a JSON
    string rather than cc-dump's user_<hash>_account_<uuid>_session_<uuid>. None for a client that is not Claude Code.
    """
    found = _header(headers, SESSION_HEADER)
    return None if found is None else SessionId(found)


def named_class(headers: Mapping[str, str]) -> str | None:
    """The class Claude Code names a request in its headers; None from a Claude Code that names none."""
    return _header(headers, CLASS_HEADER)


def login_of(headers: Iterable[tuple[str, str]]) -> tuple[str, str] | None:
    """The login a request carries, as the lowercase name of the header it is in and its value; None from one that carries
    none, an empty one included."""
    pairs = tuple(headers)
    return next(((name, value) for name in LOGIN_HEADERS if (value := _first(pairs, name))), None)


def with_login(headers: tuple[tuple[str, str], ...], login: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    """`headers` carrying `login` and no other: the client's own, in whichever header, is replaced, so a request is never
    sent with a login of each kind."""
    return (*((given, value) for given, value in headers if given.lower() not in LOGIN_HEADERS), login)


def with_header(headers: tuple[tuple[str, str], ...], name: str, value: str) -> tuple[tuple[str, str], ...]:
    """`headers` with `name`, a lowercase name, set to `value`: the client's own header of it, whatever casing it named it
    in, replaced, or one added where it sent none."""
    return (*((given, current) for given, current in headers if given.lower() != name), (name, value))


def _header(headers: Mapping[str, str], name: str) -> str | None:
    """A header's value by its lowercase name, since HTTP names are case-insensitive whatever mapping carried them."""
    return _first(headers.items(), name)


def _first(headers: Iterable[tuple[str, str]], name: str) -> str | None:
    return next((value for given, value in headers if given.lower() == name), None)


# ── The stream back ──────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Frame:
    """One server-sent event as it came off the wire: its event name and its data, before either is read."""

    event: str
    data: str


def frames(buffer: bytes) -> tuple[list[Frame], bytes]:
    """The whole frames at the front of the buffer, and the bytes after them that are not a whole frame yet.

    The rest is handed back with the next chunk appended, so a frame, a line ending, or a UTF-8 character split
    across chunks is read whole once its last byte arrives.
    """
    normal = buffer.replace(b"\r\n", b"\n")
    end = normal.rfind(b"\n\n")
    whole, rest = (normal[: end + 2], normal[end + 2 :]) if end >= 0 else (b"", normal)
    # A block with no data field, a keepalive of comment lines or a blank one, dispatches nothing.
    blocks = [block.split("\n") for block in whole.decode("utf-8").split("\n\n")]
    return [_frame(lines) for lines in blocks if any(line.startswith("data") for line in lines)], rest


def _frame(lines: list[str]) -> Frame:
    fields = [line.partition(":") for line in lines if not line.startswith(":")]
    event = next((value.strip() for name, _, value in fields if name == "event"), "message")
    data = "\n".join(value.removeprefix(" ") for name, _, value in fields if name == "data")
    return Frame(event, data)


@dataclass(frozen=True)
class MessageStarted:
    id: str
    model: str
    usage: Mapping[str, object]


@dataclass(frozen=True)
class BlockStarted:
    """A content block opened, as the API described it before any delta."""

    index: int
    block: Mapping[str, object]


@dataclass(frozen=True)
class TextDelta:
    index: int
    text: str


@dataclass(frozen=True)
class ThinkingDelta:
    index: int
    thinking: str


@dataclass(frozen=True)
class SignatureDelta:
    index: int
    signature: str


@dataclass(frozen=True)
class JsonDelta:
    """A piece of a tool call's input, which is JSON only once every piece has arrived."""

    index: int
    partial_json: str


@dataclass(frozen=True)
class BlockStopped:
    index: int


@dataclass(frozen=True)
class MessageDelta:
    stop_reason: str | None
    usage: Mapping[str, object]


@dataclass(frozen=True)
class MessageStopped:
    pass


@dataclass(frozen=True)
class Ping:
    pass


@dataclass(frozen=True)
class StreamError:
    """The API reporting an error mid-stream, an overload most often, after its 200 was already sent."""

    error: Mapping[str, object]


@dataclass(frozen=True)
class Unparsed:
    """A frame this module cannot read, kept as it came, with why."""

    frame: Frame
    reason: str


WireEvent = (
    MessageStarted
    | BlockStarted
    | TextDelta
    | ThinkingDelta
    | SignatureDelta
    | JsonDelta
    | BlockStopped
    | MessageDelta
    | MessageStopped
    | Ping
    | StreamError
    | Unparsed
)


def parse(frame: Frame) -> WireEvent:
    """The one place a frame's JSON is read: every event downstream is typed, or is Unparsed saying why."""
    # [LAW:single-enforcer] the parse boundary for the response stream; nothing after it reads raw frames.
    try:
        data = json.loads(frame.data)
    except ValueError as error:
        return Unparsed(frame, f"its data is not JSON: {error}")
    if not isinstance(data, dict):
        return Unparsed(frame, "its data is not a JSON object")
    try:
        return _event(frame.event, cast(dict[str, object], data)) or Unparsed(
            frame, f"no event is named {frame.event!r} with this data"
        )
    except (KeyError, TypeError) as error:
        return Unparsed(frame, f"a field is missing or of the wrong type: {error!r}")


def _event(name: str, data: dict[str, object]) -> WireEvent | None:
    match name:
        case "message_start":
            return _started(_object(data["message"]))
        case "content_block_start":
            return BlockStarted(index=_int(data["index"]), block=_object(data["content_block"]))
        case "content_block_delta":
            return _delta(_int(data["index"]), _object(data["delta"]))
        case "content_block_stop":
            return BlockStopped(index=_int(data["index"]))
        case "message_delta":
            stop = _object(data["delta"]).get("stop_reason")
            return MessageDelta(stop_reason=None if stop is None else _str(stop), usage=_object(data.get("usage", {})))
        case "message_stop":
            return MessageStopped()
        case "ping":
            return Ping()
        case "error":
            return StreamError(error=_object(data["error"]))
        case _:
            return None


def _delta(index: int, delta: Mapping[str, object]) -> WireEvent | None:
    match delta.get("type"):
        case "text_delta":
            return TextDelta(index, _str(delta["text"]))
        case "thinking_delta":
            return ThinkingDelta(index, _str(delta["thinking"]))
        case "signature_delta":
            return SignatureDelta(index, _str(delta["signature"]))
        case "input_json_delta":
            return JsonDelta(index, _str(delta["partial_json"]))
        case _:
            return None


def _started(message: Mapping[str, object]) -> MessageStarted:
    """A message's head, as its stream's message_start carries it and as a message sent whole begins."""
    return MessageStarted(id=_str(message["id"]), model=_str(message["model"]), usage=_object(message.get("usage", {})))


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"expected an array, got {type(value).__name__}")
    return cast(list[object], value)


def _object(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"expected an object, got {type(value).__name__}")
    return cast(dict[str, object], value)


def _str(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected a string, got {type(value).__name__}")
    return value


def _int(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"expected an integer, got {type(value).__name__}")
    return value


# ── The reply, assembled ─────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Thinking:
    thinking: str
    signature: str


@dataclass(frozen=True)
class RedactedThinking:
    data: str


@dataclass(frozen=True)
class ToolUse:
    id: str
    name: str
    input: Mapping[str, object]


Block = Text | Thinking | RedactedThinking | ToolUse


@dataclass(frozen=True)
class Message:
    """An assistant message a request is answered with: one the model wrote, streamed and put back together or sent
    whole, or one hands answered the request with itself."""

    id: str
    model: str
    content: tuple[Block, ...]
    stop_reason: str | None
    usage: Mapping[str, object]


def block_param(block: Block) -> dict[str, object]:
    """A content block as the API's JSON carries it, in a reply or in the history a later request sends back."""
    match block:
        case Text(text=text):
            return {"type": "text", "text": text}
        case Thinking(thinking=thinking, signature=signature):
            return {"type": "thinking", "thinking": thinking, "signature": signature}
        case RedactedThinking(data=data):
            return {"type": "redacted_thinking", "data": data}
        case ToolUse(id=call, name=name, input=given):
            return {"type": "tool_use", "id": call, "name": name, "input": given}


@dataclass(frozen=True)
class Written:
    """A message whole, every part of it: streamed to message_stop, or sent whole when the request asked for no stream, as
    Claude Code asks again after a stream that fails before any block of it is finished."""

    message: Message
    streamed: bool


@dataclass(frozen=True)
class Garbled:
    """A reply that cannot be put back together, and why: an error mid-stream, a frame or a part not read, or an early end.

    The bytes still reached the client unchanged; only hands' reading of them failed, so nothing is said from them.
    """

    reason: str


@dataclass(frozen=True)
class Answered:
    """A reply sent whole that is not a message: a count_tokens answer, or an error the API sent instead of one."""

    body: object

    def field(self, name: str) -> object:
        body = self.body
        return cast(Mapping[str, object], body).get(name) if isinstance(body, Mapping) else None


@dataclass(frozen=True)
class Unkept:
    """A reply from an endpoint other than the model's, read none of and kept none of: what those hold - the account, a
    key made for it, Remote Control's tokens - is the user's credentials, never the session speaking. Its size is on its
    exchange."""


Body = Written | Garbled | Answered | Unkept


def _error_category(error: Mapping[str, object]) -> str:
    """[LAW:single-enforcer] Only known provider categories are safe to repeat in diagnostics.
    The rest of a refusal, including arbitrary text in a type field, can identify an account."""
    match error:
        case {
            "type": (
                "invalid_request_error"
                | "authentication_error"
                | "billing_error"
                | "permission_error"
                | "not_found_error"
                | "request_too_large"
                | "rate_limit_error"
                | "api_error"
                | "overloaded_error"
                | "timeout_error"
            ) as kind
        }:
            return kind
        case _:
            return "unknown API error"


def refusal_category(reply: Body) -> str:
    match reply:
        case Answered() if isinstance(error := reply.field("error"), Mapping):
            return _error_category(cast(Mapping[str, object], error))
        case _:
            return "unrecognized refusal"


# A block not yet stopped: what it holds so far, and the pieces of a tool call's input not yet joined.
@dataclass(frozen=True)
class _Open:
    block: Block
    json: str


class _Broken(Exception):
    pass


def assemble(events: Sequence[WireEvent], streamed: bool) -> Written | Garbled:
    """The message these events carry, folded in order: a stream's as its frames came, or the ones a message sent whole
    stands for."""
    try:
        return Written(_fold(events), streamed)
    except _Broken as broken:
        return Garbled(str(broken))


def usage_after(usage: Mapping[str, object], delta: Mapping[str, object]) -> Mapping[str, object]:
    """A reply's usage once a message_delta has said its own: each count the delta gives is the reply's total so far and
    replaces the one before, and a count it gives as null is one it did not give."""
    return {**usage, **{name: count for name, count in delta.items() if count is not None}}


def _fold(events: Sequence[WireEvent]) -> Message:
    message: Message | None = None
    # [LAW:types-are-the-program] a block is _Open until its stop and a Block after it, so a delta after the stop and a
    # block that never stopped cannot pass for a finished one.
    blocks: dict[int, _Open | Block] = {}
    stopped = False
    for event in events:
        if stopped:
            raise _Broken(f"a {type(event).__name__} after message_stop")
        match event:
            case MessageStarted(id=id, model=model, usage=usage):
                if message is not None:
                    raise _Broken("a second message_start")
                message = Message(id=id, model=model, content=(), stop_reason=None, usage=usage)
            case BlockStarted(index=index, block=block):
                if index in blocks:
                    raise _Broken(f"block {index} started twice")
                blocks[index] = _Open(_opened(block), "")
            case TextDelta(index=index, text=text):
                blocks[index] = _grown(blocks, index, Text, lambda block: replace(block, text=block.text + text))
            case ThinkingDelta(index=index, thinking=thinking):
                blocks[index] = _grown(
                    blocks, index, Thinking, lambda block: replace(block, thinking=block.thinking + thinking)
                )
            case SignatureDelta(index=index, signature=signature):
                blocks[index] = _grown(
                    blocks, index, Thinking, lambda block: replace(block, signature=block.signature + signature)
                )
            case JsonDelta(index=index, partial_json=partial):
                building = blocks.get(index)
                if not isinstance(building, _Open) or not isinstance(building.block, ToolUse):
                    raise _Broken(f"a tool input delta for block {index}, which is not an open tool call")
                blocks[index] = replace(building, json=building.json + partial)
            case BlockStopped(index=index):
                blocks[index] = _closed(blocks, index)
            case MessageDelta(stop_reason=stop_reason, usage=usage):
                if message is None:
                    raise _Broken("a message_delta before message_start")
                message = replace(message, stop_reason=stop_reason, usage=usage_after(message.usage, usage))
            case MessageStopped():
                stopped = True
            case Ping():
                pass
            case StreamError(error=error):
                raise _Broken(f"the API sent an error mid-stream: {_error_category(error)}")
            case Unparsed(frame=frame, reason=reason):
                raise _Broken(f"a {frame.event!r} frame was not read: {reason}")
    if message is None:
        raise _Broken("the stream ended with no message_start")
    if not stopped:
        raise _Broken("the stream ended before message_stop")
    content = tuple(block for _, block in sorted(blocks.items()) if not isinstance(block, _Open))
    if len(content) != len(blocks):
        raise _Broken(
            f"blocks {sorted(index for index, block in blocks.items() if isinstance(block, _Open))} never stopped"
        )
    return replace(message, content=content)


def _opened(block: Mapping[str, object]) -> Block:
    try:
        match block.get("type"):
            case "text":
                return Text(_str(block["text"]))
            case "thinking":
                return Thinking(_str(block["thinking"]), _str(block.get("signature", "")))
            case "redacted_thinking":
                return RedactedThinking(_str(block["data"]))
            case "tool_use":
                return ToolUse(_str(block["id"]), _str(block["name"]), {})
            case other:
                raise _Broken(f"a content block of type {other!r}, which hands does not read")
    except (KeyError, TypeError) as error:
        raise _Broken(f"a {block.get('type')!r} block whose start lacks a field: {error!r}") from error


def _grown[B: Block](blocks: Mapping[int, _Open | Block], index: int, kind: type[B], grow: Callable[[B], B]) -> _Open:
    building = blocks.get(index)
    if not isinstance(building, _Open) or not isinstance(building.block, kind):
        raise _Broken(f"a {kind.__name__} delta for block {index}, which is not an open {kind.__name__} block")
    return replace(building, block=grow(building.block))


def _closed(blocks: Mapping[int, _Open | Block], index: int) -> Block:
    building = blocks.get(index)
    if not isinstance(building, _Open):
        raise _Broken(f"content_block_stop for block {index}, which is not open")
    if not isinstance(building.block, ToolUse):
        return building.block
    match tool_input(building.block.name, building.json):
        case Unreadable(reason=reason):
            raise _Broken(reason)
        case given:
            return replace(building.block, input=given)


@dataclass(frozen=True)
class Unreadable:
    """A tool call's input that is not a JSON object, and why: never passed off as an input with no arguments."""

    reason: str


def tool_input(name: str, streamed: str) -> Mapping[str, object] | Unreadable:
    """A tool call's input from the pieces its block streamed, joined.

    [LAW:one-source-of-truth] the one reading of a call's input: a reply put back together, and the brain's stage showing
    the call it runs, read the same bytes one way and fail them one way.
    """
    try:
        parsed = json.loads(streamed or "{}")
    except json.JSONDecodeError as error:
        return Unreadable(f"tool call {name}'s input is not JSON: {error}")
    if not isinstance(parsed, dict):
        return Unreadable(f"tool call {name}'s input is not a JSON object")
    return cast(dict[str, object], parsed)


def unstreamed(data: bytes) -> tuple[WireEvent, ...] | Answered | Garbled:
    """A reply sent whole: the events its stream would have carried when it is a message, so it is heard and assembled as
    one; else its JSON when it is JSON, else its text as it came."""
    text = data.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return Answered(text)
    match body:
        case {"type": "message"}:
            try:
                return _streamed(cast(dict[str, object], body))
            except (KeyError, TypeError) as error:
                return Garbled(f"a message sent whole lacks a field or has one of the wrong type: {error!r}")
        case _:
            return Answered(body)


@dataclass(frozen=True)
class WholeReply:
    """A reply sent whole, read: the events its stream would have carried, none where it is no message, and what they
    fold into."""

    events: tuple[WireEvent, ...]
    body: Written | Answered | Garbled


def whole_reply(data: bytes) -> WholeReply:
    """[LAW:one-source-of-truth] the one fold of a reply sent whole: a message's events and the message they assemble, as
    the stream it stands for; else its JSON or its text as it came, with no events."""
    match unstreamed(data):
        case tuple() as events:
            return WholeReply(events, assemble(events, streamed=False))
        case unread:
            return WholeReply((), unread)


def _streamed(message: Mapping[str, object]) -> tuple[WireEvent, ...]:
    """The events a stream of this whole message would have carried, its usage given at its start, whole already."""
    blocks = [_object(block) for block in _array(message["content"])]
    stop = message.get("stop_reason")
    return (
        _started(message),
        *(
            event
            for index, block in enumerate(blocks)
            for event in (*_block_streamed(index, block), BlockStopped(index))
        ),
        MessageDelta(stop_reason=None if stop is None else _str(stop), usage={}),
        MessageStopped(),
    )


BlockEvent = BlockStarted | TextDelta | ThinkingDelta | SignatureDelta | JsonDelta


def _block_streamed(index: int, block: Mapping[str, object]) -> tuple[BlockEvent, ...]:
    """A whole block as its stream would carry it: opened empty, then what it holds as deltas."""
    match block:
        case {"type": "text", "text": str() as text}:
            return BlockStarted(index, {**block, "text": ""}), TextDelta(index, text)
        case {"type": "thinking", "thinking": str() as thinking, "signature": str() as signature}:
            return (
                BlockStarted(index, {**block, "thinking": "", "signature": ""}),
                ThinkingDelta(index, thinking),
                SignatureDelta(index, signature),
            )
        case {"type": "tool_use", "input": given}:
            # Whatever the input is, it streams as its JSON, so tool_input reads or refuses it as it would a stream's.
            return BlockStarted(index, {**block, "input": {}}), JsonDelta(index, json.dumps(given))
        case _:
            # [LAW:single-enforcer] a block with nothing to stream, one lacking what it would stream, or one hands does
            # not read, opens as it came, and the fold reads or refuses it as it would a streamed one.
            return (BlockStarted(index, block),)


def serialized(written: Written) -> tuple[str, bytes]:
    """A whole message as the API sends it: its content type and its bytes, a stream when it was streamed.

    [LAW:one-source-of-truth] written from the message alone, each block streamed by the rule `_block_streamed` reads a
    whole one with; the envelope is laid out here, and tests/test_wire.py reads both encodings back to `written`.
    """
    message = written.message
    content = [block_param(block) for block in message.content]
    whole: dict[str, object] = {
        "id": message.id,
        "type": "message",
        "role": "assistant",
        "model": message.model,
        "content": content,
        "stop_reason": message.stop_reason,
        "stop_sequence": None,
        "usage": dict(message.usage),
    }
    if not written.streamed:
        return "application/json", json.dumps(whole).encode()
    events: list[tuple[str, Mapping[str, object]]] = [
        ("message_start", {"type": "message_start", "message": {**whole, "content": [], "stop_reason": None}}),
        *(
            frame
            for index, block in enumerate(content)
            for frame in (
                *map(_frame_of, _block_streamed(index, block)),
                ("content_block_stop", {"type": "content_block_stop", "index": index}),
            )
        ),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": message.stop_reason, "stop_sequence": None},
                "usage": dict(message.usage),
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "text/event-stream", b"".join(
        f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events
    )


def _frame_of(event: BlockEvent) -> tuple[str, Mapping[str, object]]:
    match event:
        case BlockStarted(index=index, block=block):
            return "content_block_start", {"type": "content_block_start", "index": index, "content_block": dict(block)}
        case TextDelta(index=index, text=text):
            return "content_block_delta", {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": text},
            }
        case ThinkingDelta(index=index, thinking=thinking):
            return "content_block_delta", {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "thinking_delta", "thinking": thinking},
            }
        case SignatureDelta(index=index, signature=signature):
            return "content_block_delta", {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "signature_delta", "signature": signature},
            }
        case JsonDelta(index=index, partial_json=partial):
            return "content_block_delta", {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "input_json_delta", "partial_json": partial},
            }


# A content-type is a stream when it names text/event-stream, whatever parameters follow.
_EVENT_STREAM = re.compile(r"^\s*text/event-stream\b", re.IGNORECASE)


def is_stream(content_type: str) -> bool:
    return _EVENT_STREAM.match(content_type) is not None


# ── Where a request goes ─────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Stub:
    """A tool result sent as one line in place of its text: the id of the call it answers, and the line."""

    call: str
    line: str


@dataclass(frozen=True)
class Steer:
    """A compaction sent with `prompt` in place of the summarisation prompt Claude Code wrote after the last reply.

    What Claude Code writes after its own prompt stays: the /compact arguments or a PreCompact hook's instructions, and
    the closing reminder.
    """

    prompt: str


@dataclass(frozen=True)
class Tail:
    """`text` added as one more text block at the end of the newest message.

    After the block carrying the request's cache marker, so the cached prefix is what Claude Code sent, and the next
    request, whose history lacks the tail, misses none of it.
    """

    text: str


Change = Stub | Steer | Tail


@dataclass(frozen=True)
class Send:
    """The request goes to the API with these changes made to it, and as it came when there are none."""

    changes: tuple[Change, ...] = ()
    # What the client is given when the API refuses it: the refusal as the API said it, which the client asks again
    # after or not as it decides, or the proxy's own told final, so a client that would ask again ends there instead.
    refusal: Literal["retried", "final"] = "retried"
    # Whether hands wrote the whole request (a side question), not only changed the client's.
    built: bool = False
    # [LAW:types-are-the-program] the exchange's span, which its record carries, as the router chose it: inside the unit
    # of work the request was made for, or the root of a trace of its own for one made for none.
    span: Span = field(kw_only=True)


@dataclass(frozen=True)
class Synthesize:
    """The request is answered by hands and never reaches the API, with `said` as the model's whole reply.

    Kept in the client's history as the model's own words and never spoken. Not empty: to an empty reply Claude Code
    answers "[Your previous response had no visible output. Please continue ...]" and asks again, and its
    history keeps the tool results with no reply after them.
    """

    said: str
    # The exchange's span, as Send's is: a request hands answers itself is still the part of the unit it was made for.
    span: Span


Route = Send | Synthesize


def edited(body: object, changes: Sequence[Change]) -> Mapping[str, object]:
    """A messages request with each change made to it; raises ValueError naming a change that has nothing to change."""
    if not isinstance(body, Mapping):
        raise ValueError("a request with no JSON object for a body has nothing to change")
    request = cast(Mapping[str, object], body)
    lines = {change.call: change.line for change in changes if isinstance(change, Stub)}
    messages = [
        _edited_blocks(message, lambda block: _stubbed(block, lines)) for message in _list(request.get("messages"))
    ]
    stubbed = {
        item.get("tool_use_id")
        for message in messages
        for item in _mappings(_blocks(message))
        if item.get("type") == "tool_result"
    }
    for change in changes:
        # [LAW:no-silent-failure] a change that found nothing to change is a request hands misread, said before it goes.
        match change:
            case Stub(call=call) if call not in stubbed:
                raise ValueError(f"no tool result answers call {call}")
            case Steer(prompt=prompt):
                if not any(text.startswith(COMPACTION_OPENING) for text in asked(read_request(request).messages)):
                    raise ValueError("no message since the last reply holds a compaction prompt to steer")
                since = _since_reply(messages)
                messages[since:] = [_steered(message, prompt) for message in messages[since:]]
            case _:
                pass
    tails: list[object] = [{"type": "text", "text": change.text} for change in changes if isinstance(change, Tail)]
    if tails:
        newest = _mappings(messages[-1:])
        if not newest or not _blocks(newest[0]):
            raise ValueError(f"the newest message is {messages[-1:]!r}, not blocks to append to")
        messages[-1] = {**newest[0], "content": [*_blocks(newest[0]), *tails]}
    return {**request, "messages": messages}


# What Claude Code writes after its compaction prompt, in services/compact/prompt.ts: the instructions it was given, if
# any, then the closing reminder.
COMPACTION_INSTRUCTIONS = "\n\nAdditional Instructions:\n"
COMPACTION_REMINDER = "\n\nREMINDER: Do NOT call any tools."


def _edited_blocks(message: object, edit: Callable[[object], object]) -> object:
    match message:
        case {"content": list()}:
            return {**cast(Mapping[str, object], message), "content": [edit(block) for block in _blocks(message)]}
        case _:
            return message


def _stubbed(block: object, lines: Mapping[str, str]) -> object:
    match block:
        case {"type": "tool_result", "tool_use_id": str() as call} if call in lines:
            return {**cast(Mapping[str, object], block), "content": lines[call]}
        case _:
            return block


def _steered(message: object, prompt: str) -> object:
    """A message with its compaction prompt replaced, whether its content is a string or blocks, as `_texts` reads it."""
    match message:
        case {"content": str() as text}:
            return {**cast(Mapping[str, object], message), "content": _steered_text(text, prompt)}
        case _:
            return _edited_blocks(message, lambda block: _steered_block(block, prompt))


def _steered_block(block: object, prompt: str) -> object:
    match block:
        case {"type": "text", "text": str() as text}:
            return {**cast(Mapping[str, object], block), "text": _steered_text(text, prompt)}
        case _:
            return block


def _steered_text(text: str, prompt: str) -> str:
    if not text.startswith(COMPACTION_OPENING):
        return text
    ends = [at for at in (text.find(COMPACTION_INSTRUCTIONS), text.find(COMPACTION_REMINDER)) if at >= 0]
    if not ends:
        raise ValueError("the compaction prompt has no closing reminder to keep")
    return prompt + text[min(ends) :]


# ── One exchange ─────────────────────────────────────────────────────────────────────────────────────────────────────

Seconds = float  # wall-clock seconds since the epoch, so the proxy's times read beside the audit log's own


@dataclass(frozen=True)
class Sent:
    """A request, classified, as it leaves for the API: its body parsed, or None when it is not JSON."""

    exchange: str
    session: SessionId | None
    kind: Kind
    # The class Claude Code named it in CLASS_HEADER, which `kind` was read from or, where it is not one kind, narrowed by.
    named: str | None
    body: object


@dataclass(frozen=True)
class Received:
    """A request the proxy received, whichever way it is answered: its path, its end-to-end headers, and the bytes its
    conversation goes on from, sent upstream with hands' changes made or, for one hands answers itself, as the client
    sent them. Its headers carry the credentials it was sent with, the client's or, for a request hands built, the ones hands
    gave it, so it is heard and never recorded."""

    exchange: str
    path: str
    headers: tuple[tuple[str, str], ...]
    body: bytes
    # Whether hands wrote the whole request (a side question): its headers carry the credential hands gave it, never one
    # the client sent. Named at every construction: a request left unnamed is taken for the client's.
    built: bool


@dataclass(frozen=True)
class Heard:
    """One event of a streamed reply, as its frame arrived."""

    exchange: str
    event: WireEvent


@dataclass(frozen=True)
class UsageLimitReached:
    """The model's API account has reached its usage limit; `returns` is when access comes back, if the API said."""

    returns: Seconds | None


@dataclass(frozen=True)
class Answering:
    """The head of the API's answer, heard before any of it is passed on: its status, and the spent usage limit it refuses
    under when that is why. So what the client does with the answer, its StopFailure hook included, comes after."""

    exchange: str
    status: int
    limit: UsageLimitReached | None


@dataclass(frozen=True)
class Reached:
    """The API answered: its status, when its first and last bytes arrived, and what the answer said."""

    status: int
    first_byte_at: Seconds
    last_byte_at: Seconds
    reply_bytes: int
    body: Body


@dataclass(frozen=True)
class Unreached:
    """The API was never heard from: the connection failed before a status came back, and the client was told 502."""

    error: str
    failed_at: Seconds


@dataclass(frozen=True)
class Synthetic:
    """hands answered the request itself and the API never saw it: the model was not asked, and `written` is the answer the
    client holds as the model's, as it was sent."""

    written: Written
    answered_at: Seconds


@dataclass(frozen=True)
class Unfinished:
    """The proxy stopped before the API's answer had a head: the client hung up, hands stopped, or the proxy failed, and
    `reason` says which. Whether the API ever saw the request is not known here, and the client had no answer from it."""

    reason: str
    stopped_at: Seconds


# How an exchange ended.
Ending = Reached | Unreached | Synthetic | Unfinished


@dataclass(frozen=True)
class Exchanged:
    """One request and its reply, whole: the wide record of one unit of the proxy's work."""

    exchange: str
    session: SessionId | None
    kind: Kind
    named: str | None
    method: str
    path: str
    request_bytes: int
    # What hands changed of the request before it went on; none for a request that went as it came.
    changes: tuple[Change, ...]
    requested_at: Seconds
    sent_at: Seconds
    reply: Ending
    # The client was answered the proxy's own refusal, told final (x-should-retry: false), in place of the API's answer.
    final: bool
    # [LAW:one-source-of-truth] the exchange's own span: in the trace of the unit of work it was made for, so this record
    # is that unit's part and no second one is kept of it, or the root of a trace of its own for a request made as part of
    # none, so every exchange is in the trace record.
    span: Span


Observed = Sent | Received | Heard | Answering | Exchanged

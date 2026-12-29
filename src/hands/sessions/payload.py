"""The one reader of JSON that crosses into hands: hook payloads, membership files, transcript records."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, cast

from hands.core.session import KEYSTROKES, PromptText, SessionId

# Claude Code's session ids are UUIDs. Anything else could name a path outside the sessions directory.
# [LAW:one-source-of-truth] the characters of a Claude Code session id, which the hook script names its files by too
# (hands.sessions.hookconfig.script): a bracket expression's inside, in a regular expression and in sh's patterns alike.
SESSION_ID_CHARACTERS = "A-Za-z0-9-"
_SESSION_ID = re.compile(f"[{SESSION_ID_CHARACTERS}]+")


class Rejected(Exception):
    """Input that does not parse. The message names what was wrong with it."""


def prompt_text(text: str, what: str) -> PromptText:
    if not text.strip():
        raise Rejected(f"{what} is empty")
    if KEYSTROKES.search(text):
        # A tab is one: typed into a session it cycles the mode, and fritter refuses it by name at the socket.
        # Refusing it here instead means the model is told while it still has the words to fix.
        raise Rejected(f"{what} holds a control character, which would press a key when it is typed")
    if text.endswith("\\"):
        raise Rejected(f"{what} ends with a backslash, which turns the Return that sends it into a newline")
    return PromptText(text)


class NotJson(Rejected):
    """Input that is not JSON at all, beside JSON that is not what was asked for."""


def one_of[T: str](text: str, names: tuple[T, ...], offered: str) -> T:
    """[LAW:parse-dont-validate] the one name in `names` that `text` is; raises Rejected naming what is offered."""
    for name in names:
        if text == name:
            return name
    raise Rejected(f"{offered} {', '.join(names)}, not {text!r}")


@dataclass(frozen=True)
class Payload:
    fields: Mapping[str, object]

    @classmethod
    def parse(cls, raw: bytes) -> Self:
        return cls.of(_decoded(raw), "the JSON")

    @classmethod
    def parse_list(cls, raw: bytes, each: str) -> list[Self]:
        """A JSON list of objects; `each` names one when it is not an object."""
        value = _decoded(raw)
        match value:
            case list():
                return [cls.of(entry, each) for entry in cast(list[object], value)]
            case _:
                raise Rejected(f"the JSON should be a list, got {type(value).__name__}")

    def text(self, key: str) -> str:
        match self._field(key):
            case str() as value:
                return value
            case other:
                raise self._wrong(key, "a string", other)

    def optional_text(self, key: str) -> str | None:
        match self.fields.get(key):
            case None:
                return None
            case str() as value:
                return value
            case other:
                raise self._wrong(key, "a string or null", other)

    def integer(self, key: str) -> int:
        match self._field(key):
            case bool() as other:
                raise self._wrong(key, "an integer", other)
            case int() as value:
                return value
            case other:
                raise self._wrong(key, "an integer", other)

    def optional_integer(self, key: str) -> int | None:
        return None if self.fields.get(key) is None else self.integer(key)

    def optional_number(self, key: str) -> float | None:
        return None if self.fields.get(key) is None else self.number(key)

    def number(self, key: str) -> float:
        match self._field(key):
            case bool() as other:
                raise self._wrong(key, "a number", other)
            case int() | float() as value:
                return float(value)
            case other:
                raise self._wrong(key, "a number", other)

    def mapping(self, key: str) -> Mapping[str, object]:
        value = self._field(key)
        match value:
            case dict():
                return cast(dict[str, object], value)
            case _:
                raise self._wrong(key, "an object", value)

    def items(self, key: str) -> list[object]:
        value = self._field(key)
        match value:
            case list():
                return cast(list[object], value)
            case _:
                raise self._wrong(key, "a list", value)

    def optional_items(self, key: str) -> list[object]:
        """A list that may be left out, which is the same as empty."""
        return [] if self.fields.get(key) is None else self.items(key)

    def flag(self, key: str) -> bool:
        """A flag that must be there: left out, it would be read as whichever answer the caller guessed."""
        match self._field(key):
            case bool() as value:
                return value
            case other:
                raise self._wrong(key, "a boolean", other)

    def optional_flag(self, key: str) -> bool:
        """A flag that may be left out, which is the same as false."""
        return self.fields.get(key) is not None and self.flag(key)

    @classmethod
    def of(cls, value: object, what: str) -> Self:
        """A JSON object found inside another, such as one entry of a list; `what` names it when it is not one."""
        match value:
            case dict():
                return cls(cast(dict[str, object], value))
            case _:
                raise Rejected(f"{what} should be a JSON object, got {type(value).__name__}")

    def session_id(self, key: str = "session_id") -> SessionId:
        value = self.text(key)
        if not _SESSION_ID.fullmatch(value):
            raise Rejected(f"session_id {value!r} is not a Claude Code session id")
        return SessionId(value)

    def _field(self, key: str) -> object:
        try:
            return self.fields[key]
        except KeyError:
            raise Rejected(f"missing field {key!r}") from None

    @staticmethod
    def _wrong(key: str, expected: str, got: object) -> Rejected:
        return Rejected(f"field {key!r} should be {expected}, got {type(got).__name__}")


def _decoded(raw: bytes) -> object:
    try:
        return json.loads(raw)
    except (
        ValueError,
        RecursionError,
    ) as error:  # a JSONDecodeError or UnicodeDecodeError, an integer too long to read, or nesting too deep
        raise NotJson(f"not JSON: {error}") from error

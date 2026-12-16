"""The explicitly chosen API key in Claude Code's private user settings."""

import json
from pathlib import Path
from typing import NewType

from hands.brain import configdir
from hands.sessions.claudestate import STATE
from hands.sessions.files import replace_whole
from hands.sessions.payload import Payload

SOURCE = "ANTHROPIC_API_KEY"


def read(path: Path) -> Payload:
    try:
        return Payload.parse(path.read_bytes())
    except FileNotFoundError:
        return Payload({})


def environment(settings: Payload) -> Payload:
    return Payload.of(settings.fields.get("env", {}), "env")


def selected(brain: Path) -> bool:
    return bool((environment(read(brain / configdir.SETTINGS)).optional_text(SOURCE) or "").strip())


Key = NewType("Key", str)


def parse(text: str) -> Key:
    key = text.strip()
    if not key or any(char.isspace() for char in key):
        raise ValueError("Paste one Anthropic API key without spaces.")
    return Key(key)


def save(brain: Path, key: Key | None) -> None:
    settings = read(brain / configdir.SETTINGS)
    env = dict(environment(settings).fields)
    state = read(brain / STATE)
    answers = Payload.of(state.fields.get("customApiKeyResponses", {}), "key choices")
    previous = environment(settings).optional_text(SOURCE)
    changed = {configdir.key_id(value) for value in (previous, key) if value}
    approved = [item for item in answers.optional_items("approved") if item not in changed]
    rejected = [item for item in answers.optional_items("rejected") if item not in changed]
    if key is None:
        _ = env.pop(SOURCE, None)
    else:
        env[SOURCE] = key
        approved.append(configdir.key_id(key))
    choices = {**answers.fields, "approved": approved, "rejected": rejected}
    replace_whole(brain / STATE, json.dumps({**state.fields, "customApiKeyResponses": choices}), 0o600)
    try:
        replace_whole(brain / configdir.SETTINGS, json.dumps({**settings.fields, "env": env}), 0o600)
    except OSError:
        # [LAW:no-ambient-temporal-coupling] Keep the old selection approved if the new one could not be saved.
        replace_whole(brain / STATE, json.dumps(state.fields), 0o600)
        raise

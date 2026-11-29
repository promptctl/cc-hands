"""The model hands runs on and the context the brain's Claude Code says its session has used: reported by hands' plugin in
the brain as its session starts (`hands/brain/plugin/hooks/report.js`), parsed by the brain's process, and said as hands
starts. [LAW:one-way-deps] here in core, which loads no Pipecat, so the brain's process and the voice both read it."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class RunningOn:
    """The model the brain runs on, and the tokens of context its session has used as Claude Code counts them: the input of
    its last reply, cached or not. None where Claude Code reported none, as it reports none before a reply has used any, so
    no figure is ever said that it did not report: never the window's size in its place (docs/claude-code-behavior.md)."""

    model: str
    context_used: int | None


# Why a start has no report of the model and context used: what came did not parse, or nothing came by the deadline.
type Unreported = Literal["unparsed", "late"]


@dataclass(frozen=True)
class LaunchedOn:
    """The model the brain was launched on, where nothing its Claude Code reported could be read, and why: the model it
    was told to run on, never one it said it runs on, and no context used, which only its report says."""

    model: str
    unreported: Unreported


# [LAW:types-are-the-program] what the brain's start found of the model it runs on: reported, or only launched on.
type FoundOn = RunningOn | LaunchedOn

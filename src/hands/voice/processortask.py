"""A task of a Pipecat processor's own, typed: Pipecat holds it, names it, and says its failure."""

import asyncio
from collections.abc import Coroutine
from typing import cast

from pipecat.processors.frame_processor import FrameProcessor


def task_of(processor: FrameProcessor, coroutine: Coroutine[object, object, None], name: str) -> asyncio.Task[None]:
    """`coroutine` run as a task of `processor`'s, which its task manager knows by `name`.

    [LAW:single-enforcer] the one call of Pipecat's `create_task`, whose task is untyped, so the type a task of hands'
    has is said once."""
    return cast("asyncio.Task[None]", processor.create_task(coroutine, name))  # (untyped in Pipecat)

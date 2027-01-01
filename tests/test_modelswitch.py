"""A switch of hands' model as a run says it: one under way at a time, from its line until hands restarts on it, so a
second is refused before it is said, and one that ends without a restart frees the way."""

import pytest

from hands.core.place import LineDelivery
from hands.core.playback import Labelled
from hands.core.runningon import RunningOn
from hands.core.spoken import spoken
from hands.sessions.payload import Rejected
from hands.voice.microphone import Devices
from hands.voice.modelswitch import BargedIn, Switch, Switches
from hands.voice.offeredmodels import OFFERED_MODELS, OfferedModel
from hands.voice.system import Started, system_text


class Hearing:
    """The speaker as a switch reads it: each line said, heard to its end unless `heard` says otherwise."""

    def __init__(self, *heard: LineDelivery) -> None:
        self.heard_to_end = list(heard)
        self.said: list[str] = []

    async def deliver(self, line: Labelled) -> LineDelivery:
        self.said.append(line.text)
        return self.heard_to_end.pop(0) if self.heard_to_end else "played"


def switch(to: OfferedModel, kept: list[OfferedModel], refusal: str | None = None) -> Switch:
    async def keep() -> None:
        if refusal is not None:
            raise Rejected(refusal)
        kept.append(to)

    return Switch(to, "claude-sonnet-5-5", keep)


async def test_a_switch_asked_for_while_one_is_under_way_is_refused_before_it_is_said_and_after_that_one_is_kept_too() -> (
    None
):
    hearing, kept = Hearing(), list[OfferedModel]()
    switches = Switches(hearing)
    first = await switches.announced(switch("claude-opus-5-5", kept))
    with pytest.raises(Rejected, match="hands is switching to claude-opus-5-5 already"):
        await switches.announced(switch("claude-fable-5-1", kept))
    await first.effect()
    # Kept, hands is restarting: a switch asked for now would be cut off by it.
    with pytest.raises(Rejected, match="hands is switching to claude-opus-5-5 already"):
        await switches.announced(switch("claude-fable-5-1", kept))
    assert (hearing.said, kept) == (
        ["Switching to claude-opus-5-5. I'll be back in a few seconds."],
        ["claude-opus-5-5"],
    )


async def test_a_switch_talked_over_or_whose_keep_fails_frees_the_way_for_the_next() -> None:
    hearing, kept = Hearing("interrupted"), list[OfferedModel]()
    switches = Switches(hearing)
    with pytest.raises(BargedIn):
        await switches.announced(switch("claude-opus-5-5", kept))
    failing = await switches.announced(switch("claude-opus-5-5", kept, refusal="config.toml was saved by hand"))
    with pytest.raises(Rejected):
        await failing.effect()
    await (await switches.announced(switch("claude-fable-5-1", kept))).effect()
    assert kept == ["claude-fable-5-1"]
    assert hearing.said == [
        "Switching to claude-opus-5-5. I'll be back in a few seconds.",
        "Switching to claude-opus-5-5. I'll be back in a few seconds.",
        "The switch to claude-opus-5-5 did not happen: config.toml was saved by hand",
        "Switching to claude-fable-5-1. I'll be back in a few seconds.",
    ]


async def test_an_unavailable_announcement_leaves_the_switch_unapplied_and_can_be_retried() -> None:
    hearing, kept = Hearing("undelivered"), list[OfferedModel]()
    switches = Switches(hearing)
    with pytest.raises(Rejected, match="couldn’t play the announcement"):
        await switches.announced(switch("claude-opus-5-5", kept))
    assert not kept
    outcome = await switches.announced(switch("claude-opus-5-5", kept))
    assert not kept
    await outcome.effect()
    assert kept == ["claude-opus-5-5"]


# The name each model hands offers is heard by, written out: a model it comes to offer fails here until it has one.
NAMES: dict[OfferedModel, str] = {
    "claude-sonnet-5-5": "Sonnet 5.5",
    "claude-opus-5-5": "Opus 5.5",
    "claude-fable-5-1": "Fable 5.1",
}


@pytest.mark.parametrize("model", OFFERED_MODELS)
async def test_a_switch_and_every_refusal_of_one_is_heard_naming_the_model_as_the_start_does(
    model: OfferedModel,
) -> None:
    # hands writes a model by its id as it starts and at a switch, and the brain says aloud the refusals it is handed with
    # the id in them; each crosses the one filter in front of the speaker, so each is heard here as that filter has it.
    hearing, kept = Hearing("interrupted"), list[OfferedModel]()
    switches = Switches(hearing)
    with pytest.raises(BargedIn) as talked_over:
        await switches.announced(switch(model, kept))
    failing = await switches.announced(switch(model, kept, refusal="the file was saved by hand"))
    with pytest.raises(Rejected) as underway:
        await switches.announced(switch(model, kept))
    with pytest.raises(Rejected):
        await failing.effect()
    started = system_text(
        Started(
            after_crash=False,
            running_on=RunningOn(model, None),
            devices=Devices(input="MacBook Pro Microphone", output="MacBook Pro Speakers"),
        )
    )
    name = NAMES[model]
    assert [spoken(line).text for line in (started, *hearing.said, str(talked_over.value), str(underway.value))] == [
        f"hands is up on {name}, its context used not known.",
        f"Switching to {name}. I'll be back in a few seconds.",
        f"Switching to {name}. I'll be back in a few seconds.",
        f"The switch to {name} did not happen: the file was saved by hand",
        f"The user spoke over hands saying it would switch to {name}, so it did not switch.",
        f"hands is switching to {name} already, and is back on it in a few seconds",
    ]

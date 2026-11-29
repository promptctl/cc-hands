"""A switch of hands' model as a run says it: one under way at a time, from its line until hands restarts on it, so a
second is refused before it is said, and one that ends without a restart frees the way."""

import pytest

from hands.core.playback import Labelled
from hands.core.spoken import spoken
from hands.sessions.payload import Rejected
from hands.voice.modelswitch import BargedIn, Switch, Switches
from hands.voice.offeredmodels import OFFERED_MODELS, OfferedModel


class Hearing:
    """The speaker as a switch reads it: each line said, heard to its end unless `heard` says otherwise."""

    def __init__(self, *heard: bool) -> None:
        self.heard_to_end = list(heard)
        self.said: list[str] = []

    async def heard(self, line: Labelled) -> bool:
        self.said.append(line.text)
        return self.heard_to_end.pop(0) if self.heard_to_end else True


def switch(to: OfferedModel, kept: list[OfferedModel], refusal: str | None = None) -> Switch:
    async def keep() -> None:
        if refusal is not None:
            raise Rejected(refusal)
        kept.append(to)

    return Switch(to, "claude-sonnet-5-5", keep)


async def test_a_switch_asked_for_while_one_is_under_way_is_refused_before_it_is_said_and_after_that_one_is_kept_too() -> None:
    hearing, kept = Hearing(), list[OfferedModel]()
    switches = Switches(hearing)
    first = await switches.announced(switch("claude-opus-5-5", kept))
    with pytest.raises(Rejected, match="hands is switching to claude-opus-5-5 already"):
        await switches.announced(switch("claude-fable-5-1", kept))
    await first.effect()
    # Kept, hands is restarting: a switch asked for now would be cut off by it.
    with pytest.raises(Rejected, match="hands is switching to claude-opus-5-5 already"):
        await switches.announced(switch("claude-fable-5-1", kept))
    assert (hearing.said, kept) == (["Switching to claude-opus-5-5. I'll be back in a few seconds."], ["claude-opus-5-5"])


async def test_a_switch_talked_over_or_whose_keep_fails_frees_the_way_for_the_next() -> None:
    hearing, kept = Hearing(False), list[OfferedModel]()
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


@pytest.mark.parametrize("model", OFFERED_MODELS)
async def test_a_switch_and_every_refusal_of_one_is_heard_naming_the_model_as_the_start_does(model: OfferedModel) -> None:
    # hands says a switch's lines, and the brain says aloud the refusals it is handed; each crosses the one filter in front
    # of the speaker, as the start's line does with the id it writes, so each is heard here as that filter has it.
    hearing, kept = Hearing(False), list[OfferedModel]()
    switches = Switches(hearing)
    with pytest.raises(BargedIn) as talked_over:
        await switches.announced(switch(model, kept))
    failing = await switches.announced(switch(model, kept, refusal="config.toml was saved by hand"))
    with pytest.raises(Rejected) as underway:
        await switches.announced(switch(model, kept))
    with pytest.raises(Rejected):
        await failing.effect()
    heard = [spoken(line).text for line in (*hearing.said, str(talked_over.value), str(underway.value))]
    assert len(heard) == 5 and all(spoken(model).text in line and model not in line for line in heard)

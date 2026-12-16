"""What hands' words heard at the desk put to the user, which the follow-up window opens for."""

import pytest

from hands.core.place import ReadbackReceipt, SelectionReceipt
from hands.core.playback import Labelled, Line, Own, hands_says
from hands.voice.handsvoice import asks

PERMISSION = Labelled("Docs asks: may it run make check? Say yes or no.", "the request", ReadbackReceipt())
OVERVIEW = Labelled("Docs, billing, and the release are open.", "the sessions", SelectionReceipt())
NEWS = hands_says("Session docs has exited.")


@pytest.mark.parametrize(
    ("heard", "asked"),
    [
        # A readback that makes a decision available asks by its receipt, though none of its words is put to the listener.
        ((PERMISSION,), (PERMISSION.text,)),
        # A list read back asks only where its words do.
        ((OVERVIEW,), ()),
        (
            (Labelled("Which request do you mean? The first, docs; the second, billing.", "the requests", SelectionReceipt()),),
            ("Which request do you mean?",),
        ),
        # Hands' own lines ask by their words: the brain's permission asks, news of a session does not.
        ((hands_says("May I use git push origin master? Say yes to allow it."),), ("May I use git push origin master?",)),
        ((NEWS,), ()),
        # The brain's reply is read whole: a question that what follows looks ahead from still asks.
        ((Own("Should I push?"), Own("Once you say so I will open the PR.")), ("Should I push?",)),
        ((Own("Done."), Own("It's made.")), ()),
        # A list keeps the paragraph break ahead of it, so the sentence above it asks.
        ((Own("Which one do you want?"), Own("\n\n- docs\n- billing\n")), ("Which one do you want?",)),
        # Everything heard since hands began speaking is read together, whoever's each line is: a question stays asked
        # through news said after it, a choice through the list read back after it, and a decision through the brain's
        # words after it.
        ((Own("Should I push?"), NEWS), ("Should I push?",)),
        ((Own("Which one do you want?"), OVERVIEW), ("Which one do you want?",)),
        ((PERMISSION, Own("Waiting on you.")), (PERMISSION.text,)),
    ],
)
def test_what_hands_words_put_to_the_user(heard: tuple[Line, ...], asked: tuple[str, ...]) -> None:
    assert asks(heard) == asked

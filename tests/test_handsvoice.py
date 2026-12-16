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
        ((Own("Why did it fail?"), Own("The cache was stale.")), ()),
        # A list keeps the paragraph break ahead of it, so the sentence above it asks.
        ((Own("Which one do you want?"), Own("\n\n- docs\n- billing\n")), ("Which one do you want?",)),
        # Each thing said is read on its own, and what one asks stays asked through what is said after it: a question
        # through the news hands passes on, a choice through the list read back, a decision through the brain's words.
        # A question put to nobody in particular too, which read on into the news would be the reply answering itself.
        ((Own("Should I push?"), NEWS), ("Should I push?",)),
        ((Own("Ready to merge?"), NEWS), ("Ready to merge?",)),
        ((Own("Is the build green?"), hands_says("Billing finished.")), ("Is the build green?",)),
        ((Own("Which one do you want?"), OVERVIEW), ("Which one do you want?",)),
        ((Own("Which session should take it?"), OVERVIEW), ("Which session should take it?",)),
        ((hands_says("Docs asks: may it run make check?"), NEWS), ("Docs asks: may it run make check?",)),
        ((PERMISSION, Own("Waiting on you.")), (PERMISSION.text,)),
    ],
)
def test_what_hands_words_put_to_the_user(heard: tuple[Line, ...], asked: tuple[str, ...]) -> None:
    assert asks(heard) == asked

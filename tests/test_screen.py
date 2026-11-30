"""The rule of docs/claude-code-screen.md, conditions 1 to 3, on captures shaped as that document says Claude Code draws
each surface."""

import pytest

from hands.core.screen import Box, Untypable, plain, typable

RULE = "─" * 40
NBSP = " "


@pytest.mark.parametrize(
    "shown",
    [
        pytest.param(f"{RULE}\n❯{NBSP}\n{RULE}\n  ? for shortcuts", id="an idle prompt"),
        pytest.param(f"● Done.\n\n{RULE}\n❯{NBSP}fix the tests\n  and run them\n{RULE}", id="a prompt holding a draft"),
        pytest.param(f"{'─' * 3} plan mode {'─' * 20}\n❯{NBSP}\n{RULE}", id="a top rule carrying a label"),
        pytest.param(f"{RULE}\n❯{NBSP}", id="a prompt row that captures as the pointer and U+00A0 alone"),
        pytest.param(
            f"> earlier text\n❯{NBSP}quoted in the transcript\n\n{RULE}\n❯{NBSP}\n{RULE}",
            id="the transcript imitating a prompt above the real one",
        ),
    ],
)
def test_a_turn_goes_into_the_prompt(shown: str) -> None:
    assert isinstance(typable(shown), Box)


# Each with why the turn does not go in, as hands can tell it from the capture alone.
@pytest.mark.parametrize(
    ("shown", "why"),
    [
        pytest.param(
            " Write file\n Do you want to create notes.txt?\n ❯ 1. Yes\n   2. No, and tell Claude what to do differently",
            "no_input",
            id="a permission dialog",
        ),
        pytest.param(
            f"{RULE}\n❯{NBSP}/com\n{RULE}\n ❯ /compact   Clear history but keep a summary\n   /config",
            "keys_held",
            id="autocomplete below the prompt",
        ),
        pytest.param(f"{RULE}\n❯{NBSP}fix\n{RULE}\n search prompts: fix", "keys_held", id="history search"),
        pytest.param(
            f"{RULE}\n❯{NBSP}\n{RULE}\n no matching prompt: zz", "keys_held", id="history search finding nothing"
        ),
        pytest.param(
            f"● Earlier:\n❯{NBSP}a prompt quoted in the transcript\n Do you want to proceed?\n ❯ 1. Yes\n   2. No",
            "no_input",
            id="transcript text imitating the prompt above a dialog",
        ),
        pytest.param(f"some output\n❯{NBSP}\n{RULE}", "no_input", id="a prompt row with no rule above it"),
        pytest.param(f"❯{NBSP}\n{RULE}", "no_input", id="a prompt row on the screen's first row"),
        pytest.param(f"{RULE}\n❯ hello\n{RULE}", "no_input", id="the pointer followed by an ordinary space"),
        pytest.param("", "no_input", id="a blank screen"),
        pytest.param(
            f"{RULE}\nresearcher{NBSP}\n{RULE}", "no_input", id="another agent viewed, its name in place of the pointer"
        ),
        pytest.param(
            f"{RULE}\n!{NBSP}ls\n{RULE}", "bash_mode", id="bash mode, where the turn would run as a shell command"
        ),
        pytest.param(
            f"some output\n!{NBSP}ls\n{RULE}", "no_input", id="bash mode's prefix with no rule above it, no input box"
        ),
    ],
)
def test_a_turn_does_not_go_into_the_prompt_and_why_is_said(shown: str, why: Untypable) -> None:
    assert typable(shown) == why


def test_the_box_is_what_settles_while_a_turn_draws_above_it() -> None:
    box = f"{RULE}\n❯{NBSP}\n{RULE}\n  esc to interrupt"
    assert (
        typable(f"✻ Thinking… (3s)\n● streamed\n{box}")
        == typable(f"✽ Thinking… (4s)\n● streamed more\n{box}")
        == Box(box, 1, drafted=False)
    )


DIM, INVERSE, RESET = "\x1b[2m", "\x1b[7m", "\x1b[0m"


def _boxed(*rows: str) -> str:
    return "\n".join([RULE, *rows, RULE, f"{DIM}  ? for shortcuts{RESET}"])


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            f'❯{NBSP}{INVERSE}T{RESET}{DIM}ry "fix lint errors"{RESET}', id="the placeholder, with the cursor on it"
        ),
        pytest.param(f'❯{NBSP}{DIM}Try "fix lint errors"{RESET}', id="the placeholder, unfocused"),
        pytest.param(f"{DIM}❯{NBSP}Try{RESET}", id="dim set before the pointer"),
        pytest.param(f"❯{NBSP}{INVERSE} {RESET}", id="the cursor alone"),
        pytest.param(f"❯{NBSP}", id="nothing drawn"),
        pytest.param(f"❯{NBSP}\x1b[38;2;2;7;2m{DIM}Try{RESET}", id="a colour whose numbers read as dim and inverse"),
        pytest.param(f"❯{NBSP}\x1b[58:5:3;2mTry{RESET}", id="dim behind a colon-joined colour"),
        pytest.param(f"\x1b[38;5;4m❯{RESET}{NBSP}{DIM}Try{RESET}", id="the pointer styled apart from its space"),
        pytest.param(
            f"❯{NBSP}\x1b]8;;file:///a\x1b\\{DIM}Try{RESET}\x1b]8;;\x1b\\", id="a hyperlink, which draws nothing"
        ),
    ],
)
def test_an_empty_input_holds_no_words(row: str) -> None:
    box = typable(_boxed(row))
    assert isinstance(box, Box)
    assert not box.drafted


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([f"❯{NBSP}fix it{INVERSE} {RESET}"], id="words, the cursor at their end"),
        pytest.param([f"❯{NBSP}fi{INVERSE}x{RESET} it"], id="the cursor mid-word"),
        pytest.param([f"❯{NBSP}{INVERSE}a{RESET}"], id="one character, the cursor on it"),
        pytest.param([f"❯{NBSP}", f"  second line{INVERSE} {RESET}"], id="words on a later row only"),
        pytest.param([f"❯{NBSP}\x1b[38;5;2mcoloured{RESET}"], id="words in a colour"),
        pytest.param(
            [f"❯{NBSP}", "  ─── notes", f"  words{INVERSE} {RESET}"], id="a draft row that starts with a rule"
        ),
    ],
)
def test_words_in_the_input_are_drafted(rows: list[str]) -> None:
    box = typable(_boxed(*rows))
    assert isinstance(box, Box)
    assert box.drafted


def test_the_box_s_rows_are_plain_text() -> None:
    box = typable(_boxed(f"❯{NBSP}{DIM}Try{RESET}"))
    assert isinstance(box, Box)
    assert "\x1b" not in box.rows
    assert plain(f"{DIM}a{RESET}b") == "ab"


def test_the_box_counts_the_rows_its_input_fills() -> None:
    box = typable(_boxed(f"❯{NBSP}one", "  ─── two", "  three"))
    assert isinstance(box, Box)
    assert box.input == 3


def test_attributes_carry_across_rows_as_tmux_writes_them() -> None:
    # tmux writes no SGR where a row starts in the attributes the row above ended in.
    box = typable("\n".join([f"{DIM}{RULE}", f"❯{NBSP}Try", f"{RESET}{RULE}"]))
    assert isinstance(box, Box)
    assert not box.drafted

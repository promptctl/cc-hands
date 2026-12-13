"""The words of a session’s held dialog, as the host and its narrator describe it."""

import json

from hands.core.session import AskedQuestion, Blocker, Permission, Plan, Question
from hands.core.summaries import bounded

# A tool input is shown to the model whole up to this many characters; a longer one is cut and says so.
_INPUT_SHOWN = 800


def asks(on: Blocker, *, whole_permission: bool = False) -> str:
    match on:
        case Permission(tool=tool, input=input):
            serialized = json.dumps(dict(input), ensure_ascii=False)
            shown = serialized if whole_permission else bounded(serialized, _INPUT_SHOWN)
            return f"is waiting for permission to use {tool} with this input: {shown}."
        case Question(asked=asked):
            # Shown whole, however long: a question cut short cannot be answered.
            return "is asking the user:\n" + "\n".join(
                f"{number}. {_question(question)}" for number, question in enumerate(asked, 1)
            )
        case Plan(text=text):
            # Shown whole, however long: the model can only summarise what it was given.
            return f"has a plan for the user to approve:\n{text}\n"


def _question(question: AskedQuestion) -> str:
    several = " More than one may be chosen." if question.several else ""
    options = "; ".join(
        option.label if option.description is None else f"{option.label} ({option.description})"
        for option in question.options
    )
    return (
        f"{question.question} Options: {options}.{several}"
        if options
        else f"{question.question} Answered in the user's own words."
    )

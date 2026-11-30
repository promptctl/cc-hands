"""lit as the unit layer plays it where `child.run` hands it to `_lit`: a workspace held in memory as lit's export holds
it, listed as `lit ls` lists it, exported as `lit export` exports it, and written as lit writes it. It is held to lit by
the contract in litcontract.py: TestTheFakeLit runs the contract against it, and TestLit against lit itself."""

import asyncio
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import yaml
from fakechildren import NOT_THERE, Answers, Asked, FakeChildren, exited
from fakechildren import Answer as Ended
from litcontract import Refusal, answered

from hands.clock import Clock
from hands.sessions.backlog import Backlog, Described, Lit, read_backlog, read_described
from hands.sessions.child import Ran
from hands.virtualclock import VirtualClock


def issue(
    id: str,
    title: str,
    status: str | None = "open",
    kind: str = "task",
    topic: str = "page",
    description: str | None = None,
    **extra: str,
) -> dict[str, object]:
    """An issue as lit's export holds it; an epic's status is None, since lit exports none for one."""
    made: dict[str, object] = {
        "id": id,
        "title": title,
        "description": f"The words of {title}." if description is None else description,
        "issue_type": kind,
        "topic": topic,
        **extra,
    }
    return (
        made
        if status is None
        else {
            **made,
            "status": status,
            **({"closed_at": "2026-10-19T10:00:00Z"} if status == "closed" and "closed_at" not in extra else {}),
        }
    )


def inside(parent: str, child: str) -> dict[str, object]:
    return {"src_id": child, "dst_id": parent, "type": "parent-child", "created_at": "", "created_by": ""}


def export(
    issues: Sequence[Mapping[str, object]],
    relations: Sequence[Mapping[str, object]],
    comments: Sequence[Mapping[str, object]] = (),
    labels: Sequence[Mapping[str, object]] = (),
    version: int = 5,
) -> bytes:
    """`lit export`'s JSON of `issues`, each ranked in the order given."""
    ranked = [{**each, "rank": f"{at:04d}"} for at, each in enumerate(issues)]
    return json.dumps(
        {
            "version": version,
            "workspace_id": "w",
            "issues": ranked,
            "relations": list(relations),
            "comments": list(comments),
            "labels": list(labels),
            "events": [],
            "purges": [],
            "plan_reviews": [],
        }
    ).encode()


# A workspace as lit holds it: its issues, in rank order, and its relations.
Held = tuple[list[dict[str, object]], list[dict[str, object]]]


@dataclass(frozen=True)
class Outcome:
    """How the fake lit answers a write: whether it makes it, what another writer does first, the reason it fails on
    where it fails, what every read after it answers where that is not the workspace, and whether lit is gone from PATH
    from this call on."""

    writes: bool = True
    meanwhile: Callable[["FakeLit"], object] = lambda _: None
    reason: str | None = None
    reads: "Ended | Refusal | None" = None
    # Set as lit is asked; lit answers only once `answer` is.
    asked: asyncio.Event | None = None
    answer: asyncio.Event | None = None
    gone: bool = False


# The flags of `lit ls` the fake answers, each with whether it takes a value.
_LS_FLAGS = {
    "--sort": True,
    "--columns": True,
    "--ids": True,
    "--parent": True,
    "--status": True,
    "--format": True,
    "--include-archived": False,
    "--include-deleted": False,
}


@dataclass
class FakeLit:
    """lit's workspace for one project, held in memory: its issues in rank order, its relations, its comments and its
    labels; each write of a subcommand answers as its `Outcome` scripts it, and every read as `reads` does where set."""

    issues: list[dict[str, object]]
    relations: list[dict[str, object]]
    outcomes: Mapping[str, Outcome] = field(default_factory=dict[str, Outcome])
    reads: "Ended | Refusal | None" = None
    comments: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    labels: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    # Each subcommand lit was run for, in order.
    calls: list[str] = field(default_factory=list[str])
    # What each run wrote out, in order.
    written_out: list[bytes] = field(default_factory=list[bytes])
    gone: bool = False

    @classmethod
    def of(
        cls,
        held: Held,
        outcomes: Mapping[str, Outcome] | None = None,
        reads: "Ended | Refusal | None" = None,
        comments: Sequence[Mapping[str, object]] = (),
    ) -> "FakeLit":
        """lit holding a copy of `held`, so what it writes changes nothing the test holds."""
        issues, relations = held
        return cls(
            [dict(each) for each in issues],
            [dict(each) for each in relations],
            dict(outcomes or {}),
            reads,
            [dict(each) for each in comments],
        )

    def order(self) -> list[str]:
        return [str(each["id"]) for each in self.issues]

    def parent(self, child: str) -> str | None:
        return next((str(each["dst_id"]) for each in self.relations if each["src_id"] == child), None)

    def walked(self) -> list[dict[str, object]]:
        """Every issue in the order lit lists its tree: each followed directly by what it holds, siblings in rank order.
        A deleted issue holds nothing, nor does a parent the fake keeps no issue of, so what is inside either is among
        the roots at its own rank; one lit lists not otherwise, closed or archived, keeps its place, and what it holds is
        listed there."""
        holders = {each["id"] for each in self.issues if "deleted_at" not in each}
        holding: dict[str | None, list[dict[str, object]]] = {}
        for each in self.issues:
            parent = self.parent(str(each["id"]))
            holding.setdefault(parent if parent in holders else None, []).append(each)

        def under(parent: str | None) -> list[dict[str, object]]:
            return [walked for each in holding.get(parent, []) for walked in (each, *under(str(each["id"])))]

        walked = under(None)
        assert len(walked) == len(self.issues), "the fake lit's parents make no cycle, as lit refuses one"
        return walked

    def note(self, ticket: str, body: str, by: str) -> str:
        id = f"cmt-{len(self.comments)}"
        self.comments.append(
            {
                "id": id,
                "issue_id": ticket,
                "body": body,
                "created_at": f"2026-11-21T10:00:{len(self.comments):02d}Z",
                "created_by": by,
            }
        )
        return id

    def children(self, clock: Clock) -> FakeChildren:
        """What runs lit for hands, on `clock`, answered by this lit."""
        return FakeChildren(clock, {"lit": Answers(self.run)})

    def lit(self) -> Lit:
        """lit as hands runs it, answered by this lit."""
        return Lit(self.children(VirtualClock()), os.environ)

    async def run(self, asked: Asked) -> Ended:
        _, command, *rest = asked.argv
        env, cwd = asked.env, asked.cwd
        self.calls.append(command)
        outcome = self.outcomes.get(command, Outcome())
        self.gone |= outcome.gone
        if self.gone:
            return NOT_THERE
        assert env is not None, "hands runs lit in a directory and an environment it names, its trace among it"
        assert cwd is not None, "hands runs lit in a directory and an environment it names, its trace among it"
        if command in ("ls", "export"):
            if self.reads is not None:
                return answered(self.reads, env, cwd, f"lit {command}")
            out = (
                self.listed(rest)
                if command == "ls"
                else export(self.issues, self.relations, self.comments, self.labels)
            )
            self.written_out.append(out)
            return exited(0, out)
        if outcome.asked is not None and outcome.answer is not None:
            outcome.asked.set()
            await outcome.answer.wait()
        outcome.meanwhile(self)
        ran = self.written(command, rest) if outcome.writes else said("")
        self.reads = outcome.reads or self.reads
        match outcome.reason:
            case None:
                return answered(ran, env, cwd, f"lit {command}")
            case reason:
                return answered(Refusal(reason, f"the fake's {command} stopped"), env, cwd, f"lit {command}")

    def state(self, each: Mapping[str, object]) -> str:
        """The issue's state as lit's listing writes it: its status, an epic's the one its leaves add up to, and what lit
        did with it where it keeps it out of its listing."""
        status = self.status(each)
        retention = "+deleted" if "deleted_at" in each else "+archived" if "archived_at" in each else ""
        resolution = f":{each['resolution']}" if "resolution" in each else ""
        return f"{status}{resolution}{retention}"

    def status(self, each: Mapping[str, object]) -> str:
        """lit's status of the issue: an epic's is closed once it has a leaf and every leaf is closed, in progress once
        any is started or closed, and open otherwise (links internal/model/lifecycle, AllOf), an empty epic, and a ticket
        lit archived or deleted, counting none."""
        if each["issue_type"] != "epic":
            return str(each["status"])
        leaves = list(self.leaves(str(each["id"])))
        if leaves and all(leaf == "closed" for leaf in leaves):
            return "closed"
        return "in_progress" if any(leaf in ("in_progress", "closed") for leaf in leaves) else "open"

    def leaves(self, epic: str) -> Sequence[str]:
        found: list[str] = []
        for child in (
            each
            for each in self.issues
            if self.parent(str(each["id"])) == epic and not {"archived_at", "deleted_at"} & each.keys()
        ):
            found.extend(self.leaves(str(child["id"])) if child["issue_type"] == "epic" else [str(child["status"])])
        return found

    def listed(self, rest: Sequence[str]) -> bytes:
        """What `lit ls` with `rest` writes out of this workspace."""
        flags: dict[str, str] = {}
        at = 0
        while at < len(rest):
            flag = rest[at]
            assert flag in _LS_FLAGS, f"the fake lit lists by no {flag}"
            flags[flag] = rest[at + 1] if _LS_FLAGS[flag] else ""
            at += 2 if _LS_FLAGS[flag] else 1
        assert flags.get("--sort", "rank:asc") == "rank:asc", (
            f"the fake lit lists in rank order alone, not {flags['--sort']}"
        )
        statuses = flags.get("--status", "open,in_progress").split(",")
        ids = None if "--ids" not in flags else flags["--ids"].split(",")
        parents = None if "--parent" not in flags else flags["--parent"].split(",")
        chosen = [
            each
            for each in self.walked()
            if ("archived_at" not in each or "--include-archived" in flags)
            and ("deleted_at" not in each or "--include-deleted" in flags)
            and self.status(each) in statuses
            and (ids is None or each["id"] in ids)
            and (parents is None or self.parent(str(each["id"])) in parents)
        ]
        if flags.get("--format") == "yaml":
            documents = [
                {
                    "id": each["id"],
                    "title": each["title"],
                    "description": each["description"],
                    "type": each["issue_type"],
                    **({} if (parent := self.parent(str(each["id"]))) is None else {"parent": parent}),
                }
                for each in chosen
            ]
            return (
                yaml.safe_dump_all(documents, explicit_start=True, sort_keys=False, allow_unicode=True).encode()
                if documents
                else b""
            )
        columns = flags["--columns"].split(",")
        cells: dict[str, Callable[[Mapping[str, object]], str]] = {
            "id": lambda each: str(each["id"]),
            "state": self.state,
            "type": lambda each: str(each["issue_type"]),
            "topic": lambda each: str(each["topic"]),
            "parent": lambda each: self.parent(str(each["id"])) or "-",
            "title": lambda each: str(each["title"]),
        }
        return "".join(" | ".join(cells[column](each) for column in columns) + "\n" for each in chosen).encode()

    def written(self, command: str, rest: list[str]) -> "Ended | Refusal":
        """Make the write lit is asked for, and answer as lit answers it."""
        flags = {flag: value for flag, value in pairwise(rest) if flag.startswith("--")}
        match command, rest:
            case "rank", [ticket, side, target]:
                moving = next(each for each in self.issues if each["id"] == ticket)
                self.issues.remove(moving)
                at = self.order().index(target) + (side == "--below")
                self.issues.insert(at, moving)
                return said(f"{ticket} [open/task/page/normal] {moving['title']}")
            case "new", _:
                id, kind, parent = f"made-{len(self.issues)}", flags["--type"], flags.get("--parent")
                # At the bottom of its frame, or with --top at the top of it.
                frame = [at for at, each in enumerate(self.issues) if self.parent(str(each["id"])) == parent]
                at = frame[0] if "--top" in rest and frame else len(self.issues)
                self.issues.insert(
                    at,
                    issue(
                        id,
                        flags["--title"],
                        status=None if kind == "epic" else "open",
                        kind=kind,
                        topic=flags["--topic"],
                        description=flags.get("--description", ""),
                    ),
                )
                self.relations += [] if parent is None else [inside(parent, id)]
                return said(f"{id} [open/{kind}/{flags['--topic']}/normal] {flags['--title']}")
            case "parent", ["set", *_]:
                child, epic = flags["--child"], flags["--parent"]
                if self.parent(child) == epic:
                    return Refusal(
                        "state_already_holds",
                        f"relation src={child} dst={epic} type=parent-child already exists, so there is nothing to add",
                    )
                self.relations = [each for each in self.relations if each["src_id"] != child] + [inside(epic, child)]
                return said(f"{child} child of {epic}")
            case "comment", ["add", ticket, *_]:
                return said(f"{ticket} {self.note(ticket, flags['--body'], flags['--by'])}")
            case "done", [ticket, *_]:
                closing = next(each for each in self.issues if each["id"] == ticket)
                closing.update(status="closed", closed_at="2026-11-21T10:00:00Z")
                return said(f"Ticket {ticket} has been closed.")
            case "archive", [ticket, *_]:
                next(each for each in self.issues if each["id"] == ticket).update(archived_at="2026-11-21T10:00:00Z")
                return said(f"{ticket} archived")
            case "delete", [ticket, *_]:
                next(each for each in self.issues if each["id"] == ticket).update(deleted_at="2026-11-21T10:00:00Z")
                return said(f"{ticket} deleted")
            case _:
                raise AssertionError(f"the fake lit makes no {command} {rest}")


def said(words: str) -> Ran:
    """lit's answer to a write it made: its words, and the guidance line after them."""
    return exited(0, f"{words}\ndeeper guidance: lit quickstart update\n".encode())


def with_history(held: Held, comments: Sequence[Mapping[str, object]] = ()) -> FakeLit:
    """lit holding `held`, with `comments`, and years of finished work beside it: an epic of closed tickets, and what
    was said on each."""
    issues, relations = held
    closed = [issue(f"old{n}", f"Old {n}", "closed", description="What it fixed. " * 100) for n in range(300)]
    history = [
        {
            "id": f"old-c{n}",
            "issue_id": f"old{n}",
            "body": "Landed. " * 100,
            "created_at": "2026-09-29T10:00:00Z",
            "created_by": "claude",
        }
        for n in range(300)
    ]
    old = (
        [*issues, issue("old", "Last year", None, "epic"), *closed],
        [*relations, *(inside("old", f"old{n}") for n in range(300))],
    )
    return FakeLit.of(old, comments=[*comments, *history])


async def read(held: Held | FakeLit) -> Backlog:
    """The backlog hands reads of `held`, through `read_backlog` as it reads lit's."""
    lit = held if isinstance(held, FakeLit) else FakeLit.of(held)
    backlog = await read_backlog(lit.lit(), Path("/project"))
    assert isinstance(backlog, Backlog), backlog
    return backlog


async def described(held: Held | FakeLit) -> Described:
    """The backlog hands reads of `held` with its descriptions, through `read_described` as it reads lit's."""
    lit = held if isinstance(held, FakeLit) else FakeLit.of(held)
    read = await read_described(lit.lit(), Path("/project"))
    assert isinstance(read, Described), read
    return read


# What lit answers while another lit holds its store, and in a directory it has no workspace in.
BUSY = Refusal("workspace_busy", "another lit holds the store")
UNTRACKED = Refusal("workspace_not_initialized", "no lit workspace here")

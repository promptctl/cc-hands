"""Whether the shards of a run collected the same tests, which is what puts each test in exactly one of them: every shard cuts
the collection alone (tests/shards.py), so a collection that differs between jobs loses or doubles a test and no job fails.

Each shard records its number, the number of shards, the collection it cut (the groups of weights its tests load, sorted, None
for a run not told, and the paths it was given), and a digest of the test ids it collected; the verdict job of test.yml and
outside.yml holds what they recorded to one with

    python3 -I tests/agreement.py RECORD...

It reads only the standard library, since the verdict job runs on a runner with no environment built.
"""

import hashlib
import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast


def digest(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(ids))).encode()).hexdigest()


@dataclass(frozen=True)
class Record:
    """What a shard recorded: its number of `total`, the collection it cut, and the digest of the ids it collected."""

    shard: int
    total: int
    digest: str
    # The groups of weights and the paths the shard was given, as one value: the shards of one collection are each its 1 to N.
    collection: str


def parsed(text: str) -> Record:
    """[LAW:parse-dont-validate] a shard's record, or a failure quoting what is not one."""
    # (json types what it read as Any: a JSON value, whose object's keys are strings)
    loaded = cast(dict[str, object] | list[object] | str | float | bool | None, json.loads(text))
    fields: dict[str, object] = loaded if isinstance(loaded, dict) else {}
    match (fields.get("shard"), fields.get("total"), fields.get("digest"), fields.get("paths")):
        case (int(shard), int(total), str(collected), list()) if "weights" in fields:
            collection: list[object] = [fields["weights"], fields["paths"]]
            return Record(shard, total, collected, json.dumps(collection))
        case _:
            raise ValueError(f"not a shard's record: {text[:200]}")


def held_to_one(records: Mapping[str, Record]) -> None:
    """Raise unless `records`, each shard's by its name, are every shard of each collection, each once, and one digest in each:
    the shards of a collection cut the tests it collects, and are another collection's no more than a test is."""
    collections: dict[str, dict[str, Record]] = {}
    for name, record in records.items():
        collections.setdefault(record.collection, {})[name] = record
    if not collections:
        raise ValueError("no shard recorded what it collected")
    for held in collections.values():
        held_to_one_collection(held)


def held_to_one_collection(records: Mapping[str, Record]) -> None:
    totals = {record.total for record in records.values()}
    shards = sorted(record.shard for record in records.values())
    if len(totals) != 1 or shards != list(range(1, next(iter(totals)) + 1)):
        raise ValueError(f"the shards that recorded are {shards} of {sorted(totals)}, not each of 1 to N once")
    if len({record.digest for record in records.values()}) != 1 or not all(
        record.digest for record in records.values()
    ):
        listing = "\n".join(
            f"{name}: shard {record.shard} collected {record.digest or 'nothing'}"
            for name, record in sorted(records.items())
        )
        raise ValueError(f"the shards collected different tests, so one may run in none:\n{listing}")


if __name__ == "__main__":
    try:
        held_to_one({each: parsed(Path(each).read_text()) for each in sys.argv[1:]})
    except ValueError as error:
        sys.exit(f"{type(error).__name__}: {error}")

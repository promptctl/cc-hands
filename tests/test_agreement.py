"""tests/agreement.py holds the shards of a run to one collection: every shard of each collection the run cuts (its groups of
weights and its paths), each once, and one digest among a collection's."""

import json

import pytest
from agreement import Record, digest, held_to_one, parsed


def recorded(
    shard: int, total: int, collected: str, weights: list[str] | None = None, paths: tuple[str, ...] = ()
) -> Record:
    return parsed(
        json.dumps({"shard": shard, "total": total, "digest": collected, "weights": weights, "paths": list(paths)})
    )


def test_the_shards_of_a_run_that_collected_the_same_tests_agree() -> None:
    held_to_one({f"collected-{k}": recorded(k, 3, "abc") for k in (1, 2, 3)})


def test_each_collection_is_held_to_its_own_shards_and_digest() -> None:
    held_to_one(
        {
            "a-1": recorded(1, 2, "abc", ["whisper"]),
            "a-2": recorded(2, 2, "abc", ["whisper"]),
            "b-1": recorded(1, 1, "xyz", []),
            "c-1": recorded(1, 1, "uvw", [], ("tests/test_a.py",)),
            "d-1": recorded(1, 1, "rst", [], ("tests/test_b.py", "tests/test_c.py")),
        }
    )


def test_a_collection_with_a_shard_missing_is_refused_whatever_the_others_hold() -> None:
    with pytest.raises(ValueError, match=r"\[1\] of \[2\]"):
        held_to_one({"a-1": recorded(1, 2, "abc", [], ("tests/test_a.py",)), "b-1": recorded(1, 1, "xyz", [])})


def test_a_digest_is_of_the_ids_collected_and_not_of_the_order_or_the_repeats() -> None:
    assert digest(["b", "a", "b"]) == digest(["a", "b"])
    assert digest(["a", "b"]) != digest(["a", "c"])


def test_what_is_not_a_shards_record_is_refused_quoting_it() -> None:
    with pytest.raises(ValueError, match=r'not a shard\'s record: \{"shard": "1"'):
        _ = parsed(json.dumps({"shard": "1", "total": 1, "digest": "abc", "weights": None, "paths": []}))


@pytest.mark.parametrize(
    ("records", "said"),
    [
        ({}, "no shard recorded"),
        ({"collected-1": recorded(1, 3, "abc"), "collected-3": recorded(3, 3, "abc")}, r"\[1, 3\] of \[3\]"),
        ({"collected-1": recorded(1, 2, "abc"), "collected-2": recorded(1, 2, "abc")}, r"\[1, 1\] of \[2\]"),
        ({"collected-1": recorded(1, 2, "abc"), "collected-2": recorded(2, 3, "abc")}, r"of \[2, 3\]"),
        (
            {"collected-1": recorded(1, 2, "abc"), "collected-2": recorded(2, 2, "abd")},
            "collected-2: shard 2 collected abd",
        ),
        ({"collected-1": recorded(1, 2, ""), "collected-2": recorded(2, 2, "")}, "collected nothing"),
    ],
)
def test_anything_but_every_shard_once_with_one_digest_is_refused_naming_what_each_recorded(
    records: dict[str, Record], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        held_to_one(records)

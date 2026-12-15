"""Only an identified, accepted submission and the exact retrieved bytes can advance."""

import plistlib
from pathlib import Path

import pytest
from macpkg import Developer, accepted, digest, require_digest


@pytest.mark.parametrize("status", ["Invalid", "In Progress", "Rejected", "Unknown"])
def test_a_finished_notary_process_is_not_enough_for_acceptance(status: str) -> None:
    with pytest.raises(ValueError, match="not accept"):
        _ = accepted(plistlib.dumps({"id": "submission", "status": status}))


def test_the_accepted_submission_can_be_identified_in_the_release_record() -> None:
    with pytest.raises(ValueError, match="not accept"):
        _ = accepted(plistlib.dumps({"status": "Accepted"}))
    assert accepted(plistlib.dumps({"status": "Accepted", "id": "submission"})) == "submission"


def test_a_different_download_with_the_same_name_is_rejected(tmp_path: Path) -> None:
    package = tmp_path / "Hands.pkg"
    _ = package.write_bytes(b"candidate")
    expected = digest(package)
    require_digest(package, expected)
    _ = package.write_bytes(b"another package")
    with pytest.raises(ValueError, match="differs"):
        require_digest(package, expected)


@pytest.mark.parametrize(("team", "publisher"), [("", "Example"), ("ABCDE12345", "  "), ("* or true", "Example")])
def test_a_release_needs_a_specific_signing_identity(team: str, publisher: str) -> None:
    with pytest.raises(ValueError, match="Developer ID"):
        _ = Developer(team, publisher)

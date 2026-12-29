"""A visitor following an older release must reach its own download and requirements."""

import pytest
from release_notes import introduction


@pytest.fixture
def report() -> dict[str, object]:
    return {
        "version": "1.2.3",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "minimum_macos": "16.3",
        "signer": "Developer ID Application: Example (ABCDE12345)",
    }


def test_download_and_source_addresses_stay_with_the_build(report: dict[str, object]) -> None:
    notes = introduction("v1.2.3", "a" * 40, "b" * 64, report)
    download = "https://github.com/promptctl/cc-hands/releases/download/v1.2.3"
    assert notes.startswith(f"## [Download Hands.pkg]({download}/Hands.pkg)")
    assert f"({download}/Hands-sources.tar)" in notes
    assert f"({download}/SHA256SUMS)" in notes
    assert "(https://github.com/promptctl/cc-hands/blob/v1.2.3/README.md#send-your-first-prompt)" in notes
    assert "macOS 16.3" in notes
    assert "b" * 64 in notes
    assert "/commit/" + "a" * 40 in notes


@pytest.mark.parametrize(
    ("field", "different"),
    [("version", "1.2.4"), ("revision", "c" * 40), ("sha256", "d" * 64), ("signer", "local rehearsal")],
)
def test_another_build_cannot_supply_the_download_notes(report: dict[str, object], field: str, different: str) -> None:
    with pytest.raises(ValueError, match="signed installer"):
        _ = introduction("v1.2.3", "a" * 40, "b" * 64, {**report, field: different})

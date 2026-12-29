"""A Mac preview is installable. Only the complete, accepted draft can go public."""

import hashlib
import json
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest
import release_draft
from candidate import Build
from macpkg import Developer

BUILD = Build("1.2.3", "a" * 40, "44")
SIGNER = Developer("ABCDE12345", "Example")


class Releases:
    def __init__(self, root: Path) -> None:
        self.record = root / "record"
        self.download = root / "download"
        self.download.mkdir()
        self.assets = {
            "Hands.pkg": b"signed",
            "Hands-sources.tar": b"sources",
            "Hands.json": b'{"number": "44"}',
            "constraints.txt": b"locked",
            "hands-1.2.3-py3-none-macosx_12_0_arm64.whl": b"mac",
            "hands-1.2.3-py3-none-linux_aarch64.whl": b"arm",
            "hands-1.2.3-py3-none-linux_x86_64.whl": b"x86",
        }
        self.published: list[int] = []
        self.public_requests: list[str] = []
        self.draft = True
        self.seal()

    def seal(self) -> None:
        manifest = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in self.assets.items() if name != "SHA256SUMS"
        )
        _ = self.record.write_text(manifest)
        self.assets["SHA256SUMS"] = manifest.encode()

    def gh(self, *args: str) -> str:
        match args:
            case ("release", "view", "v1.2.3", *_):
                return json.dumps({"databaseId": 93, "tagName": "v1.2.3", "url": "draft", "isDraft": self.draft})
            case ("release", "download", "v1.2.3", "--dir", folder):
                for name, data in self.assets.items():
                    _ = (Path(folder) / name).write_bytes(data)
                return ""
            case ("api", "--method", "PATCH", endpoint, *fields) if "draft=false" in fields:
                identifier = int(endpoint.rsplit("/", 1)[-1])
                self.published.append(identifier)
                return json.dumps({"id": identifier, "draft": False, "tag_name": "v1.2.3", "html_url": "published"})
            case _:
                raise AssertionError(args)

    def transfer(self, publish_id: int | None = None) -> None:
        release_draft.transfer(BUILD, SIGNER, self.record, self.download, publish_id=publish_id)

    def open_public(self, url: str, *, timeout: int) -> BytesIO:
        prefix = "https://github.com/promptctl/cc-hands/releases/download/v1.2.3/"
        assert url.startswith(prefix)
        assert timeout > 0
        name = url.removeprefix(prefix)
        self.public_requests.append(name)
        if name not in self.assets:
            raise HTTPError(url, 404, "asset unavailable", hdrs=Message(), fp=None)
        return BytesIO(self.assets[name])

    def verify_public(self) -> None:
        release_draft.verify_public(BUILD, SIGNER, self.record, self.download)


@pytest.fixture
def releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Releases:
    releases = Releases(tmp_path)

    def inspect(
        package: Path, expected: str, _expanded: Path, build: Build, wheel: Path, sources: Path, developer: Developer,
    ) -> dict[str, str]:
        assert developer == SIGNER
        assert hashlib.sha256(package.read_bytes()).hexdigest() == expected
        assert wheel.read_bytes() == b"mac"
        assert sources.read_bytes() == b"sources"
        return {"number": build.number}

    monkeypatch.setattr(release_draft, "gh", releases.gh)
    monkeypatch.setattr(release_draft, "inspect_package", inspect)
    monkeypatch.setattr(release_draft, "urlopen", releases.open_public)
    return releases


def test_download_never_promotes_even_a_complete_draft(releases: Releases) -> None:
    releases.transfer()
    assert (releases.download / "Hands.pkg").read_bytes() == b"signed"
    assert releases.published == []


def test_browser_download_can_have_finder_metadata(releases: Releases) -> None:
    _ = (releases.download / ".DS_Store").write_bytes(b"view settings")
    releases.transfer()
    assert releases.published == []


def test_missing_asset_is_identified_before_promotion(releases: Releases) -> None:
    del releases.assets["Hands-sources.tar"]
    with pytest.raises(ValueError, match=r"Hands-sources\.tar"):
        releases.transfer(93)
    assert releases.published == []


def test_mac_preview_is_deliverable_before_linux_wheels(releases: Releases) -> None:
    del releases.assets["hands-1.2.3-py3-none-linux_aarch64.whl"]
    releases.seal()
    releases.transfer()
    with pytest.raises(ValueError, match="Missing Linux"):
        releases.transfer(93)
    assert releases.published == []


def test_publish_only_the_accepted_draft(releases: Releases) -> None:
    releases.transfer(93)
    assert releases.published == [93]


def test_a_different_draft_cannot_replace_the_accepted_one(releases: Releases) -> None:
    with pytest.raises(ValueError, match="draft ID"):
        releases.transfer(62)
    assert releases.published == []


def test_already_published_version_stays_untouched(releases: Releases) -> None:
    releases.draft = False
    with pytest.raises(ValueError, match="unpublished"):
        releases.transfer(93)
    assert releases.published == []


@pytest.mark.parametrize("changed", ["Hands.pkg", "Hands-sources.tar", "SHA256SUMS", "constraints.txt"])
def test_a_changed_download_blocks_publication(releases: Releases, changed: str) -> None:
    releases.assets[changed] = b"changed"
    with pytest.raises(ValueError, match="signing record"):
        releases.transfer(93)
    assert releases.published == []


def test_a_different_build_report_blocks_publication_even_if_transferred_intact(releases: Releases) -> None:
    releases.assets["Hands.json"] = b'{"number": "45"}'
    releases.seal()
    with pytest.raises(ValueError, match="build report"):
        releases.transfer(93)
    assert releases.published == []


def test_public_route_downloads_the_versioned_distribution(releases: Releases, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_account(*_args: str) -> str:
        raise AssertionError("The public check needs no GitHub account")

    monkeypatch.setattr(release_draft, "gh", no_account)
    releases.verify_public()
    assert len(releases.public_requests) == len(releases.assets)
    assert set(releases.public_requests) == releases.assets.keys()
    assert (releases.download / "Hands.pkg").read_bytes() == b"signed"
    assert releases.published == []


def test_public_route_rejects_a_changed_installer(releases: Releases) -> None:
    releases.assets["Hands.pkg"] = b"changed after promotion"
    with pytest.raises(ValueError, match=r"Downloaded Hands\.pkg differs"):
        releases.verify_public()


def test_public_route_reports_an_unavailable_release_asset(releases: Releases) -> None:
    del releases.assets["Hands-sources.tar"]
    with pytest.raises(HTTPError, match="asset unavailable"):
        releases.verify_public()

"""Rehearse the app's speech setup from an empty home, then check a new launch with the network denied."""

import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path


def rehearsal(root: Path, source: Path | None, *, cold: bool) -> None:
    from hands.brain.pinned import Write
    from hands.daemon import desktop, speech
    from hands.daemon.cli import PROCESS_CLOCK
    from hands.sessions.child import SpawnedChildren

    assert Path.home() == root
    home = desktop.application_home(root)
    environment = desktop.environment(os.environ, home, Path(sys.prefix))
    os.environ.clear()
    os.environ.update(environment)
    if cold:
        # A token lookup would try to decode the developer's data, even in offline mode.
        sentinel = root / ".hands/foreign"
        _ = sentinel.write_bytes(bytes([255]))
        hub = Path(environment["HF_HOME"])
        hub.mkdir(parents=True)
        (hub / "token").symlink_to(sentinel)
    seen: set[str] = set()

    def progress(title: str, detail: str) -> bool:
        if title not in seen:
            print(title, detail, flush=True)
            seen.add(title)
        return True

    guide = speech.setup(
        home,
        SpawnedChildren(PROCESS_CLOCK, lambda _: None),
        environment,
        Path(sys.executable),
        lambda _: None,
        progress,
    )
    if source:
        # A fixture supplies bytes only. The app still installs into an empty home and checks every digest.
        files = {asset.pin.url: source / asset.path.relative_to(home.root) for asset in guide.assets}

        async def fixture(url: str, write: Write) -> None:
            with files[url].open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    _ = write(block)

        read: speech.Fetch = fixture
        guide = replace(guide, fetch=read)
    page = guide.page()
    if cold:
        print(page.title, page.detail, flush=True)
        assert page.action == "Download speech"
        assert page.advance
        page = page.advance()
    print(page.title, page.detail, flush=True)
    assert page.title == "Local speech is ready"
    if not cold:
        model = next(
            asset for asset in guide.assets if asset.component == "End of turn" and asset.path.suffix == ".safetensors"
        )
        foreign = model.path.with_name("extra.safetensors")
        foreign.symlink_to(root / ".hands/keep")
        speech.for_voice(home, PROCESS_CLOCK, lambda _: None)
        assert list(model.path.parent.glob("*.safetensors")) == [model.path]
        print("Voice startup isolated extra weights and loaded English sentences offline", flush=True)
    assert (root / ".hands" / "keep").read_text() == "development"
    assert (root / ".hands/foreign").read_bytes() == bytes([255])
    assert (root / "nltk_data/tokenizers/punkt_tab/english/abbrev_types.txt").read_text() == "development"
    assert home.root != root / ".hands"
    print(f"{len(guide.assets)} verified files, {sum(file.size for file in guide.assets)} bytes", flush=True)


def verify(app: Path, source: Path | None) -> None:
    python = app.resolve() / "Contents/Resources/runtime/bin/python3.12"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        (root / ".hands").mkdir()
        _ = (root / ".hands/keep").write_text("development")
        english = root / "nltk_data/tokenizers/punkt_tab/english"
        english.mkdir(parents=True)
        _ = (english / "abbrev_types.txt").write_text("development")
        env = {"HOME": str(root), "CFFIXED_USER_HOME": str(root), "PATH": "/usr/bin:/bin"}
        command = [str(python), "-IB", str(Path(__file__).resolve())]
        offline = ["/usr/bin/sandbox-exec", "-f", str(Path("tests/offline.sb").resolve())]
        cold = [*command, "download", str(root)]
        if source:
            print("Using supplied speech files. The public download still needs a live check.", flush=True)
            cold = [*offline, *cold, str(source.resolve())]
        _ = subprocess.run(cold, check=True, env=env, cwd=root)
        _ = subprocess.run([*offline, *command, "offline", str(root)], check=True, env=env, cwd=root)


if __name__ == "__main__":
    if sys.argv[1:2] in (["download"], ["offline"]):
        rehearsal(Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None, cold=sys.argv[1] == "download")
    elif len(sys.argv) == 2:
        verify(Path(sys.argv[1]), None)
    elif len(sys.argv) == 4 and sys.argv[2] == "--from-cache":
        verify(Path(sys.argv[1]), Path(sys.argv[3]))
    else:
        raise SystemExit("Usage: verify-mac-speech.py Hands.app [--from-cache REHEARSAL_DATA]")

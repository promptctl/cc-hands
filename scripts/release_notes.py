"""Prepare the opening of the GitHub draft from the verified Mac build."""

import json
import sys
from pathlib import Path

from candidate import digest, release_version

REPOSITORY = "https://github.com/promptctl/cc-hands"


def introduction(tag: str, revision: str, package_hash: str, report: dict[str, object]) -> str:
    version = release_version(tag)
    match report:
        case {
            "version": str(built), "revision": str(commit), "sha256": str(checksum),
            "minimum_macos": str(floor), "signer": str(signer),
        } if (
            (built, commit, checksum) == (version, revision, package_hash)
            and floor and signer.startswith("Developer ID Application: ")
        ):
            pass
        case _:
            raise ValueError("The signed installer report must match the tag, commit and package.")

    # [LAW:no-ambient-temporal-coupling] A bookmarked release must keep serving its own installer.
    files = f"{REPOSITORY}/releases/download/{tag}"
    return f"""## [Download Hands.pkg]({files}/Hands.pkg)

**Hands {version}** for Apple silicon · macOS {floor} or later · English

Open **Hands.pkg** and stay online for setup. Sign in with an account that has Claude Code access.
After the voice check, open a new terminal in your project and start `claude`.
Review any trust prompt there. Hold right Shift, ask
“Which sessions are open?” and release. [Send your first prompt]({REPOSITORY}#send-your-first-prompt).

**Updating?** Finish your draft, end any call and choose **Quit Hands** from the hand menu.
Leave your project terminals open. Open the package to update or repair Hands.
If you also run Hands from source, stop that instance and use **Project Terminal…** for the app.

**Need help?** Choose **Check setup** to try the microphone or check your projects.
Run `hands recall` in the project terminal to see recent exchanges. The voice check shows the
data folder. Hands stores recordings in `clips/app` and history in `audit/app` there.
If `~/.hands` was already in use, look under `~/Library/Application Support/com.promptctl.hands/`.

**Phone privacy.** Audio travels directly between the phone and Mac. The address service receives
the Mac’s local network addresses and public certificate request. Closing a call leaves companion
tabs authorized. Choose **Disconnect and revoke** or **Quit Hands** to end access.

[Source bundle]({files}/Hands-sources.tar) · [Checksums]({files}/SHA256SUMS) · [Commit]({REPOSITORY}/commit/{commit})

Hands.pkg SHA-256 `{checksum}`
"""


if __name__ == "__main__":
    tag, revision, directory = sys.argv[1:]
    assets = Path(directory)
    report: dict[str, object] = json.loads((assets / "Hands.json").read_text())
    print(introduction(tag, revision, digest(assets / "Hands.pkg"), report), end="")

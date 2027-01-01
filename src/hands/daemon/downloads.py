"""What local speech requires and what the person has chosen to download."""

from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial

from hands.daemon import speech
from hands.daemon.operations import Cancellation, Failure, Operation, Stopped
from hands.daemon.panels import Button, Panel
from hands.voice.speechfiles import Asset, embeddings, phone_runtime
from hands.voice.voicechoice import DEFAULT, Voice, chosen, spoken, voice_files

PURPOSE = {
    "English transcription": "Whisper · final transcript",
    "Live speech": "Nemotron · hear interruptions as you speak",
    "Speaker detection": "Distinguish speakers",
    "End of turn": "Know when you finish speaking",
    "Spoken replies": f"Pocket TTS · reply in {spoken(DEFAULT)}",
    "English sentences": "Split replies into sentences",
    "Wake word": "Recognize “Hey Hands” on this Mac",
}


def present(asset: Asset) -> bool:
    try:
        return asset.path.stat().st_size == asset.size
    except FileNotFoundError:
        return False


@dataclass(frozen=True)
class Inventory:
    remaining: int
    installed: int
    details: str
    can_speak: bool
    extras: tuple[tuple[Voice, Asset, bool], ...]
    problem: str = ""


def inventory(setup: speech.Setup, damaged: tuple[Asset, ...] = ()) -> Inventory:
    try:
        return inspect(setup, damaged)
    except OSError as error:
        return Inventory(0, 0, "", False, (), f"Check access to the speech folder. {error}")


def inspect(setup: speech.Setup, damaged: tuple[Asset, ...]) -> Inventory:
    required: dict[str, int] = {}
    missing: dict[str, int] = {}
    for file in setup.assets:
        name = file.component
        required[name] = required.get(name, 0) + file.size
        if file in damaged or not present(file):
            missing[name] = missing.get(name, 0) + file.size
    remaining = sum(missing.values())
    extras = tuple(
        (voice, asset, present(asset)) for voice, asset in embeddings(setup.home).items() if voice != DEFAULT
    )
    installed = sum(required.values()) - remaining + sum(asset.size for _, asset, kept in extras if kept)
    lines = []
    for name, size in required.items():
        status = "installed" if name not in missing else f"{speech.amount(missing[name])} left"
        lines.append(f"{PURPOSE.get(name, name)}   {speech.amount(size)} · {status}")
    phone = sum(file.size for file in phone_runtime(setup.home) if not present(file))
    if phone:
        lines.append(f"\nPhone wake word · {speech.amount(phone)} on first use on your phone.")
    return Inventory(remaining, installed, "\n".join(lines), "Spoken replies" not in missing, extras)


class Phase(Enum):
    RUNNING = auto()
    PAUSING = auto()
    PAUSED = auto()
    CANCELLING = auto()


@dataclass
class Transfer:
    install: Callable[[speech.Setup], speech.Result]
    staging: speech.Staging
    stop: Cancellation
    phase: Phase = Phase.RUNNING
    message: str = "Checking installed files…"

    def progress(self, title: str, detail: str) -> None:
        self.message = f"{title} · {detail}"

    def run(self, setup: speech.Setup) -> speech.Result:
        try:
            self.stop.check()
            return self.install(replace(setup, progress=self.progress, stop=self.stop, staging=self.staging))
        except speech.Interrupted as error:
            return error.result()
        except Stopped:
            return speech.Suspended("Paused", "Completed files are saved.")


class Downloads:
    """A transfer owns the writer until its worker returns, including cancellation cleanup."""

    def __init__(self, setup: speech.Setup, worker: Executor) -> None:
        self.setup = setup
        self.work = Operation[speech.Result](worker)
        self.current: Transfer | None = None
        self.result: speech.Result | None = None

    def begin(self, install: Callable[[speech.Setup], speech.Result]) -> None:
        if self.current:
            raise RuntimeError("Resume or cancel the current download first.")
        self.submit(Transfer(install, speech.Staging(), Cancellation()))

    def submit(self, transfer: Transfer) -> None:
        self.work.begin(partial(transfer.run, self.setup))
        self.current = transfer

    def pause(self) -> None:
        if self.current and self.current.phase == Phase.RUNNING:
            self.current.phase = Phase.PAUSING
            self.current.stop.stop()

    def resume(self) -> None:
        if self.current and self.current.phase == Phase.PAUSED:
            self.submit(Transfer(self.current.install, self.current.staging, Cancellation()))

    def cancel(self) -> None:
        if transfer := self.current:
            transfer.phase = Phase.CANCELLING
            transfer.stop.stop()
            if not self.work.busy:
                self.finish(transfer, None)

    def close(self) -> None:
        self.cancel()
        if (task := self.work.pending) and (transfer := self.current):
            task.add_done_callback(lambda _: transfer.staging.discard())

    def finish(self, transfer: Transfer, result: speech.Result | None) -> None:
        self.current = None
        transfer.staging.discard()
        self.result = result or speech.Result("Download cancelled", "Completed files are saved.")

    def collect(self) -> speech.Result | None:
        outcome = self.work.take()
        transfer = self.current
        if outcome is None or not transfer:
            return None
        if isinstance(outcome, Failure):
            outcome = speech.NeedsCheck("Couldn’t finish the download", outcome.message)
        if isinstance(outcome, speech.Suspended):
            if transfer.phase == Phase.CANCELLING:
                self.finish(transfer, None)
            else:
                transfer.phase = Phase.PAUSED
                if isinstance(outcome, speech.Disconnected):
                    transfer.message = f"{outcome.title} · {outcome.detail}"
        else:
            self.finish(transfer, outcome)
        return outcome

    def progress(self) -> Panel | None:
        current = self.current
        if not current:
            return None
        cancel = Button(("cancel-transfer", current.staging), "Cancel download", self.cancel)
        match current.phase:
            case Phase.PAUSED:
                return Panel("Paused", current.message + "\nResume continues this file if the host supports it.",
                             (Button(("resume-transfer", current.staging), "Resume", self.resume), cancel))
            case Phase.PAUSING:
                return Panel("Pausing…", current.message, (cancel,))
            case Phase.CANCELLING:
                return Panel("Cancelling…", current.message)
            case Phase.RUNNING:
                return Panel("Installing speech", current.message,
                             (Button(("pause-transfer", current.staging), "Pause", self.pause), cancel))


def extra(name: Voice, remove: bool, setup: speech.Setup) -> speech.Result:
    asset = embeddings(setup.home)[name]
    speech.private(setup.home, asset.path)
    if remove:
        with voice_files(setup.home, removing=True):
            if name == chosen(setup.home):
                return speech.Result("This is your current voice", "Choose another voice in Audio before removing it.")
            asset.path.unlink(missing_ok=True)
        return speech.Result("Voice removed", spoken(name))

    def progress(received: int) -> None:
        setup.show(spoken(name), f"{speech.amount(asset.size - received)} left")

    if not speech.complete(asset, setup.stop):
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        setup.receive(asset, progress, deadline=speech.VOICE_DEADLINE)
    return speech.Result("Voice installed", f"Choose {spoken(name)} in Audio.")


class Library:
    """[LAW:one-source-of-truth] The last required check survives every optional operation."""

    def __init__(self, setup: speech.Setup, worker: Executor) -> None:
        self.setup = setup
        self.required = Downloads(setup, worker)
        self.issue: speech.NeedsCheck | None = None
        self.optional = Downloads(setup, worker)
        self.extras = False
        self.files = inventory(setup)
        self.free = self.space()

    def refresh(self) -> None:
        damaged = self.issue.missing if isinstance(self.issue, speech.DownloadOffer) else ()
        self.files = inventory(self.setup, damaged)
        self.free = self.space()

    def space(self) -> int | None:
        try:
            return self.setup.free()
        except OSError:
            return None

    def collect(self) -> None:
        required = self.required.collect()
        optional = self.optional.collect()
        if isinstance(required, speech.Ready):
            self.issue = None
        elif isinstance(required, speech.NeedsCheck):
            self.issue = required
        if required or optional:
            self.refresh()

    def close(self) -> None:
        self.required.close()
        self.optional.close()

    def failed(self) -> None:
        self.issue = self.issue or speech.NeedsCheck("Check speech files", "Voice couldn’t load local speech. Check and repair here.")

    @property
    def ready(self) -> bool:
        return not (self.files.problem or self.files.remaining or self.required.current or self.issue)

    @property
    def status(self) -> str:
        if transfer := self.required.current:
            return "Speech download paused" if transfer.phase == Phase.PAUSED else transfer.message
        if self.files.problem:
            return self.files.problem
        if self.issue:
            return "Repair speech files"
        if self.files.remaining:
            return f"{speech.amount(self.files.remaining)} needed for speech"
        if optional := self.optional.current:
            return f"Additional voice · {optional.message}"
        return "Speech files installed"

    def toggle(self) -> None:
        self.extras = not self.extras

    def download(self, consent: int) -> None:
        self.required.begin(lambda setup: setup.install(consent))

    def panel(self, active: bool) -> Panel:
        lane = self.optional if self.extras else self.required
        switch = Button(("show-extras", not self.extras), "Speech downloads" if self.extras else "Additional voices…", self.toggle)
        if progress := lane.progress():
            return replace(progress, buttons=(*progress.buttons, switch))
        if self.files.problem:
            return Panel("Can’t read speech files", self.files.problem, (Button("refresh-files", "Check again", self.refresh),))
        summary = lane.result if self.extras else self.issue or lane.result
        note = f"{summary.title} · {summary.detail}\n\n" if summary else ""
        if self.extras:
            voices = tuple(
                Button(("extra-voice", name, kept), ("Remove " if kept else "Install ") + spoken(name),
                       partial(lane.begin, partial(extra, name, kept)), speech.amount(file.size))
                for name, file, kept in self.files.extras
            )
            return Panel("Additional voices", note + "Optional · Select your speaking voice in Audio.", (switch, *voices))
        remaining = self.files.remaining
        space = "Free space unavailable" if self.free is None else f"{speech.amount(self.free)} free"
        total = f"{speech.amount(self.files.installed)} installed · {space}"
        buttons = [switch]
        if isinstance(summary, speech.DownloadOffer):
            buttons.insert(0, Button(("download", summary.required), f"Repair · {speech.amount(summary.required)}",
                                     partial(self.download, summary.required)))
        elif remaining:
            buttons.insert(0, Button(("download", remaining), f"Download {speech.amount(remaining)}",
                                     partial(self.download, remaining)))
        elif not active:
            buttons.insert(0, Button(("download", 0), "Check and repair", partial(self.download, 0)))
        return Panel("Speech for this Mac", note + total + "\n\n" + self.files.details, tuple(buttons))

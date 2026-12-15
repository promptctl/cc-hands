"""The desktop's local speech downloads. Keep the runtime revisions with the file digests that verify them."""

from dataclasses import dataclass
from pathlib import Path

from hands.sessions.home import Home
from hands.voice import dtln, ortweb, wakemodels
from hands.voice.pinnedfile import Pin


@dataclass(frozen=True)
class Asset:
    component: str
    path: Path
    pin: Pin
    size: int


@dataclass(frozen=True)
class Snapshot:
    repo: str
    revision: str
    files: tuple[tuple[str, int, str], ...]

    def mlx_path(self) -> Path:
        """A revision already present needs no listing from the hub, including on an offline Mac."""
        from huggingface_hub import is_offline_mode, snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS, get_model_path

        try:
            return Path(
                snapshot_download(
                    self.repo,
                    revision=self.revision,
                    local_files_only=True,
                    allow_patterns=list(DEFAULT_ALLOW_PATTERNS),
                )
            )
        except LocalEntryNotFoundError:
            if is_offline_mode():
                raise
            return get_model_path(self.repo, revision=self.revision)

    def assets(self, cache: Path, component: str) -> list[Asset]:
        # [LAW:one-source-of-truth] These are the same revision directories the pinned hub client
        # looks up offline. Store regular files, like a hub cache on a volume without symlink support.
        directory = cache / "hub" / ("models--" + self.repo.replace("/", "--")) / "snapshots" / self.revision
        base = f"https://huggingface.co/{self.repo}/resolve/{self.revision}"
        return [
            Asset(component, directory / name, Pin(name, f"{base}/{name}", digest, self.revision), size)
            for name, size, digest in self.files
        ]


WHISPER = Snapshot(
    "mlx-community/whisper-large-v3-turbo",
    "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
    (
        ("config.json", 268, "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379"),
        ("weights.safetensors", 1_613_977_612, "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6"),
    ),
)

TURN = Snapshot(
    "mlx-community/smart-turn-v3",
    "74af1538ebace37b0fcc667a6a8a3d902d73eee0",
    (
        ("config.json", 351, "44492cae08ddac368d225a153db31e570af46e0d62b7aff459ae2b19b01caed7"),
        ("model.safetensors", 32_010_016, "12d072e170f17145340ffcc4318530249faca9704748d16130a325ddb7ac2cd6"),
    ),
)

DIARIZER = Snapshot(
    "mlx-community/Nemotron-3-Diarization",
    "59ed2dbfc1346dcea9d423c71306a3a2499c568f",
    (
        ("config.json", 1_521, "f215091252bc54f8dcc7d682962a659e03a6bcb26d1c86e4728b8c6730130eb4"),
        ("model.safetensors", 198_632_220, "21e8427d1795c9c46c5800f56b16061734ffd0dcadd71d9bcf0b4d6ef7261da5"),
    ),
)

STREAMING = Snapshot(
    "nvidia/nemotron-speech-streaming-en-0.6b",
    "ebe59e5a817142986528bbbee5dba8db7b38ed50",
    (
        ("config.json", 1_284, "dffe850bc79ad2b0f8117804502b24d2c4a445aafbed4c1e40f8d78e0cb44065"),
        ("generation_config.json", 192, "6ce531b39df8046cc8dbbe29dc64458b72972011d4717e160e6efb2c1af198d1"),
        ("model.safetensors", 2_472_413_604, "bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473"),
        ("processor_config.json", 525, "cf35efc9abdd0963db7e96967f8a91d9c8243803b9f6bbd900aa936ee3ce42f3"),
        ("tokenizer.json", 400_216, "60dc0361763fa3cd62df60f34fca3e61134676a939967853931db5f3869b2db2"),
        ("tokenizer_config.json", 270, "0665bee664daf39a155e5ee013bb1d885c58b4901994abc07b9a6b3904cce132"),
    ),
)

SPEAKER = Snapshot(
    "kyutai/pocket-tts-without-voice-cloning",
    "d29db7978e464fb90cb3359ee0c69a273b9142cc",
    (
        (
            "languages/english/model.safetensors",
            219_029_196,
            "be9c6b4876d3f30740a8225dfcaa2e43dc4aeb753c15272735bee16bbb4abb0a",
        ),
        (
            "languages/english/tokenizer.model",
            59_339,
            "d461765ae179566678c93091c5fa6f2984c31bbe990bf1aa62d92c64d91bc3f6",
        ),
    ),
)

CHARLES = Snapshot(
    "kyutai/pocket-tts-without-voice-cloning",
    "e041936c75475d350b405bc870bcf7c22da4e9e6",
    (
        (
            "languages/english/embeddings/charles.safetensors",
            6_194_424,
            "299edc20182eeccfbf94e308626f259da4fbf339daa8d5905218f2b1774639b8",
        ),
    ),
)

SENTENCES = Pin(
    "punkt_tab.zip",
    "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt_tab.zip",
    "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    "NLTK English sentence data",
)


def local_sentences(home: Home) -> None:
    """Prime Pipecat's cached tokenizer only after the app's own data is in place.
    Its lazy initializer otherwise downloads to the user's home when the directory is missing.
    """
    from nltk import data
    from pipecat.utils.string import match_endofsentence

    directory = home.root / "cache/nltk_data"
    if data.path[:1] != [str(directory)] or not (directory / "tokenizers/punkt_tab/english").is_dir():
        raise LookupError("Cannot find the app’s English sentence data")
    if not match_endofsentence("Hands here. I can hear you."):
        raise ValueError("No English sentence boundary")


def inventory(home: Home) -> tuple[Asset, ...]:
    cache = home.root / "cache"
    hub = cache / "huggingface"
    return (
        *WHISPER.assets(hub, "English transcription"),
        *STREAMING.assets(hub, "Live speech"),
        *DIARIZER.assets(hub, "Speaker detection"),
        *TURN.assets(hub, "End of turn"),
        *SPEAKER.assets(hub, "Spoken replies"),
        *CHARLES.assets(hub, "Charles’s voice"),
        Asset("English sentences", cache / SENTENCES.name, SENTENCES, 4_319_076),
        *(
            Asset("Echo cancellation", cache / dtln.MODEL_DIRECTORY / pin.name, pin, size)
            for pin, size in zip(dtln.pins(), (17_358_136, 24_163_668), strict=True)
        ),
        Asset("Wake word", home.wake_word / wakemodels.MELSPECTROGRAM.name, wakemodels.MELSPECTROGRAM, 1_087_958),
        Asset("Wake word", home.wake_word / wakemodels.EMBEDDING.name, wakemodels.EMBEDDING, 1_326_578),
        *(
            Asset("Phone wake word", home.onnx_runtime / file.pin.name, file.pin, size)
            for file, size in zip(ortweb.BUILD.files, (77_024, 14_848_852), strict=True)
        ),
    )

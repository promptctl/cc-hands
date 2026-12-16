"""The desktop's local speech downloads. Keep the runtime revisions with the file digests that verify them."""

from dataclasses import dataclass
from pathlib import Path

from hands.sessions.home import Home
from hands.voice import dtln, ortweb, wakemodels
from hands.voice.pinnedfile import Pin
from hands.voice.voicechoice import DEFAULT, Voice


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

# Public English voice states from the revision Pocket resolves by name. Only the default
# belongs to setup. Every other state is optional and downloaded when the person asks for it.
EMBEDDINGS = Snapshot(
    SPEAKER.repo,
    "e041936c75475d350b405bc870bcf7c22da4e9e6",
    tuple(
        (f"languages/english/embeddings/{name}.safetensors", size, digest)
        for name, size, digest in (
            ("alba", 6_194_424, "69c32db63ca56843d994f81f343f62e0bf2d73f7e4c9bc73e44bb1110b1d8845"),
            ("anna", 7_816_440, "5ea82f78db006c9fd34e32ddd5aae82674b5b32646097977436458d00af80dfa"),
            ("azelma", 7_963_896, "9f3e69f29075f991fd47774566865ef0e0e637cb5a35992c9919761b5b84b1de"),
            ("bill_boerst", 6_735_096, "75610127d44e0b05b442154f80f89f993df235aecc6cad7070f11000d006c188"),
            ("caro_davy", 5_260_536, "a5961b63a2e7a5cfd7edc383aa9042fb70fd14a9dee6310cdc633881a7f2449a"),
            ("charles", 6_194_424, "299edc20182eeccfbf94e308626f259da4fbf339daa8d5905218f2b1774639b8"),
            ("cosette", 6_194_424, "c4fdc15f5a3a20c44dd0064a37e87d15d25562936e8dbad7e07b9832015a545d"),
            ("eponine", 6_931_704, "bda3b76a384ff355fe0350736387765946304ae8ca16e59f60ea3296a1c99cc6"),
            ("estelle", 8_258_808, "ccebef7f51762c7fc08870f5ecf268e8713551ae2c9f7984ddaec0c1e1c77153"),
            ("eve", 6_538_488, "ea9c2faf862a6c9d2cb61910fdf02842ae56940382cc8c1000fdb1b43269692b"),
            ("fantine", 6_538_488, "51a8a4355d7f912d4959e4b1918314fda85ad47eba0a33a1d78a4a505d3465f5"),
            ("george", 6_243_576, "0c1c6c57c55a98d81254b33728150c7776f40647fe95258d1a6c1a02780b5d02"),
            ("giovanni", 4_621_552, "a5ee718157ec1c6fd9c1e66a7733c7e6337d474a74a7da756455d27717885c59"),
            ("jane", 7_374_072, "37386227ca8ec5bf1b8e516c13d132ce5ff5437a304fe90129a1c62f41d9a008"),
            ("javert", 6_194_424, "0ae88e03ca4e76a0e16cbf321a807428febda9d9e9bc0358c02e7f9c9e2c263b"),
            ("jean", 6_194_424, "90be4b8f50bb4d2dbe27e3fb4e31417cf6a57928931f0a60426a1748821a3d12"),
            ("juergen", 6_243_576, "e74d67b38339fc01118e3bbe2c90d6d40e601b161dbf7be906421956ba80a532"),
            ("lola", 5_948_664, "34972e86b07b17272a8061460054a08119399cace9454979052b9e2d96664e8c"),
            ("marius", 6_194_424, "04f84efcb77a0547ba582c058db496f7ff4920891d49d37b9950d128422582a8"),
            ("mary", 6_194_424, "a8f2adf260cab966fe0a113d6b549d6efdeaa79de544ae0ff34b5b6a41445a59"),
            ("michael", 7_275_768, "8937f724ac4719b9aa51ea0ba1f18f9de0af7a663ad6263558266c1a53c9722d"),
            ("paul", 6_980_856, "ed7a019168f94dfe77009f1b0de59387abc6fbb0db954d38ce722ecb77da61aa"),
            ("peter_yearsley", 3_736_816, "dd977a6e15591e347c9a23fa7cc09e35a65b462917f5eeb162baff6dc9e3f685"),
            ("rafael", 6_194_424, "ac19f099f6cd839875a629c3e2e91e0dfc2c197acf2875db168d0ae244fb58bd"),
            ("stuart_bell", 5_260_536, "5a49da7ca5df05d02587ec4a0981c0d318e045f68e24423c4203ce474d9b33dc"),
            ("vera", 6_735_096, "4bf50ddd957b5d218b264fdcf18efbbc7384d12da3eca98ca19b9e8dd6976acc"),
        )
    ),
)


def embeddings(home: Home) -> dict[Voice, Asset]:
    return {
        Voice(asset.path.stem): asset
        for asset in EMBEDDINGS.assets(home.root / "cache/huggingface", "Spoken replies")
    }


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
        embeddings(home)[DEFAULT],
        Asset("English sentences", cache / SENTENCES.name, SENTENCES, 4_319_076),
        *(
            Asset("Echo cancellation", cache / dtln.MODEL_DIRECTORY / pin.name, pin, size)
            for pin, size in zip(dtln.pins(), (17_358_136, 24_163_668), strict=True)
        ),
        Asset("Wake word", home.wake_word / wakemodels.MELSPECTROGRAM.name, wakemodels.MELSPECTROGRAM, 1_087_958),
        Asset("Wake word", home.wake_word / wakemodels.EMBEDDING.name, wakemodels.EMBEDDING, 1_326_578),
    )


def phone_runtime(home: Home) -> tuple[Asset, ...]:
    """The phone requests these files from the Mac when its browser loads the detector."""
    return tuple(
        Asset("Phone wake word", home.onnx_runtime / file.pin.name, file.pin, size)
        for file, size in zip(ortweb.BUILD.files, (77_024, 14_848_852), strict=True)
    )

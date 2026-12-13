"""The speech models hands fetches from the Hugging Face hub, each a snapshot of a model repository pinned to a commit: the
one place their pins live, read by each load and by everything that fetches or keeps what a load reads. It imports nothing
but the standard library, so CI keys each model's cache on these pins with no environment built (tests/caches.py)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Snapshot:
    """The files of a model repository on the hub at a commit that `patterns` match, as the hub client's allow_patterns
    matches them: all a load reads, and all a fetch takes."""

    repo: str
    revision: str
    patterns: tuple[str, ...]

    @property
    def folder(self) -> str:
        """The repository's directory in a hub cache, as the hub client names a model repository's
        (`huggingface_hub.file_download.repo_folder_name`)."""
        return "models--" + self.repo.replace("/", "--")


# The files mlx-audio's loads read from a model's directory: its own fetch's allow patterns, as mlx-audio 0.6.2 names them.
MLX_AUDIO = (
    "*.json",
    "*.safetensors",
    "*.py",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.jinja",
    "*.jsonl",
    "*.yaml",
    "*.npz",
    "*.pth",
)

# The streaming pair (hands.voice.streaming): the recognizer and the diarizer, at the revisions measured for them.
RECOGNIZER = Snapshot("nvidia/nemotron-speech-streaming-en-0.6b", "ebe59e5a817142986528bbbee5dba8db7b38ed50", MLX_AUDIO)
DIARIZER = Snapshot("mlx-community/Nemotron-3-Diarization", "59ed2dbfc1346dcea9d423c71306a3a2499c568f", MLX_AUDIO)
# Smart Turn v3.2 ported to MLX (hands.voice.deskdriver), at the revision measured for it.
SMART_TURN = Snapshot("mlx-community/smart-turn-v3", "74af1538ebace37b0fcc667a6a8a3d902d73eee0", MLX_AUDIO)
# The model every clip is transcribed with (hands.voice.transcription), the whole repository: the weights a test measured
# are the weights hands runs.
WHISPER = Snapshot("mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", ("*",))
# The voiceprint model's one file (hands.voice.voiceprints), of a repository that holds many.
VOICEPRINT_FILE = "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
VOICEPRINTS = Snapshot(
    "csukuangfj/speaker-embedding-models", "0743f301363dec56491a490f6d6cbc9d67f9a3bf", (VOICEPRINT_FILE,)
)

import json
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from wake_training import cli, recipe
from wake_training.corpus import ASSETS, VALIDATION_FEATURES, Asset, Corpus, Download
from wake_training.stage import Fact
from wake_training.word import word

TRAINER_FAILED = subprocess.CalledProcessError(1, "trainer")


def _trainer(outputs: list[Path], fails: bool = False) -> tuple[Callable[[list[str]], None], list[list[str]]]:
    """The trainer, as a stand-in that finds `outputs` as it starts, then makes them whole: what each step it ran saw."""
    seen: list[list[str]] = []

    def run(_command: list[str]) -> None:
        seen.append(sorted(path.name for path in outputs if path.exists()))
        if fails:
            raise TRAINER_FAILED
        for output in outputs:
            output.mkdir(parents=True, exist_ok=True)
            (output / "whole.wav").touch()

    return run, seen


def test_a_step_cut_short_starts_over_and_a_finished_one_keeps_what_it_made(tmp_path: Path) -> None:
    clips = [tmp_path / "positive_train", tmp_path / "negative_train"]
    done = tmp_path / "generate_clips.done"

    def cut_short() -> None:
        clips[0].mkdir(exist_ok=True)
        (clips[0] / "cut_short.wav").touch()

    cut_short()
    run, seen = _trainer(clips, fails=True)
    with pytest.raises(subprocess.CalledProcessError):
        cli._finished(tmp_path, "generate_clips", clips, dict, run)
    assert seen == [[]]
    assert not done.exists()

    cut_short()
    run, seen = _trainer(clips)
    assert cli._finished(tmp_path, "generate_clips", clips, lambda: cli._clips(clips), run) == {
        "positive_train": 1,
        "negative_train": 1,
    }
    assert seen == [[]]
    assert done.exists()

    run, seen = _trainer(clips)
    assert cli._finished(tmp_path, "generate_clips", clips, lambda: cli._clips(clips), run) == {
        "positive_train": 1,
        "negative_train": 1,
    }
    assert seen == []


def test_a_feature_file_is_counted_by_its_rows(tmp_path: Path) -> None:
    features = tmp_path / "positive_features_train.npy"
    np.save(features, np.zeros((7, 16, 96), dtype=np.float32))
    assert cli._features([features]) == {"positive_features_train": 7}


def test_the_recipe_stage_writes_the_trainer_config_and_says_its_sizes(tmp_path: Path) -> None:
    hey = word("Hey Hands")
    corpus = Corpus(tmp_path / "corpus")
    run = tmp_path / "words" / recipe.made(hey, corpus)

    facts = cli._recipe(hey, corpus, run)

    assert facts == {"samples": recipe.SAMPLES, "validation_samples": recipe.VALIDATION_SAMPLES, "steps": recipe.STEPS}
    assert yaml.safe_load((run / "training.yaml").read_text()) == recipe.config(hey, corpus, run)
    assert (run / "piper" / "generate_samples.py").read_text() == recipe.adapter(corpus)


def test_the_install_stage_puts_the_model_where_it_says(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "hey_hands.onnx").write_bytes(b"model")
    model = tmp_path / "wake" / "hey_hands.onnx"

    assert cli._install(word("Hey Hands"), run, model) == {"model": str(model)}
    assert model.read_bytes() == b"model"
    assert [path.name for path in model.parent.iterdir()] == ["hey_hands.onnx"]


CLIP_SETS = ("positive_train", "positive_test", "negative_train", "negative_test")
FEATURE_FILES = tuple(
    f"{kind}_features_{split}.npy" for kind in ("positive", "negative") for split in ("train", "test")
)
FIXTURE_MODEL = b"the trained fixture model"
AT = datetime(2026, 10, 23, 19, tzinfo=UTC)


class FixtureTrainer:
    """The external trainer and evaluator for a small corpus."""

    def __init__(self, work: Path, validation: NDArray[np.float32], phrase: str, *, interrupt_augmentation: bool = False) -> None:
        self.word = word(phrase)
        self.corpus = Corpus(work / "corpus")
        self.run = work / "words" / recipe.made(self.word, self.corpus)
        self.validation = validation
        self.contents = FIXTURE_MODEL
        self.steps: list[str] = []
        self.interrupt_augmentation = interrupt_augmentation

    def launch(self, command: list[str]) -> None:
        config = self.run / "training.yaml"
        assert command[:-1] == [sys.executable, "-m", "wake_training.trainer", "--training_config", str(config)]
        data = cast(dict[str, object], yaml.safe_load(config.read_text()))  # (untyped in PyYAML)
        assert data["target_phrase"] == [self.word.spoken]
        assert data["model_name"] == self.word.name
        assert data["output_dir"] == str(self.run)
        assert data["piper_sample_generator_path"] == str(self.run / "piper")
        assert data["false_positive_validation_data_path"] == str(self.corpus.at(VALIDATION_FEATURES))
        assert (self.run / "piper" / "generate_samples.py").read_text() == recipe.adapter(self.corpus)
        made = self.run / self.word.name
        self.steps.append(command[-1])
        match command[-1]:
            case "--generate_clips":
                for group in CLIP_SETS:
                    (made / group).mkdir(parents=True)
                    _ = (made / group / "fixture.wav").write_bytes(b"the generated clip")
            case "--augment_clips":
                assert all((made / group / "fixture.wav").read_bytes() == b"the generated clip" for group in CLIP_SETS)
                assert not any((made / name).exists() for name in FEATURE_FILES)
                if self.interrupt_augmentation:
                    self.interrupt_augmentation = False
                    _ = (made / FEATURE_FILES[0]).write_bytes(b"unfinished features")
                    raise TRAINER_FAILED
                for rows, name in enumerate(FEATURE_FILES, start=2):
                    np.save(made / name, np.zeros((rows, 3, 2), dtype=np.float32))
            case "--train_model":
                features = [cast(NDArray[np.float32], np.load(made / name)) for name in FEATURE_FILES]
                assert [feature.shape[0] for feature in features] == [2, 3, 4, 5]
                _ = (self.run / f"{self.word.name}.onnx").write_bytes(self.contents)
            case _:
                raise AssertionError(command)

    def peaks(self, model: Path, clips: Sequence[Path]) -> list[float]:
        assert model.read_bytes() == self.contents
        made = self.run / self.word.name
        if clips == [made / "positive_test" / "fixture.wav"]:
            return [0.75]
        assert clips == [made / "negative_test" / "fixture.wav"]
        return [0.25]

    def scores(self, model: Path, features: NDArray[np.float32]) -> list[float]:
        assert model.read_bytes() == self.contents
        np.testing.assert_array_equal(features, self.validation)  # (untyped in NumPy)
        return [0.8]


def cached_corpus(work: Path) -> NDArray[np.float32]:
    corpus = Corpus(work / "corpus")
    validation = np.arange(900, dtype=np.float32).reshape(450, 2)
    for asset in ASSETS:
        path = corpus.at(asset)
        if isinstance(asset.fetch, Download):
            path.parent.mkdir(parents=True, exist_ok=True)
            if asset == VALIDATION_FEATURES:
                np.save(path, validation)
            else:
                _ = path.write_bytes(b"cached corpus fixture")
        else:
            path.mkdir(parents=True)
    return validation


def test_a_run_resumes_the_recipe_and_prints_an_absolute_installed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    work = tmp_path.resolve() / "train"
    model = tmp_path.resolve() / "models" / "phrase-hey_hands.onnx"
    trainer = FixtureTrainer(work, cached_corpus(work), "Hey Hands", interrupt_augmentation=True)
    tools = cli.Training(dict, trainer.launch, trainer.peaks, trainer.scores, lambda: 0, lambda: AT)
    arguments = ["Hey Hands", "--work", "train", "--to", "models"]
    log = work / "runs" / "phrase-hey_hands.jsonl"
    first_stages = [*["corpus"] * len(ASSETS), "feature_models", "recipe", "generate_clips"]

    with pytest.raises(subprocess.CalledProcessError):
        _ = cli.main(arguments, training=tools)
    assert not model.exists()
    assert (trainer.run / "generate_clips.done").is_file()
    assert not (trainer.run / "augment_clips.done").exists()
    assert (trainer.run / "hey_hands" / FEATURE_FILES[0]).read_bytes() == b"unfinished features"
    assert capsys.readouterr().out == ""
    before = log.read_text().splitlines()
    assert [cast(dict[str, Fact], json.loads(text))["stage"] for text in before] == first_stages

    assert cli.main(arguments, training=tools) == 0
    assert trainer.steps == ["--generate_clips", "--augment_clips", "--augment_clips", "--train_model"]
    assert (trainer.run / "augment_clips.done").is_file()
    assert model.read_bytes() == FIXTURE_MODEL

    printed = capsys.readouterr()
    assert printed.out == f'[talk]\nwake_word = "Hey Hands"\nwake_word_model = "{model}"\n'
    logged = log.read_text().splitlines()[len(before) :]
    records = [cast(dict[str, Fact], json.loads(text)) for text in logged]
    assert [entry["stage"] for entry in records] == [
        *first_stages, "augment_clips", "train_model", "evaluate", "install"
    ]
    assert all(entry["at"] == AT.isoformat() and entry["seconds"] == 0 for entry in records)
    assert all(entry["fetched"] == 0 for entry in records[: len(ASSETS)])
    assert [records[-4][Path(name).stem] for name in FEATURE_FILES] == [2, 3, 4, 5]
    assert records[-3]["model_bytes"] == len(FIXTURE_MODEL)
    assert records[-2]["recall"] == 1 and records[-2]["false_accepts"] == 0
    assert records[-2]["false_wakes_per_hour"] == 100
    assert records[-1]["model"] == str(model)
    # What each stage made is said as it ends, as it is logged.
    assert all(line in printed.err.splitlines() for line in logged)


def test_training_wake_phrases_with_the_same_old_name_preserves_each_model_and_the_old_install(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    work, destination = tmp_path / "train", tmp_path / "models"
    validation = cached_corpus(work)
    destination.mkdir()
    legacy = destination / "hey_its.onnx"
    legacy.write_bytes(b"previous model of unknown phrase")
    other_legacy = destination / "phrases" / "hey_its.onnx"
    other_legacy.parent.mkdir()
    other_legacy.write_bytes(b"previous model from a custom destination")
    legacy_log = work / "runs" / "hey_its.jsonl"
    legacy_log.parent.mkdir()
    legacy_log.write_text("previous run\n")

    def train(trainer: FixtureTrainer, phrase: str, contents: bytes) -> Path:
        trainer.contents = contents
        tools = cli.Training(dict, trainer.launch, trainer.peaks, trainer.scores, lambda: 0, lambda: AT)
        assert cli.main([phrase, "--work", str(work), "--to", str(destination)], training=tools) == 0
        settings = cast(dict[str, str], tomllib.loads(capsys.readouterr().out)["talk"])
        assert settings["wake_word"] == word(phrase).phrase
        model = Path(settings["wake_word_model"])
        assert model.is_absolute() and model.read_bytes() == contents
        return model

    apostrophe = FixtureTrainer(work, validation, "Hey It's")
    plain = FixtureTrainer(work, validation, "Hey Its")
    first = train(apostrophe, "Hey It's", b"apostrophe model")
    second = train(plain, "Hey Its", b"plain model")
    assert first == destination / "phrase-hey_it-s.onnx"
    assert second == destination / "phrase-hey_its.onnx"
    assert train(plain, "  HEY   ITS  ", b"refreshed plain model") == second
    assert first.read_bytes() == b"apostrophe model"
    assert legacy.read_bytes() == b"previous model of unknown phrase"
    assert other_legacy.read_bytes() == b"previous model from a custom destination"
    assert legacy_log.read_text() == "previous run\n"
    for model, phrases in ((first, {"Hey It's"}), (second, {"Hey Its", "HEY ITS"})):
        log = work / "runs" / model.relative_to(destination).with_suffix(".jsonl")
        records = [cast(dict[str, Fact], json.loads(line)) for line in log.read_text().splitlines()]
        assert {entry["word"] for entry in records} == phrases
        assert {entry["model"] for entry in records if entry["stage"] == "install"} == {str(model)}


def test_an_asset_fetched_says_what_it_is_and_how_big(tmp_path: Path) -> None:
    served = tmp_path / "served.bin"
    served.write_bytes(b"features")
    corpus = Corpus(tmp_path / "corpus")
    asset = Asset("features.bin", Download(served.as_uri()))
    assert cli._fetch(corpus, asset) == {"asset": "features.bin", "fetched": 1, "bytes": 8}
    assert cli._fetch(corpus, asset) == {"asset": "features.bin", "fetched": 0, "bytes": 8}

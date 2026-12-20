"""Tests for the Nano-Jev runner, with a stand-in for the checkpoint."""

import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "baselines"))

import classify_with_nanojev
import score_predictions
import test_split_runner

SCHEMA = {
    "name": "pets",
    "classes": ["cat", "dog"],
    "columns": {"id": "id", "text": "text", "target": "class"},
    "encoding": "utf-8",
    "splits": {"test": {"file": "test.csv"}},
}
ROWS = [
    ["t0", "cat", "meows"],
    ["t1", "dog", "barks"],
    ["t2", "cat", "purrs"],
    ["t3", "dog", "fetches"],
    ["t4", "dog", "meows at the door"],
]
DESCRIPTIONS = {"cat": "An animal that meows or purrs.", "dog": "An animal that barks."}


class MeowMeansCat:
    """A stand-in checkpoint: the first option wins when the text has a meow or purr."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def decide_many(self, items: list[dict]) -> list[dict[str, float]]:
        self.calls.append(items)
        answers = []
        for item in items:
            first, second = item["options"]
            cat_like = "meow" in item["state"] or "purr" in item["state"]
            answers.append(
                {first: 0.9, second: 0.1} if cat_like else {first: 0.2, second: 0.8}
            )
        return answers


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary project root holding one made-up dataset with class descriptions."""
    dataset_dir = tmp_path / "datasets" / "pets"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "schema.yaml").write_text(yaml.safe_dump(SCHEMA))
    (dataset_dir / "class_descriptions.yaml").write_text(yaml.safe_dump(DESCRIPTIONS))
    with (dataset_dir / "test.csv").open("w", newline="") as file:
        csv.writer(file).writerows([["id", "class", "text"], *ROWS])
    monkeypatch.setattr(test_split_runner, "ROOT", tmp_path)
    monkeypatch.setattr(score_predictions, "ROOT", tmp_path)
    return tmp_path


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_each_row_gets_the_most_probable_class_and_its_probability() -> None:
    rows = [
        {"id": "a", "class": "cat", "text": "purrs"},
        {"id": "b", "class": "dog", "text": "barks"},
    ]
    results = classify_with_nanojev.classify_rows(
        MeowMeansCat(), rows, ["cat", "dog"], ["cat", "dog"], rows_per_call=8
    )
    assert [(row["id"], row["predicted"], row["confidence"]) for row in results] == [
        ("a", "cat", 0.9),
        ("b", "dog", 0.8),
    ]


def test_a_run_with_descriptions_sends_them_and_saves_the_plain_class_names(
    project: Path,
) -> None:
    decider = MeowMeansCat()
    path = classify_with_nanojev.classify_and_score(
        "pets", "v1.0", decider, None, True, pairs_per_call=64, run_details={}
    )
    assert decider.calls[0][0]["options"] == [
        "cat: An animal that meows or purrs.",
        "dog: An animal that barks.",
    ]
    assert {row["predicted"] for row in read_rows(path)} == {"cat", "dog"}


def test_rows_are_sent_in_calls_of_whole_rows_that_fit_the_pair_count(
    project: Path,
) -> None:
    decider = MeowMeansCat()
    path = classify_with_nanojev.classify_and_score(
        "pets", "v1.0", decider, None, False, pairs_per_call=5, run_details={}
    )
    # Two classes, so five pairs hold two rows. The first call is the untimed one.
    assert [len(call) for call in decider.calls] == [2, 2, 2, 1]
    assert [row["id"] for row in read_rows(path)] == ["t0", "t1", "t2", "t3", "t4"]


def test_a_run_saves_predictions_without_cost_and_metrics_with_the_run_details(
    project: Path,
) -> None:
    path = classify_with_nanojev.classify_and_score(
        "pets", "v0.1", MeowMeansCat(), None, False, 64, {"device": "cpu"}
    )
    assert path.name == "nano-jev-v0.1_test_predictions.csv"
    assert {(row["cost"], row["input_tokens"]) for row in read_rows(path)} == {("", "")}
    metrics = json.loads(path.with_name("nano-jev-v0.1_test_metrics.json").read_text())
    # The stand-in is wrong on the dog that meows at the door.
    assert (metrics["rows"], metrics["accuracy"], metrics["device"]) == (5, 0.8, "cpu")
    assert "inference_seconds" in metrics


def test_a_sampled_run_is_saved_under_a_name_with_its_row_count(project: Path) -> None:
    path = classify_with_nanojev.classify_and_score(
        "pets", "v1.0", MeowMeansCat(), 3, True, 64, {}
    )
    assert path.name == "nano-jev-v1.0+descriptions_3rows_test_predictions.csv"
    assert len(read_rows(path)) == 3

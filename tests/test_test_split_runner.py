"""Tests for resuming a run and for sampling the test split."""

import csv
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

import score_predictions
import test_split_runner

SCHEMA = {
    "name": "pets",
    "classes": ["cat", "dog"],
    "columns": {"id": "id", "text": "text", "target": "class"},
    "encoding": "utf-8",
    "splits": {"test": {"file": "test.csv", "rows": 4}},
}
ROWS = [
    ["t0", "cat", "meows"],
    ["t1", "dog", "barks"],
    ["t2", "cat", "purrs"],
    ["t3", "dog", "fetches"],
]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary project root holding one made-up dataset."""
    dataset_dir = tmp_path / "datasets" / "pets"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "schema.yaml").write_text(yaml.safe_dump(SCHEMA))
    with (dataset_dir / "test.csv").open("w", newline="") as file:
        csv.writer(file).writerows([["id", "class", "text"], *ROWS])
    monkeypatch.setattr(test_split_runner, "ROOT", tmp_path)
    monkeypatch.setattr(score_predictions, "ROOT", tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")
    return tmp_path


def always_cat(client: object, row: dict, classes: list[str]) -> dict:
    """An answer function that needs no network."""
    return {"predicted": "cat", "confidence": 1, "input_tokens": 1, "cost": 0.5}


def test_a_second_run_only_answers_rows_missing_from_the_results_file(
    project: Path,
) -> None:
    asked: list[str] = []

    def record(client: object, row: dict, classes: list[str]) -> dict:
        asked.append(row["id"])
        return always_cat(client, row, classes)

    test_split_runner.run_over_test_rows("pets", "fake/model", 2, 1, record)
    first_run = set(asked)
    asked.clear()
    test_split_runner.run_over_test_rows("pets", "fake/model", None, 1, record)

    assert len(first_run) == 2
    assert set(asked) == {"t0", "t1", "t2", "t3"} - first_run
    results = test_split_runner.read_results(
        project / "results" / "pets" / "fake_model_test_predictions.csv"
    )
    assert sorted(row["id"] for row in results) == ["t0", "t1", "t2", "t3"]


def test_the_same_limit_always_selects_the_same_rows(project: Path) -> None:
    first = test_split_runner.load_test_rows("pets", SCHEMA, 2)
    second = test_split_runner.load_test_rows("pets", SCHEMA, 2)
    assert [row["id"] for row in first] == [row["id"] for row in second]


def test_a_finished_run_saves_metrics_with_the_total_cost(project: Path) -> None:
    test_split_runner.run_over_test_rows("pets", "fake/model", None, 1, always_cat)
    metrics_path = project / "results" / "pets" / "fake_model_test_metrics.json"
    metrics = yaml.safe_load(metrics_path.read_text())
    assert metrics["accuracy"] == 0.5
    assert metrics["cost_usd"] == 2.0


def test_a_dataset_with_no_target_column_saves_predictions_and_skips_scoring(
    project: Path,
) -> None:
    dataset_dir = project / "datasets" / "unlabelled"
    dataset_dir.mkdir()
    schema = {**SCHEMA, "name": "unlabelled", "columns": {"id": "id", "text": "text"}}
    (dataset_dir / "schema.yaml").write_text(yaml.safe_dump(schema))
    with (dataset_dir / "test.csv").open("w", newline="") as file:
        csv.writer(file).writerows([["id", "text"], ["u0", "meows"], ["u1", "barks"]])

    test_split_runner.run_over_test_rows("unlabelled", "fake/model", None, 1, always_cat)

    results_dir = project / "results" / "unlabelled"
    results = test_split_runner.read_results(
        results_dir / "fake_model_test_predictions.csv"
    )
    assert [(row["id"], row["predicted"]) for row in results] == [
        ("u0", "cat"),
        ("u1", "cat"),
    ]
    assert not (results_dir / "fake_model_test_metrics.json").exists()


def test_the_key_is_read_from_the_env_file_when_the_environment_has_none(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(test_split_runner, "KEYS_FILE", project / "no-such-file")
    (project / ".env").write_text("OPENROUTER_API_KEY='made-up-key'\n")
    assert test_split_runner.read_key() == "made-up-key"


def test_a_missing_key_stops_the_run_with_a_message_naming_the_env_file(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(test_split_runner, "KEYS_FILE", project / "no-such-file")
    (project / ".env").write_text("OPENROUTER_API_KEY=\n")
    with pytest.raises(SystemExit, match=".env.example"):
        test_split_runner.read_key()

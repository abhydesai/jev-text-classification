"""Tests for comparing models on the test rows that all of them answered."""

import csv
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

import compare_models_on_shared_rows
import score_predictions

SCHEMA = {
    "name": "pets",
    "classes": ["cat", "dog"],
    "columns": {"id": "id", "text": "text", "target": "class"},
    "encoding": "utf-8",
    "splits": {"test": {"file": "test.csv"}},
}
ROWS = [["t0", "cat", "meows"], ["t1", "dog", "barks"], ["t2", "cat", "purrs"]]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project root with one dataset and two models' predictions for it.

    The full model answered every row and is right on all. The sampled model answered
    the first two rows, called both cat, and has a cost.
    """
    dataset_dir = tmp_path / "datasets" / "pets"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "schema.yaml").write_text(yaml.safe_dump(SCHEMA))
    with (dataset_dir / "test.csv").open("w", newline="") as file:
        csv.writer(file).writerows([["id", "class", "text"], *ROWS])
    results_dir = tmp_path / "results" / "pets"
    results_dir.mkdir(parents=True)
    with (results_dir / "full_test_predictions.csv").open("w", newline="") as file:
        csv.writer(file).writerows(
            [
                ["id", "predicted", "cost"],
                ["t0", "cat", ""],
                ["t1", "dog", ""],
                ["t2", "cat", ""],
            ]
        )
    with (results_dir / "sampled_test_predictions.csv").open("w", newline="") as file:
        csv.writer(file).writerows(
            [["id", "predicted", "cost"], ["t0", "cat", "0.5"], ["t1", "cat", "0.5"]]
        )
    monkeypatch.setattr(score_predictions, "ROOT", tmp_path)
    return tmp_path


def test_models_are_scored_only_on_the_rows_that_every_model_answered(
    project: Path,
) -> None:
    shared_rows, comparison = compare_models_on_shared_rows.shared_row_comparison("pets")
    by_model = {entry["model"]: entry for entry in comparison}
    assert shared_rows == 2
    assert (by_model["full"]["correct"], by_model["full"]["macro_f1"]) == (2, 1.0)
    assert by_model["sampled"]["correct"] == 1
    assert by_model["sampled"]["macro_f1"] == pytest.approx(0.3333, abs=1e-4)
    assert (by_model["full"]["cost"], by_model["sampled"]["cost"]) == (None, 1.0)


def test_a_shared_row_count_other_than_the_expected_one_stops_the_comparison(
    project: Path,
) -> None:
    with pytest.raises(SystemExit, match="share 2 test rows, not 3"):
        compare_models_on_shared_rows.shared_row_comparison("pets", expected_rows=3)

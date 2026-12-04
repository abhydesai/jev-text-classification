"""Tests for the metric calculation and the two prediction formats."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from score_predictions import classification_metrics, predicted_class

CLASSES = ["cat", "dog", "bird"]


def test_metrics_match_hand_counted_values_on_a_small_example() -> None:
    pairs = [("cat", "cat"), ("cat", "dog"), ("dog", "dog"), ("bird", "dog")]
    metrics = classification_metrics(pairs, CLASSES)
    assert metrics["rows"] == 4
    assert metrics["correct"] == 2
    assert metrics["accuracy"] == 0.5
    # cat: precision 1, recall 0.5; dog: precision 1/3, recall 1; bird: all zero
    assert metrics["per_class"]["cat"]["f1"] == 0.6667
    assert metrics["per_class"]["dog"]["f1"] == 0.5
    assert metrics["per_class"]["bird"]["f1"] == 0.0
    assert metrics["macro_f1"] == round((0.6667 + 0.5 + 0.0) / 3, 4)


def test_a_class_never_predicted_and_never_present_scores_zero_without_error() -> None:
    metrics = classification_metrics([("cat", "cat")], CLASSES)
    assert metrics["per_class"]["bird"] == {
        "support": 0,
        "predicted": 0,
        "correct": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }


def test_an_empty_prediction_counts_as_wrong() -> None:
    metrics = classification_metrics([("cat", ""), ("dog", "dog")], CLASSES)
    assert metrics["correct"] == 1


def test_predicted_column_is_used_when_present() -> None:
    assert predicted_class({"id": "1", "predicted": "dog"}, CLASSES) == "dog"


def test_highest_probability_column_is_used_when_there_is_no_predicted_column() -> None:
    row = {"id": "1", "cat": "0.2", "dog": "0.1", "bird": "0.7"}
    assert predicted_class(row, CLASSES) == "bird"

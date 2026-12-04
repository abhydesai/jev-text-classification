# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml"]
# ///
"""Score a predictions CSV against a dataset's test labels and save the metrics."""

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parent

csv.field_size_limit(sys.maxsize)


def read_csv_rows(path: Path) -> list[dict]:
    """All rows of a CSV as dicts."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def predicted_class(row: dict, classes: list[str]) -> str:
    """The row's `predicted` value, else the class with the highest probability column."""
    if "predicted" in row:
        return row["predicted"]
    return max(classes, key=lambda name: float(row[name]))


def classification_metrics(pairs: list[tuple[str, str]], classes: list[str]) -> dict:
    """Accuracy, macro F1 and per-class figures from (true, predicted) pairs."""
    per_class: dict[str, dict] = {}
    for name in classes:
        support = sum(true == name for true, _ in pairs)
        predicted = sum(guess == name for _, guess in pairs)
        correct = sum(true == name == guess for true, guess in pairs)
        precision = correct / predicted if predicted else 0.0
        recall = correct / support if support else 0.0
        both = precision + recall
        per_class[name] = {
            "support": support,
            "predicted": predicted,
            "correct": correct,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / both if both else 0.0, 4),
        }
    correct_total = sum(true == guess for true, guess in pairs)
    return {
        "rows": len(pairs),
        "correct": correct_total,
        "accuracy": round(correct_total / len(pairs), 4),
        "macro_f1": round(sum(c["f1"] for c in per_class.values()) / len(classes), 4),
        "per_class": per_class,
    }


def score_predictions(
    dataset: str, model: str, predictions_path: Path, extra: dict | None = None
) -> dict:
    """Score a predictions file on the dataset's test split and save a metrics JSON."""
    dataset_dir = ROOT / "datasets" / dataset
    schema = yaml.safe_load((dataset_dir / "schema.yaml").read_text(encoding="utf-8"))
    columns, classes = schema["columns"], schema["classes"]
    test_rows = read_csv_rows(dataset_dir / schema["splits"]["test"]["file"])
    truth = {row[columns["id"]]: row[columns["target"]] for row in test_rows}

    predictions = read_csv_rows(predictions_path)
    pairs = [
        (truth[row[columns["id"]]], predicted_class(row, classes)) for row in predictions
    ]
    metrics = {
        "dataset": schema["name"],
        "model": model,
        "split": "test",
        "split_rows": len(truth),
        **(extra or {}),
        **classification_metrics(pairs, classes),
    }
    out_path = ROOT / "results" / dataset / f"{model.replace('/', '_')}_test_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"{metrics['dataset']} | {model} | rows {metrics['rows']} | "
        f"accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f} | "
        f"saved {out_path.relative_to(ROOT)}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="folder name under datasets/")
    parser.add_argument("model", help="name the metrics file is saved under")
    parser.add_argument("predictions", type=Path, help="CSV with id and predictions")
    args = parser.parse_args()
    score_predictions(args.dataset, args.model, args.predictions)


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml"]
# ///
"""Compare a dataset's models on the test rows that every one of them answered."""

import argparse

import yaml

from score_predictions import ROOT, predicted_class, read_csv_rows

SUFFIX = "_test_predictions.csv"


def shared_row_comparison(dataset: str) -> tuple[int, list[dict]]:
    """The shared row count and, per model, correct answers and cost on those rows."""
    dataset_dir = ROOT / "datasets" / dataset
    schema = yaml.safe_load((dataset_dir / "schema.yaml").read_text(encoding="utf-8"))
    columns, classes = schema["columns"], schema["classes"]
    test_rows = read_csv_rows(dataset_dir / schema["splits"]["test"]["file"])
    truth = {row[columns["id"]]: row[columns["target"]] for row in test_rows}

    by_model: dict[str, dict[str, dict]] = {}
    for path in sorted((ROOT / "results" / dataset).glob(f"*{SUFFIX}")):
        rows = read_csv_rows(path)
        model = path.name.removesuffix(SUFFIX)
        by_model[model] = {row[columns["id"]]: row for row in rows}
    shared = set.intersection(*(set(rows) for rows in by_model.values()))

    comparison = []
    for model, rows in by_model.items():
        correct = sum(predicted_class(rows[i], classes) == truth[i] for i in shared)
        has_cost = all(rows[i].get("cost") for i in shared)
        cost = sum(float(rows[i]["cost"]) for i in shared) if has_cost else None
        comparison.append({"model": model, "correct": correct, "cost": cost})
    return len(shared), comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="folder name under datasets/")
    args = parser.parse_args()

    shared_rows, comparison = shared_row_comparison(args.dataset)
    print(f"{args.dataset}: {shared_rows} test rows shared by all models\n")
    print("| Model | Correct | Accuracy | Cost of these rows |")
    print("|---|---|---|---|")
    for entry in sorted(comparison, key=lambda entry: -entry["correct"]):
        cost = "" if entry["cost"] is None else f"${entry['cost']:.3f}"
        accuracy = entry["correct"] / shared_rows
        print(f"| {entry['model']} | {entry['correct']} | {accuracy:.1%} | {cost} |")


if __name__ == "__main__":
    main()

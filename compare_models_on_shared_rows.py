# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml"]
# ///
"""Compare a dataset's models on the test rows that every one of them answered."""

import argparse

import yaml

import score_predictions
from score_predictions import classification_metrics, predicted_class, read_csv_rows

SUFFIX = "_test_predictions.csv"


def shared_row_comparison(
    dataset: str, expected_rows: int | None = None
) -> tuple[int, list[dict]]:
    """The shared row count and, per model, its scores and cost on those rows.

    With expected_rows, a different shared row count stops the run, so that a file
    holding fewer rows cannot shrink the comparison unnoticed.
    """
    root = score_predictions.ROOT
    dataset_dir = root / "datasets" / dataset
    schema = yaml.safe_load((dataset_dir / "schema.yaml").read_text(encoding="utf-8"))
    columns, classes = schema["columns"], schema["classes"]
    test_rows = read_csv_rows(dataset_dir / schema["splits"]["test"]["file"])
    truth = {row[columns["id"]]: row[columns["target"]] for row in test_rows}

    by_model: dict[str, dict[str, dict]] = {}
    for path in sorted((root / "results" / dataset).glob(f"*{SUFFIX}")):
        rows = read_csv_rows(path)
        model = path.name.removesuffix(SUFFIX)
        by_model[model] = {row[columns["id"]]: row for row in rows}
    shared = set.intersection(*(set(rows) for rows in by_model.values()))
    counts = ", ".join(f"{model} {len(rows)}" for model, rows in by_model.items())
    if not shared:
        raise SystemExit(
            f"{dataset}: the models share no test rows. Rows per model: {counts}"
        )
    if expected_rows is not None and len(shared) != expected_rows:
        raise SystemExit(
            f"{dataset}: the models share {len(shared)} test rows, not {expected_rows}. "
            f"Rows per model: {counts}"
        )

    comparison = []
    for model, rows in by_model.items():
        pairs = [(truth[i], predicted_class(rows[i], classes)) for i in shared]
        metrics = classification_metrics(pairs, classes)
        has_cost = all(rows[i].get("cost") for i in shared)
        cost = sum(float(rows[i]["cost"]) for i in shared) if has_cost else None
        comparison.append(
            {
                "model": model,
                "correct": metrics["correct"],
                "macro_f1": metrics["macro_f1"],
                "cost": cost,
            }
        )
    return len(shared), comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="folder name under datasets/")
    parser.add_argument(
        "--expect-rows", type=int, help="stop unless the models share this many rows"
    )
    args = parser.parse_args()

    shared_rows, comparison = shared_row_comparison(args.dataset, args.expect_rows)
    print(f"{args.dataset}: {shared_rows} test rows shared by all models\n")
    print("| Model | Correct | Accuracy | Macro F1 | Cost of these rows |")
    print("|---|---|---|---|---|")
    for entry in sorted(comparison, key=lambda entry: -entry["correct"]):
        cost = "" if entry["cost"] is None else f"${entry['cost']:.3f}"
        accuracy = entry["correct"] / shared_rows
        print(
            f"| {entry['model']} | {entry['correct']} | {accuracy:.1%} | "
            f"{entry['macro_f1']:.3f} | {cost} |"
        )


if __name__ == "__main__":
    main()

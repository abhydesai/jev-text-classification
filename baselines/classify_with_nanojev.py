# /// script
# requires-python = ">=3.10"
# dependencies = ["nano-jev==1.0.1", "httpx", "pyyaml"]
# ///
"""Classify a dataset's test split with a local Nano-Jev checkpoint and score it.

The first run of a checkpoint downloads it from Hugging Face. Later runs load it from
the local cache and need no network and no OpenRouter key.

Nano-Jev reads at most 512 tokens of the question, one class and the text together, and
cuts the text to fit, so a long text is classified from its start.
"""

import argparse
import csv
import platform
import sys
import time
from pathlib import Path
from typing import Protocol

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

import test_split_runner
from score_predictions import score_predictions
from test_split_runner import INSTRUCTIONS, RESULT_COLUMNS, load_schema, load_test_rows


class Decider(Protocol):
    """The part of a loaded Nano-Jev checkpoint that this script calls."""

    def decide_many(self, items: list[dict]) -> list[dict[str, float]]:
        """For each item, the probability of each of its options."""
        ...


def option_texts(classes: list[str], descriptions: dict[str, str]) -> list[str]:
    """What Nano-Jev reads for each class: its name, and its description if it has one."""
    return [
        f"{name}: {descriptions[name]}" if descriptions.get(name) else name
        for name in classes
    ]


def classify_rows(
    decider: Decider,
    rows: list[dict],
    classes: list[str],
    options: list[str],
    rows_per_call: int,
) -> list[dict]:
    """One result row per test row: the class of the most probable option."""
    results = []
    for start in range(0, len(rows), rows_per_call):
        chunk = rows[start : start + rows_per_call]
        items = [
            {"question": INSTRUCTIONS, "options": options, "state": row["text"]}
            for row in chunk
        ]
        for row, probabilities in zip(chunk, decider.decide_many(items)):
            # The probabilities are a plain softmax over the classes: Nano-Jev fits a
            # temperature only for its built-in questions.
            best = max(options, key=lambda option: probabilities[option])
            results.append(
                {
                    "id": row["id"],
                    "class": row["class"],
                    "predicted": classes[options.index(best)],
                    "confidence": round(probabilities[best], 4),
                    "input_tokens": "",
                    "cost": "",
                }
            )
    return results


def saved_name(checkpoint: str, with_descriptions: bool, sampled_rows: int | None) -> str:
    """The name the results are saved under; a sampled run carries its row count."""
    name = f"nano-jev-{checkpoint}"
    if with_descriptions:
        name += "+descriptions"
    if sampled_rows is not None:
        name += f"_{sampled_rows}rows"
    return name


def classify_and_score(
    dataset: str,
    checkpoint: str,
    decider: Decider,
    limit: int | None,
    with_descriptions: bool,
    pairs_per_call: int,
    run_details: dict,
) -> Path:
    """Classify the test rows, save the predictions and score them; returns their path.

    Every run classifies all its rows again and replaces the predictions file, so the
    time in the metrics file is that of one whole pass. The time leaves out loading the
    checkpoint and a first untimed call.
    """
    schema = load_schema(dataset)
    rows = load_test_rows(dataset, schema, limit)
    classes = schema["classes"]
    dataset_dir = test_split_runner.ROOT / "datasets" / dataset
    descriptions: dict[str, str] = {}
    if with_descriptions:
        path = dataset_dir / "class_descriptions.yaml"
        descriptions = yaml.safe_load(path.read_text(encoding="utf-8"))
    options = option_texts(classes, descriptions)
    # Nano-Jev scores each text with each class, so the work of one call is rows times
    # classes. A row's classes are never split over two calls.
    rows_per_call = max(1, pairs_per_call // len(classes))

    classify_rows(decider, rows[:rows_per_call], classes, options, rows_per_call)
    start = time.perf_counter()
    results = classify_rows(decider, rows, classes, options, rows_per_call)
    seconds = time.perf_counter() - start

    name = saved_name(checkpoint, with_descriptions, None if limit is None else len(rows))
    out_path = (
        test_split_runner.ROOT / "results" / dataset / f"{name}_test_predictions.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    timing = {
        "inference_seconds": round(seconds, 2),
        "rows_per_second": round(len(rows) / seconds, 1) if seconds else None,
        "pairs_per_call": rows_per_call * len(classes),
    }
    if schema["columns"].get("target"):
        score_predictions(dataset, name, out_path, {**run_details, **timing})
    else:
        saved = out_path.relative_to(test_split_runner.ROOT)
        print(f"{dataset} | {name} | rows {len(rows)} | saved {saved}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="folder name under datasets/")
    parser.add_argument(
        "--model",
        choices=["v1.0", "v0.1"],
        default="v1.0",
        help="the checkpoint; v0.1 is a research baseline whose base model was trained "
        "on MS MARCO, which is for non-commercial use",
    )
    parser.add_argument("--limit", type=int, help="score a fixed random sample")
    parser.add_argument(
        "--class-descriptions",
        action="store_true",
        help="give each class with its line from the dataset's class_descriptions.yaml",
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--threads", type=int, help="CPU threads; default is torch's")
    parser.add_argument(
        "--batch-pairs",
        type=int,
        default=64,
        help="text and class pairs scored per call, rounded down to whole rows",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    # Imported here so that the tests, which use a stand-in for the checkpoint, need
    # neither package.
    import nanojev
    import torch
    import transformers

    if args.threads:
        torch.set_num_threads(args.threads)
    # Named in full, so that a NANOJEV_MODEL variable or a saved choice cannot swap it.
    decider = nanojev.load(args.model, device=args.device)
    run_details = {
        "device": args.device,
        "threads": torch.get_num_threads(),
        "machine": platform.platform(),
        "nano_jev": nanojev.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    classify_and_score(
        args.dataset,
        args.model,
        decider,
        args.limit,
        args.class_descriptions,
        args.batch_pairs,
        run_details,
    )


if __name__ == "__main__":
    main()

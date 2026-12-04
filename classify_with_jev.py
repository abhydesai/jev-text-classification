# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx", "pyyaml"]
# ///
"""Classify a dataset's test split with Jev through OpenRouter and score it."""

import argparse

import httpx
import yaml

from test_split_runner import ROOT, INSTRUCTIONS, post_with_retries, run_over_test_rows

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="folder name under datasets/")
    parser.add_argument("--model", default="typesafe/jev-1.14")
    parser.add_argument("--limit", type=int, help="score a fixed random sample")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--class-descriptions",
        action="store_true",
        help="send the dataset's class_descriptions.yaml with the class names",
    )
    args = parser.parse_args()

    descriptions: dict[str, str] = {}
    saved_as = args.model
    if args.class_descriptions:
        path = ROOT / "datasets" / args.dataset / "class_descriptions.yaml"
        descriptions = yaml.safe_load(path.read_text(encoding="utf-8"))
        saved_as = f"{args.model}+descriptions"

    def ask_jev(client: httpx.Client, row: dict, classes: list[str]) -> dict:
        """One choice question over the classes; a refusal leaves predicted empty."""
        body = {
            "model": args.model,
            "state": {"text": row["text"]},
            "questions": {
                "label": {
                    "type": "choice",
                    "instructions": INSTRUCTIONS,
                    "criteria": {name: descriptions.get(name) for name in classes},
                }
            },
        }
        reply = post_with_retries(client, DECISIONS_URL, body)
        answer = reply["answers"]["label"]
        return {
            "predicted": answer.get("choice", ""),
            "confidence": answer.get("confidence", ""),
            "input_tokens": reply["usage"]["input_tokens"],
            "cost": reply["usage"]["cost"],
        }

    run_over_test_rows(args.dataset, saved_as, args.limit, args.workers, ask_jev)


if __name__ == "__main__":
    main()

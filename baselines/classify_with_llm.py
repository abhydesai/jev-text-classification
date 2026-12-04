# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx", "pyyaml"]
# ///
"""Classify a dataset's test split with a chat model through OpenRouter and score it."""

import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent.parent))

from test_split_runner import INSTRUCTIONS, post_with_retries, run_over_test_rows

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


def chat_body(model: str, text: str, classes: list[str], effort: str) -> dict:
    """A chat request whose reply must be one of the class names."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": f"{INSTRUCTIONS}\n\nText:\n{text}"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "classification",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"label": {"type": "string", "enum": classes}},
                    "required": ["label"],
                    "additionalProperties": False,
                },
            },
        },
        "reasoning": {"effort": effort},
        "max_tokens": 500,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="folder name under datasets/")
    parser.add_argument("model", help="OpenRouter model id")
    parser.add_argument("--limit", type=int, help="score a fixed random sample")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--reasoning-effort",
        default="none",
        help="none where the model allows it; some models need minimal or low",
    )
    args = parser.parse_args()

    def ask_llm(client: httpx.Client, row: dict, classes: list[str]) -> dict:
        """One chat call; a reply that is not a class name leaves predicted empty."""
        body = chat_body(args.model, row["text"], classes, args.reasoning_effort)
        reply = post_with_retries(client, CHAT_URL, body)
        content = reply["choices"][0]["message"]["content"] or ""
        try:
            label = json.loads(content).get("label", "")
        except (json.JSONDecodeError, AttributeError):
            label = ""
        return {
            "predicted": label if label in classes else "",
            "confidence": "",
            "input_tokens": reply["usage"]["prompt_tokens"],
            "cost": reply["usage"]["cost"],
        }

    run_over_test_rows(args.dataset, args.model, args.limit, args.workers, ask_llm)


if __name__ == "__main__":
    main()

"""Shared steps for sending a dataset's test rows to an OpenRouter model."""

import csv
import os
import random
import re
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml

from score_predictions import score_predictions

ROOT = Path(__file__).parent
KEY_NAME = "OPENROUTER_API_KEY"
KEYS_FILE = Path.home() / ".api-keys"
INSTRUCTIONS = "Which class best describes the text?"
RESULT_COLUMNS = ["id", "class", "predicted", "confidence", "input_tokens", "cost"]
SAMPLE_SEED = 0

csv.field_size_limit(sys.maxsize)


def read_key() -> str:
    """The OpenRouter key from the environment, else the repo's .env, else ~/.api-keys."""
    if os.environ.get(KEY_NAME):
        return os.environ[KEY_NAME]
    line = re.compile(rf"^\s*(?:export\s+)?{KEY_NAME}=(.+)$")
    for path in (ROOT / ".env", KEYS_FILE):
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            match = line.match(raw)
            if match:
                return match.group(1).strip().strip("'\"")
    raise SystemExit(f"{KEY_NAME} is not set. Copy .env.example to .env and add the key.")


def load_schema(dataset: str) -> dict:
    """A dataset's schema.yaml."""
    path = ROOT / "datasets" / dataset / "schema.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_test_rows(dataset: str, schema: dict, limit: int | None) -> list[dict]:
    """The test rows as id, class, text; a fixed random sample when limit is given.

    class is empty when the schema names no target column.
    """
    columns = schema["columns"]
    target = columns.get("target")
    path = ROOT / "datasets" / dataset / schema["splits"]["test"]["file"]
    with path.open(newline="", encoding=schema["encoding"]) as file:
        rows = [
            {
                "id": row[columns["id"]],
                "class": row[target] if target else "",
                "text": row[columns["text"]],
            }
            for row in csv.DictReader(file)
        ]
    if limit is not None and limit < len(rows):
        rows = random.Random(SAMPLE_SEED).sample(rows, limit)
    return rows


def post_with_retries(client: httpx.Client, url: str, body: dict) -> dict:
    """POST a JSON body and return the JSON reply; retries when the API is busy."""
    for attempt in range(6):
        try:
            response = client.post(url, json=body)
        except httpx.TransportError:
            time.sleep(2**attempt)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(2**attempt)
            continue
        if response.status_code != 200:
            raise RuntimeError(f"{url} {response.status_code}: {response.text[:300]}")
        return response.json()
    raise RuntimeError(f"{url} still failing after 6 attempts")


def read_results(path: Path) -> list[dict]:
    """The rows already written to the results file, empty when it does not exist."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def run_over_test_rows(
    dataset: str,
    model: str,
    limit: int | None,
    workers: int,
    answer_row: Callable[[httpx.Client, dict, list[str]], dict],
) -> None:
    """Answer each test row not yet in the results file, then score the file.

    answer_row returns predicted, confidence, input_tokens and cost for one row.
    Scoring is skipped when the schema names no target column.
    """
    schema = load_schema(dataset)
    rows = load_test_rows(dataset, schema, limit)
    slug = model.replace("/", "_")
    out_path = ROOT / "results" / dataset / f"{slug}_test_predictions.csv"
    done_ids = {row["id"] for row in read_results(out_path)}
    todo = [row for row in rows if row["id"] not in done_ids]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {read_key()}"}
    with (
        httpx.Client(headers=headers, timeout=120) as client,
        out_path.open("a", newline="", encoding="utf-8") as file,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        if not done_ids:
            writer.writeheader()
        answers = pool.map(lambda row: answer_row(client, row, schema["classes"]), todo)
        for count, (row, answer) in enumerate(zip(todo, answers), start=1):
            writer.writerow({"id": row["id"], "class": row["class"], **answer})
            if count % 500 == 0:
                file.flush()
                print(f"  {count}/{len(todo)}", flush=True)
    results = read_results(out_path)
    cost = round(sum(float(row["cost"]) for row in results), 4)
    if schema["columns"].get("target"):
        score_predictions(dataset, model, out_path, {"cost_usd": cost})
    else:
        saved = out_path.relative_to(ROOT)
        print(f"{dataset} | {model} | rows {len(results)} | cost ${cost} | saved {saved}")

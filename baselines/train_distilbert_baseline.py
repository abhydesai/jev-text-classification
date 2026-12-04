"""Fine-tune DistilBERT on a dataset's train split and score its test split."""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from score_predictions import score_predictions  # noqa: E402

PRETRAINED = "distilbert-base-uncased"
MODEL_NAME = "distilbert"
MAX_TOKENS = 512
SAMPLE_SEED = 0

csv.field_size_limit(sys.maxsize)


def read_split(dataset_dir: Path, schema: dict, split: str) -> list[dict]:
    """One split's rows as id, text and class."""
    columns = schema["columns"]
    path = dataset_dir / schema["splits"][split]["file"]
    with path.open(newline="", encoding=schema["encoding"]) as file:
        return [
            {
                "id": row[columns["id"]],
                "text": row[columns["text"]],
                "class": row[columns["target"]],
            }
            for row in csv.DictReader(file)
        ]


def tokenized(rows: list[dict], classes: list[str], tokenizer: AutoTokenizer) -> Dataset:
    """Rows as a token dataset with integer labels, truncated at MAX_TOKENS."""
    dataset = Dataset.from_dict(
        {
            "text": [row["text"] for row in rows],
            "label": [classes.index(row["class"]) for row in rows],
        }
    )
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_TOKENS),
        batched=True,
        remove_columns=["text"],
    )


def write_predictions(
    path: Path, rows: list[dict], probabilities: torch.Tensor, classes: list[str]
) -> None:
    """Save id, predicted class and its probability for every test row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    confidence, index = probabilities.max(dim=1)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "predicted", "confidence"])
        for row, class_index, value in zip(rows, index.tolist(), confidence.tolist()):
            writer.writerow([row["id"], classes[class_index], round(value, 4)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="folder name under datasets/")
    parser.add_argument("--train-rows", type=int, help="train on a fixed random sample")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    dataset_dir = ROOT / "datasets" / args.dataset
    schema = yaml.safe_load((dataset_dir / "schema.yaml").read_text(encoding="utf-8"))
    classes: list[str] = schema["classes"]
    train_rows = read_split(dataset_dir, schema, "train")
    if args.train_rows is not None and args.train_rows < len(train_rows):
        train_rows = random.Random(SAMPLE_SEED).sample(train_rows, args.train_rows)
    test_rows = read_split(dataset_dir, schema, "test")

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED, num_labels=len(classes)
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(ROOT / "baselines" / "training_output" / args.dataset),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=64,
            learning_rate=5e-5,
            group_by_length=True,
            save_strategy="no",
            logging_steps=200,
            report_to="none",
            seed=SAMPLE_SEED,
        ),
        train_dataset=tokenized(train_rows, classes, tokenizer),
        # Few distinct batch widths: a new width per batch ran out of Apple GPU memory.
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=128),
    )
    start = time.time()
    trainer.train()
    train_seconds = round(time.time() - start)

    logits = trainer.predict(tokenized(test_rows, classes, tokenizer)).predictions
    probabilities = torch.softmax(torch.tensor(logits), dim=1)
    out_path = ROOT / "results" / args.dataset / f"{MODEL_NAME}_test_predictions.csv"
    write_predictions(out_path, test_rows, probabilities, classes)
    extra = {
        "pretrained": PRETRAINED,
        "train_rows": len(train_rows),
        "epochs": args.epochs,
        "train_seconds": train_seconds,
    }
    score_predictions(args.dataset, MODEL_NAME, out_path, extra)


if __name__ == "__main__":
    main()

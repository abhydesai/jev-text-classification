# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets", "pyyaml"]
# ///
"""Download benchmark text classification datasets as CSVs with a schema.yaml each."""

import csv
from pathlib import Path

import yaml
from datasets import Dataset, load_dataset

DATASETS_DIR = Path(__file__).parent / "datasets"
SPLITS = ("train", "test")
ID_COLUMN, TEXT_COLUMN, TARGET_COLUMN = "id", "text", "class"

# One entry per dataset. The classes come from the hub's own label names.
SPECS: list[dict[str, str]] = [
    {
        "name": "imdb",
        "title": "IMDB Movie Reviews",
        "hub_id": "stanfordnlp/imdb",
        "description": (
            "Movie reviews from IMDB labeled by sentiment polarity. "
            "The task is to predict whether a review is negative or positive."
        ),
        "reference": "Maas et al., Learning Word Vectors for Sentiment Analysis, 2011",
    },
    {
        "name": "ag_news",
        "title": "AG News",
        "hub_id": "fancyzhx/ag_news",
        "description": (
            "News article titles and descriptions from the AG corpus. "
            "The task is to predict which of four topics an article belongs to."
        ),
        "reference": (
            "Zhang et al., Character-level Convolutional Networks for "
            "Text Classification, 2015"
        ),
    },
    {
        "name": "banking77",
        "title": "Banking77",
        "hub_id": "PolyAI/banking77",
        "description": (
            "Customer service queries sent to an online bank. "
            "The task is to predict which of 77 intents a query expresses."
        ),
        "reference": (
            "Casanueva et al., Efficient Intent Detection with Dual "
            "Sentence Encoders, 2020"
        ),
    },
]


def write_split_csv(split: Dataset, split_name: str, path: Path) -> int:
    """Write one split as id, class, text rows and return the row count."""
    class_names: list[str] = split.features["label"].names
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([ID_COLUMN, TARGET_COLUMN, TEXT_COLUMN])
        for index, row in enumerate(split):
            row_id = f"{split_name}_{index:06d}"
            writer.writerow([row_id, class_names[row["label"]], row["text"]])
    return len(split)


def prepare_dataset(spec: dict[str, str]) -> None:
    """Download one dataset and write its split CSVs and schema.yaml."""
    out_dir = DATASETS_DIR / spec["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    hub_dataset = load_dataset(spec["hub_id"])

    split_entries: dict[str, dict[str, str | int]] = {}
    for split_name in SPLITS:
        file_name = f"{split_name}.csv"
        rows = write_split_csv(hub_dataset[split_name], split_name, out_dir / file_name)
        split_entries[split_name] = {"file": file_name, "rows": rows}

    schema = {
        "name": spec["name"],
        "title": spec["title"],
        "description": spec["description"],
        "task": "single_label_text_classification",
        "classes": hub_dataset["train"].features["label"].names,
        "columns": {"id": ID_COLUMN, "text": TEXT_COLUMN, "target": TARGET_COLUMN},
        "format": "csv",
        "encoding": "utf-8",
        "splits": split_entries,
        "source": {
            "hub_id": spec["hub_id"],
            "url": f"https://huggingface.co/datasets/{spec['hub_id']}",
            "reference": spec["reference"],
        },
    }
    with (out_dir / "schema.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(schema, file, sort_keys=False, allow_unicode=True, width=88)
    print(f"{spec['name']}: {split_entries}")


if __name__ == "__main__":
    for dataset_spec in SPECS:
        prepare_dataset(dataset_spec)

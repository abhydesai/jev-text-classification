# Text classification with Jev

Jev is a hosted classification model from TypeSafe. You send it a document and a question
with a fixed list of answers, and it returns one answer with a probability for each. It has
no downloadable weights; this project calls it through OpenRouter.

This project runs Jev on three public text classification datasets and compares it with two
chat models and a fine-tuned DistilBERT. It is set up so that a new dataset can be added
with one folder and one schema file.

## Results

Jev, with no training data, scores about the same as the two chat models at a lower cost.
A fine-tuned DistilBERT is ahead of all three on the datasets with more classes, and behind
them on IMDB.

### Full test sets

| Dataset | Classes | Test rows | Jev 1.14 | Jev 1.14 with class descriptions | DistilBERT, fine-tuned |
|---|---|---|---|---|---|
| IMDB | 2 | 25,000 | **95.7%** | not run | 93.4% |
| AG News | 4 | 7,600 | 87.5% | not run | **94.5%** |
| Banking77 | 77 | 3,080 | 79.8% | 85.9% | **91.7%** |

<sub>Bold marks the best accuracy in each row.</sub><br>
<sub>Jev gets the class names and one instruction, "Which class best describes the text?".
It sees no training rows.</sub><br>
<sub>DistilBERT is `distilbert-base-uncased` fine-tuned for 3 epochs on the full training
split.</sub><br>
<sub>The class descriptions are one line per class, written by hand after reading four
training examples per class.</sub>

On Banking77, class descriptions raise Jev from 79.8% to 85.9%. One class explains much of
that: `get_physical_card` is about the card's PIN, which the name does not say.

### Same 500 test rows, all models

| Dataset | Jev 1.14 | Claude Haiku 5.5 | Gemini 3.5 Flash-Lite | DistilBERT, fine-tuned |
|---|---|---|---|---|
| IMDB | 93.8% | 93.8% | **94.6%** | 92.4% |
| AG News | 87.6% | 88.0% | 84.8% | **95.2%** |
| Banking77 | 80.4% | 74.2% | 79.4% | **92.4%** |

<sub>Bold marks the best accuracy in each row.</sub><br>
<sub>The 500 rows are one fixed random sample per dataset. The chat models were only run on
this sample.</sub><br>
<sub>The chat models get the same instruction and class names as Jev, and must answer with
one of the class names.</sub>

### Cost of those 500 rows

| Dataset | Jev 1.14 | Claude Haiku 5.5 | Gemini 3.5 Flash-Lite |
|---|---|---|---|
| IMDB | **$0.013** | $0.037 | $0.070 |
| AG News | **$0.008** | $0.019 | $0.034 |
| Banking77 | **$0.022** | $0.064 | $0.122 |

<sub>Bold marks the lowest cost in each row. Costs are as reported by OpenRouter in
December 2026.</sub>

Every number above comes from a metrics file in `results/`.

## Setup

1. Put an OpenRouter key in the environment as `OPENROUTER_API_KEY`, or in `~/.api-keys`
   as a line `OPENROUTER_API_KEY=...`.
2. Install [uv](https://docs.astral.sh/uv/). The scripts list their own packages, so
   `uv run <script>.py` works with no further setup. Without uv, install
   `requirements.txt`.
3. Download the three datasets: `uv run prepare_datasets.py`. The repo holds their schema
   files; the CSVs are not committed.

## Using Jev on your own dataset

1. Create `datasets/<name>/` with a `test.csv` that has an id column, a text column and a
   class column.
2. Add `datasets/<name>/schema.yaml`. Copy one from an existing dataset; the fields the
   scripts read are:

   ```yaml
   name: my_dataset
   classes: [billing, shipping, other]
   columns: {id: id, text: text, target: class}
   encoding: utf-8
   splits:
     test: {file: test.csv, rows: 1200}
   ```

3. Run Jev on a small sample first, then on everything:

   ```
   uv run classify_with_jev.py my_dataset --limit 200
   uv run classify_with_jev.py my_dataset
   ```

   A rerun only sends the rows that are not yet in the results file.
4. Optional: add `datasets/<name>/class_descriptions.yaml` with one line per class, and
   run with `--class-descriptions`. See `datasets/banking77/class_descriptions.yaml`.

Each run writes two files to `results/<name>/`: `<model>_test_predictions.csv` with one row
per document, and `<model>_test_metrics.json` with accuracy, macro F1, cost and per-class
precision, recall and F1.

The class column is needed because every run is scored. The instruction sent to Jev is the
constant `INSTRUCTIONS` in `test_split_runner.py`.

## Scripts

| Script | What it does |
|---|---|
| `prepare_datasets.py` | Downloads IMDB, AG News and Banking77 and writes each as CSVs with a `schema.yaml` |
| `classify_with_jev.py` | Sends a dataset's test rows to Jev and scores the answers |
| `baselines/classify_with_llm.py` | The same with any OpenRouter chat model, for comparison |
| `baselines/train_distilbert_baseline.py` | Fine-tunes DistilBERT on the train split and scores the test split |
| `score_predictions.py` | Scores a predictions CSV against the test labels and saves the metrics |
| `test_split_runner.py` | Shared code for the Jev and chat-model runners: sampling, retries, resuming, saving |

Examples:

```
uv run baselines/classify_with_llm.py ag_news anthropic/claude-haiku-5.5 --limit 500
uv run baselines/classify_with_llm.py ag_news google/gemini-3.5-flash-lite --limit 500 \
    --reasoning-effort minimal
.venv-baselines/bin/python baselines/train_distilbert_baseline.py banking77
uv run --with pytest --with pyyaml --with httpx pytest tests
```

The DistilBERT script needs its own environment; the commands are at the top of
`baselines/requirements.txt`.

## What we learned about the Jev API

- **Endpoint.** `POST https://openrouter.ai/api/alpha/decisions` with a `model`, a `state`
  (the document) and `questions`. A `choice` question takes its options as the keys of
  `criteria`; each value is an optional description of that option. OpenRouter marks the
  endpoint as alpha, so its shape may change.
- **One document per request.** Throughput comes from sending requests concurrently.
  Several documents can be packed into one request with one question each, but in a test
  on 40 rows that changed some answers, so the runner does not do it.
- **Answers vary slightly between identical requests.** The probabilities move a little
  from run to run, and a row whose top two classes are close can change class. There is no
  temperature or seed setting; a `temperature` field is accepted and has no visible effect.
- **Billing is on input tokens only.** The class list and descriptions are sent with every
  request, so many classes or long descriptions raise the cost per row.
- **Chat models.** Gemini 3.5 Flash-Lite will not run with reasoning off, hence
  `--reasoning-effort minimal` above.

## Limits of this comparison

- The chat models were scored on 500 rows per dataset. Differences of one or two points
  between them and Jev on that sample are within sampling noise.
- The models were run once each. Run-to-run variation was not measured on the full sets.
- DistilBERT uses fixed settings (3 epochs, learning rate 5e-5, batch size 16) with no
  tuning.

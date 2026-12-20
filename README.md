# Text classification with Jev

Jev is a hosted classification model from TypeSafe. You send it a document and a question
with a fixed list of answers, and it returns one answer with a probability for each. It has
no downloadable weights; this project calls it through OpenRouter.

This project runs Jev on three public text classification datasets: IMDB, AG News and
Banking77. It compares Jev with three other models: two chat models, Claude Haiku 5.5 and
Gemini 3.5 Flash-Lite, and a fine-tuned DistilBERT. The two chat models are also called
through OpenRouter, with the same API key as Jev. It is set up so that a new dataset can
be added with one folder and one schema file.

## Results

Jev, with no training data, scores about the same as the two chat models at a lower cost.
The fine-tuned DistilBERT is ahead of Jev and both chat models on AG News and Banking77,
and behind them on IMDB.

### Accuracy on the full test sets

Jev and DistilBERT were run on every test row. The chat models were not run on the full
test sets.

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

### Accuracy on a 500-row sample of each test set

Claude Haiku 5.5 and Gemini 3.5 Flash-Lite were run on a fixed random sample of 500 test
rows per dataset. This table scores Jev and DistilBERT on those 500 rows too, so the
columns are comparable. DistilBERT was trained on the training split only, so none of
these rows was seen in training.

| Dataset | Jev 1.14 | Claude Haiku 5.5 | Gemini 3.5 Flash-Lite | DistilBERT, fine-tuned |
|---|---|---|---|---|
| IMDB | 93.8% | 93.8% | **94.6%** | 92.4% |
| AG News | 87.6% | 88.0% | 84.8% | **95.2%** |
| Banking77 | 80.4% | 74.2% | 79.4% | **92.4%** |

<sub>Bold marks the best accuracy in each row.</sub><br>
<sub>The chat models get the instruction and class names that Jev gets, and must answer
with one of the class names.</sub>

### Cost of the 500-row sample

| Dataset | Jev 1.14 | Claude Haiku 5.5 | Gemini 3.5 Flash-Lite |
|---|---|---|---|
| IMDB | **$0.013** | $0.037 | $0.070 |
| AG News | **$0.008** | $0.019 | $0.034 |
| Banking77 | **$0.022** | $0.064 | $0.122 |

<sub>Bold marks the lowest cost in each row. Costs are as reported by OpenRouter in
December 2026.</sub>

The full-test-set numbers come from the metrics files in `results/`. The two 500-row
tables come from `compare_models_on_shared_rows.py`.

## Usage

These steps reproduce every number in the Results section. All commands run from the
repo root.

### 1. Setup

- Install [uv](https://docs.astral.sh/uv/). The scripts list their own packages, so
  `uv run <script>.py` needs no further setup. Without uv, install `requirements.txt`.
- For the Jev and chat-model steps, copy `.env.example` to `.env` and add an OpenRouter
  key to it. `.env` is git-ignored. A key set in the environment as `OPENROUTER_API_KEY`
  is used first if there is one.

### 2. Download the datasets

```
uv run prepare_datasets.py
```

This downloads IMDB, AG News and Banking77 from the Hugging Face hub and writes
`train.csv` and `test.csv` into each `datasets/<name>/` folder. The repo holds only the
schema files; the CSVs are not committed. No account is needed.

### 3. Start from empty results, if you want fresh runs

The repo ships the predictions behind the reported numbers in `results/`. A run only
sends rows that are not already in its predictions file, so with those files in place
the commands below make no API calls and only rescore. To run a model again from
scratch, delete its predictions file first, for example:

```
rm results/banking77/typesafe_jev-1.14_test_predictions.csv
```

### 4. Jev on the full test sets

```
uv run classify_with_jev.py imdb
uv run classify_with_jev.py ag_news
uv run classify_with_jev.py banking77
uv run classify_with_jev.py banking77 --class-descriptions
```

Add `--limit 200` to try a fixed random sample of 200 rows first. `--workers` sets the
number of concurrent requests (default 8).

### 5. Chat-model baselines on 500 rows

```
uv run baselines/classify_with_llm.py imdb anthropic/claude-haiku-5.5 --limit 500
uv run baselines/classify_with_llm.py imdb google/gemini-3.5-flash-lite --limit 500 \
    --reasoning-effort minimal
```

Both models use the OpenRouter key from step 1. Repeat with `ag_news` and `banking77`.
Any OpenRouter chat model id works in place of these two. `--limit 500` always selects
the same 500 rows.

### 6. DistilBERT baseline

Create its environment once (Python 3.11, for the pinned torch):

```
uv venv --python 3.11 .venv-baselines
uv pip install --python .venv-baselines/bin/python -r baselines/requirements.txt
```

Then train and score each dataset:

```
.venv-baselines/bin/python baselines/train_distilbert_baseline.py banking77
.venv-baselines/bin/python baselines/train_distilbert_baseline.py ag_news
.venv-baselines/bin/python baselines/train_distilbert_baseline.py imdb
```

Each run fine-tunes `distilbert-base-uncased` on the train split, predicts the test
split and scores it. The model itself is not saved. It uses a GPU when one is available
(Apple or NVIDIA) and otherwise the CPU.

### 7. Compare the models on the 500-row sample

```
uv run compare_models_on_shared_rows.py banking77
```

This prints accuracy and cost for every model with saved predictions for the dataset,
on the test rows that all of them answered. Here that is the 500-row sample, so it
produces the two 500-row tables in the Results section.

## Cost and time of each step

| Step | IMDB | AG News | Banking77 |
|---|---|---|---|
| Jev, full test set | $0.62 | $0.12 | $0.13 |
| Jev with class descriptions, full test set | not run | not run | $0.33 |
| Claude Haiku 5.5, 500 rows | $0.04 | $0.02 | $0.06 |
| Gemini 3.5 Flash-Lite, 500 rows | $0.07 | $0.03 | $0.12 |
| DistilBERT training time | 28 min | 31 min | 83 s |

<sub>Costs are what OpenRouter charged in December 2026. Training times are on an Apple
M5 Pro laptop GPU.</sub>

The IMDB Jev run is the most expensive step, at $0.62.

## Output files

Each run writes two files to `results/<dataset>/`: `<model>_test_predictions.csv` with
one row per document, and `<model>_test_metrics.json` with accuracy, macro F1, cost and
per-class precision, recall and F1.

Expect small differences from the reported numbers. Jev's answers vary slightly between
identical requests, chat models are not deterministic, and DistilBERT results shift a
little across hardware.

## Tests and checks

```
uv sync
npm run check
```

`npm run check` runs the formatter and linter (ruff), the type checker (ty), a secrets
scan (gitleaks) and the tests. It needs Node.js and
[gitleaks](https://github.com/gitleaks/gitleaks) installed. CI runs the same command on
every push. `uv run lefthook install` sets up a pre-commit hook that runs all of these
except the tests. `uv run pytest` runs the tests alone.

## Using Jev on your own dataset

The documents go in a CSV with an id column and a text column. A class column with the
true labels is optional: with it the run is scored, without it the run only saves Jev's
predictions.

1. Create `datasets/<name>/` and put the CSV in it as `test.csv`.
2. Add `datasets/<name>/schema.yaml`:

   ```yaml
   name: my_dataset
   classes: [billing, shipping, other]
   columns: {id: id, text: text, target: class}
   encoding: utf-8
   splits:
     test: {file: test.csv}
   ```

   `classes` is the list of answers Jev chooses from. If the CSV has no true labels,
   leave `target` out: `columns: {id: id, text: text}`.
3. Run Jev on a small sample first, then on everything:

   ```
   uv run classify_with_jev.py my_dataset --limit 200
   uv run classify_with_jev.py my_dataset
   ```

   A rerun only sends the rows that are not yet in the results file.
4. Optional: add `datasets/<name>/class_descriptions.yaml` with one line per class, and
   run with `--class-descriptions`. See `datasets/banking77/class_descriptions.yaml`.

Every run writes `results/<name>/<model>_test_predictions.csv`, with one row per document:
its id, Jev's predicted class and the confidence value Jev returned with it. With true
labels it also writes the metrics file described under Output files.

The instruction sent to Jev is the constant `INSTRUCTIONS` in `test_split_runner.py`.

## Scripts

| Script | What it does |
|---|---|
| `prepare_datasets.py` | Downloads IMDB, AG News and Banking77 and writes each as CSVs with a `schema.yaml` |
| `classify_with_jev.py` | Sends a dataset's test rows to Jev and scores the answers |
| `baselines/classify_with_llm.py` | Sends a dataset's test rows to any OpenRouter chat model and scores the answers |
| `baselines/train_distilbert_baseline.py` | Fine-tunes DistilBERT on the train split and scores the test split |
| `score_predictions.py` | Scores a predictions CSV against the test labels and saves the metrics |
| `compare_models_on_shared_rows.py` | Compares a dataset's models on the test rows all of them answered |
| `test_split_runner.py` | Shared code for the Jev and chat-model runners: sampling, retries, resuming, saving |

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
  `--reasoning-effort minimal` in Usage step 5.

## Limits of this comparison

- The chat models were scored on 500 rows per dataset. Differences of one or two points
  between them and Jev on that sample are within sampling noise.
- The models were run once each. Run-to-run variation was not measured on the full sets.
- DistilBERT uses fixed settings (3 epochs, learning rate 5e-5, batch size 16) with no
  tuning.

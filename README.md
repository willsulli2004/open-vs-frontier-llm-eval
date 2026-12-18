# Open-weight vs. frontier language models for engineering data-analysis code

[![DOI](https://zenodo.org/badge/1502554547.svg)](https://doi.org/10.5281/zenodo.25398520)

Code, test items, raw model responses and analysis for the paper

> W. Sullivan, I. Fonua and S. Latifi, "Open-Weight Versus Frontier Proprietary
> Language Models for Engineering Data-Analysis Code: Quality, Cost, and
> Reliability." Submitted to *Electronics* (MDPI).

The study asks a practical question: for an assistant that answers questions
about engineering data by writing Python, does a frontier proprietary model
give better results than a much cheaper open-weight model, and when is the
price difference worth paying?

Four models answer questions about a household electric power dataset by
writing Python. The code is executed in a sandbox and its printed answer is
graded against a reference answer computed from the data.

| | Models |
| --- | --- |
| Frontier, proprietary | Claude Fable 5.1 (Anthropic API), GPT-6 Astra (OpenAI API) |
| Open-weight | GLM-5.3 and DeepSeek V4.1 Flash (both served by Fireworks) |
| Self-hosted | DeepSeek V4.1 Flash on 4 rented H200 GPUs with vLLM |

There are two suites of 150 items each, and every model answers every item
three times:

- **Coding** (19 templates): answerable questions with one correct numeric or
  date answer.
- **Impossible** (6 families): questions the data cannot answer. The right
  response is to say so; inventing an answer counts as a hallucination.

Each response is scored correct (+1), incorrect (−1) or abstained (0). In
brief, the open models were nearly as accurate as the frontier models on
answerable questions at a small fraction of the cost, but fabricated answers
to unanswerable questions noticeably more often. Every number the paper
quotes is listed, with the file it comes from, in
[`results/journal_numbers.md`](results/journal_numbers.md).

## Quick start: rebuild the paper's results

Python 3.13 was used. Everything below runs offline from the committed
results, with no API keys and no downloads.

```
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` rebuilds every table and figure, the list of quoted numbers
and the grader agreement result, then runs the tests. Afterwards
`git status` should show no changes, apart from a few CSV values that can
differ in the last floating-point digit on other library versions.

To also download the dataset and check that the item bank and every
reference answer come out the same from the raw data:

```
python reproduce.py --data
```

The GitHub Actions workflow in `.github/workflows/tests.yml` runs
`python reproduce.py --data` on every push.

## Figures in the paper

| Paper | File | Shows |
| --- | --- | --- |
| Figure 1 | `figures/accuracy_by_tier_full.png` | Accuracy per model and tier, Wilson 95% intervals |
| Figure 2 | `figures/net_score_vs_cost_full.png` | Net score against cost per request |
| Figure 3 | `figures/prompt_variant_full_vs_rule.png` | Neutral prompt vs. a prompt that states the scoring rule |
| Figure 4 | `figures/memorization_full_vs_memo.png` | Memorization check: perturbed vs. original data |

`cost_per_correct_full.png`, `breakeven_sensitivity.png` and the other
`net_score_vs_cost_*.png` files are drawn by the same command but are not
figures in the paper.

## Repository layout

```
src/            the experiment, in the order it runs
  data_prep.py    download, clean and perturb the UCI dataset
  templates.py    item templates: prompt text and reference computation side by side
  items_gen.py    generate the item bank (items/coding.jsonl, items/impossible.jsonl)
  reference.py    compute the reference answers (items/answers*.json)
  schema.py       render items under the perturbed or original column names
  prompts.py      the system prompt and the prompt variants, shared by every model
  config.py       models, request settings and paths
  clients.py      one ask() for every provider, with token and latency measurement
  prices.py       list prices (with the date read) and cost estimates
  run.py          send items x models x samples; resumable, with a cost limit
  sandbox.py      execute model-written code and read back its answer
  grader.py       the grading rules
  regrade.py      regrade a stored run without calling any model
  review.py       draft the hand-label file for responses the grader flags
  agreement.py    blind check of the grader against hand labels
  analyze.py      metrics, confidence intervals and paired comparisons
  cost_model.py   self-hosting cost per request and break-even volumes
  figures.py      every figure and table in the paper
  journal_numbers.py  one sheet of every quoted number and its source
scripts/gpu_bench.py  throughput benchmark run on the GPU server
tests/          unit tests (no network)
items/          item bank, reference answers, hand labels
results/        raw responses (results/raw/), tables and the self-hosting record
figures/        PNG figures
data/           perturbation record; the dataset itself is downloaded
```

## Data

The dataset is the UCI *Individual Household Electric Power Consumption*
dataset (Hébrail and Bérard, UCI Machine Learning Repository, CC BY 4.0).
`python -m src.data_prep` downloads it and writes a perturbed copy: columns
renamed to neutral names, all timestamps shifted by a fixed number of days,
and a fixed-seed subset of whole days kept. The models only ever see the
perturbed copy, so an answer cannot come from memory of the public file.
`data/perturbation.json` records everything needed to map between the two.
The raw download and processed files are not committed; they rebuild
byte-identically.

## Runs

Each run is one condition, stored as `results/raw/<run_id>.csv` (one row per
model, item and sample) with a `.meta.json` recording the prompt hash,
dataset hash, settings, model IDs and prices.

| Run | What it is |
| --- | --- |
| `full` | Main run: neutral prompt, perturbed data, all 300 items, 3 samples |
| `rule` | Same, with the scoring rule stated in the prompt |
| `memo` | Memorization check: 30 items on the original (unperturbed) data |
| `selfhost` | Self-hosted DeepSeek V4.1 Flash on the same 300 items |

The first 12 items of each suite come from an earlier 24-item pilot and are
kept verbatim. Pilot results are not included.

## Grading and hand labels

`src/grader.py` gives every response one label. Responses it cannot settle
automatically (an API refusal, an empty answer, a NaN printed without a
reason, an answer given under a stated assumption) are
marked `needs_review` and labeled by hand in `items/hand_labels_<run>.csv`,
each with the reason.

To check the grader itself, `python -m src.agreement sample` drew a
stratified random sample of 100 impossible-suite responses the grader had
labeled on its own. The author labeled them blind, with the model names and
the grader's labels hidden (`items/blind_labels_full.csv`), and
`python -m src.agreement score` compares the two
(`results/agreement_full.md`).

## Running the models again

This sends real, paid requests. The full run (`full`, 3,600 requests) cost
about 34 USD at list prices read in October 2026
(`results/cost_totals_full.csv`); prices and model availability may have
changed since.

```
pip install -r requirements-run.txt
cp .env.example .env          # add your API keys and the Fireworks model IDs
python -m src.data_prep
python -m src.run --dry-run   # shows what would be sent, sends nothing
python -m src.run --run-id myrun --samples 3 --max-usd 40
```

`--max-usd` stops the run before the estimated cost passes the limit. A run
can be stopped and restarted; finished requests are skipped. Then rebuild
the tables and figures for the new run with `python -m src.figures --full myrun`.
Use a new `run_id` for any change of prompt, data or settings; `run.py`
refuses to append to a run made under different conditions.

## Self-hosting

The self-hosted run used DeepSeek V4.1 Flash on 4 NVIDIA H200 GPUs rented
on demand, served with vLLM. The hardware, software versions, launch flags,
hourly rate and billed total are in
[`results/selfhost_session.md`](results/selfhost_session.md), and the
throughput benchmark is in `results/gpu_bench_2026-12-17.csv` and `.json`.
To repeat it, start vLLM with the launch flags listed there, set
`SELFHOST_BASE_URL`, `SELFHOST_MODEL_ID` and `SELFHOST_API_KEY` in `.env`,
and run `python -m src.run --run-id selfhost --models deepseek_selfhost --samples 3`.
`scripts/gpu_bench.py` runs the throughput sweep on the GPU server itself.

## Citation

Version 1.0 of this repository is archived on Zenodo:
https://doi.org/10.5281/zenodo.25398521. The DOI
https://doi.org/10.5281/zenodo.25398520 always points to the latest version.
See [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository"
button for it.

## License

Code: MIT ([`LICENSE`](LICENSE)). Items, hand labels, results and figures:
CC BY 4.0 ([`LICENSE-data`](LICENSE-data)). The UCI dataset keeps its own
CC BY 4.0 license.

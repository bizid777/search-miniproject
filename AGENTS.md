# AGENTS.md

Instructions for any coding agent working in this repository. Read this file fully before
doing anything, then read `EXPERIMENT.md`. Task-specific how-tos live in `skills/`.

## What this project is

Mini-project for MIT 6.7960 Deep Learning (Fall 2026), Option 2 (empirical track).

**Central question:** on candidate-search queries, where do dense embeddings fail on
*hard criteria* (degree, location, seniority, negation), and how much do (a) cross-encoder
re-ranking and (b) contrastive fine-tuning of the embedding model fix it?

The full experimental design, conditions and results tables are in `EXPERIMENT.md`.
That file is the source of truth for *what* to run; this file says *how* to work.

Budget: ~10 hours of human time in total. Prefer the simplest implementation that answers
the question. Do not add features, methods or datasets that `EXPERIMENT.md` does not list.

## Environment

- Runs on the **MIT ORCD Engaging cluster**, accessed via Open OnDemand
  (`https://engaging-ood.mit.edu`). Jobs are scheduled with **Slurm**.
  Read `skills/engaging-cluster/SKILL.md` before installing anything or using a GPU.
- LLM calls go through **MIT Parley** (`parley.mit.edu`) with an API key.
  Read `skills/parley-llm/SKILL.md` before writing or running any code that calls an LLM.
- Python 3.11, one conda/mamba environment named `search-mp` (see the cluster skill).
- The final deliverable must be viewable by course staff as a **Colab notebook or an HTML
  file** on Google Drive. Everything heavy runs on Engaging; the notebook only loads
  cached results and makes plots.

## Repository layout

```
AGENTS.md            this file
EXPERIMENT.md        design, conditions, results table, experiment log
CLAUDE.md            one-line pointer to this file (for Claude Code)
skills/              task how-tos (read the relevant one before starting a task)
configs/             one YAML per experimental condition (E0.yaml, E1.yaml, ...)
src/
  data/generate.py     synthetic profiles + queries + relevance labels
  retrieval/bm25.py    BM25 retriever
  retrieval/dense.py   bi-encoder retriever (frozen or fine-tuned checkpoint)
  retrieval/hybrid.py  reciprocal rank fusion
  retrieval/rerank.py  cross-encoder (and optional LLM) re-ranker
  retrieval/filters.py hard-criteria parsing (rules / LLM) and filtering
  train/finetune.py    contrastive (InfoNCE) fine-tuning of the bi-encoder
  eval/metrics.py      P@k, R@k, MRR, NDCG@k
  llm.py               the ONLY module allowed to call Parley
  run.py               CLI: python -m src.run --config configs/E1.yaml --split dev
data/                generated data (gitignored)
cache/               LLM responses, embeddings (gitignored)
checkpoints/         fine-tuned models (gitignored)
results/
  runs.csv             one row per run (append-only)
  <run_id>/            metrics.json, per-query results, config copy
slurm/               sbatch scripts
notebooks/report.ipynb  final Colab-viewable notebook (loads results/, plots)
```

Create this layout as you go; don't create empty modules ahead of time.

## Hard rules

1. **Never write or edit the write-up.** The course requires the 2–3 paragraph write-up to
   be written without AI. You may produce figures, tables and the factual results section
   of `EXPERIMENT.md`, nothing that reads as the report's prose.
2. **Retrievers see only profile `text`.** Each profile also has structured `fields`
   (degree, city, seniority, ...). `fields` are ground truth for labels. A method may use
   them only if its condition is explicitly marked `ORACLE` in `EXPERIMENT.md`.
3. **The test split is touched once.** Tune, debug and compare on `dev`. Run `test` only
   for the final table, after the user says the configs are frozen.
4. **One change per run.** Each new condition differs from its parent condition in exactly
   one thing. Record the parent in `runs.csv`.
5. **Log every run**, including failures and bad results, in `results/runs.csv` and in the
   experiment log at the bottom of `EXPERIMENT.md`. See `skills/evaluation-and-logging`.
6. **Cache every LLM call** to `cache/llm/` keyed by a hash of (model, prompt, params).
   Re-running an experiment must not re-call the API. Only `src/llm.py` calls Parley.
7. **No secrets in the repo.** The Parley key lives in the environment variable
   `PARLEY_API_KEY`, never in code, configs, notebooks or logs. `.env` is gitignored.
8. **Only synthetic data goes to Parley.** Never send real personal data.
9. **Ask before** submitting a Slurm job longer than 2 hours or requesting more than one
   GPU, deleting anything under `results/` or `checkpoints/`, or changing `EXPERIMENT.md`'s
   design (conditions, metrics, splits). Logging results there needs no permission.
10. **Fix seeds** (`random`, `numpy`, `torch`) from the config; default seed 0.

## Working method

- Start each session by reading `EXPERIMENT.md`'s status and log to see what is done.
- Get the baseline (E0) number on `dev` before building anything else.
- Smoke-test every new piece on 10 queries before a full run.
- After each run: append to `runs.csv`, add a dated log entry, update the status line.
- If a result looks too good (e.g. NDCG@10 > 0.95) suspect leakage: check that the method
  is not reading `fields`, and that train and test queries don't share templates.
- When stuck for more than ~20 minutes on one bug, stop and report what you tried.

## Commands

```bash
# activate
module load miniforge && mamba activate search-mp   # exact module: see cluster skill

# generate data (deterministic from seed)
python -m src.data.generate --n-profiles 2000 --seed 0

# run one condition on dev
python -m src.run --config configs/E1.yaml --split dev

# fine-tune (GPU, via Slurm)
sbatch slurm/finetune.sbatch

# tests
pytest -q
```

## Definition of done

- Every condition in `EXPERIMENT.md` has a `dev` result; the final configs have one `test`
  result each; the results table in `EXPERIMENT.md` is filled from `results/runs.csv`.
- `notebooks/report.ipynb` runs top to bottom on Colab from the committed `results/`
  files only (no cluster, no API key), and is also exported to HTML.
- `pytest -q` passes (at least the metric unit tests).

## Skills index

| Skill | Read it before |
|---|---|
| `skills/engaging-cluster` | installing packages, downloading models, using a GPU, writing sbatch scripts |
| `skills/parley-llm` | writing `src/llm.py` or anything that calls an LLM |
| `skills/synthetic-candidates` | generating profiles, queries, labels or splits |
| `skills/retrieval-methods` | implementing BM25, dense, hybrid, re-ranking, filters or fine-tuning |
| `skills/evaluation-and-logging` | computing metrics, logging runs, filling the results table |

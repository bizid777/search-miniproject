---
name: evaluation-and-logging
description: Exact metric definitions (P@k, R@k, MRR, NDCG@k), their unit tests, the run-logging format (results/runs.csv and the EXPERIMENT.md log), bootstrap confidence intervals, and the plots for the final notebook. Read before computing or reporting any number.
---

# Evaluation and logging

## Metric definitions (implement exactly these in `src/eval/metrics.py`)

For one query: `ranked` = list of profile IDs returned, best first; `rel[d]` ∈ {0,1,2}
from qrels (missing → 0); "relevant" means `rel >= 1`; `R` = number of relevant profiles
for the query (from qrels, not from the ranked list).

- **P@k** = (# relevant in top k) / k. Divide by k even if fewer than k were returned.
- **R@k** = (# relevant in top k) / R.
- **MRR** = 1 / rank of the first relevant result within the top 100; 0 if none.
- **DCG@k** = Σ_{i=1..k} (2^{rel_i} − 1) / log2(i + 1).
- **NDCG@k** = DCG@k / IDCG@k, where IDCG@k is the DCG of the ideal ordering of *all*
  judged profiles for that query (sorted by rel descending), truncated at k.
- Average over queries (macro). Report overall and per category.

Unit tests (`tests/test_metrics.py`) with hand-computed values, at least:

1. perfect ranking → NDCG@10 = 1, MRR = 1
2. no relevant retrieved → all metrics 0
3. single relevant at rank 3 → MRR = 1/3, P@10 = 0.1
4. a graded example where swapping a rel-2 and a rel-1 lowers NDCG
5. fewer than k results returned → P@k still divides by k

## Confidence intervals

NDCG@10: 95% percentile bootstrap over queries, 1,000 resamples, seed 0.
For comparing two conditions on the same queries, use a **paired** bootstrap on the
per-query difference, and report the mean difference and its CI.

## Per-run artifacts

Run ID: `<condition>-<split>-<YYYYMMDD-HHMM>`, e.g. `E3-dev-20261202-1415`.

```
results/<run_id>/config.yaml       exact config used (copied)
results/<run_id>/metrics.json      overall + per-category metrics, CIs
results/<run_id>/per_query.csv     query_id, category, ndcg@10, p@10, r@100, mrr
results/<run_id>/rankings.jsonl    query_id → top-100 [(profile_id, score)]
```

## `results/runs.csv` (append-only; never edit past rows)

Columns:

```
run_id, date, condition, parent, split, change_vs_parent, git_commit,
ndcg10, ndcg10_ci_low, ndcg10_ci_high, p10, r100, mrr,
ndcg10_soft, ndcg10_hard, ndcg10_negation, ndcg10_mixed,
llm_calls, llm_cache_hits, slurm_job_id, runtime_s, notes
```

A rerun of the same condition gets a new row; the notes say why (bug fix, etc.).
The tables in `EXPERIMENT.md` use the latest valid row per condition and say which run_id.

## Experiment log entry (append to `EXPERIMENT.md` §10 after every run)

```
### 2026-12-02 14:15 · E3-dev-20261202-1415 · E3 · dev
change vs parent: added cross-encoder re-rank of top-100 (parent E2)
result: NDCG@10 = 0.612 [0.57, 0.65] (soft 0.80, hard 0.55, neg 0.41, mixed 0.50), R@100 = 0.83
notes: 2.1 min on 1 L40S; 0 LLM calls
```

Failed or buggy runs get logged too, with what went wrong. Update the status line at the
top of `EXPERIMENT.md` after each entry.

## Discipline

- Compare conditions only on `dev`. `test` runs once per final config, after the user
  freezes the configs, and the log entry says "TEST RUN".
- Don't pick the best of many seeds or many prompt variants and report it as the result.
  If something was tried several times, say so in the log.
- When a difference's paired CI includes 0, record it as "no clear difference", not as a win.

## Plots for `notebooks/report.ipynb` (load from `results/` only)

1. Grouped bar chart: NDCG@10 per category (x) for E0, E1, E2, E3, E5, E6 (bars), with
   CI error bars. This is the main figure for H1–H4.
2. R@100 vs NDCG@10 per condition: separates first-stage recall from ranking quality.
3. E4 vs E4-ORACLE on hard/negation queries, with LLM extraction accuracy beside it (H5).
4. One worked example: a mixed query and the top-5 results of E1 vs E3 vs E6, with a
   ✓/✗ per hard criterion. Pick it from dev by a fixed rule (e.g. the query with the
   largest E6−E1 gain), and state the rule.

Label every axis, title every plot with what it shows, and add a one-line caption cell
under each plot stating the observation in numbers. The notebook must run on Colab with no
cluster access and no API key, then be exported with `jupyter nbconvert --to html`.

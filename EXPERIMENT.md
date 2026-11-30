# EXPERIMENT.md

**Status:** not started · last updated: YYYY-MM-DD · next step: Phase 1 (data)

Design of the 6.7960 mini-project. Agents: you may fill in results, the status line and
the log. Ask the user before changing the question, hypotheses, conditions, metrics or
splits.

---

## 1. Question

On candidate-search queries ("senior ML engineer, PhD, New York, not a manager"), dense
embeddings are expected to capture *topic* well but *hard criteria* poorly, because a
bi-encoder compresses each profile into one vector before it sees the query.

**Where do dense embeddings fail on hard criteria, and how much of that failure is fixed
by (a) cross-encoder re-ranking and (b) contrastive (InfoNCE) fine-tuning of the
bi-encoder?**

Course links: contrastive representation learning / InfoNCE (Lecture 11), transformers
and attention (cross-encoder), transfer learning (frozen vs fine-tuned encoder).

## 2. Hypotheses (write the prediction before running; record the verdict after)

| ID | Prediction | Verdict |
|---|---|---|
| H1 | Dense beats BM25 on **soft** queries, because profiles paraphrase skills and titles. | |
| H2 | Dense is no better than BM25 on **hard** and **negation** queries. | |
| H3 | Cross-encoder re-ranking improves **hard** queries more than **soft** ones. | |
| H4 | Contrastive fine-tuning improves hard-criteria queries on **held-out** criteria combinations, not just on training templates. | |
| H5 | Explicit hard-criteria filters fix most hard-criteria errors, limited by how accurately the criteria are extracted from text (gap to the ORACLE filter). | |

## 3. Data (synthetic, see `skills/synthetic-candidates`)

- **Corpus:** 2,000 candidate profiles. Each has structured `fields` (title, seniority,
  years_experience, degree, field_of_study, city, skills, is_manager) and a free-text
  `text` bio written from those fields with varied wording ("PhD" / "Ph.D." / "doctorate";
  "NYC" / "New York" / "Manhattan"). Retrievers see only `text`.
- **Queries**, four categories, each with structured `criteria` split into `hard` and
  `soft`:
  - `soft`: role / skills / domain only ("NLP engineer who has worked on search")
  - `hard`: role plus 1–3 hard constraints (degree, city, seniority, min years)
  - `negation`: includes an exclusion ("not a manager", "no PhD")
  - `mixed`: soft + hard + possibly negation
- **Relevance labels** (computed from `fields`, never by hand):
  - `rel = 0` if any hard criterion is violated
  - `rel = 2` if all hard criteria and all soft criteria are satisfied
  - `rel = 1` if all hard criteria are satisfied and at least one soft criterion is
  - binary "relevant" (for P@k, R@k, MRR) means `rel >= 1`
  - keep only queries with 3–100 relevant profiles; regenerate the rest
- **Splits** (queries; the corpus is shared):
  - `train`: ~1,000 queries, used only for fine-tuning (E5, E6)
  - `dev`: 150 queries (≈ 38 per category): all tuning and comparisons
  - `test`: 150 queries (≈ 38 per category): final numbers only, run once
  - Held out of `train` entirely: one city, one skill, and every *combination* of hard
    criteria that appears in `dev`/`test`. This is what makes H4 a real test.
- Optional realism pass: LLM-paraphrase a subset of profile texts via Parley (cached).

## 4. Conditions

Each condition changes exactly one thing relative to its parent. Retrieve top-100, then
(if any) re-rank, then (if any) filter, then score the top-k.

| ID | Pipeline | Parent | Notes |
|---|---|---|---|
| E0 | BM25 | — | baseline |
| E1 | Dense, frozen `sentence-transformers/all-MiniLM-L6-v2` | E0 | swap retriever |
| E2 | Hybrid: RRF(BM25, Dense frozen), k=60 | E1 | add fusion |
| E3 | E2 + cross-encoder re-rank of top-100 (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | E2 | add re-ranker |
| E4 | E3 + hard-criteria post-filter; query criteria and profile attributes extracted from **text** by LLM (Parley) | E3 | add filter |
| E4-ORACLE | E3 + post-filter using true query `criteria` and profile `fields` | E3 | upper bound, not a real method |
| E5 | Dense, **fine-tuned** with InfoNCE (in-batch negatives) on `train` | E1 | swap encoder weights |
| E6 | E3 with the fine-tuned dense model in the hybrid | E3 | best full pipeline |
| E7 *(optional)* | E3 with an LLM re-ranker (Parley, small model) instead of the cross-encoder | E3 | only if time remains |

Fixed across conditions unless the condition says otherwise: seed 0, top-100 candidates,
same corpus text, same query text.

## 5. Metrics

Computed on `dev` for every condition, on `test` once for the final configs.
Report **overall and per query category** (soft / hard / negation / mixed).

| Metric | What it measures | Role here |
|---|---|---|
| **NDCG@10** | graded ranking quality of the top 10 (uses rel 0/1/2) | **primary** |
| P@10 | fraction of the top 10 that is relevant | is the first page useful |
| R@100 | fraction of all relevant profiles inside the top 100 | first-stage ceiling: a re-ranker can't recover what isn't retrieved |
| MRR | 1 / rank of the first relevant result | how fast the first good hit appears |

Also record for E4: accuracy of LLM criteria extraction against ground truth.
Uncertainty: report the mean and a 95% bootstrap CI over queries (1,000 resamples) for NDCG@10.

## 6. Plan and time budget (~10 h)

| Phase | Work | Budget | Done |
|---|---|---|---|
| 1 | Data generator, labels, splits, sanity checks | 2 h | [ ] |
| 2 | Metrics + unit tests, E0 on dev | 1 h | [ ] |
| 3 | E1, E2, E3 on dev | 1.5 h | [ ] |
| 4 | E4 and E4-ORACLE (LLM extraction, cached) | 1.5 h | [ ] |
| 5 | Fine-tuning (Slurm GPU), E5, E6 | 2 h | [ ] |
| 6 | Freeze configs, run test once, fill tables, notebook + HTML export | 1 h | [ ] |
| — | Write-up (human only, not agents) | 1 h | [ ] |

If behind schedule, cut E7, then E4 (keep E4-ORACLE), in that order. Never cut E0–E3 or E5.

## 7. Results (dev) — filled from `results/runs.csv`

NDCG@10 (mean [95% CI]):

| ID | overall | soft | hard | negation | mixed | R@100 overall |
|---|---|---|---|---|---|---|
| E0 | | | | | | |
| E1 | | | | | | |
| E2 | | | | | | |
| E3 | | | | | | |
| E4 | | | | | | |
| E4-ORACLE | | | | | | |
| E5 | | | | | | |
| E6 | | | | | | |

## 8. Results (test) — run once, after the user freezes configs

| ID | NDCG@10 | P@10 | R@100 | MRR |
|---|---|---|---|---|
| | | | | |

## 9. Factual observations (agents: numbers and facts only, no interpretation prose)

-

## 10. Experiment log (append-only, newest at the bottom)

Format:

```
### YYYY-MM-DD HH:MM · run_id · condition · split
change vs parent: ...
result: NDCG@10 = ... (soft ..., hard ..., neg ..., mixed ...), R@100 = ...
notes: bugs, surprises, decisions
```

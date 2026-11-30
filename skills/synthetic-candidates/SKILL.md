---
name: synthetic-candidates
description: How to generate the synthetic candidate profiles, queries, relevance labels and train/dev/test splits for this project, with the leakage checks that keep the experiment honest. Read before touching src/data/.
---

# Synthetic candidates, queries and labels

The point of synthetic data here is that **relevance is computable**: because every
profile has structured `fields` and every query has structured `criteria`, labels come
from code, not from hand-labelling. The risk is that the data is too easy or leaks
templates, so most of this skill is about avoiding that.

## Files produced (`data/`, gitignored, regenerated from the seed)

```
data/profiles.jsonl   {"id", "fields": {...}, "text": "..."}
data/queries.jsonl    {"id", "split", "category", "text", "criteria": {"hard": [...], "soft": [...]}, "template_id", "combo_key"}
data/qrels.jsonl      {"query_id", "profile_id", "rel"}   # only rel >= 1 rows
data/stats.json       counts and sanity-check results
```

## Profile `fields`

| Field | Values (example) |
|---|---|
| title | ML engineer, data scientist, backend engineer, research scientist, ... (~10) |
| seniority | junior, mid, senior, staff |
| years_experience | int, consistent with seniority |
| degree | BS, MS, PhD |
| field_of_study | CS, EE, math, physics, statistics |
| city | ~10 cities (New York, Boston, SF, Seattle, Austin, Chicago, London, Paris, Toronto, Berlin) |
| skills | 3–6 from a pool of ~40 (pytorch, NLP, computer vision, search, SQL, kubernetes, ...) |
| is_manager | bool, mostly for staff/senior |

Sample fields with realistic correlations (PhDs more often research scientists; staff
has more years), but not deterministic ones, otherwise one attribute predicts another.

## Profile `text`

Write each bio from its fields with **varied surface forms**, so retrieval is non-trivial:

- synonyms: PhD / Ph.D. / doctorate / "completed a doctorate in"; NYC / New York /
  Manhattan / "based in Brooklyn"; senior / "8 years of experience" / lead
- several sentence templates per field, randomly ordered, plus 1–2 distractor sentences
  (hobbies, past projects) that mention other cities or skills in a non-qualifying way
  ("grew up in Chicago", "curious about computer vision")
- some fields omitted from text on purpose (~10%), with the label still based on the
  field. Document this choice; it caps achievable recall and is realistic

Optional: paraphrase ~25% of bios via Parley (cached) and keep a flag `paraphrased: true`.

## Queries

Four categories, about equal counts per split:

| Category | Example | criteria |
|---|---|---|
| soft | "NLP engineer who has built search systems" | soft: title family, skills |
| hard | "senior ML engineer, PhD, New York" | soft: title; hard: seniority, degree, city |
| negation | "data scientist in Boston, not a manager" | hard includes `is_manager == False` |
| mixed | "staff research scientist with a doctorate, not in management, strong in PyTorch, Bay Area" | both |

Query text also uses varied surface forms, and never copies a sentence template from
the profile generator verbatim.

## Labels

Per query and profile: `rel = 0` if any hard criterion fails; else `2` if every soft
criterion holds, `1` if at least one soft criterion holds (a query with no soft criteria
gives `2` whenever all hard ones hold), else `0`. Keep queries with 3–100 relevant
profiles; resample the rest. These rules are fixed in `EXPERIMENT.md`.

## Splits and leakage control (critical for H4)

- `combo_key` = sorted tuple of hard-criterion *types and values* (e.g.
  `degree=PhD|city=New York|seniority=senior`).
- `dev` and `test` use only `combo_key`s that never appear in `train`.
- Hold out entirely from `train`: one city (e.g. Toronto) and one skill (e.g. "search").
- Query text templates: use separate template pools for `train` vs `dev/test`.
- Corpus profiles are shared across splits (that's normal for retrieval).

## Sanity checks (write them as tests; print results to `data/stats.json`)

1. Label distribution per category: relevant counts per query within [3, 100].
2. Each hard criterion is actually mentioned in the text of ≥ 90% of profiles where it
   holds (so it is findable).
3. A "cheating" retriever that reads `fields` gets NDCG@10 ≈ 1; a random retriever gets
   ≈ 0. If not, the labels are wrong.
4. No `combo_key` overlap between train and dev/test; held-out city/skill absent from train.
5. Deterministic: same seed → identical files (compare hashes).

Show the user 5 random profiles and 5 queries per category with their relevant sets
before moving on to retrieval.

---
name: retrieval-methods
description: Implementation notes for the retrieval conditions in EXPERIMENT.md — BM25, frozen and fine-tuned bi-encoders, reciprocal rank fusion, cross-encoder and LLM re-ranking, hard-criteria filters, and InfoNCE fine-tuning. Read before writing anything in src/retrieval/ or src/train/.
---

# Retrieval methods

All retrievers share one interface so `src/run.py` can compose them from a config:

```python
class Retriever:
    def index(self, profiles: list[dict]) -> None: ...        # uses profile["text"] only
    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]: ...  # (profile_id, score), best first

class Reranker:
    def rerank(self, query: str, candidates: list[tuple[str, float]], texts: dict[str, str]) -> list[tuple[str, float]]: ...
```

Rule: no retriever, re-ranker or filter may read `profile["fields"]` or
`query["criteria"]` unless its config has `oracle: true` (E4-ORACLE only). Add an assert.

## BM25 (E0)

- `rank_bm25.BM25Okapi`, default `k1=1.5, b=0.75`; do not tune them (one change at a time).
- Tokenizer: lowercase, split on `[^a-z0-9.+#]+` (keeps "c++", "ph.d"), no stemming,
  no stopword removal. Use the same tokenizer for queries and profiles.

## Dense bi-encoder (E1, E5)

- `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`, no query/document prefixes.
- Encode all profile texts once with `normalize_embeddings=True`, cache to
  `cache/emb/<model_tag>.npy` together with the profile-ID order. Score = dot product.
- Brute-force search with numpy (2,000 × 384 is tiny); no FAISS needed.
- `max_seq_length`: check that bios fit (MiniLM default 256 word pieces); report how many
  are truncated.

## Hybrid with reciprocal rank fusion (E2)

`score(d) = Σ_r 1 / (k + rank_r(d))` over the BM25 and dense lists (rank starts at 1),
`k = 60`, each list truncated to top-100; documents missing from a list contribute 0.
Fuse on ranks only, never on raw scores.

## Cross-encoder re-ranking (E3)

- `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)`.
- Score `(query_text, profile_text)` pairs for the top-100 candidates, batch size 64,
  sort by score. GPU if available. Cache scores per (model, query_id, profile_id).
- It was trained on web search (MS MARCO), not on candidate search. That's part of
  the experiment, not a bug to fix.

## Hard-criteria filters (E4, E4-ORACLE)

- Applied **after** re-ranking, as a post-filter that preserves order.
- E4: criteria parsed from query text and attributes extracted from profile text, both by
  LLM via `src/llm.py` (cached), using the same schema as `criteria` / `fields`. If an
  attribute is unknown for a profile, keep the profile (don't filter on missing data) and
  count how often that happens.
- E4-ORACLE: same filter code, fed the true `criteria` and `fields`.
- Negations are criteria like `is_manager == False` or `degree != PhD`.
- If fewer than 10 survive the filter, the top-10 metrics are computed on what remains
  (no backfilling). Log how often this happens.

## LLM re-ranker (E7, optional)

One call per query: the query plus the top-30 candidate texts (numbered), ask for JSON
`{"ranking": [ids best first]}`. Keep re-ranked top-30 followed by the rest in E3
order. Temperature 0, cached. Validate that the returned IDs are a permutation; on
failure keep the E3 order and count it.

## Contrastive fine-tuning (E5) — the InfoNCE part

- Start from the same `all-MiniLM-L6-v2` checkpoint.
- Training data from `train` queries only: for each query, pairs `(query_text,
  positive_profile_text)` with `rel == 2`, plus one **hard negative** per pair: a profile
  that satisfies the query's soft criteria but violates exactly one hard criterion. Hard
  negatives are what teach the model the hard criteria; log the count of each kind.
- Loss: `MultipleNegativesRankingLoss` (InfoNCE with in-batch negatives plus the
  explicit hard negative), default scale 20.
- Hyperparameters (fixed, don't sweep): batch size 64, 2 epochs, lr 2e-5, 10% warmup,
  seed from config. Avoid duplicate positives in a batch where possible
  (`batch_sampler=NO_DUPLICATES` in sentence-transformers v3+).
- Check the installed sentence-transformers version first (`pip show
  sentence-transformers`). v3+ uses `SentenceTransformerTrainer`; older versions use
  `model.fit`. Use whichever is installed; don't upgrade mid-project.
- Save to `checkpoints/E5/`; record the Slurm job ID, training time and final loss.
- Select the checkpoint by dev NDCG@10 at the end of each epoch, and log both values.
- Leakage check before training: assert no train pair's query has a `combo_key` used in
  dev/test, and that the held-out city and skill don't appear in training query texts.

## E6

E3 with the dense half of the hybrid swapped for the E5 checkpoint. Nothing else changes.

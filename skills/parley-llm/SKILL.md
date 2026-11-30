---
name: parley-llm
description: How this project calls LLMs through MIT Parley (parley.mit.edu) — API key handling, the single client module src/llm.py, caching, retries, structured JSON output and data rules. Read before writing or running any code that calls an LLM.
---

# Calling LLMs through MIT Parley

Parley is MIT's hosted generative-AI platform. Its API gives programmatic access to the
models Parley hosts (Claude, Gemini, OpenAI and others), authenticated with a personal API
key generated at `https://parley.mit.edu` → **Parley API**. The API documentation is on
that same page, behind MIT login.

## Step 0: get the API details from the user. Do not guess.

Before writing `src/llm.py`, ask the user to paste from the Parley API page:

1. the base URL / endpoint,
2. the auth header format,
3. one working request example (curl or Python),
4. the exact model IDs available (we want one small, cheap model, e.g. a Haiku-class
   model, and optionally one stronger model).

Then make a single test call with a 5-word prompt and print the raw response before
building anything on top of it. Record the base URL and model IDs in `configs/llm.yaml`.
If the API turns out to be OpenAI-compatible, using the `openai` client with a custom
`base_url` is fine; otherwise use `requests`. Either way, confirm against the docs.

## The key

- Read it only from the environment: `os.environ["PARLEY_API_KEY"]`.
- The user sets it in `~/.bashrc` or in a `.env` file at the repo root (gitignored,
  loaded with `python-dotenv`). Never print it, log it, or write it into a config,
  notebook output or commit. If a traceback could include headers, strip them.

## Data rule

Parley is approved for low/medium-risk data. This project sends **only synthetic
profiles and queries**. Never send real CVs, real names or anything scraped.

## `src/llm.py` contract

This is the only module that talks to Parley. Everything else calls:

```python
def complete(prompt: str, *, model: str, system: str | None = None,
             temperature: float = 0.0, max_tokens: int = 512,
             json_schema: dict | None = None) -> str: ...
```

Required behaviour:

- **Cache first.** Key = sha256 of `(model, system, prompt, temperature, max_tokens,
  json_schema)`. Store in `cache/llm/<task>.jsonl` (append one JSON line per call:
  key, model, prompt hash, response, timestamp). On a hit, return without calling the API.
  A full experiment rerun must make zero API calls.
- **Temperature 0** for extraction and re-ranking, so results are reproducible.
- **Retries:** up to 5 attempts with exponential backoff (1, 2, 4, 8, 16 s) on timeouts,
  429 and 5xx. Never retry on 4xx auth errors; surface them.
- **Concurrency:** at most 4 requests in flight. Be polite to a shared MIT service.
- **Structured output:** when `json_schema` is given, instruct the model to return only
  JSON, parse it, validate required keys, and on failure retry once with the parse error
  appended. If it still fails, return a sentinel and log the item ID; do not crash a run.
- **Counters:** keep per-task counts of calls, cache hits and failures, and print them at
  the end of each run so they can go in the experiment log.

## Where LLMs are used in this project

| Use | Condition | Model | Volume |
|---|---|---|---|
| Paraphrase profile texts (optional realism) | data | small | ≤ 2,000 calls, once |
| Extract hard criteria from query text | E4 | small | ~300 calls (dev+test) |
| Extract attributes from profile text | E4 | small | 2,000 calls, once |
| Re-rank top candidates | E7 (optional) | small | ~150 queries × 1 call each |

For extraction, the JSON schema mirrors the structured `criteria` / `fields` format from
`skills/synthetic-candidates`, so extraction accuracy can be measured against ground
truth. Evaluate extraction on 20 items and show the user the errors before running the
full set.

## Workflow for any new LLM step

1. Write the prompt in `src/prompts/<task>.txt`, not inline.
2. Run on 10 items, inspect outputs by eye, fix the prompt.
3. Run the full set; report calls / cache hits / failures.
4. Never change a prompt after its outputs were used for a logged `dev` result without
   logging it as a new run.

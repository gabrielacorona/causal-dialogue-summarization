# Causal Chain Preservation as a Lens for Understanding LLM Dialogue Summarization

Abstractive summarization of long, multi-speaker dialogues requires preserving both events and the causal structure that links them across thousands of turns. Standard n-gram metrics cannot separate causal accuracy from content coverage, so quality assessment for this setting has been limited. We introduce a structural F1 metric that extracts turn-grounded causal event graphs from both the dialogue and its summary, then measures precision (summary causal claims validated against the dialogue graph via bounded BFS) and recall (dialogue causal structure covered by the summary).

Across three full episodes of Critical Role Campaign 1 (2-3K turns each), one-shot LLM summarization shows a sharp precision cliff: causal accuracy drops by a factor of three from short prefixes to the full episode. The cliff is position-invariant, appearing at prefix, mid, and end windows of the dialogue, so it is not an artifact of content type. Chunking the dialogue into smaller segments and summarizing each independently with the same model substantially recovers the lost precision. Human wiki summaries show a smaller but real cliff, and chunked LLM precision is comparable to or exceeds human wiki precision on every episode. The cliff is consistent with known complexity thresholds for reasoning models: one-shot summarization of long dialogues pushes causal reasoning past the point where accuracy collapses, and chunking keeps each generation within the tractable regime.

---

## Documentation

- [docs/PIPELINE_V2.md](docs/PIPELINE_V2.md) — pipeline diagram, step-by-step description, model/cost breakdown
- [docs/FINAL_ASSERTIONS.md](docs/FINAL_ASSERTIONS.md) — all findings with numbers across E001, E002, E003

---

## Quick start

```bash
# 1. Install deps (one-time)
pip install requests numpy

# 2. Configure API keys
cp .env.example .env
# edit .env and fill in OPENAI_API_KEY (and DEEPINFRA_API_KEY if running R1)

# 3. Restore API cache from the tarball (one-time after clone)
./scripts/restore_cache.sh

# 4. Run one episode end-to-end
source .env && export $(grep -v '^#' .env | xargs)
python3 pipeline_v2/run_episode.py --episode C1E001

# 5. Run Causal-Aware Summarization Experiment (New Logic)
python3 pipeline_v2/run_episode.py --episode C1E001 --run-causal-aware
```

Outputs land in `outputs/run_{episode}_{timestamp}/`. API calls are disk-cached so re-runs are free (see caching section below).
The new Causal-Aware experiment generates summaries guided by pre-computed event graphs and compares the resulting structural F1 metrics.

---

## Repository layout

```
repo/
├── data/                        # committed inputs (LFS)
│   ├── transcripts/             # CRD3 dialogue JSON per episode
│   ├── aligned/                 # CRD3 aligned wiki chunks per episode
│   ├── wiki_summaries/          # human wiki summaries (flat text, derived)
│   └── events/                  # pre-extracted Phase A events (skip re-extraction)
├── outputs/                     # committed results (LFS)
│   └── run_{episode}_{date}/    # one folder per episode run
│       ├── graph_v2_structured_fwd20_{ep}.json        # step1b output
│       ├── graph_v2_structured_fwd20_{ep}_reasons.json
│       ├── graph_v2_filtered_{ep}.json                # step1c output
│       ├── a1/                  # A1 per-N summaries + summary graphs + human per-N
│       ├── a2/                  # A2 position-window summaries + graphs
│       └── a5/                  # A5 chunked summary + graph + per-N comparison
├── pipeline_v2/
│   ├── cache.tar.zst            # tarballed .api_cache (LFS)
│   ├── .api_cache/              # extracted via scripts/restore_cache.sh (gitignored)
│   ├── run_episode.py           # main orchestrator
│   ├── run_a1.py                # standalone A1 runner (rarely used; run_episode.py covers it)
│   ├── run_a2_new.py            # A2 position-invariance runner
│   ├── run_a5_chunked.py        # A5 chunked comparison runner
│   ├── run_human_per_n.py       # A1-style human wiki per-N evaluator
│   ├── backfill_dialogue_reasons.py   # one-off: dump reasons files from existing caches
│   ├── step1_dialogue_graph.py        # Phase A event extraction + C/D recovery phases
│   ├── step1b_structured_fwd20.py     # step1b orchestrator, Phase B' structured linking
│   ├── step1c_filter_batch.py         # speech-act filter for dialogue graph
│   ├── step4b_structured_summary.py   # summary graph extraction (all-to-all sentence pairs)
│   ├── step4c_filter_summary.py       # narrative prose filter for summary graph
│   ├── step5c_align_match.py          # embedding NW alignment + precise turn matching + F1
│   └── shared.py                      # API client, cache, constants (C1 speaker map, etc.)
├── scripts/
│   └── restore_cache.sh         # extract cache.tar.zst into .api_cache/ (run once after clone)
├── docs/
│   ├── FINAL_ASSERTIONS.md
│   └── PIPELINE_V2.md
└── .env.example                 # template for API keys; real .env is gitignored
```

---

## How to add a new episode

Only CRD3 (Critical Role Dataset) Campaign 1 episodes are wired up out of the box. For `C1E00N` where `N` is any episode number with a CRD3 transcript:

```bash
python3 pipeline_v2/run_episode.py --episode C1E004
```

`run_episode.py` handles download, event extraction, graph construction, summaries, metrics, and writes everything to a fresh `outputs/run_C1E004_{timestamp}/`. Expected cost: **~$8 per episode** with both GPT-5.4-mini and the default chunked/A2/human-per-N experiments. Expected wall time: ~10-15 min for a ~2000-turn episode, ~30-55 min for longer ones (E003 took 55 min for 2858 turns on first run).

For a Campaign 2 or non-Critical-Role dialogue, you would need to: (1) provide your own transcript in the CRD3 JSON format at `data/transcripts/{ep}.json`, (2) provide a speaker map (see `shared.C1_SPEAKER_MAP` for the format), (3) skip the wiki/human-baseline step or provide your own human summary at `data/wiki_summaries/human_summary_{ep}.txt`. See `run_episode.py:ensure_transcript` and `run_episode.py:ensure_wiki_summary` for what's auto-fetched.

---

## How to run a single step

Every pipeline step is importable and standalone-runnable. Useful for debugging or re-running just one assertion.

```bash
# Step 1b only (dialogue graph extraction)
python3 pipeline_v2/step1b_structured_fwd20.py \
    --transcript data/transcripts/C1E001.json \
    --episode C1E001 \
    --events data/events/events_C1E001.json \
    --out outputs/run_manual/graph_v2_structured_fwd20_C1E001.json

# A1 precision cliff only (needs an existing filtered dialogue graph)
python3 pipeline_v2/run_a1.py \
    --transcript data/transcripts/C1E001.json \
    --graph outputs/run_C1E001_*/graph_v2_filtered_C1E001.json \
    --n-values 250,500,700,1000,2160 \
    --out-dir outputs/a1_manual

# A5 chunked only (needs filtered dialogue graph + full-N one-shot summary)
python3 pipeline_v2/run_a5_chunked.py \
    --transcript data/transcripts/C1E001.json \
    --episode C1E001 \
    --dialogue-graph outputs/run_C1E001_*/graph_v2_filtered_C1E001.json \
    --oneshot-summary outputs/run_C1E001_*/a1/summary_C1E001_n2160.txt \
    --oneshot-sg outputs/run_C1E001_*/a1/sg_filtered_C1E001_n2160.json \
    --out-dir outputs/a5_manual

# Human per-N (uses existing outputs/run_{ep}_*/ for the filtered graph)
python3 pipeline_v2/run_human_per_n.py --episode C1E001
```

---

## Caching

All OpenAI and DeepInfra calls are disk-cached in `pipeline_v2/.api_cache/`. Cache key is `sha256(model + system + user + max_tokens)`, deterministic and content-addressed. A cached cost of re-running a completed episode is **$0**.

**Rules of the cache:**

- Cache entries are only written after a successful JSON parse (for `api_call_openai`) or successful text response (for `api_call_text`). Failed calls are never cached, so a re-run retries them cleanly.
- The `.api_cache/` directory is gitignored. The canonical form is `pipeline_v2/cache.tar.zst` (LFS-tracked, ~42 MB zstd-compressed from ~730 MB raw).
- After cloning or a fresh pull, run `./scripts/restore_cache.sh` to extract the tarball back into `.api_cache/`.
- If you add new episodes or new experiments, re-tar the cache before committing: `tar --use-compress-program="zstd -T0 -19" -cf pipeline_v2/cache.tar.zst -C pipeline_v2 .api_cache && git add pipeline_v2/cache.tar.zst`.

**Re-run behavior:** `run_episode.py` creates a fresh timestamped folder for each invocation. The A2 position summaries and the A5 chunked summary automatically fall back to prior `outputs/run_{ep}_*/` folders if they exist, so rerunning a completed episode doesn't regenerate those summaries (which would shift the cache key and cause drift). See `run_a2_new.py:118` and `run_a5_chunked.py:98` for the fallback logic.

---

## API errors — loud, not silent

`shared.api_call_openai` and `shared.api_call_text` raise `FatalAPIError` and abort the run in two cases:

1. **Immediately:** response indicates quota exhaustion, invalid API key, HTTP 401, billing inactive, or any type in `_FATAL_ERROR_TYPES` / `_FATAL_ERROR_CODES`.
2. **After retries exhausted:** 4 retries for `api_call_openai`, 3 for `api_call_text`. Last error message is included in the exception.

Every retry prints a `WARN:` line with the error message, so rate-limit degradation is visible in the log rather than hidden inside a silent sleep. Because cache writes only happen on success, a crashed run loses no work — restart and continue.

---

## Key code invariants

**Determinism.** Cache keys must be stable across runs. Anywhere the pipeline builds an LLM prompt by iterating a Python `set`, sort it first. The fix in `step1_dialogue_graph.py:agent_recovery` is the reference example. If you see cache misses that show up in the same count every run but never converge to zero on subsequent runs, suspect set/dict iteration order.

**No non-deterministic prompt content.** Timestamps, UUIDs, random IDs, ordering-dependent joins must never appear in the prompt body. Cache miss = new API call = divergent downstream output.

**Temperature=0 is not fully deterministic.** GPT-5.4-mini at temperature 0 still has minor non-determinism from batching and backend routing. The pipeline is stable down to "within a handful of links per graph" — enough for reproducible averages, not byte-identical graphs.

**Threading.** Thread pools use `as_completed`, so the order of `all_links` is non-deterministic — that's fine for downstream consumers that use it as a set. If a future consumer needs order, sort the list before using it.

---

## Contributing / adding an experiment

For a new assertion or analysis, the cheapest path is:

1. Write a standalone runner in `pipeline_v2/run_<assertion>.py`. It should load existing `outputs/run_{ep}_*/` artifacts (don't re-run step1b/1c) and produce its own subfolder in the run directory.
2. Reuse `align_and_match` from `step5c_align_match.py` if you need precision/recall against the dialogue graph.
3. Don't invent new summary-generation prompts without checking against the existing cache — new prompts mean cache misses mean API cost.
4. Add a row to `docs/FINAL_ASSERTIONS.md` with the E001/E002/E003 numbers and the averaged finding.

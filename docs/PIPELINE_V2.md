# Pipeline V2

## Overview

The pipeline measures LLM summarization quality on long dialogues using a structural F1 metric based on causal event graphs. It decomposes quality into precision (the summary's causal claims are supported by the dialogue) and recall (the dialogue's causal structure is covered by the summary).

## Pipeline Diagram

```mermaid
flowchart TD
    subgraph INPUT["Input"]
        D[("Dialogue Transcript<br/>CRD3 JSON, 2000-3000 turns")]
    end

    subgraph STEP1["Step 1: Dialogue Event Graph"]
        D --> PA["Phase A: 1-event-per-turn extraction<br/>(GPT-5.4-mini, 20-turn windows)<br/>step1_dialogue_graph.py"]
        PA --> PB["Step 1b: Structured fwd20 linking<br/>(per-event JSON with reasons)<br/>step1b_structured_fwd20.py"]
        PB --> FILT_D["Step 1c: Speech act filter<br/>(GPT-5.4-mini, ~19% kept)<br/>step1c_filter_batch.py"]
        FILT_D --> DG[("Filtered Dialogue Graph<br/>~4,200 links, 2.0 l/e")]
    end

    subgraph STEP3["Step 3: Summary Generation"]
        D --> SG_GPT["GPT-5.4-mini oneshot (at each N)"]
        D --> SG_R1["DeepSeek R1 oneshot (at each N)"]
        D --> SG_CHUNK["Chunked summary (10 chunks)"]
    end

    subgraph STEP4["Step 4: Summary Event Graph"]
        SG_GPT & SG_R1 & SG_CHUNK --> SE["Step 4b: Structured extraction<br/>(1 event per sentence, all-to-all)<br/>step4b_structured_summary.py"]
        SE --> FILT_S["Step 4c: Narrative prose filter<br/>(GPT-5.4-mini, 25-45% kept)<br/>step4c_filter_summary.py"]
        FILT_S --> SEG[("Filtered Summary Graphs")]
    end

    subgraph STEP5["Step 5: Matching and F1"]
        DG --> F1
        SEG --> F1["Step 5c: Embedding NW alignment<br/>(gap_penalty=-0.15)<br/>+ precise matching (±15 turns)<br/>+ BFS≤3 validation<br/>step5c_align_match.py"]
    end

    subgraph ASSERTIONS["Assertions"]
        F1 --> A1["A1: Precision cliff"]
        F1 --> A2["A2: Position invariance"]
        SG_GPT & SG_R1 --> A3["A3: Output saturation"]
        F1 --> A5["A5: Chunked recovers cliff"]
        F1 --> HUMAN["Human wiki per-N baseline"]
    end
```

## Pipeline Steps

| Step | Script | Input | Output | Model | Cost/ep |
|---|---|---|---|---|---|
| 1a | `step1_dialogue_graph.py` | transcript + speaker_map | event extraction | GPT-5.4-mini | ~$0.50 |
| 1b | `step1b_structured_fwd20.py` | transcript + events | structured graph with reasons | GPT-5.4-mini | ~$4.00 |
| 1c | `run_filter_parallel.py` | structured graph | filtered dialogue graph | GPT-5.4-mini | ~$0.70 |
| 3 | `run_a1.py` | transcript prefix (turns 0-N) | summary text | GPT-5.4-mini or R1 | ~$0.30/N |
| 4b | `step4b_structured_summary.py` | summary text | structured summary graph | GPT-5.4-mini | ~$0.05/N |
| 4c | `step4c_filter_summary.py` | structured summary graph | filtered summary graph | GPT-5.4-mini | ~$0.08/N |
| 5c | `step5c_align_match.py` | summary + graphs + transcript | F1 results | embedding + mini | ~$0.05/N |
| Human per-N | `run_human_per_n.py` | aligned wiki + filtered DG | human P/R/F1 at each N | GPT-5.4-mini + emb | ~$0.80 |
| A2 | `run_a2_new.py` | transcript + filtered DG + position summaries | position invariance | GPT-5.4-mini + emb | ~$0.50 |
| A5 | `run_a5_chunked.py` | transcript + filtered DG + oneshot summary | chunked comparison | GPT-5.4-mini | ~$1.50 |

Total per episode: about $6.30 for A1 + Human per-N baseline. A2 adds $0.50, A5 adds $1.50. Full run is around $8.30 per episode.

All API calls are disk-cached. Re-runs are free after the initial cost.

## How to Run on a New Episode

```bash
export $(cat .env | xargs)
EPISODE=C1E003
SPEAKER_MAP="MATT=DM, TRAVIS=Grog Strongjaw, LAURA=Vex'ahlia, LIAM=Vax'ildan, SAM=Scanlan Shorthalt, MARISHA=Keyleth, TALIESIN=Percy, ORION=Tiberius Stormwind, ASHLEY=Pike Trickfoot"

# Download transcript
curl -sL "https://raw.githubusercontent.com/RevanthRameshkumar/CRD3/master/data/cleaned%20data/${EPISODE}.json" -o ${EPISODE}.json

# Download wiki for human baseline
curl -sL "https://raw.githubusercontent.com/RevanthRameshkumar/CRD3/master/data/aligned%20data/c%3D2/${EPISODE}_2_0.json" -o aligned_c2_${EPISODE}.json
python -c "
import json
d = json.load(open('aligned_c2_${EPISODE}.json'))
wiki = []
seen = set()
for entry in d:
    if entry['CHUNK'] not in seen:
        wiki.append(entry['CHUNK'])
        seen.add(entry['CHUNK'])
open('pipeline_v2/human_summary_${EPISODE}.txt', 'w').write('\n'.join(wiki))
"

# Run everything (orchestrated)
python pipeline_v2/run_episode.py --episode ${EPISODE}
```

`run_episode.py` chains all the steps: event extraction, structured linking, filtering, summary generation at each N, summary extraction and filtering, human baseline, A2, and A5.

The speaker map is the same for all Campaign 1 episodes.

## Step 1b and 1c: Graph Construction

The original Step 1 (fwd10 with batch verdicts) produced dialogue graphs with 66 disconnected components in E001. BFS validation couldn't reach across component boundaries, so the metric was unreliable.

### Step 1b: Structured Forward-20 Linking

Replaces batch verdicts with structured JSON output. For each event, the model evaluates the next 20 candidates and returns explicit connections with reasons:

```json
{"connections": [{"target_id": "t101_scanlan_asks", "reason": "Scanlan's request prompts Matt to point out the Pig Pits"}]}
```

This gives full connectivity (1 component, 92% adjacent coverage on E001) but produces about 3x too many links because the model treats conversational flow as causation. This is topological ordering bias (Yamin et al. 2024).

### Step 1c: Causal Link Filtering

A second LLM (GPT-5.4-mini) audits each link's stated reason against linguistic criteria for dialogue causation. Grounded in:

1. Speech Act Theory (Austin 1962, Searle 1969). In dialogue, causality is pragmatic: a speech act (question, request, command, joke, threat) by one speaker triggers the cognitive or verbal event in the next turn.
2. Force Dynamics (Talmy 1988). Causation involves a force that changes trajectory, including "causing" (direct force) and "letting" (removing a blocker).
3. Topological Ordering Bias (Yamin et al. 2024). LLMs assume A causes B simply because A precedes B. This is the primary failure mode the filter targets.
4. Centering Theory (Grosz, Joshi, Weinstein 1995). Discourse continuations require the discourse center to be maintained. Same-speaker continuations across large gaps are not genuine continuations.

The filter keeps about 19% of structured links on average across episodes.

#### Categories Kept

| Category | Example |
|---|---|
| Speech act trigger | "Vex asks about halfling" to "bartender answers" |
| Informational trigger | "DM says area is guarded" to "player decides to leave" |
| Force dynamics | "Audio fixed" to "show continues" |
| Same-speaker continuation | "Travis intro part 1" to "Travis intro part 2" |

#### Categories Rejected

| Category | Signal |
|---|---|
| Transitive chain | Reason mentions intermediate events |
| Wrong agent | Reason names a different source than the one given |
| Mere sequence | "after", "following", "continues" without a specific mechanism |
| Topic co-occurrence | Same topic but no causal force |
| Self-contradictory | Reason says "no causal link" |

## Step 4b and 4c: Summary Graph Construction

Each summary sentence becomes an event. Step 4b extracts causal links between sentences using structured JSON with reasons (all-to-all for small summaries). Step 4c filters using an adapted speech act prompt that handles narrative prose (rather than multi-speaker dialogue).

The narrative prose filter accepts same-topic elaboration and specification patterns (for example, "Donations accepted" to "Half goes to charity" is kept as same-topic elaboration). It rejects topic changes, parallel events, and thematic co-occurrence.

## Step 5c: Embedding-Aligned Matching

Pass 1 uses OpenAI embeddings (text-embedding-3-small) to compute cosine similarity between each summary sentence and each dialogue event. Needleman-Wunsch alignment with `gap_penalty=-0.15` finds the optimal monotonic alignment. The negative gap penalty prevents the algorithm from skipping across long stretches. Without it, NW degenerates because cosine similarities are uniformly positive.

Pass 2 takes the primary turn from NW alignment, builds a ±15 turn context window with actual dialogue text plus event descriptions, and asks the LLM for specific turn matches (capped at 10).

The two-pass approach gives consistent 2.6-4.5 turns per sentence across all N values and summary types. The old single-pass matching varied from 2.8 (at N=250) to 37.5 (at N=2160) turns per sentence, which inflated both precision and recall at certain N values.

## BFS Depth

BFS≤3 is set based on dialogue graph structure and compression ratios, not by optimizing for signal-to-noise. The filtered graph has a median link span of 2 turns, and 72% of links span 3 turns or fewer. At N=500, each summary sentence covers about 10 turns, requiring ~2.2 hops. At N=2160, each sentence covers about 43 turns, requiring ~9.8 hops, which exceeds BFS≤3. That is the over-compression the metric detects.

## Results Summary

See [FINAL_ASSERTIONS.md](./FINAL_ASSERTIONS.md) for the complete results table. Key findings across E001 and E002:

- Precision cliff: averaged 40.4% at N=250, drops to 9.6% at full episode (-30.8pp).
- Position invariance: cliff exists at prefix, mid, and end positions (-12.3 to -23.2pp drop from N=200 to N=500).
- Output saturation: both GPT-5.4-mini and R1 produce ~7K char summaries regardless of input N.
- Chunked recovery: chunked summaries stay flat at 34-41% precision across all N, recovering +24.4pp on average at full episode.
- Human baseline: wiki precision (averaged 30.5%) is 3.1x better than LLM one-shot (averaged 9.6%).

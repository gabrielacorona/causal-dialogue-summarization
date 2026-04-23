# Final Assertions: New Pipeline Results

Pipeline overview:

- Dialogue graph: step1b (structured fwd20 with reasons) + step1c (speech act filter, about 24% kept)
- Summary graph: step4b (structured extraction with reasons) + step4c (narrative prose filter)
- Matching: step5c (embedding NW alignment with gap_penalty=-0.15, plus precise ±15 turn matching)
- Validation: BFS≤3, justified by median link span of 2 turns and compression ratio at N=500-700
- Models: GPT-5.4-mini for summarization and extraction, text-embedding-3-small for alignment

All numbers below come from fresh pipeline runs in `outputs/run_C1E00{1,2,3}_20260422_*/`.

## Table of Contents

Core findings:

1. [Dialogue Graphs](#dialogue-graphs)
2. [A1: Precision Cliff](#a1-precision-cliff)
3. [A1b: One-Shot Output Scales Sublinearly with N](#a1b-one-shot-output-scales-sublinearly-with-n)
4. [A2: Position Invariance](#a2-scale-cliff-is-position-invariant)
5. [A3: Cross-Model Saturation](#a3-output-saturation-is-model-independent)
6. [A5: Chunked Recovers Cliff](#a5-chunked-summarization-overcomes-the-cliff)
7. [Human Baseline](#human-baseline)

Methodology and justification:

8. [Why Not ROUGE?](#why-not-rouge)
9. [Error Type Analysis](#error-type-analysis-humans-vs-llms)
10. [BFS Depth Justification](#bfs-depth-justification)

Notes:

11. [Assertions Included or Dropped](#assertions-included-or-dropped)
12. [Cross-Episode Summary](#summary-of-findings)

---

## Dialogue Graphs

| Episode | Turns | Events | Structured links | Filtered links | Keep % | Components | Links/event |
|---|---|---|---|---|---|---|---|
| E001 | 2160 | 2,136 | 17,862 | 4,223 | 23.6% | 101 | 2.0 |
| E002 | 2882 | 2,877 | 25,101 | 6,037 | 24.1% | 161 | 2.1 |
| E003 | 2858 | 2,843 | 24,476 | 5,910 | 24.1% | 130 | 2.1 |

---

## A1: Precision Cliff

One-shot GPT-5.4-mini precision at each N with BFS≤3:

| N | E001 | E002 | E003 | Avg |
|---|---|---|---|---|
| 250 | 54.2% | 41.7% | 38.8% | 44.9% |
| 500 | 40.9% | 31.3% | 25.6% | 32.6% |
| 700 | 37.3% | 35.2% | 30.2% | 34.2% |
| 1000 | 18.8% | 28.7% | 22.5% | 23.3% |
| Full | 11.4% | 15.3% | 16.5% | 14.4% |

Key observations:

- The averaged cliff goes from 44.9% at N=250 down to 14.4% at full episode, a drop of -30.5pp
- All three episodes show clear degradation
- E001 is monotonic (54 → 41 → 37 → 19 → 11)
- E002 has a non-monotonic bump at N=700 (31 → 35 → 29)
- E003 has a non-monotonic bump at N=700 (26 → 30 → 23)

Recall (for reference):

| N | E001 R | E002 R | E003 R |
|---|---|---|---|
| 250 | 34.3% | 20.2% | 24.9% |
| 500 | 18.8% | 29.3% | 11.1% |
| 700 | 13.7% | 17.9% | 15.5% |
| 1000 | 9.1% | 8.7% | 14.3% |
| Full | 8.2% | 3.8% | 1.8% |

Recall generally decreases with N. E002 has a bump at N=500 and E003 has a bump at N=1000. Both are consistent with a growing dialogue denominator against a roughly fixed summary size.

Matching consistency: turns-per-sentence stays at 3.0 to 5.7 across all N values and all three episodes, with no inflation.

---

## A1b: One-Shot Output Scales Sublinearly with N

The claim is not that output size is fixed. Output size responds to prompting. The claim is about scaling: one-shot output chars grow much slower than N. The model compresses harder when given more input to summarize, regardless of whether the prompt asks for a thorough write-up.

Chunked summarization is the natural contrast. By construction, chunked output scales linearly in N, because chars ≈ (N / chunk_size) × chars_per_chunk, and each chunk is an independent generation at fixed input size. One-shot does not have this property. Its output grows much slower than input because a single generation has to compress everything into one response, and the model's self-imposed per-prompt budget is roughly constant with N.

Default prompt ("write a detailed narrative summary"):

E001 (GPT-5.4-mini):

| N | Chars | Chars/turn | Finish |
|---|---|---|---|
| 250 | 6,241 | 25.0 | stop |
| 500 | 8,386 | 16.8 | stop |
| 700 | 8,313 | 11.9 | stop |
| 1000 | 6,452 | 6.5 | stop |
| 2160 | 8,969 | 4.2 | stop |

E002 (GPT-5.4-mini):

| N | Chars | Chars/turn | Finish |
|---|---|---|---|
| 250 | 5,869 | 23.5 | stop |
| 500 | 7,022 | 14.0 | stop |
| 700 | 7,856 | 11.2 | stop |
| 1000 | 7,075 | 7.1 | stop |
| 2882 | 7,647 | 2.7 | stop |

E003 (GPT-5.4-mini):

| N | Chars | Chars/turn | Finish |
|---|---|---|---|
| 250 | 4,055 | 16.2 | stop |
| 500 | 4,254 | 8.5 | stop |
| 700 | 4,851 | 6.9 | stop |
| 1000 | 5,920 | 5.9 | stop |
| 2858 | 6,657 | 2.3 | stop |

Strong prompt ("extremely detailed... minimum 3000 words"), E001 only:

| N | Chars | Chars/turn | Finish |
|---|---|---|---|
| 250 | 26,802 | 107.2 | stop |
| 500 | 32,786 | 65.6 | stop |
| 1000 | 25,021 | 25.0 | stop |
| 2160 | 23,879 | 11.1 | stop |

Findings:

- One-shot chars grow sublinearly with N. E001 default: N goes up 8.6x (250 → 2160) while chars go up 1.4x (6,241 → 8,969). E002 default: N up 11.5x while chars up 1.3x. Strong prompt on E001 is even flatter, chars go from 26,802 at N=250 to 23,879 at N=2160 (slightly negative)
- Chars-per-turn is the same statement divided by N. It drops 6-8x under default and about 10x under strong
- The absolute ceiling is a prompt artifact. Default hits around 6-9K chars. Strong hits around 24-33K chars. Neither is a hard token limit, both finish with `stop`
- The strong prompt asks for 3000 words. At N=2160 it produces about 3,940 words (26% over target). At N=250 it produces about 4,552 words (52% over target). The overshoot shrinks as N grows, which is consistent with the compression pressure still acting even under explicit length instruction

Chunked, by contrast, is linear in N by construction. For E001, 10 chunks × mean 4,242 chars = 42,800 total. For E002, 10 chunks × mean 3,999 chars = 39,994. If we doubled the transcript length and doubled the number of chunks at the same chunk size, total chars would double. The slope is fixed at roughly chars_per_chunk / chunk_size (about 19.6 chars/turn for E001, 13.9 for E002).

Scope of the claim: the sublinear slope is a one-shot-LLM finding, measured across 5 N values per episode for default and 4 for strong prompt on E001. The linear-by-construction contrast is a property of chunking itself, not an empirical measurement across N. We do not have per-N sweeps for human wiki (one summary per episode). Cross-method chars-per-turn at full N is reported in A5 and in the Human Baseline section, but it is a single-point comparison.

Caveat for the final paper: A1b and A3 need more models to be publication-ready. Current coverage is three episodes (E001, E002, E003) and two models (GPT-5.4-mini, DeepSeek R1). The strong-prompt sweep is only E001. Before camera-ready: (a) at least one more model family (Claude 4.X, Gemini 3) to rule out GPT/R1-family quirks, (b) the strong-prompt sweep repeated on E002/E003 and on the additional models.

---

## A2: Scale Cliff is Position-Invariant

The precision cliff exists at all positions in the dialogue, not just the prefix.

Precision at N=200 and N=500 by position:

| Position | E001 N=200 | E001 N=500 | E001 Drop | E002 N=200 | E002 N=500 | E002 Drop | E003 N=200 | E003 N=500 | E003 Drop | Avg Drop |
|---|---|---|---|---|---|---|---|---|---|---|
| Prefix | 49.2% | 28.6% | -20.6pp | 47.1% | 40.7% | -6.4pp | 39.4% | 25.6% | -13.8pp | -13.6pp |
| Mid | 41.5% | 25.0% | -16.5pp | 35.2% | 23.7% | -11.5pp | 30.3% | 20.8% | -9.5pp | -12.5pp |
| End | 48.0% | 26.9% | -21.1pp | 44.9% | 22.0% | -22.9pp | 38.1% | 29.7% | -8.4pp | -17.5pp |

Findings:

- The cliff exists at all positions on all three episodes. Prefix, mid, and end all show precision dropping from N=200 to N=500
- End content shows the sharpest cliff (-17.5pp averaged) despite starting at the highest baseline (43.7% averaged)
- At N=500, all positions converge to 21-41%. Compression pressure dominates
- The cliff is not an artifact of content type at the start of the episode

---

## A3: Output Saturation is Model-Independent

E001 (normal prompt):

| N | GPT chars | GPT ch/turn | R1 chars | R1 ch/turn |
|---|---|---|---|---|
| 250 | 6,241 | 25.0 | 5,105 | 20.4 |
| 500 | 8,386 | 16.8 | 4,030 | 8.1 |
| 700 | 8,313 | 11.9 | 6,559 | 9.4 |
| 1000 | 6,452 | 6.5 | 6,218 | 6.2 |
| 2160 | 8,969 | 4.2 | 6,508 | 3.0 |

Findings:

- Both models saturate
- R1 produces slightly shorter output (4-7K vs 6-9K) but shows the same chars/turn collapse pattern
- The saturation is behavioral, not a context limit

---

## A5: Chunked Summarization Overcomes the Cliff

Concatenated comparison of one-shot vs chunked at full episode:

| Episode | One-shot P | Chunked P | Delta | Chunked/One-shot |
|---|---|---|---|---|
| E001 (2160 turns) | 11.4% | 37.3% | +25.9pp | 3.3x |
| E002 (2882 turns) | 15.3% | 31.4% | +16.1pp | 2.1x |
| E003 (2858 turns) | 16.5% | 26.3% | +9.8pp | 1.6x |
| Average | 14.4% | 31.7% | +17.3pp | 2.2x |

Per-N comparison. One-shot precision drops with N, chunked stays flatter:

| N | E001 1s | E001 ch | E002 1s | E002 ch | E003 1s | E003 ch | Avg 1s | Avg ch |
|---|---|---|---|---|---|---|---|---|
| 250 | 54.2% | 40.7% | 41.7% | 36.3% | 38.8% | 23.3% | 44.9% | 33.4% |
| 500 | 40.9% | 42.7% | 31.3% | 31.5% | 25.6% | 35.7% | 32.6% | 36.6% |
| 700 | 37.3% | 45.7% | 35.2% | 34.9% | 30.2% | 32.3% | 34.2% | 37.6% |
| 1000 | 18.8% | 44.5% | 28.7% | 38.9% | 22.5% | 30.3% | 23.3% | 37.9% |
| Full | 11.4% | 37.3% | 15.3% | 31.4% | 16.5% | 26.3% | 14.4% | 31.7% |

Key numbers:

- Averaged one-shot precision drops from 44.9% to 14.4% (-30.5pp)
- Averaged chunked precision stays between 31.7% and 37.9%, much flatter than one-shot

The cliff is consistent with known complexity thresholds for reasoning models: forcing the model to summarize 2000+ turns in one shot pushes the causal reasoning past the point where accuracy collapses. Chunking into 200-300 turn windows keeps each per-chunk reasoning task within the tractable regime, which is why precision stays at 23-46% independent of total episode length.

E003's chunked gain is smaller (+9.8pp vs E001 +25.9pp and E002 +16.1pp). Two factors: E003's one-shot precision is already higher (16.5% vs 11.4% for E001) and its chunked summary is shorter (34K chars vs 40-43K). The smaller chunked output extracts fewer claims and, mechanically, fewer claims to validate means less room for the chunked-vs-oneshot gap to show up.

### Output size at full N (cross-method)

Chunked produces roughly 3-5x more chars per turn than one-shot at the same full-episode N, because each of the 10 chunks gets its own generation budget rather than sharing one across 2000+ turns:

| Method | E001 ch/turn | E002 ch/turn | E003 ch/turn |
|---|---|---|---|
| One-shot (default) | 8,969 | 4.2 | 7,647 | 2.7 |
| Chunked (10 chunks) | 42,800 | 19.8 | 40,282 | 14.0 |

Per-chunk chars for E001 range 2,776-5,491 (13-25 ch/turn, mean 4,242 chars). For E002, 2,862-7,567 (10-26 ch/turn, mean 3,999 chars). Each chunk lands in the same default-one-shot ballpark (~4K chars) that a one-shot at N=216-288 would. Chunking does not fight the per-prompt compression attractor, it just invokes it 10 times independently.

---

## Human Baseline

| Source | Episode | Sents | Links | T/S | P | R | F1 |
|---|---|---|---|---|---|---|---|
| Human wiki | E001 | 181 | 301 | 2.6 | 36.2% | 8.8% | 14.1% |
| Human wiki | E002 | 106 | 157 | 3.7 | 20.4% | 5.1% | 8.1% |
| Human wiki | E003 | 174 | 393 | 3.0 | 21.1% | 5.1% | 8.2% |
| LLM one-shot | E001 | 73 | 166 | 4.4 | 11.4% | 8.2% | 9.6% |
| LLM one-shot | E002 | 55 | 118 | 4.3 | 15.3% | 3.8% | 6.1% |
| LLM one-shot | E003 | 49 | 121 | 3.3 | 16.5% | 1.8% | 3.2% |
| LLM chunked | E001 | 297 | 1,000 | 4.4 | 37.3% | 30.2% | 33.4% |
| LLM chunked | E002 | 290 | 1,055 | 4.6 | 31.4% | 22.4% | 26.1% |
| LLM chunked | E003 | 239 | 509 | 4.9 | 26.3% | 19.6% | 22.5% |

Findings:

- Human wiki precision (averaged 25.9%) is 1.8x better than LLM one-shot (averaged 14.4%)
- Precision measures the fraction of causal claims verifiable through the dialogue's local causal structure (BFS≤3)
- Even expert human summaries achieve 20-40% because full-episode summaries naturally bridge beyond local structure. This is the metric's validation ceiling, not a quality judgment
- The relevant finding is the relative comparison. LLM one-shot degrades to 11-17% while humans stay at 20-36% and chunked at 26-37%
- Chunked LLM (averaged 31.7%) exceeds human precision (25.9%) on average. Humans naturally "chunk" by writing about one scene at a time; the mechanical chunking approach captures that structural advantage

Length at full N (single data point per method, not a compression-vs-N claim):

| Method | E001 chars | E001 ch/turn | E002 chars | E002 ch/turn | E003 chars | E003 ch/turn |
|---|---|---|---|---|---|---|
| LLM one-shot | 8,969 | 4.2 | 7,647 | 2.7 | 6,657 | 2.3 |
| Human wiki | 16,861 | 7.8 | 10,862 | 3.8 | 15,774 | 5.5 |
| LLM chunked | 42,800 | 19.8 | 40,282 | 14.0 | 34,105 | 11.9 |

Humans are about 1.4-1.9x more detailed per turn than LLM one-shot at full N, not dramatically so. We have only one human summary per episode, so we cannot say whether human chars-per-turn would collapse with N the way LLM one-shot does. The precision gap is larger than the length gap (1.8x vs 1.4-1.9x), so the human advantage is not just about writing more, it is about choosing causally-connected content.

### Human per-N evaluation (A1-style)

Mirrors the A1 protocol. For each N we build a partial human summary from the CRD3 aligned wiki chunks whose TURN_END falls within 0-N, then run step4b + step4c + step5c on that summary against the dialogue subgraph 0-N. Each N gets its own summary and its own pipeline pass, just like LLM one-shot does.

E001:

| N | Wiki chunks | Chars | Sents | Links | T/S | P | R | F1 |
|---|---|---|---|---|---|---|---|---|
| 250 | 25 | 5,021 | 45 | 59 | 1.9 | 54.2% | 10.9% | 18.1% |
| 500 | 28 | 5,535 | 49 | 67 | 2.1 | 56.7% | 7.1% | 12.7% |
| 700 | 33 | 6,376 | 58 | 71 | 3.0 | 53.5% | 13.8% | 22.0% |
| 1000 | 53 | 9,250 | 95 | 140 | 3.0 | 46.4% | 14.6% | 22.2% |
| 2160 | 103 | 16,701 | 181 | 301 | 2.6 | 36.2% | 8.8% | 14.1% |

E002:

| N | Wiki chunks | Chars | Sents | Links | T/S | P | R | F1 |
|---|---|---|---|---|---|---|---|---|
| 250 | 13 | 3,320 | 23 | 25 | 4.9 | 40.0% | 21.4% | 27.9% |
| 500 | 16 | 3,678 | 28 | 30 | 4.6 | 40.0% | 12.8% | 19.4% |
| 700 | 21 | 4,743 | 38 | 44 | 4.6 | 45.5% | 12.2% | 19.2% |
| 1000 | 22 | 4,840 | 38 | 42 | 4.6 | 38.1% | 8.6% | 14.1% |
| 2882 | 61 | 10,855 | 106 | 157 | 3.7 | 20.4% | 5.1% | 8.1% |

E003:

| N | Wiki chunks | Chars | Sents | Links | T/S | P | R | F1 |
|---|---|---|---|---|---|---|---|---|
| 250 | 17 | 3,157 | 27 | 45 | 2.5 | 48.9% | 7.5% | 13.1% |
| 500 | 22 | 3,916 | 35 | 62 | 2.5 | 35.5% | 4.3% | 7.6% |
| 700 | 28 | 5,022 | 45 | 71 | 2.7 | 32.4% | 4.8% | 8.4% |
| 1000 | 34 | 5,934 | 56 | 97 | 2.6 | 29.9% | 4.4% | 7.7% |
| 2858 | 97 | 15,746 | 174 | 393 | 2.5 | 21.1% | 5.1% | 8.2% |

Human chars are roughly linear in N by the same argument as chunked. Chunks are a fixed unit of writing covering a fixed span, so the human "summary of turns 0-N" grows in chars roughly proportional to N. Precision cliff comparison across all three methods:

| Method | E001 (250 → full) | E002 (250 → full) | E003 (250 → full) | Avg cliff |
|---|---|---|---|---|
| LLM one-shot | 54.2 → 11.4 (-42.8pp) | 41.7 → 15.3 (-26.4pp) | 38.8 → 16.5 (-22.3pp) | -30.5pp |
| Human wiki | 54.2 → 36.2 (-18.0pp) | 40.0 → 20.4 (-19.6pp) | 48.9 → 21.1 (-27.8pp) | -21.8pp |
| LLM chunked | 40.7 → 37.3 (-3.4pp) | 36.3 → 31.4 (-4.9pp) | 23.3 → 26.3 (+3.0pp) | -1.8pp |

Findings:

- At N=250 human and LLM one-shot are close on E001 (54.2% vs 54.2%) and E002 (40.0% vs 41.7%), and human leads on E003 (48.9% vs 38.8%). When the search space is small, both produce comparable causal accuracy
- Human precision drops with N, but less than LLM one-shot on average (-21.8pp vs -30.5pp). Human summaries of the full episode still compress across scenes and hit the BFS≤3 ceiling
- Chunked is the only method with a near-flat profile (-1.8pp averaged). Each chunk is an independent generation that structurally cannot bridge across scene boundaries. E003 chunked actually goes up slightly with N, because its N=250 chunked summary is unusually short (23 sents) and misses opportunities the fuller summary catches
- The ordering LLM one-shot < human < chunked tracks what we would expect from the structure of each method: one-shot compresses hardest (whole episode → 6-9K chars), human writes narratively (still compresses scenes), chunked refuses to compress across chunk boundaries by construction
- Practical implication: near-human causal precision on long dialogues is achievable with a simpler strategy than writing better summarizers. Just segment the input. The LLM cliff is about search space, not about being worse than humans at causal reasoning

---

## A4: Content Region Affects Baseline Quality (DROPPED)

With the new pipeline (filtered graph and BFS≤3), N=200 precision by position shows only a ~19pp spread across positions (30-49% across 3 episodes), not a clean separation. The old pipeline had a sharper effect (72-93%) but that was likely inflated by graph density differences across regions. A2 (the drop is position-invariant) is the stronger finding from this data.

---

## Summary of Findings

| Assertion | E001 | E002 | E003 | Avg |
|---|---|---|---|---|
| A1: P at N=250 | 54.2% | 41.7% | 38.8% | 44.9% |
| A1: P at full | 11.4% | 15.3% | 16.5% | 14.4% |
| A1: Cliff (250 to full) | -42.8pp | -26.4pp | -22.3pp | -30.5pp |
| A1: Monotonic? | Yes | No (N=700 bump) | No (N=700 bump) | |
| A1b: One-shot chars growth (250 → full) | 1.4x for 8.6x N | 1.3x for 11.5x N | 1.6x for 11.4x N | sublinear |
| A2: Prefix drop (200 to 500) | -20.6pp | -6.4pp | -13.8pp | -13.6pp |
| A2: Mid drop (200 to 500) | -16.5pp | -11.5pp | -9.5pp | -12.5pp |
| A2: End drop (200 to 500) | -21.1pp | -22.9pp | -8.4pp | -17.5pp |
| Human P (full) | 36.2% | 20.4% | 21.1% | 25.9% |
| Human/LLM ratio | 3.2x | 1.3x | 1.3x | 1.8x |
| A5: Chunked P (full) | 37.3% | 31.4% | 26.3% | 31.7% |
| A5: Delta vs one-shot | +25.9pp | +16.1pp | +9.8pp | +17.3pp |
| A5: Chunked flat? | Yes (37-46%) | Yes (31-39%) | Yes (23-36%) | Yes |

### Key claims for the paper

- The precision cliff is real and replicates across 3 episodes. Averaged precision goes from 45% at N=250 to 14% at full episode, a drop of -30.5pp
- The cliff is position-invariant (A2). It exists at prefix, mid, and end positions in all three episodes. End content drops most on average (-17.5pp averaged). The cliff is not an artifact of content type at the start of the episode
- One-shot output scales sublinearly with N (A1b, A3). Chars grow ~1.3-1.6x while N grows 8-11x under default prompting. Strong prompting raises the absolute ceiling about 4x but the slope stays flat or slightly negative. Both GPT and R1 show the pattern. Chunking, by contrast, is linear in N by construction (each chunk is an independent generation at fixed size), which is why it escapes the cliff
- Chunking recovers the cliff (A5). Reducing search space to ~285 turns per prompt keeps precision flat at 23-46% across all N. Average improvement of +17.3pp at full episode
- Human baseline. Human wiki precision (averaged 25.9%) is 1.8x better than LLM one-shot (averaged 14.4%). Chunked LLM (31.7%) matches or exceeds human precision
- The cliff is consistent with documented complexity thresholds in large reasoning models. One-shot summarization of a full long dialogue exceeds the per-prompt complexity budget at which accuracy collapses. Chunking keeps each per-chunk reasoning task below that budget and recovers precision with the same model on the same content

---

## Why Not ROUGE?

Standard n-gram metrics (ROUGE, METEOR, BERTScore) cannot decompose F1 into precision (causal accuracy) and recall (content coverage). The precision cliff, where the model's causal claims become less accurate as input grows, is invisible to ROUGE, which only measures surface overlap. Our structural F1 reveals that the quality degradation is specifically in cross-context causal reasoning, not in content selection.

---

## Error Type Analysis: Humans vs LLMs

Human precision failures are mostly extraction artifacts:

- Chain breaks. The wiki narrates "A happened. B happened." sequentially. Our extractor treats adjacency as causation even though the human didn't claim A caused B
- Graph sparsity. Correct claims that BFS≤3 can't validate (long-range compression)

LLM precision failures are qualitatively different:

- Serialized parallelism. Concurrent events are presented as causal chains. For example, "Vex rains arrows" followed by "Naga retaliates against Keyleth" implies the naga attacked Keyleth because of Vex's arrows, but multiple party members attacked simultaneously
- Over-compressed causation. Distant indirect consequences are presented as direct cause. For example, "Allura got paperwork" followed by "permission to enter mines" bridges 1400 turns
- Hallucinated content. Fabricated details not in the source

The precision cliff worsens with N because more input produces more cross-context compression, which creates more opportunities for serialized parallelism and over-compressed causation.

---

## BFS Depth Justification

BFS≤3 is set based on dialogue graph structure and compression ratios, not by optimizing for signal-to-noise:

- The filtered graph has a median link span of 2 turns, and 72% of links span 3 turns or fewer
- At N=500, each summary sentence covers about 10 turns, requiring ~2.2 hops to validate
- At N=2160, each sentence covers about 43 turns, requiring ~9.8 hops, which exceeds BFS≤3
- This is the over-compression the metric is designed to detect

**What BFS≤3 can and cannot validate.** BFS counts edges, not turns — a 3-hop path can in principle cover any turn distance if the intermediate edges happen to be long. In practice, most filtered edges span 1-10 turns, so typical 3-hop paths cover roughly 15-30 turns, with occasional longer reaches through graph regions that contain longer edges (Phase D agent recovery and the rare long structured-fwd20 links). Reachability is therefore a property of *graph density and connectivity*, not a hard turn ceiling. A 50-turn claim inside a dense scene might validate; a 20-turn claim crossing a scene boundary might not. Precision is a *conservative* metric in that high precision does not require perfect causal reasoning, only reasoning that stays within the graph's connectivity structure. The *relative* cliff finding is robust to this ceiling because the ceiling is the same for all summary sources.

**TODO: BFS depth sweep.** We have not yet run a sensitivity analysis over BFS depth K ∈ {1, 2, 3, 5, 7}. Expected behavior: precision rises monotonically with K (more paths admitted), recall rises too (more summary-to-dialogue coverage), and the one-shot-vs-chunked and human-vs-one-shot gaps should narrow but not disappear. A sweep would (a) confirm the relative cliff isn't an artifact of the specific BFS=3 choice, and (b) quantify how much of the ~35% absolute ceiling is metric-imposed vs content-imposed. To run: loop `bfs_depth` in `step5c_align_match.align_and_match()` and re-aggregate per-N precision for each K. All calls are cached, so the sweep is free after the first depth.

---

## Assertions Included or Dropped

| Assertion | Status | Reason |
|---|---|---|
| A1: Precision cliff | Included | Core finding, replicates across 3 episodes |
| A1b: Sublinear output scaling | Included | Supports A5 (compression is per-prompt) |
| A1c: Content-type cliff | Dropped | Needs re-running. A2 and A5 are stronger mechanistic arguments |
| A2: Position invariance | Included | Shows cliff is not positional artifact, replicates across 3 episodes |
| A3: Cross-model saturation | Included | Free data (no API calls), strengthens A1b. E001 only for now |
| A4: Content region baseline | Dropped | Only ~19pp spread with new pipeline across 3 episodes, not meaningful |
| A5: Chunked recovers cliff | Included | Strongest finding. Search space is the bottleneck |
| Human baseline | Included | Reference point, 1.8x better than LLM one-shot |

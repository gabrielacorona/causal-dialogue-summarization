"""Pipeline V2 — Step 5c: Embedding-aligned matching + F1.

Pass 1: Needleman-Wunsch alignment using OpenAI embeddings.
  - Embed all summary sentences and dialogue events
  - Build cosine similarity scoring matrix
  - NW alignment enforces monotonicity by construction
  - Result: each summary sentence → aligned turn range

Pass 2: Precise matching within aligned range ± MARGIN.
  - Pass actual dialogue text + event descriptions
  - LLM returns specific turns (capped at 10)

Same algorithm for human and LLM summaries.

Cost: ~$0.01 for embeddings (text-embedding-3-small) + ~$0.10 for Pass 2 LLM calls.
All calls disk-cached.

Usage:
  python step5c_align_match.py --summary oneshot_n250.txt \
    --summary-graph sg_filtered_n250.json \
    --dialogue-graph graph_v2_filtered_C1E001.json \
    --transcript C1E001.json --max-turn 250
"""
import json, os, sys, time, argparse, hashlib
import concurrent.futures
import numpy as np
import requests
from collections import defaultdict, deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (EXTRACT_MODEL, OPENAI_KEY, CACHE_DIR,
                    _cache_key, _cache_get, _cache_set, _cache_stats)

EMBED_MODEL = "text-embedding-3-small"
MARGIN = 15  # turns on each side for Pass 2


# ── Embedding with disk cache ──────────────────────────────────────────

def _embed_cache_path(text_hash):
    return os.path.join(CACHE_DIR, f"emb_{text_hash}.json")


def get_embeddings(texts, batch_size=100):
    """Get embeddings for a list of texts. Disk-cached per text."""
    results = [None] * len(texts)
    uncached_indices = []
    uncached_texts = []

    # Check cache
    for i, text in enumerate(texts):
        h = hashlib.sha256(text.encode()).hexdigest()[:16]
        path = _embed_cache_path(h)
        if os.path.exists(path):
            results[i] = json.load(open(path))
            _cache_stats["hits"] += 1
        else:
            uncached_indices.append(i)
            uncached_texts.append(text)

    if uncached_texts:
        _cache_stats["misses"] += len(uncached_texts)
        # Batch API calls
        for start in range(0, len(uncached_texts), batch_size):
            batch = uncached_texts[start:start + batch_size]
            for attempt in range(3):
                try:
                    r = requests.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                        json={"model": EMBED_MODEL, "input": batch},
                        timeout=60)
                    res = r.json()
                    if "data" in res:
                        for j, item in enumerate(res["data"]):
                            idx = uncached_indices[start + j]
                            emb = item["embedding"]
                            results[idx] = emb
                            # Cache
                            h = hashlib.sha256(
                                uncached_texts[start + j].encode()
                            ).hexdigest()[:16]
                            with open(_embed_cache_path(h), "w") as f:
                                json.dump(emb, f)
                        break
                    else:
                        if attempt < 2:
                            time.sleep(2)
                except Exception:
                    if attempt < 2:
                        time.sleep(2)

    return results


def cosine_sim(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ── Needleman-Wunsch alignment ────────────────────────────────────────
# Adapted from CRD3 (Rameshkumar & Bailey, 2020)

def needleman_wunsch(summary_ids, dialogue_ids, score_matrix, gap_penalty=-0.15):
    """NW alignment: summary sentences (rows) aligned to dialogue turns (cols).

    Gap penalty controls locality: more negative = stronger preference to
    match diagonally rather than skip. With cosine similarities in [0, 1],
    gap_penalty=-0.15 means skipping one dialogue event costs 0.15 — roughly
    the cost of a mediocre match (mean similarity ~0.23). This prevents
    the algorithm from jumping far for a marginally better score.

    Returns list of (summary_idx, dialogue_idx) pairs in alignment order.
    Gaps marked as None.
    """
    m = len(summary_ids)   # rows = summary sentences
    n = len(dialogue_ids)  # cols = dialogue turns

    # Build cumulative score matrix H
    H = np.zeros((m + 1, n + 1))
    # Initialize borders with cumulative gap penalties
    for i in range(1, m + 1):
        H[i, 0] = H[i - 1, 0] + gap_penalty
    for j in range(1, n + 1):
        H[0, j] = H[0, j - 1] + gap_penalty

    # Fill
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            match = H[i - 1, j - 1] + score_matrix[i - 1, j - 1]
            skip_dial = H[i, j - 1] + gap_penalty   # skip dialogue event
            skip_summ = H[i - 1, j] + gap_penalty    # skip summary sentence
            H[i, j] = max(match, skip_dial, skip_summ)

    # Traceback
    alignment = []
    i, j = m, n
    while i > 0 and j > 0:
        current = H[i, j]
        diag = H[i - 1, j - 1] + score_matrix[i - 1, j - 1]
        up = H[i - 1, j] + gap_penalty
        left = H[i, j - 1] + gap_penalty

        # Prefer diagonal when scores are close (tie-break toward matching)
        if abs(current - diag) < 1e-9 or (diag >= up and diag >= left):
            alignment.insert(0, (i - 1, j - 1))
            i -= 1
            j -= 1
        elif up >= left:
            alignment.insert(0, (i - 1, None))
            i -= 1
        else:
            alignment.insert(0, (None, j - 1))
            j -= 1

    while i > 0:
        alignment.insert(0, (i - 1, None))
        i -= 1
    while j > 0:
        alignment.insert(0, (None, j - 1))
        j -= 1

    return alignment


def get_aligned_turn_ranges(alignment, dialogue_events):
    """Convert NW alignment to primary turn per summary sentence.
    If a sentence aligned to a gap, interpolate from neighbors."""
    sent_to_dial = {}
    for s_idx, d_idx in alignment:
        if s_idx is not None and d_idx is not None:
            sent_to_dial[s_idx] = d_idx

    dial_turns = [e.get("turn", 0) for e in dialogue_events]
    n_sents = max((s for s, _ in alignment if s is not None), default=0) + 1

    primary_turns = {}
    for s_idx in range(n_sents):
        if s_idx in sent_to_dial:
            primary_turns[s_idx] = dial_turns[sent_to_dial[s_idx]]
        else:
            # Interpolate: find nearest aligned neighbor
            prev_turn = 0
            for k in range(s_idx - 1, -1, -1):
                if k in sent_to_dial:
                    prev_turn = dial_turns[sent_to_dial[k]]
                    break
            next_turn = dial_turns[-1] if dial_turns else 0
            for k in range(s_idx + 1, n_sents):
                if k in sent_to_dial:
                    next_turn = dial_turns[sent_to_dial[k]]
                    break
            primary_turns[s_idx] = (prev_turn + next_turn) // 2

    return primary_turns


def greedy_forward_align(s_events, d_events, score_matrix):
    """Greedy forward alignment: for each summary sentence in order,
    find the best-matching dialogue event at or after the previous match.

    Monotonic by construction. Handles mismatched sequence lengths naturally
    (many dialogue events per summary sentence is fine).

    Based on CRD3's greedy approach (Figure 2 left, Rameshkumar & Bailey 2020).
    """
    m = len(s_events)
    n = len(d_events)
    dial_turns = [e.get("turn", 0) for e in d_events]

    primary_turns = {}
    min_j = 0  # search from here forward

    for i in range(m):
        # Find best match in [min_j, n) — but allow a small lookback
        # for cases where the summary briefly references something earlier
        search_start = max(0, min_j - 5)
        best_j = search_start
        best_score = -1
        for j in range(search_start, n):
            if score_matrix[i, j] > best_score:
                best_score = score_matrix[i, j]
                best_j = j

        primary_turns[i] = dial_turns[best_j]
        # Advance the search window forward (allow some overlap)
        min_j = max(min_j, best_j - 2)

    return primary_turns


# ── Pass 2: Precise matching ──────────────────────────────────────────

def api_call_structured(system, user, max_tokens=128):
    """Call GPT with json_object format. Disk-cached."""
    key = _cache_key(EXTRACT_MODEL + "_match_p2", system, user, max_tokens)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    _cache_stats["misses"] += 1
    for a in range(3):
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                json={"model": EXTRACT_MODEL,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}],
                      "max_completion_tokens": max_tokens,
                      "temperature": 0,
                      "response_format": {"type": "json_object"}},
                timeout=120)
            res = r.json()
            if "choices" in res:
                result = json.loads(
                    res["choices"][0]["message"]["content"].strip())
                _cache_set(key, result)
                return result
            if a < 2:
                time.sleep(3)
        except Exception:
            if a < 2:
                time.sleep(3)
    return None


def bfs_path(adj, src, dst, max_d=3):
    if src == dst:
        return True
    v = {src}
    q = deque([(src, 0)])
    while q:
        n, d = q.popleft()
        if max_d > 0 and d >= max_d:
            continue
        for nxt in adj.get(n, ()):
            if nxt == dst:
                return True
            if nxt not in v:
                v.add(nxt)
                q.append((nxt, d + 1))
    return False


# ── Main ───────────────────────────────────────────────────────────────

def align_and_match(summary_text, summary_graph, dialogue_graph,
                    transcript, max_turn, bfs_depth=3, workers=8):
    """Embedding-aligned matching + F1."""

    # Build subgraph for this N
    d_events_all = [e for e in dialogue_graph["events"]
                    if e.get("turn", 0) < max_turn]
    d_events = {e["id"]: e for e in d_events_all}
    d_adj = defaultdict(set)
    d_links = [l for l in dialogue_graph["causal_links"]
               if l["cause"] in d_events and l["effect"] in d_events]
    for l in d_links:
        d_adj[l["cause"]].add(l["effect"])

    s_events = summary_graph["events"]
    s_adj = defaultdict(set)
    for l in summary_graph["causal_links"]:
        s_adj[l["cause"]].add(l["effect"])

    turn_to_id = {e.get("turn", 0): e["id"] for e in d_events_all}

    # Transcript text
    turns_data = transcript["TURNS"][:max_turn]
    turn_text = {}
    for i, t in enumerate(turns_data):
        speaker = t["NAMES"][0] if t["NAMES"] else "???"
        turn_text[i] = f"[T{i}] {speaker}: {' '.join(t['UTTERANCES'])}"

    # ── Pass 1: Embedding + NW alignment ────────────────────────────────
    print(f"  Pass 1: Embedding {len(s_events)} sentences + "
          f"{len(d_events_all)} events...", flush=True)

    # Embed summary sentences
    s_texts = [e["description"] for e in s_events]
    s_embeds = get_embeddings(s_texts)

    # Embed dialogue events
    d_texts = [e["description"] for e in d_events_all]
    d_embeds = get_embeddings(d_texts)

    # Build cosine similarity matrix
    score_matrix = np.zeros((len(s_events), len(d_events_all)))
    for i in range(len(s_events)):
        for j in range(len(d_events_all)):
            if s_embeds[i] is not None and d_embeds[j] is not None:
                score_matrix[i, j] = cosine_sim(s_embeds[i], d_embeds[j])

    # Run NW alignment with negative gap penalty
    print(f"  Pass 1: Running Needleman-Wunsch alignment "
          f"(gap_penalty=-0.15)...", flush=True)
    s_ids = [e["id"] for e in s_events]
    d_ids = [e["id"] for e in d_events_all]
    alignment = needleman_wunsch(s_ids, d_ids, score_matrix,
                                 gap_penalty=-0.15)
    primary_turns = get_aligned_turn_ranges(alignment, d_events_all)

    # Stats
    matched_pairs = sum(1 for s, d in alignment
                        if s is not None and d is not None)
    aligned_turns = [primary_turns.get(i, -1) for i in range(len(s_events))]
    violations = sum(1 for i in range(1, len(aligned_turns))
                     if aligned_turns[i] < aligned_turns[i - 1]
                     and aligned_turns[i] >= 0 and aligned_turns[i - 1] >= 0)
    print(f"  Pass 1: {matched_pairs}/{len(s_events)} matched, "
          f"{violations} violations. "
          f"Range: T{min(aligned_turns)}-T{max(aligned_turns)}", flush=True)

    # ── Pass 2: Precise matching within ±MARGIN ─────────────────────────
    s2d = defaultdict(list)
    d2s = defaultdict(set)

    def pass2_match(idx):
        se = s_events[idx]
        primary = primary_turns.get(idx)
        if primary is None:
            return se["id"], []

        t_min = max(0, primary - MARGIN)
        t_max = min(max_turn - 1, primary + MARGIN)

        dialogue_window = "\n".join(
            turn_text[t] for t in range(t_min, t_max + 1) if t in turn_text)
        events_window = "\n".join(
            f"T{e.get('turn', 0)}: {e['description']}"
            for e in d_events_all if t_min <= e.get("turn", 0) <= t_max)

        PASS2_SYS = (
            f"Match a summary sentence to specific dialogue turns. "
            f"You are given the actual dialogue text and event descriptions "
            f"for turns T{t_min}-T{t_max}.\n\n"
            f"ACTUAL DIALOGUE:\n{dialogue_window}\n\n"
            f"EVENT DESCRIPTIONS:\n{events_window}")

        r = api_call_structured(
            PASS2_SYS,
            f"Which specific turn(s) does this sentence describe? "
            f"Only include turns where the described event ACTUALLY occurs. "
            f"Maximum 10 turns.\n"
            f"SENTENCE: {se['description']}\n"
            f"Return JSON: {{\"turns\": [N, M, ...]}}",
            max_tokens=128)

        if r and r.get("turns"):
            turns = [t for t in r["turns"] if t_min <= t <= t_max]
            return se["id"], turns
        return se["id"], [primary]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(pass2_match, i) for i in range(len(s_events))]
        for f in concurrent.futures.as_completed(futures):
            sid, turns = f.result()
            for t in turns:
                did = turn_to_id.get(t)
                if did:
                    s2d[sid].append(did)
                    d2s[did].add(sid)

    total_matched = sum(len(v) for v in s2d.values())
    avg_per_sent = total_matched / max(len(s_events), 1)
    print(f"  Pass 2: {total_matched} pairs, avg {avg_per_sent:.1f} t/s, "
          f"d_covered={len(d2s)}/{len(d_events)}", flush=True)

    # ── Precision & Recall ──────────────────────────────────────────────
    s_links = summary_graph["causal_links"]
    tp_p = sum(1 for l in s_links
               if s2d.get(l["cause"]) and s2d.get(l["effect"]) and
               any(bfs_path(d_adj, ci, ei, bfs_depth)
                   for ci in s2d[l["cause"]] for ei in s2d[l["effect"]]))

    tp_r = sum(1 for dl in d_links
               if d2s.get(dl["cause"]) and d2s.get(dl["effect"]) and
               any(bfs_path(s_adj, sa, sb, bfs_depth)
                   for sa in d2s[dl["cause"]] for sb in d2s[dl["effect"]]))

    p = tp_p / max(len(s_links), 1)
    r = tp_r / max(len(d_links), 1)
    f1 = 2 * p * r / (p + r) if (p + r) else 0

    k_label = "unbounded" if bfs_depth <= 0 else bfs_depth
    k_str = "∞" if bfs_depth <= 0 else str(bfs_depth)

    result = {
        "N": max_turn, "bfs_depth": k_label, "margin": MARGIN,
        "summary_chars": len(summary_text),
        "s_sents": len(s_events), "s_links": len(s_links),
        "d_events": len(d_events), "d_links": len(d_links),
        "matched": sum(1 for v in s2d.values() if v),
        "d_covered": len(d2s),
        "avg_turns_per_sent": round(avg_per_sent, 1),
        "precision": round(100 * p, 1),
        "recall": round(100 * r, 1),
        "f1": round(100 * f1, 1),
    }

    print(f"  N={max_turn} BFS≤{k_str}: "
          f"P={result['precision']}% R={result['recall']}% "
          f"F1={result['f1']}%", flush=True)

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2 Step 5c: Embedding-aligned matching + F1")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--summary-graph", required=True)
    parser.add_argument("--dialogue-graph", required=True)
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--max-turn", type=int, required=True)
    parser.add_argument("--bfs-depth", type=int, default=3)
    parser.add_argument("--margin", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    MARGIN = args.margin

    summary_text = open(args.summary).read()
    sg = json.load(open(args.summary_graph))
    dg = json.load(open(args.dialogue_graph))
    transcript = json.load(open(args.transcript))

    result = align_and_match(summary_text, sg, dg, transcript,
                             args.max_turn, bfs_depth=args.bfs_depth,
                             workers=args.workers)

    out_path = args.out or f"match_v3_n{args.max_turn}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {out_path}")

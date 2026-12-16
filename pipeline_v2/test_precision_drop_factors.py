import json
import os
import sys
import glob
import argparse
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step5c_align_match import get_embeddings, cosine_sim, needleman_wunsch, get_aligned_turn_ranges, api_call_structured, bfs_path, MARGIN

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)

def bfs_shortest_path_length(adj, src, dst):
    """Finds the actual shortest path length in the ground truth graph."""
    if src == dst:
        return 0
    v = {src}
    q = deque([(src, 0)])
    while q:
        n, d = q.popleft()
        for nxt in adj.get(n, ()):
            if nxt == dst:
                return d + 1
            if nxt not in v:
                v.add(nxt)
                q.append((nxt, d + 1))
    return -1 # Disconnected

def analyze_precision_drop(episode, max_turn=2000, k_bound=3):
    print(f"\nAnalyzing Precision Drop Factors for {episode} at N={max_turn} (K={k_bound})...")
    
    # 1. Load Data
    run_dir = sorted(glob.glob(os.path.join(BASE_DIR, "outputs", f"run_{episode}_*")))[-1]
    dg_path = os.path.join(run_dir, f"graph_v2_filtered_{episode}.json")
    transcript_path = os.path.join(BASE_DIR, "data", "transcripts", f"{episode}.json")
    a1_dir = os.path.join(run_dir, "a1")
    sum_path = os.path.join(a1_dir, f"summary_{episode}_n{max_turn}.txt")
    sg_path = os.path.join(a1_dir, f"sg_filtered_{episode}_n{max_turn}.json")

    dg = json.load(open(dg_path))
    transcript = json.load(open(transcript_path))
    summary_text = open(sum_path).read()
    sg = json.load(open(sg_path))

    # 2. Build Dialogue Subgraph
    d_events_all = [e for e in dg["events"] if e.get("turn", 0) < max_turn]
    d_events = {e["id"]: e for e in d_events_all}
    d_adj = defaultdict(set)
    d_links = [l for l in dg["causal_links"] if l["cause"] in d_events and l["effect"] in d_events]
    for l in d_links:
        d_adj[l["cause"]].add(l["effect"])
        
    s_events = sg["events"]
    s_links = sg["causal_links"]
    turn_to_id = {e.get("turn", 0): e["id"] for e in d_events_all}
    
    turns_data = transcript["TURNS"][:max_turn]
    turn_text = {}
    for i, t in enumerate(turns_data):
        speaker = t["NAMES"][0] if t["NAMES"] else "???"
        turn_text[i] = f"[T{i}] {speaker}: {' '.join(t['UTTERANCES'])}"

    # 3. Pass 1: Embedding + NW alignment
    s_texts = [e["description"] for e in s_events]
    s_embeds = get_embeddings(s_texts)
    d_texts = [e["description"] for e in d_events_all]
    d_embeds = get_embeddings(d_texts)

    score_matrix = np.zeros((len(s_events), len(d_events_all)))
    for i in range(len(s_events)):
        for j in range(len(d_events_all)):
            if s_embeds[i] is not None and d_embeds[j] is not None:
                score_matrix[i, j] = cosine_sim(s_embeds[i], d_embeds[j])

    alignment = needleman_wunsch([e["id"] for e in s_events], [e["id"] for e in d_events_all], score_matrix, gap_penalty=-0.15)
    primary_turns = get_aligned_turn_ranges(alignment, d_events_all)

    # 4. Pass 2: Precise Matching (Single Thread for simplicity in script)
    s2d = defaultdict(list)
    s_turn_mapping = {} # Store primary turn for positional bias analysis
    
    for idx, se in enumerate(s_events):
        primary = primary_turns.get(idx)
        if primary is None: continue
        s_turn_mapping[se["id"]] = primary
        
        t_min = max(0, primary - MARGIN)
        t_max = min(max_turn - 1, primary + MARGIN)

        dialogue_window = "\n".join(turn_text[t] for t in range(t_min, t_max + 1) if t in turn_text)
        events_window = "\n".join(f"T{e.get('turn', 0)}: {e['description']}" for e in d_events_all if t_min <= e.get("turn", 0) <= t_max)
        
        PASS2_SYS = (f"Match a summary sentence to specific dialogue turns. "
                     f"You are given the actual dialogue text and event descriptions for turns T{t_min}-T{t_max}.\n\n"
                     f"ACTUAL DIALOGUE:\n{dialogue_window}\n\n"
                     f"EVENT DESCRIPTIONS:\n{events_window}")
        
        r = api_call_structured(PASS2_SYS, f"Which specific turn(s) does this sentence describe? SENTENCE: {se['description']}\nReturn JSON: {{\"turns\": [N, M, ...]}}", max_tokens=128)
        if r and r.get("turns"):
            turns = [t for t in r["turns"] if t_min <= t <= t_max]
            for t in turns:
                did = turn_to_id.get(t)
                if did: s2d[se["id"]].append(did)

    # 5. Analyze Links
    validated_links = []
    unvalidated_links = []
    path_lengths = []
    disconnected_count = 0
    
    for l in s_links:
        cause_id, effect_id = l["cause"], l["effect"]
        if not s2d.get(cause_id) or not s2d.get(effect_id):
            continue
            
        # Check standard bounded BFS
        is_valid = any(bfs_path(d_adj, ci, ei, k_bound) for ci in s2d[cause_id] for ei in s2d[effect_id])
        
        # Check actual shortest path
        shortest_d = float('inf')
        for ci in s2d[cause_id]:
            for ei in s2d[effect_id]:
                d = bfs_shortest_path_length(d_adj, ci, ei)
                if d != -1 and d < shortest_d:
                    shortest_d = d
        
        cause_turn = s_turn_mapping.get(cause_id, 0)
        effect_turn = s_turn_mapping.get(effect_id, 0)
        link_data = {'cause': cause_id, 'effect': effect_id, 'cause_turn': cause_turn, 'effect_turn': effect_turn, 'shortest_path': shortest_d}
        
        if is_valid:
            validated_links.append(link_data)
        else:
            unvalidated_links.append(link_data)
            if shortest_d == float('inf'):
                disconnected_count += 1
            else:
                path_lengths.append(shortest_d)

    print(f"\n--- Analysis Results for N={max_turn} ---")
    print(f"Total Summary Links Analyzed: {len(validated_links) + len(unvalidated_links)}")
    print(f"Validated (K<={k_bound}): {len(validated_links)}")
    print(f"Unvalidated (K>{k_bound} or Disconnected): {len(unvalidated_links)}")
    
    if len(unvalidated_links) > 0:
        print(f"\n1. Transitive Decay (Path Length Analysis):")
        print(f"   Of the {len(unvalidated_links)} unvalidated links:")
        print(f"   - {disconnected_count} are completely disconnected (Hallucination / Prior Contradiction).")
        print(f"   - {len(path_lengths)} exist in the ground truth but exceed K={k_bound} (Transitive Decay).")
        if path_lengths:
            print(f"   - Average path length of delayed links: {np.mean(path_lengths):.2f}")
            print(f"   - Max path length: {np.max(path_lengths)}")
            
        print(f"\n2. Positional Bias (Where do unvalidated links originate?):")
        turn_segments = {'0-33%': 0, '33-66%': 0, '66-100%': 0}
        for l in unvalidated_links:
            ratio = l['cause_turn'] / max_turn
            if ratio < 0.33: turn_segments['0-33%'] += 1
            elif ratio < 0.66: turn_segments['33-66%'] += 1
            else: turn_segments['66-100%'] += 1
        for k, v in turn_segments.items():
            print(f"   - Events from {k} of dialogue: {v} unvalidated links")
            
        print(f"\n3. Topological Inversion:")
        # Check if effect -> cause exists
        inversions = 0
        for l in unvalidated_links:
            if l['shortest_path'] == float('inf'): # Disconnected forward
                for ei in s2d[l['effect']]:
                    for ci in s2d[l['cause']]:
                        if bfs_shortest_path_length(d_adj, ei, ci) != -1:
                            inversions += 1
                            break
        print(f"   - {inversions} unvalidated links are actually inverted (Effect -> Cause in ground truth).")

if __name__ == "__main__":
    analyze_precision_drop("C1E001", max_turn=2160, k_bound=3)

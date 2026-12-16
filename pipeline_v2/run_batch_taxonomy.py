import json
import os
import glob
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from step6_categorize_links import categorize_link

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)

def get_latest_run_dir(episode_id):
    pattern = os.path.join(BASE_DIR, "outputs", f"run_{episode_id}_*")
    dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]
    return sorted(dirs)[-1] if dirs else None

def extract_n_from_filename(filename):
    # e.g. sg_filtered_C1E001_n250.json -> 250
    # e.g. sg_filtered_C1E001_human_n250.json -> 250
    # e.g. sg_filtered_C1E001_chunked.json -> "chunked"
    base = os.path.basename(filename)
    if "chunked" in base:
        return "chunked"
    parts = base.replace(".json", "").split("_")
    for p in parts:
        if p.startswith("n") and p[1:].isdigit():
            return p[1:]
    return "full"

def categorize_graph(graph_path, workers=4):
    if not os.path.exists(graph_path):
        return None
        
    with open(graph_path, "r") as f:
        graph = json.load(f)
        
    links = graph.get("causal_links", [])
    events = {e["id"]: e for e in graph.get("events", [])}
    
    distribution = defaultdict(int)
    
    # Early exit if empty
    if not links:
        return dict(distribution)
        
    def process_link(link):
        cause_event = events.get(link["cause"], {})
        effect_event = events.get(link["effect"], {})
        cause_text = cause_event.get("description", "")
        effect_text = effect_event.get("description", "")
        rationale = link.get("reason", "")
        
        cat_result = categorize_link(cause_text, effect_text, rationale)
        return cat_result.get("category", "Unknown")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process_link, l) for l in links]
        done = 0
        for f in as_completed(futures):
            cat = f.result()
            distribution[cat] += 1
            done += 1
            if done % 100 == 0:
                print(f"    Categorized {done}/{len(links)} links...")
                
    return dict(distribution)

def run_batch_taxonomy():
    episodes = ["C1E001", "C1E002", "C1E003", "C1E004"]
    out_dir = os.path.join(BASE_DIR, "outputs", "taxonomy")
    os.makedirs(out_dir, exist_ok=True)
    
    print("Starting Batch Categorization across all episodes...\n")
    
    for ep in episodes:
        run_dir = get_latest_run_dir(ep)
        if not run_dir:
            print(f"[WARN] No run directory found for {ep}. Skipping.")
            continue
            
        print(f"Processing {ep} (Run Dir: {os.path.basename(run_dir)})...")
        
        # distribution dict structure: dist[method][n_val] = {cat: count}
        # method: "dialogue_graph", "baseline", "human", "causal_aware", "chunked"
        ep_dist = defaultdict(lambda: defaultdict(dict))
        
        # 1. Dialogue Graph
        dg_path = os.path.join(run_dir, f"graph_v2_filtered_{ep}.json")
        print("  Categorizing Ground-Truth Dialogue Graph...")
        ep_dist["dialogue_graph"]["full"] = categorize_graph(dg_path)
        
        # 2. Baseline (a1)
        a1_pattern = os.path.join(run_dir, "a1", f"sg_filtered_{ep}_n*.json")
        for p in sorted(glob.glob(a1_pattern)):
            if "human" in p: continue
            n_val = extract_n_from_filename(p)
            print(f"  Categorizing Baseline N={n_val}...")
            ep_dist["baseline"][n_val] = categorize_graph(p)
            
        # 3. Human Baseline (a1)
        human_pattern = os.path.join(run_dir, "a1", f"sg_filtered_{ep}_human_n*.json")
        for p in sorted(glob.glob(human_pattern)):
            n_val = extract_n_from_filename(p)
            print(f"  Categorizing Human Baseline N={n_val}...")
            ep_dist["human"][n_val] = categorize_graph(p)
            
        # 4. Causal-Aware (causal_aware)
        ca_pattern = os.path.join(run_dir, "causal_aware", f"sg_filtered_{ep}_n*.json")
        for p in sorted(glob.glob(ca_pattern)):
            n_val = extract_n_from_filename(p)
            print(f"  Categorizing Causal-Aware N={n_val}...")
            ep_dist["causal_aware"][n_val] = categorize_graph(p)
            
        # 5. Chunked (a5)
        chunked_path = os.path.join(run_dir, "a5", f"sg_filtered_{ep}_chunked.json")
        if not os.path.exists(chunked_path):
            # Fallback: look across earlier run directories for this episode if latest didn't run a5
            alt_paths = sorted(glob.glob(os.path.join(BASE_DIR, "outputs", f"run_{ep}_*", "a5", f"sg_filtered_{ep}_chunked.json")))
            if alt_paths:
                chunked_path = alt_paths[-1]
        if os.path.exists(chunked_path):
            print("  Categorizing Chunked Baseline...")
            ep_dist["chunked"]["chunked"] = categorize_graph(chunked_path)
            
        # Save results for this episode
        out_file = os.path.join(out_dir, f"distributions_{ep}.json")
        with open(out_file, "w") as f:
            json.dump({k: dict(v) for k, v in ep_dist.items()}, f, indent=2)
            
        print(f"Saved {ep} distributions to {out_file}\n")

if __name__ == "__main__":
    run_batch_taxonomy()

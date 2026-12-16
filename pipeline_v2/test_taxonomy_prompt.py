import json
import os
import random
import csv
import glob
from step6_categorize_links import categorize_link

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)

def get_latest_filtered_graph(episode_id):
    pattern = os.path.join(BASE_DIR, "outputs", f"run_{episode_id}_*", f"graph_v2_filtered_{episode_id}.json")
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None

def sample_and_categorize():
    episodes = ["C1E001", "C1E002", "C1E003", "C1E004"]
    sample_size = 25
    random.seed(42) # Reproducibility
    
    out_dir = os.path.join(BASE_DIR, "outputs", "taxonomy")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "taxonomy_sample_100.csv")
    
    results = []
    
    print("Sampling and categorizing 100 links (25 per episode)...")
    
    for ep in episodes:
        print(f"\nProcessing {ep}...")
        graph_path = get_latest_filtered_graph(ep)
        
        if not graph_path:
            print(f"Warning: No filtered graph found for {ep}")
            continue
            
        with open(graph_path, "r") as f:
            graph = json.load(f)
            
        links = graph.get("causal_links", [])
        events = {e["id"]: e for e in graph.get("events", [])}
        
        if len(links) < sample_size:
            sampled_links = links
        else:
            sampled_links = random.sample(links, sample_size)
            
        for i, link in enumerate(sampled_links):
            cause_event = events.get(link["cause"], {})
            effect_event = events.get(link["effect"], {})
            
            cause_text = cause_event.get("description", "")
            effect_text = effect_event.get("description", "")
            # Look for reasons either in the link directly, or assume empty if not found
            # The reason might be stored separately, but let's check link["reason"] first.
            # If we don't have rationale here, the categorization is based on cause and effect texts.
            rationale = link.get("reason", "") 
            
            print(f"  Categorizing link {i+1}/{len(sampled_links)}...")
            cat_result = categorize_link(cause_text, effect_text, rationale)
            
            results.append({
                "Episode": ep,
                "Cause": cause_text,
                "Effect": effect_text,
                "Original Rationale": rationale,
                "Category": cat_result.get("category", "Unknown"),
                "LLM Reason": cat_result.get("reason", "")
            })
            
    print(f"\nSaving results to {out_csv}...")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Episode", "Cause", "Effect", "Original Rationale", "Category", "LLM Reason"])
        writer.writeheader()
        writer.writerows(results)
        
    print("Done!")

if __name__ == "__main__":
    sample_and_categorize()

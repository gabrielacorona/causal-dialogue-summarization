"""Backfill per-link reasons for existing dialogue graphs.

Reads cache-only (no API calls) by replaying the step1b prompts and pulling
the `reason` field out of each cached response. Writes
graph_v2_structured_fwd20_{ep}_reasons.json next to the graph.

Usage:
  python backfill_dialogue_reasons.py --episode C1E001 [--run-dir ...]
  python backfill_dialogue_reasons.py --all   # every run_*/ under outputs/
"""
import json, os, sys, argparse, glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import cache_stats
from step1c_filter_batch import extract_reasons_from_cache

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)


def backfill(run_dir):
    graphs = glob.glob(os.path.join(run_dir,
                                    "graph_v2_structured_fwd20_*.json"))
    graphs = [g for g in graphs if "_reasons" not in g]
    if not graphs:
        return
    graph_path = graphs[0]
    ep = os.path.basename(graph_path).replace("graph_v2_structured_fwd20_",
                                              "").replace(".json", "")
    reasons_path = graph_path.replace(".json", "_reasons.json")
    if os.path.exists(reasons_path):
        print(f"[{ep}] reasons file exists, skipping: {reasons_path}")
        return

    transcript_path = os.path.join(BASE_DIR, "data", "transcripts",
                                   f"{ep}.json")
    if not os.path.exists(transcript_path):
        print(f"[{ep}] missing transcript at {transcript_path}")
        return

    graph = json.load(open(graph_path))
    transcript = json.load(open(transcript_path))
    events = graph["events"]
    max_turns = len(transcript["TURNS"])

    print(f"[{ep}] extracting reasons from cache for {len(events)} events...")
    reasons = extract_reasons_from_cache(events, transcript, max_turns)
    serializable = {f"{c}|{e}": r for (c, e), r in reasons.items()}
    with open(reasons_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"[{ep}] saved {len(serializable)} reasons to {reasons_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill dialogue reasons")
    parser.add_argument("--episode")
    parser.add_argument("--run-dir")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all:
        runs = sorted(glob.glob(os.path.join(BASE_DIR, "outputs", "run_*")))
    elif args.run_dir:
        runs = [args.run_dir]
    elif args.episode:
        pattern = os.path.join(BASE_DIR, "outputs", f"run_{args.episode}_*")
        runs = sorted(glob.glob(pattern))
    else:
        parser.error("pass --episode, --run-dir, or --all")

    for r in runs:
        backfill(r)
    print(cache_stats())

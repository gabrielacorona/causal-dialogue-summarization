"""Pipeline V2 — Run Causal-Aware One-shot Summarization.

This script implements the new experiment logic to see if explicitly including
the Causal Chain Graph as a guide in the LLM prompt improves structural F1 metrics
and mitigates the one-shot precision cliff.

Usage:
  python run_causal_aware.py --episode C1E001 --dialogue-graph outputs/run_C1E001_*/graph_v2_filtered_C1E001.json
"""
import json, os, sys, time, argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (api_call_text, cache_stats, C1_SPEAKER_MAP,
                    _cache_key, _cache_get, _cache_set, _cache_stats)
from step4b_structured_summary import extract_summary_graph_structured
from step5c_align_match import align_and_match

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)


def format_causal_context(dg, N):
    """Format filtered causal links within turn range [0, N] as ultra-compact readable edge lists."""
    events = [e for e in dg["events"] if e.get("turn", 0) < N]
    events_by_id = {e["id"]: e for e in events}
    event_ids = {e["id"] for e in events}

    links_text_lines = []
    for l in dg["causal_links"]:
        if l["cause"] in event_ids and l["effect"] in event_ids:
            cause_ev = events_by_id[l["cause"]]
            effect_ev = events_by_id[l["effect"]]
            cause_turn = cause_ev.get("turn")
            effect_turn = effect_ev.get("turn")
            cause_desc = cause_ev["description"]
            effect_desc = effect_ev["description"]
            
            # Ultra-compact representation: Turn X (Event Description snippet) -> Turn Y (Event Description snippet)
            links_text_lines.append(
                f"  - Turn {cause_turn} (\"{cause_desc[:25]}...\") -> Turn {effect_turn} (\"{effect_desc[:25]}...\")"
            )
    
    links_text = "\n".join(links_text_lines) if links_text_lines else "  (No direct causal links identified in this range)"
    return links_text


def run_causal_aware_experiment(episode_id, dialogue_graph_path, out_dir):
    transcript_path = os.path.join(BASE_DIR, "data", "transcripts", f"{episode_id}.json")
    transcript = json.load(open(transcript_path))
    dg = json.load(open(dialogue_graph_path))
    total_turns = len(transcript["TURNS"])

    os.makedirs(out_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"Causal-Aware Dialogue Summarization — {episode_id}")
    print(f"{'='*60}\n")

    n_values = [250, 500, 700, 1000, total_turns]
    results = []

    print(f"{'N':>5} {'Sents':>5} {'Links':>5} {'T/S':>5} "
          f"{'P':>7} {'R':>7} {'F1':>7}")

    for N in n_values:
        # 1. Build causal-aware prompt
        links_text = format_causal_context(dg, N)
        
        turns = transcript["TURNS"][:N]
        turns_text = "\n".join(
            f"[Turn {i}] {t['NAMES'][0]}: {' '.join(t['UTTERANCES'])}"
            for i, t in enumerate(turns))
        
        system = "You write detailed narrative summaries of D&D sessions."
        user = (
            f"Write a detailed narrative summary of this transcript (turns 0-{N-1}):\n\n"
            f"{turns_text}\n\n"
            f"To ensure the summary is accurate, you MUST base your narrative on the validated Causal Event Graph provided below. "
            f"Ensure that every causal link described in the graph (where one action directly triggers or enables another) "
            f"is preserved in your abstractive summary, without introducing false chronological causal connections or serialized parallel events.\n\n"
            f"VALIDATED CAUSAL CHAINS & LINKS:\n"
            f"{links_text}"
        )

        # 2. Generate summary (cached on disk)
        sum_path = os.path.join(out_dir, f"summary_causal_aware_{episode_id}_n{N}.txt")
        summary = api_call_text(system, user, max_tokens=8192)
        with open(sum_path, "w") as f:
            f.write(summary)

        # 3. Extract structured summary graph
        sg_path = os.path.join(out_dir, f"sg_structured_{episode_id}_n{N}.json")
        sg_filt_path = os.path.join(out_dir, f"sg_filtered_{episode_id}_n{N}.json")

        if not os.path.exists(sg_path):
            sg = extract_summary_graph_structured(summary, workers=8)
            with open(sg_path, "w") as f:
                json.dump(sg, f, indent=2)
            with open(sg_path.replace(".json", "_reasons.json"), "w") as f:
                json.dump(sg.get("reasons", {}), f, indent=2)

        # 4. Filter summary graph
        class FilterArgs:
            pass
        fargs = FilterArgs()
        fargs.sg = sg_path
        fargs.out = sg_filt_path
        fargs.workers = 4
        from step4c_filter_summary import cmd_run
        cmd_run(fargs)

        # 5. Compute structural metrics
        sg_filtered = json.load(open(sg_filt_path))
        r = align_and_match(summary, sg_filtered, dg, transcript,
                            N, bfs_depth=3, workers=8)

        print(f"{N:>5} {r['s_sents']:>5} {r['s_links']:>5} "
              f"{r['avg_turns_per_sent']:>5.1f} "
              f"{r['precision']:>6.1f}% {r['recall']:>6.1f}% "
              f"{r['f1']:>6.1f}%")

        results.append({
            "N": N,
            "sents": r["s_sents"],
            "links": r["s_links"],
            "turns_per_sent": round(r["avg_turns_per_sent"], 1),
            "precision": round(r["precision"], 1),
            "recall": round(r["recall"], 1),
            "f1": round(r["f1"], 1),
        })

    # Save results to JSON
    results_path = os.path.join(out_dir, f"results_{episode_id}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nSaved: {results_path}")
    print(cache_stats())
    return results_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Causal-Aware Dialogue Summarization Experiment")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--dialogue-graph", required=True)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(BASE_DIR, "pipeline_v2", "causal_aware")
    run_causal_aware_experiment(args.episode, args.dialogue_graph, out_dir)

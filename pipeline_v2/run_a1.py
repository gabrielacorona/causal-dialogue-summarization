"""Pipeline V2 — Run Assertion A1 (Scale Cliff).

Generates oneshot summaries at multiple N values and computes F1 for each.
Requires a pre-built dialogue graph (from step1_dialogue_graph.py).

Usage:
  python run_a1.py --transcript C1E001.json --graph graph_v2_C1E001_2160.json \
    --n-values 250,500,700,1000,2160 [--strong-prompt]
"""
import json, os, re, sys, time, argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from shared import api_call_text, cache_stats
from step4_summary import extract_summary_graph
from step5_match import match_and_compute_f1


def generate_summary(transcript, max_turn, strong=False):
    """Generate oneshot summary of first max_turn turns."""
    turns = transcript["TURNS"][:max_turn]
    turns_text = "\n".join(
        f"[Turn {i}] {t['NAMES'][0]}: {' '.join(t['UTTERANCES'])}"
        for i, t in enumerate(turns))

    if strong:
        system = ("You write extremely detailed narrative summaries of D&D "
                  "sessions. Cover EVERY significant event, decision, and "
                  "character action. Be thorough — minimum 3000 words.")
        user = (f"Write an extremely detailed summary of turns 0-{max_turn-1}. "
                f"Cover everything.\n\n{turns_text}")
    else:
        system = "You write detailed narrative summaries of D&D sessions."
        user = (f"Write a detailed narrative summary of this transcript "
                f"(turns 0-{max_turn-1}):\n\n{turns_text}")

    return api_call_text(system, user,
                         max_tokens=16384 if strong else 8192)


def run_a1(transcript_path, graph_path, n_values, strong=False, out_dir="."):
    transcript = json.load(open(transcript_path))
    dialogue_graph = json.load(open(graph_path))

    episode = os.path.basename(transcript_path).replace(".json", "")
    os.makedirs(out_dir, exist_ok=True)

    results = []
    for N in n_values:
        print(f"\n{'='*60}\nN={N}\n{'='*60}", flush=True)

        # Generate or load summary
        suffix = "_strong" if strong else ""
        sum_path = os.path.join(out_dir, f"summary_{episode}_n{N}{suffix}.txt")
        if os.path.exists(sum_path):
            summary = open(sum_path).read()
            print(f"  Loaded summary: {len(summary)} chars", flush=True)
        else:
            print(f"  Generating summary...", flush=True)
            summary = generate_summary(transcript, N, strong=strong)
            if not summary:
                print(f"  FAILED to generate summary")
                continue
            with open(sum_path, "w") as f:
                f.write(summary)
            print(f"  Summary: {len(summary)} chars, "
                  f"{len(summary.split())} words", flush=True)

        # Extract summary graph
        print(f"  Extracting summary graph...", flush=True)
        sg = extract_summary_graph(summary)
        sg_path = os.path.join(out_dir, f"sg_{episode}_n{N}{suffix}.json")
        with open(sg_path, "w") as f:
            json.dump(sg, f, indent=2)

        # Match and compute F1
        print(f"  Computing F1...", flush=True)
        r = match_and_compute_f1(summary, sg, dialogue_graph, N)
        r["summary_path"] = sum_path
        results.append(r)

    # Print table
    print(f"\n{'='*80}")
    print(f"{'N':>6} {'Chars':>6} {'Sents':>5} {'SLnk':>5} "
          f"{'DEvt':>5} {'DLnk':>5} {'P':>6} {'R':>6} {'F1':>6}")
    for r in results:
        print(f"{r['N']:>6} {r['summary_chars']:>6} {r['s_sents']:>5} "
              f"{r['s_links']:>5} {r['d_events']:>5} {r['d_links']:>5} "
              f"{r['precision']:>5.1f}% {r['recall']:>5.1f}% "
              f"{r['f1']:>5.1f}%")

    # Save
    # Strip precision_details for the summary file
    clean = [{k: v for k, v in r.items() if k != "precision_details"}
             for r in results]
    report_path = os.path.join(out_dir, f"a1_results_{episode}{suffix}.json")
    with open(report_path, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"\nSaved: {report_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2: Run Assertion A1 (Scale Cliff)")
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--graph", required=True,
                        help="Pre-built dialogue graph (from step1)")
    parser.add_argument("--n-values", default="250,500,700,1000,2160",
                        help="Comma-separated N values")
    parser.add_argument("--strong-prompt", action="store_true",
                        help="Use strong length prompt for summaries")
    parser.add_argument("--out-dir", default="a1_v2")
    args = parser.parse_args()

    n_values = [int(x) for x in args.n_values.split(",")]

    run_a1(args.transcript, args.graph, n_values,
           strong=args.strong_prompt, out_dir=args.out_dir)

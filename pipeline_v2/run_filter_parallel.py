"""Run full episode filter with parallel workers (bypass batch API).

Reads the batch input JSONL, checks cache for each request, runs uncached
ones with parallel workers, caches results, and builds the filtered graph.
"""
import json, os, sys, time, requests
import concurrent.futures
from collections import defaultdict, deque, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (OPENAI_KEY, _cache_key, _cache_get, _cache_set,
                    _cache_stats)

FILTER_MODEL = "gpt-5.4-mini"

# Load system prompt from batch file
BATCH_INPUT = os.path.join(os.path.dirname(__file__), "filter_full_batch.jsonl")
with open(BATCH_INPUT) as f:
    first = json.loads(f.readline())
FILTER_SYSTEM = first["body"]["messages"][0]["content"]


def filter_cache_key(user_prompt):
    return _cache_key(FILTER_MODEL + "_filter_v5", FILTER_SYSTEM,
                      user_prompt, 64)


def api_call_filter(user_prompt):
    key = filter_cache_key(user_prompt)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    _cache_stats["misses"] += 1
    for a in range(3):
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                json={"model": FILTER_MODEL,
                      "messages": [
                          {"role": "system", "content": FILTER_SYSTEM},
                          {"role": "user", "content": user_prompt}],
                      "max_completion_tokens": 64,
                      "temperature": 0,
                      "response_format": {"type": "json_object"}},
                timeout=60)
            res = r.json()
            if "choices" in res:
                result = json.loads(
                    res["choices"][0]["message"]["content"].strip())
                _cache_set(key, result)
                return result
            if a < 2:
                time.sleep(2 * (a + 1))
        except:
            if a < 2:
                time.sleep(2)
    return None


def main():
    # Load all requests from batch input
    items = []
    with open(BATCH_INPUT) as f:
        for line in f:
            req = json.loads(line)
            cid = req["custom_id"]
            user_prompt = req["body"]["messages"][1]["content"]
            items.append((cid, user_prompt))

    print(f"Total requests: {len(items)}", flush=True)

    # Check cache
    cached_results = {}
    uncached = []
    for cid, prompt in items:
        cached = _cache_get(filter_cache_key(prompt))
        if cached is not None:
            cached_results[cid] = cached.get("keep", False)
        else:
            uncached.append((cid, prompt))

    print(f"Cached: {len(cached_results)} "
          f"({sum(1 for v in cached_results.values() if v)} kept)",
          flush=True)
    print(f"Uncached (need API calls): {len(uncached)}", flush=True)

    if not uncached:
        print("All cached! No API calls needed.")
    else:
        # Run uncached with parallel workers
        t0 = time.time()
        done = 0

        def process(item):
            cid, prompt = item
            result = api_call_filter(prompt)
            if result is None:
                raise RuntimeError(
                    f"API call failed for {cid}. "
                    f"Check quota/billing. Cached results are safe.")
            keep = result.get("keep", False)
            return cid, keep

        with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
            futures = [ex.submit(process, item) for item in uncached]
            for f in concurrent.futures.as_completed(futures):
                cid, keep = f.result()
                cached_results[cid] = keep
                done += 1
                if done % 500 == 0:
                    kept_so_far = sum(1 for v in cached_results.values() if v)
                    print(f"  {done}/{len(uncached)} done, "
                          f"{kept_so_far} kept total", flush=True)

        elapsed = time.time() - t0
        print(f"API calls done in {elapsed:.0f}s", flush=True)

    # Also load cached verdicts from prepare step
    cached_json = BATCH_INPUT.replace(".jsonl", "_cached.json")
    if os.path.exists(cached_json):
        prepare_cached = json.load(open(cached_json))
        print(f"Merging {len(prepare_cached)} prepare-step cached verdicts",
              flush=True)
        cached_results.update(prepare_cached)

    # Stats
    total = len(cached_results)
    kept = sum(1 for v in cached_results.values() if v)
    print(f"\nFinal: {kept}/{total} kept ({100*kept/max(total,1):.1f}%)",
          flush=True)

    # Build filtered graph
    graph_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "graph_v2_structured_fwd20_C1E001.json")
    graph = json.load(open(graph_path))
    events = graph["events"]
    links = graph["causal_links"]

    kept_links = []
    removed = 0
    other = 0  # P4/P3 links not in batch
    for l in links:
        cid = f"{l['cause']}|{l['effect']}"
        if cid in cached_results:
            if cached_results[cid]:
                kept_links.append(l)
            else:
                removed += 1
        else:
            # P4/P3 link — keep
            kept_links.append(l)
            other += 1

    # Graph stats
    adj = defaultdict(set)
    rev = defaultdict(set)
    for l in kept_links:
        adj[l["cause"]].add(l["effect"])
        rev[l["effect"]].add(l["cause"])

    orphans = sum(1 for e in events
                  if e["id"] not in adj and e["id"] not in rev)

    undirected = defaultdict(set)
    for l in kept_links:
        undirected[l["cause"]].add(l["effect"])
        undirected[l["effect"]].add(l["cause"])
    ids = {e["id"] for e in events}
    visited = set()
    components = 0
    for eid in ids:
        if eid not in visited:
            components += 1
            q = deque([eid])
            while q:
                n = q.popleft()
                if n in visited:
                    continue
                visited.add(n)
                for nb in undirected.get(n, ()):
                    if nb not in visited:
                        q.append(nb)

    sorted_events = sorted(events, key=lambda e: e.get("turn", 0))
    adj_linked = 0
    adj_total = 0
    for i in range(len(sorted_events) - 1):
        t1 = sorted_events[i].get("turn", 0)
        t2 = sorted_events[i + 1].get("turn", 0)
        if t2 - t1 <= 3:
            adj_total += 1
            if sorted_events[i + 1]["id"] in adj.get(sorted_events[i]["id"], set()):
                adj_linked += 1

    print(f"\n{'='*50}")
    print(f"Filtered graph:")
    print(f"  Events: {len(events)}")
    print(f"  Links: {len(kept_links)} "
          f"(fwd kept: {len(kept_links)-other}, P4/P3: {other}, "
          f"removed: {removed})")
    print(f"  Links/event: {len(kept_links)/max(len(events),1):.1f}")
    print(f"  Adjacent coverage: {adj_linked}/{adj_total} "
          f"({100*adj_linked/max(adj_total,1):.0f}%)")
    print(f"  Orphans: {orphans} ({100*orphans/max(len(events),1):.0f}%)")
    print(f"  Components: {components}")
    print(f"{'='*50}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "graph_v2_filtered_C1E001.json")
    output = {
        "metadata": {
            **graph["metadata"],
            "method": "v2_1ept_structured_fwd20_filtered_v5",
            "pre_filter_links": len(links),
            "post_filter_links": len(kept_links),
            "fwd_kept": len(kept_links) - other,
            "p4p3_kept": other,
            "fwd_removed": removed,
            "filter_model": FILTER_MODEL,
            "components": components,
            "orphans": orphans,
            "adjacent_coverage": round(
                100 * adj_linked / max(adj_total, 1), 1),
        },
        "events": events,
        "causal_links": kept_links,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved: {out_path}")
    print(f"Cache: {_cache_stats}")


if __name__ == "__main__":
    main()

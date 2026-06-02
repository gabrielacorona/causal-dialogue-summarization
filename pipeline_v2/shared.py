"""Pipeline V2 — Shared definitions and utilities."""

import os, re, json, time, hashlib, requests
from collections import defaultdict, deque

EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", "gpt-5.4-mini")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
DEEPINFRA_KEY = os.environ.get("DEEPINFRA_API_KEY", "")

SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')

# Campaign 1 speaker map (same for all C1 episodes)
C1_SPEAKER_MAP = ("MATT=DM, TRAVIS=Grog Strongjaw, LAURA=Vex'ahlia, "
                  "LIAM=Vax'ildan, SAM=Scanlan Shorthalt, MARISHA=Keyleth, "
                  "TALIESIN=Percy, ORION=Tiberius Stormwind, "
                  "ASHLEY=Pike Trickfoot")

CAUSATION_DEFINITION = """A causes B if A enables, triggers, or directly leads to B in the narrative.
This includes: action→consequence, question→answer, decision→outcome, request→response.
NOT causal: two unrelated events near each other, same concept restated, temporal proximity alone."""

# ── Disk Cache ───────────────────────────────────────────────────────────

CACHE_DIR = os.path.join(os.path.dirname(__file__), ".api_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

_cache_stats = {"hits": 0, "misses": 0}


def _cache_key(model, system, user, max_tokens):
    """Generate a deterministic cache key from API call params."""
    blob = json.dumps({"model": model, "system": system, "user": user,
                        "max_tokens": max_tokens}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_get(key):
    path = os.path.join(CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        _cache_stats["hits"] += 1
        return json.load(open(path))
    return None


def _cache_set(key, value):
    path = os.path.join(CACHE_DIR, f"{key}.json")
    with open(path, "w") as f:
        json.dump(value, f)


def cache_stats():
    total = _cache_stats["hits"] + _cache_stats["misses"]
    rate = _cache_stats["hits"] / max(total, 1)
    return f"Cache: {_cache_stats['hits']} hits, {_cache_stats['misses']} misses ({100*rate:.0f}%)"


# ── API Calls (with disk cache) ─────────────────────────────────────────

class FatalAPIError(RuntimeError):
    """Non-retryable API failure (quota, auth, billing). Abort the run."""


# Error types that mean "this key will never work again without user action"
_FATAL_ERROR_TYPES = {
    "insufficient_quota",
    "invalid_api_key",
    "invalid_request_error",  # only if code is auth/billing-related
    "billing_not_active",
    "account_deactivated",
    "permission_denied",
}
_FATAL_ERROR_CODES = {
    "insufficient_quota",
    "invalid_api_key",
    "billing_hard_limit_reached",
    "account_deactivated",
}


def _check_fatal_error(res, status_code=None):
    """Raise FatalAPIError if the response signals a non-retryable failure."""
    err = res.get("error") if isinstance(res, dict) else None
    if not err:
        return
    etype = (err.get("type") or "").lower()
    ecode = (err.get("code") or "").lower()
    msg = err.get("message", "")
    # 401 Unauthorized is always fatal
    if status_code == 401:
        raise FatalAPIError(f"Auth failed ({status_code}): {msg}")
    # Match by type or code
    if etype in _FATAL_ERROR_TYPES or ecode in _FATAL_ERROR_CODES:
        raise FatalAPIError(f"API fatal error [{etype}/{ecode}]: {msg}")


def api_call_openai(system, user, max_tokens=4096):
    """Call GPT-5.4-mini via OpenAI API. Results cached to disk.
    Raises FatalAPIError on quota/auth/billing failures, or after all retries
    are exhausted. Never returns None — callers can assume success or crash."""
    key = _cache_key(EXTRACT_MODEL, system, user, max_tokens)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    _cache_stats["misses"] += 1
    payload = {"model": EXTRACT_MODEL,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}],
               "max_completion_tokens": max_tokens, "temperature": 0,
               "response_format": {"type": "json_object"}}
    last_err = "unknown"
    for a in range(4):
        try:
            r = requests.post("https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                json=payload, timeout=300)
            res = r.json()
            _check_fatal_error(res, status_code=r.status_code)
            if "choices" not in res:
                last_err = (res.get("error") or {}).get("message",
                                                        "no choices in response")
                print(f"  WARN: API error (retry {a+1}/4): {last_err[:120]}",
                      flush=True)
                if a < 3:
                    time.sleep(5 * (a + 1))
                    continue
                break
            c = res["choices"][0]["message"]["content"].strip()
            if c.startswith("```"): c = c.split("\n", 1)[1]
            if c.endswith("```"): c = c.rsplit("```", 1)[0]
            result = json.loads(c.strip())
            _cache_set(key, result)
            return result
        except FatalAPIError:
            raise
        except json.JSONDecodeError as e:
            last_err = f"JSON decode error: {e}"
            print(f"  WARN: {last_err} (retry {a+1}/4)", flush=True)
            if a < 3: time.sleep(3); continue
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            print(f"  WARN: {last_err} (retry {a+1}/4)", flush=True)
            if a < 3: time.sleep(5); continue
    raise FatalAPIError(
        f"api_call_openai failed after 4 retries. Last error: {last_err}. "
        f"Cache is preserved — safe to rerun.")


def api_call_text(system, user, max_tokens=8192, model=None):
    """Call LLM, return raw text (not JSON). Results cached to disk."""
    use_model = model or EXTRACT_MODEL
    key = _cache_key(use_model, system, user, max_tokens)

    # Text cache uses .txt extension
    path = os.path.join(CACHE_DIR, f"{key}.txt")
    if os.path.exists(path):
        _cache_stats["hits"] += 1
        return open(path).read()

    _cache_stats["misses"] += 1

    if "deepseek" in use_model.lower() or "r1" in use_model.lower():
        url = "https://api.deepinfra.com/v1/openai/chat/completions"
        headers = {"Authorization": f"Bearer {DEEPINFRA_KEY}"}
        tok_key = "max_tokens"
    else:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {OPENAI_KEY}"}
        tok_key = "max_completion_tokens"

    payload = {"model": use_model,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}],
               tok_key: max_tokens, "temperature": 0}

    last_err = "unknown"
    for a in range(3):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=600)
            res = r.json()
            _check_fatal_error(res, status_code=r.status_code)
            if "choices" in res:
                content = res["choices"][0]["message"]["content"].strip()
                # R1: strip <think>...</think>
                if "<think>" in content:
                    parts = content.split("</think>")
                    if len(parts) > 1:
                        content = parts[-1].strip()
                with open(path, "w") as f:
                    f.write(content)
                return content
            last_err = (res.get("error") or {}).get("message",
                                                    "no choices in response")
            print(f"  WARN: API error (retry {a+1}/3): {last_err[:120]}",
                  flush=True)
            if a < 2:
                time.sleep(20 * (a + 1))
                continue
        except FatalAPIError:
            raise
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            print(f"  WARN: {last_err} (retry {a+1}/3)", flush=True)
            if a < 2: time.sleep(20 * (a + 1))
    raise FatalAPIError(
        f"api_call_text failed after 3 retries. Last error: {last_err}. "
        f"Cache is preserved — safe to rerun.")


def get_turn(eid):
    m = re.match(r't?(\d+)', eid)
    return int(m.group(1)) if m else 0


def bfs_path(adj, src, dst, max_d=6):
    if src == dst: return True
    v = {src}; q = deque([(src, 0)])
    while q:
        n, d = q.popleft()
        if d >= max_d: continue
        for nxt in adj.get(n, ()):
            if nxt == dst: return True
            if nxt not in v: v.add(nxt); q.append((nxt, d + 1))
    return False


def load_dialogue_graph(path):
    """Load dialogue graph and build adjacency."""
    dg = json.load(open(path))
    adj = defaultdict(set)
    for l in dg["causal_links"]:
        adj[l["cause"]].add(l["effect"])
    return dg, adj

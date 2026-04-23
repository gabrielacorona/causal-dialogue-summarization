"""Build a standalone dialogue-graph visualization bundle.

Writes a self-contained folder (HTML + per-episode/per-N JS data files) that
can be opened directly via file:// in any browser. Data is packed as
`window.DATA.<key> = {...}` in JS files; the HTML loads them on demand.

Output: repo/visualizations/dialogue_graph_viz/
  viz.html
  data/ep{1,2,3}_base.js             (turns + filtered dialogue graph)
  data/ep{1,2,3}_chunked.js          (full-episode chunked summary, aligned)
  data/ep{1,2,3}_n{N}.js             ({oneshot, human} summaries at N)
"""
import json, os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step5c_align_match import (get_embeddings, cosine_sim,
                                needleman_wunsch, get_aligned_turn_ranges)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(REPO, "visualizations", "dialogue_graph_viz")
DATA_DIR = os.path.join(OUT, "data")

def _latest(ep):
    import glob
    matches = sorted(glob.glob(os.path.join(REPO, "outputs", f"run_{ep}_*")))
    if not matches:
        raise SystemExit(f"No run found for {ep}")
    return os.path.basename(matches[-1])


def _total_turns(ep):
    tr = json.load(open(os.path.join(REPO, "data", "transcripts", f"{ep}.json")))
    return len(tr["TURNS"])


def _default_ns(ep):
    return [250, 500, 700, 1000, _total_turns(ep)]


EPISODES = [
    ("C1E001", _latest("C1E001"), _default_ns("C1E001")),
    ("C1E002", _latest("C1E002"), _default_ns("C1E002")),
    ("C1E003", _latest("C1E003"), _default_ns("C1E003")),
    ("C1E004", _latest("C1E004"), _default_ns("C1E004")),
]


def write_js(path, key, obj):
    with open(path, "w") as f:
        f.write("window.DATA=window.DATA||{};window.DATA[")
        f.write(json.dumps(key))
        f.write("]=")
        json.dump(obj, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";")


def build_base(ep, run):
    with open(f"{REPO}/data/transcripts/{ep}.json") as f:
        tr = json.load(f)
    with open(f"{REPO}/outputs/{run}/graph_v2_filtered_{ep}.json") as f:
        fg = json.load(f)

    evs = {e["id"]: e for e in fg["events"]}
    ev_by_turn = defaultdict(list)
    for e in fg["events"]:
        ev_by_turn[e["turn"]].append(e)

    fwd = defaultdict(list)
    back = defaultdict(list)
    for l in fg["causal_links"]:
        fwd[l["cause"]].append(l["effect"])
        back[l["effect"]].append(l["cause"])

    turns = []
    for t in tr["TURNS"]:
        n = t["NUMBER"]
        who = t["NAMES"][0] if t["NAMES"] else ""
        text = " ".join(t["UTTERANCES"])

        row_events = []
        row_fwd = []
        row_back = []
        seen_fwd = set()
        seen_back = set()
        for e in ev_by_turn.get(n, []):
            row_events.append({
                "id": e["id"],
                "desc": e["description"],
                "agents": e.get("agents", []),
            })
            for eid in fwd.get(e["id"], []):
                te = evs.get(eid)
                if te and te["turn"] != n and eid not in seen_fwd:
                    seen_fwd.add(eid)
                    row_fwd.append({"t": te["turn"], "desc": te["description"]})
            for cid in back.get(e["id"], []):
                te = evs.get(cid)
                if te and te["turn"] != n and cid not in seen_back:
                    seen_back.add(cid)
                    row_back.append({"t": te["turn"], "desc": te["description"]})

        row_fwd.sort(key=lambda x: x["t"])
        row_back.sort(key=lambda x: x["t"])

        turns.append({
            "n": n, "who": who, "text": text,
            "events": row_events,
            "fwd": row_fwd, "back": row_back,
        })

    return {
        "episode": ep,
        "n_turns": len(turns),
        "n_events": len(fg["events"]),
        "n_links": len(fg["causal_links"]),
        "turns": turns,
    }


def align_summary_to_turns(sg, d_events_all):
    """Run NW alignment between summary sentences and dialogue events.

    Returns dict: sent_id -> primary_turn.
    """
    s_texts = [e["description"] for e in sg["events"]]
    d_texts = [e["description"] for e in d_events_all]

    s_embeds = get_embeddings(s_texts)
    d_embeds = get_embeddings(d_texts)

    miss_s = sum(1 for x in s_embeds if x is None)
    miss_d = sum(1 for x in d_embeds if x is None)
    if miss_s or miss_d:
        print(f"    WARN: {miss_s}/{len(s_embeds)} sent embeds and "
              f"{miss_d}/{len(d_embeds)} dial embeds missing", flush=True)

    m, n = len(sg["events"]), len(d_events_all)
    score_matrix = np.zeros((m, n))
    for i in range(m):
        if s_embeds[i] is None:
            continue
        for j in range(n):
            if d_embeds[j] is not None:
                score_matrix[i, j] = cosine_sim(s_embeds[i], d_embeds[j])

    alignment = needleman_wunsch(
        [e["id"] for e in sg["events"]],
        [e["id"] for e in d_events_all],
        score_matrix, gap_penalty=-0.15,
    )
    primary_turns = get_aligned_turn_ranges(alignment, d_events_all)
    return {e["id"]: primary_turns.get(i, 0)
            for i, e in enumerate(sg["events"])}


def sg_to_by_turn(sg, sent_to_turn):
    """Build by_turn view of a summary graph given sent->turn mapping."""
    sent_map = {e["id"]: e for e in sg["events"]}

    sent_fwd = defaultdict(list)
    sent_back = defaultdict(list)
    for l in sg["causal_links"]:
        sent_fwd[l["cause"]].append(l["effect"])
        sent_back[l["effect"]].append(l["cause"])

    by_turn = defaultdict(list)
    for e in sg["events"]:
        sid = e["id"]
        if sid not in sent_to_turn:
            continue
        t = sent_to_turn[sid]
        fwd_items, seen_f = [], set()
        for eff in sent_fwd.get(sid, []):
            if eff in sent_to_turn and eff not in seen_f:
                seen_f.add(eff)
                fwd_items.append({
                    "t": sent_to_turn[eff],
                    "text": sent_map[eff]["description"],
                })
        back_items, seen_b = [], set()
        for cau in sent_back.get(sid, []):
            if cau in sent_to_turn and cau not in seen_b:
                seen_b.add(cau)
                back_items.append({
                    "t": sent_to_turn[cau],
                    "text": sent_map[cau]["description"],
                })
        fwd_items.sort(key=lambda x: x["t"])
        back_items.sort(key=lambda x: x["t"])
        by_turn[t].append({
            "id": sid, "text": e["description"],
            "fwd": fwd_items, "back": back_items,
        })
    return {str(k): v for k, v in by_turn.items()}


def build_summary_potential(structured_path, reasons_path, filtered_links,
                             sent_to_turn, sent_map):
    """Build potential-links data for a summary variant.

    - structured_path: pre-filter summary graph (all proposed links)
    - reasons_path: dict "cause|effect" -> reason text
    - filtered_links: set of (cause, effect) from sg_filtered (accepted)
    - sent_to_turn: alignment dict (sent_id -> primary turn)
    - sent_map: sent_id -> event dict with description
    """
    if not os.path.exists(structured_path):
        return None
    with open(structured_path) as f:
        sg = json.load(f)
    reasons = {}
    if os.path.exists(reasons_path):
        with open(reasons_path) as f:
            reasons = json.load(f)

    byId = {}
    for e in sg["events"]:
        sid = e["id"]
        byId[sid] = {
            "t": sent_to_turn.get(sid, 0),
            "text": e["description"],
        }
    links = []
    for l in sg["causal_links"]:
        c, e = l["cause"], l["effect"]
        ok = (c, e) in filtered_links
        reason = reasons.get(f"{c}|{e}", "")
        links.append([c, e, 1 if ok else 0, reason])
    return {
        "n_proposed": len(links),
        "n_accepted": sum(1 for l in links if l[2]),
        "byId": byId,
        "links": links,
    }


def build_summary_at_n(structured_path, filtered_path, reasons_path,
                       filtered_graph, N):
    """Load summary graph, restrict dialogue to turns<N, align, build by_turn.

    Returns a dict with 'by_turn' (using ONLY accepted links for display) and
    a 'potential' field (all proposed links + accepted flag + reason) for
    the click-to-inspect modal.
    """
    if not os.path.exists(structured_path):
        return None
    with open(structured_path) as f:
        sg_pre = json.load(f)
    if not sg_pre.get("events"):
        return {"n_sents": 0, "n_links": 0, "by_turn": {}, "potential": None}

    # Alignment uses the pre-filter events (same event set as filtered).
    d_events_all = [e for e in filtered_graph["events"]
                    if e.get("turn", 0) < N]
    sent_to_turn = align_summary_to_turns(sg_pre, d_events_all)
    sent_map = {e["id"]: e for e in sg_pre["events"]}

    # Display uses only filtered (accepted) links for the summary column.
    if os.path.exists(filtered_path):
        with open(filtered_path) as f:
            sg_filt = json.load(f)
    else:
        sg_filt = sg_pre
    filtered_set = {(l["cause"], l["effect"]) for l in sg_filt["causal_links"]}

    potential = build_summary_potential(
        structured_path, reasons_path, filtered_set, sent_to_turn, sent_map)

    return {
        "n_sents": len(sg_filt["events"]),
        "n_links": len(sg_filt["causal_links"]),
        "by_turn": sg_to_by_turn(sg_filt, sent_to_turn),
        "potential": potential,
    }


def build_potential(ep, run):
    """All proposed dialogue-graph links (pre-filter) with accepted flag + reason.

    Emits a flat link list; the client builds fwd/back indexes on demand.
    """
    with open(f"{REPO}/outputs/{run}/graph_v2_structured_fwd20_{ep}.json") as f:
        sg = json.load(f)
    with open(f"{REPO}/outputs/{run}/graph_v2_structured_fwd20_{ep}_reasons.json") as f:
        reasons = json.load(f)
    with open(f"{REPO}/outputs/{run}/graph_v2_filtered_{ep}.json") as f:
        fg = json.load(f)

    accepted_set = {(l["cause"], l["effect"]) for l in fg["causal_links"]}

    links = []
    for l in sg["causal_links"]:
        c, e = l["cause"], l["effect"]
        ok = (c, e) in accepted_set
        reason = reasons.get(f"{c}|{e}", "")
        # Compact tuple encoding: [cause, effect, accepted_int, reason]
        links.append([c, e, 1 if ok else 0, reason])

    return {
        "n_proposed": len(sg["causal_links"]),
        "n_accepted": sum(1 for l in links if l[2]),
        "links": links,
    }


def build_chunked(ep, run, filtered_graph):
    """Chunked summary is per-episode (full-dialogue). Align once."""
    structured_path = f"{REPO}/outputs/{run}/a5/sg_structured_{ep}_chunked.json"
    filtered_path   = f"{REPO}/outputs/{run}/a5/sg_filtered_{ep}_chunked.json"
    reasons_path    = f"{REPO}/outputs/{run}/a5/sg_structured_{ep}_chunked_reasons.json"
    if not os.path.exists(structured_path):
        return None
    with open(structured_path) as f:
        sg_pre = json.load(f)

    d_events_all = list(filtered_graph["events"])
    sent_to_turn = align_summary_to_turns(sg_pre, d_events_all)
    sent_map = {e["id"]: e for e in sg_pre["events"]}

    if os.path.exists(filtered_path):
        with open(filtered_path) as f:
            sg_filt = json.load(f)
    else:
        sg_filt = sg_pre
    filtered_set = {(l["cause"], l["effect"]) for l in sg_filt["causal_links"]}

    potential = build_summary_potential(
        structured_path, reasons_path, filtered_set, sent_to_turn, sent_map)

    return {
        "n_sents": len(sg_filt["events"]),
        "n_links": len(sg_filt["causal_links"]),
        "by_turn": sg_to_by_turn(sg_filt, sent_to_turn),
        "potential": potential,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Dialogue Graph — Critical Role</title>
<style>
body{font-family:ui-monospace,Menlo,Monaco,monospace;margin:0;padding:10px;background:#1a1a2e;color:#e0e0e0;font-size:11px}
h1{color:#00d4ff;font-size:16px;margin:0 0 8px}
.ctrl{background:#16213e;padding:8px 12px;border-radius:8px;margin-bottom:10px;font-size:12px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
select{background:#0a3d62;color:#e0e0e0;border:1px solid #444;padding:4px 8px;font-family:inherit;font-size:12px}
input[type=search]{background:#0a3d62;color:#e0e0e0;border:1px solid #444;padding:4px 8px;font-family:inherit;font-size:12px;width:220px}
table{width:100%;border-collapse:collapse;table-layout:fixed}
th{text-align:left;padding:6px;border-bottom:2px solid #444;position:sticky;top:0;background:#1a1a2e;z-index:10;font-size:11px}
td{padding:4px 6px;border-bottom:1px solid #222;vertical-align:top;word-wrap:break-word;overflow-wrap:anywhere}
.tn{color:#888;font-weight:bold}
.sp{color:#ffd700;font-weight:bold}
.ev{background:#0a3d62;border-left:3px solid #00d4ff;padding:2px 5px;border-radius:3px;margin:1px 0;cursor:pointer}
.ev:hover{background:#0e4a75;outline:1px solid #00d4ff}
.ev-a{color:#ffa500;font-size:9px}
.nm{color:#444;font-style:italic}
.lo a{color:#00ff88;text-decoration:none;display:block;margin:1px 0;font-size:10px}
.lo a:hover{text-decoration:underline;background:#1a3a1a}
.li a{color:#ff88ff;text-decoration:none;display:block;margin:1px 0;font-size:10px}
.li a:hover{text-decoration:underline;background:#3a1a3a}

/* One-shot GPT summary (green) */
.os-ev,.ch-ev,.hu-ev{cursor:pointer}
.os-ev:hover{background:#22552b;outline:1px solid #00ff88}
.ch-ev:hover{background:#553822;outline:1px solid #ff8844}
.hu-ev:hover{background:#38225a;outline:1px solid #aa88ff}
.os-ev{background:#1a3d1a;border-left:3px solid #00ff88;padding:2px 5px;margin:2px 0;border-radius:3px}
.os-lk a{color:#00ff88;text-decoration:none;font-size:10px;display:block;margin:1px 0}
.os-lk a:hover{text-decoration:underline;background:#1a3a1a}
.os-lk.back a{color:#88ffcc}

/* Chunked GPT summary (orange) */
.ch-ev{background:#3d2a1a;border-left:3px solid #ff8844;padding:2px 5px;margin:2px 0;border-radius:3px}
.ch-lk a{color:#ff8844;text-decoration:none;font-size:10px;display:block;margin:1px 0}
.ch-lk a:hover{text-decoration:underline;background:#3a2a1a}
.ch-lk.back a{color:#ffcc88}

/* Human summary (purple) */
.hu-ev{background:#2a1a3d;border-left:3px solid #aa88ff;padding:2px 5px;margin:2px 0;border-radius:3px}
.hu-lk a{color:#aa88ff;text-decoration:none;font-size:10px;display:block;margin:1px 0}
.hu-lk a:hover{text-decoration:underline;background:#2a1a3a}
.hu-lk.back a{color:#ccaaff}

tr:target{background:#2a2a4e}
tr:target td{border-bottom:1px solid #00d4ff}
.loading{padding:20px;color:#888;text-align:center}
.hint{color:#666;font-size:10px}
.legend{font-size:10px;color:#888}
.legend span{display:inline-block;padding:1px 6px;margin-right:6px;border-radius:3px;border-left:2px solid}

/* Modal for potential-links inspector */
.overlay{position:fixed;inset:0;background:rgba(0,0,0,0.7);display:none;z-index:100;align-items:flex-start;justify-content:center;padding:40px 20px;overflow-y:auto}
.overlay.show{display:flex}
.modal{background:#16213e;border:1px solid #444;border-radius:8px;padding:16px 20px;width:min(1200px,100%);color:#e0e0e0;font-size:12px;max-height:calc(100vh - 80px);overflow-y:auto}
.modal h2{margin:0 0 8px;color:#00d4ff;font-size:14px}
.modal .close{float:right;cursor:pointer;color:#888;font-size:18px;line-height:1;user-select:none;background:none;border:none;padding:0 4px}
.modal .close:hover{color:#fff}
.modal .anchor{color:#888;font-size:11px;margin-bottom:12px}
.modal .cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.modal .section{background:#0f1830;padding:10px 12px;border-radius:6px}
.modal h3{font-size:12px;margin:0 0 8px;color:#ffd700}
.modal .sub{font-size:11px;margin:8px 0 4px;color:#aaa;font-weight:bold;text-transform:uppercase}
.modal .sub.ok{color:#00ff88}
.modal .sub.no{color:#ff6666}
.modal .lnk{padding:6px 8px;margin:3px 0;border-radius:4px;font-size:11px;line-height:1.35}
.modal .lnk.ok{background:#15341a;border-left:3px solid #00ff88}
.modal .lnk.no{background:#2d1515;border-left:3px solid #ff6666}
.modal .lnk a{color:#9ad;text-decoration:none}
.modal .lnk a:hover{text-decoration:underline}
.modal .lnk .reason{color:#bbb;font-style:italic;margin-top:2px;font-size:10px}
.modal .empty{color:#555;font-style:italic;font-size:10px}
</style>
</head>
<body>
<h1>Dialogue Graph — Vox Machina (Critical Role)</h1>
<div class="ctrl">
  <span><b>Episode:</b> <select id="ep-select"></select></span>
  <span><b>N:</b> <select id="n-select"></select></span>
  <span id="stats" class="hint">—</span>
  <span><input id="search" type="search" placeholder="search dialogue…"></span>
</div>
<div class="ctrl legend">
  <span style="background:#1a3d1a;border-left-color:#00ff88;color:#00ff88">GPT one-shot (at N)</span>
  <span style="background:#3d2a1a;border-left-color:#ff8844;color:#ff8844">GPT chunked (full episode)</span>
  <span style="background:#2a1a3d;border-left-color:#aa88ff;color:#aa88ff">Human wiki (at N)</span>
</div>
<div id="content"><div class="loading">Loading…</div></div>

<div class="overlay" id="overlay" onclick="if(event.target===this)closeModal()">
  <div class="modal" id="modal"></div>
</div>

<script>
const EPISODES = {
  '1': {name: 'Episode 1 (C1E001)', ns: [250, 500, 700, 1000, 2160]},
  '2': {name: 'Episode 2 (C1E002)', ns: [250, 500, 700, 1000, 2882]},
  '3': {name: 'Episode 3 (C1E003)', ns: [250, 500, 700, 1000, 2858]},
};
window.DATA = window.DATA || {};

let curEp = '1';
let curN = 250;
let searchQuery = '';

function loadScript(src){
  return new Promise((res, rej) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = res;
    s.onerror = () => rej(new Error('Failed to load ' + src));
    document.head.appendChild(s);
  });
}

async function ensureData(ep, n){
  const tasks = [];
  for (const key of ['ep' + ep + '_base', 'ep' + ep + '_chunked', 'ep' + ep + '_n' + n]) {
    if (!window.DATA[key]) tasks.push(loadScript('data/' + key + '.js'));
  }
  await Promise.all(tasks);
}

const _potentialIndex = {}; // ep -> {fwd:{id:[linkIdx]}, back:{id:[linkIdx]}, byId:{id:{t,desc,agents}}}

async function ensurePotential(ep){
  const key = 'ep' + ep + '_potential';
  if (!window.DATA[key]) await loadScript('data/' + key + '.js');
  if (!_potentialIndex[ep]) {
    const pot = window.DATA[key];
    const fwd = {}, back = {};
    const links = pot.links;
    for (let i = 0; i < links.length; i++) {
      const [c, e] = links[i];
      (fwd[c] = fwd[c] || []).push(i);
      (back[e] = back[e] || []).push(i);
    }
    // Build event-by-id from base
    const base = window.DATA['ep' + ep + '_base'];
    const byId = {};
    for (const turn of base.turns) {
      for (const e of turn.events) byId[e.id] = {t: turn.n, desc: e.desc, agents: e.agents};
    }
    _potentialIndex[ep] = {fwd, back, byId, links};
  }
  return _potentialIndex[ep];
}

function esc(s){
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

function trunc(s, n){
  s = String(s);
  return s.length > n ? s.slice(0, n-1) + '…' : s;
}

function renderEpSelect(){
  const sel = document.getElementById('ep-select');
  sel.innerHTML = Object.entries(EPISODES).map(([k,v]) =>
    '<option value="' + k + '"' + (k===curEp?' selected':'') + '>' + v.name + '</option>'
  ).join('');
  sel.onchange = () => { switchEp(sel.value); };
}

function renderNSelect(){
  const sel = document.getElementById('n-select');
  const ns = EPISODES[curEp].ns;
  if (!ns.includes(curN)) curN = ns[0];
  sel.innerHTML = ns.map(n => '<option value="' + n + '"' + (n===curN?' selected':'') + '>N=' + n + '</option>').join('');
  sel.onchange = () => { curN = parseInt(sel.value, 10); render(); };
}

async function switchEp(ep){
  if (ep === curEp) return;
  curEp = ep;
  renderNSelect();
  await render();
}

function renderSummaryCell(items, evClass, lkClass, maxLinks, kind){
  if (!items || !items.length) return '';
  return items.map(s => {
    const fwd = s.fwd.slice(0, maxLinks).map(l =>
      '<span class="' + lkClass + '"><a href="#t' + l.t + '">→T' + l.t + ': ' + esc(trunc(l.text, 70)) + '</a></span>'
    ).join('');
    const back = s.back.slice(0, maxLinks).map(l =>
      '<span class="' + lkClass + ' back"><a href="#t' + l.t + '">←T' + l.t + ': ' + esc(trunc(l.text, 70)) + '</a></span>'
    ).join('');
    return '<div class="' + evClass + '" data-sid="' + esc(s.id) + '" data-kind="' + kind + '" title="Click to see all potential links">'
      + esc(s.text) + '</div>' + fwd + back;
  }).join('');
}

function renderTurnRow(turn, oneshot, chunked, human, N){
  const evCol = turn.events.length === 0
    ? '<span class="nm">—</span>'
    : turn.events.map(e =>
        '<div class="ev" data-eid="' + esc(e.id) + '" title="Click to see all potential links">' +
        esc(e.desc) +
        ' <span class="ev-a">[' + esc(e.agents.join(', ')) + ']</span></div>'
      ).join('');

  const fwdLinks = turn.fwd.slice(0, 8).map(l =>
    '<span class="lo"><a href="#t' + l.t + '">→T' + l.t + ': ' + esc(trunc(l.desc, 70)) + '</a></span>'
  ).join('');
  const backLinks = turn.back.slice(0, 8).map(l =>
    '<span class="li"><a href="#t' + l.t + '">←T' + l.t + ': ' + esc(trunc(l.desc, 70)) + '</a></span>'
  ).join('');
  const lkCol = (fwdLinks + backLinks) || '<span class="nm">—</span>';

  // chunked: show only sentences aligned to turns in [0, N)
  const chItems = (chunked.by_turn[String(turn.n)] || [])
    .filter(() => turn.n < N);

  const osCol = renderSummaryCell(
    (oneshot && oneshot.by_turn[String(turn.n)]) || [], 'os-ev', 'os-lk', 5, 'oneshot');
  const chCol = renderSummaryCell(chItems, 'ch-ev', 'ch-lk', 5, 'chunked');
  const huCol = renderSummaryCell(
    (human && human.by_turn[String(turn.n)]) || [], 'hu-ev', 'hu-lk', 5, 'human');

  return '<tr id="t' + turn.n + '">'
    + '<td class="tn">' + turn.n + '</td>'
    + '<td class="sp">' + esc(turn.who) + '</td>'
    + '<td>' + esc(turn.text) + '</td>'
    + '<td>' + evCol + '</td>'
    + '<td>' + lkCol + '</td>'
    + '<td>' + osCol + '</td>'
    + '<td>' + chCol + '</td>'
    + '<td>' + huCol + '</td>'
    + '</tr>';
}

async function render(){
  document.getElementById('content').innerHTML = '<div class="loading">Loading…</div>';
  try {
    await ensureData(curEp, curN);
  } catch (err) {
    document.getElementById('content').innerHTML =
      '<div class="loading">Error loading data: ' + esc(err.message) + '</div>';
    return;
  }
  const base    = window.DATA['ep' + curEp + '_base'];
  const chunked = window.DATA['ep' + curEp + '_chunked'];
  const nbundle = window.DATA['ep' + curEp + '_n' + curN];
  const oneshot = nbundle && nbundle.oneshot;
  const human   = nbundle && nbundle.human;

  const bits = [
    base.n_turns + ' turns · ' + base.n_events + 'e ' + base.n_links + 'l dialogue',
    'GPT 1-shot: ' + (oneshot ? oneshot.n_sents + 's ' + oneshot.n_links + 'l' : 'n/a'),
    'GPT chunked: ' + (chunked ? chunked.n_sents + 's ' + chunked.n_links + 'l' : 'n/a'),
    'Human: ' + (human ? human.n_sents + 's ' + human.n_links + 'l' : 'n/a'),
  ];
  document.getElementById('stats').textContent = bits.join(' · ');

  const q = searchQuery.toLowerCase().trim();
  const rows = base.turns.filter(t =>
    !q || t.text.toLowerCase().includes(q) || t.who.toLowerCase().includes(q)
  );

  const parts = [];
  parts.push('<table><colgroup>'
    + '<col style="width:40px"><col style="width:55px"><col style="width:22%">'
    + '<col style="width:12%"><col style="width:12%">'
    + '<col style="width:18%"><col style="width:18%"><col style="width:18%">'
    + '</colgroup>');
  parts.push('<thead><tr>'
    + '<th>T</th><th>Who</th><th>Dialogue</th><th>Event</th><th>Links</th>'
    + '<th>GPT one-shot (N=' + curN + ')</th>'
    + '<th>GPT chunked (full ep)</th>'
    + '<th>Human wiki (N=' + curN + ')</th>'
    + '</tr></thead><tbody>');

  for (const turn of rows) parts.push(renderTurnRow(turn, oneshot, chunked, human, curN));
  parts.push('</tbody></table>');
  document.getElementById('content').innerHTML = parts.join('');
}

function closeModal(){
  document.getElementById('overlay').classList.remove('show');
}

function renderLinkItem(link, otherId, idx, direction){
  const [, , ok, reason] = link;
  const data = _potentialIndex[curEp];
  const other = data.byId[otherId];
  if (!other) return '';
  const label = direction === 'fwd' ? '→' : '←';
  const cls = ok ? 'ok' : 'no';
  const desc = esc(other.desc);
  const agents = other.agents && other.agents.length
    ? ' <span class="ev-a">[' + esc(other.agents.join(', ')) + ']</span>' : '';
  return '<div class="lnk ' + cls + '">'
    + '<a href="#t' + other.t + '" onclick="closeModal()">' + label + 'T' + other.t + '</a>: '
    + desc + agents
    + (reason ? '<div class="reason">' + esc(reason) + '</div>' : '')
    + '</div>';
}

async function openEventModal(eventId){
  const overlay = document.getElementById('overlay');
  const modal = document.getElementById('modal');
  modal.innerHTML = '<div class="loading">Loading potential links…</div>';
  overlay.classList.add('show');

  try {
    await ensurePotential(curEp);
  } catch (err) {
    modal.innerHTML = '<div class="loading">Error: ' + esc(err.message) + '</div>';
    return;
  }

  const data = _potentialIndex[curEp];
  const self = data.byId[eventId];
  if (!self) {
    modal.innerHTML = '<div class="loading">Event not found.</div>';
    return;
  }

  const fwdIdx = data.fwd[eventId] || [];
  const backIdx = data.back[eventId] || [];

  const outAcc = [], outRej = [];
  for (const i of fwdIdx){
    const l = data.links[i];
    (l[2] ? outAcc : outRej).push(l);
  }
  const inAcc = [], inRej = [];
  for (const i of backIdx){
    const l = data.links[i];
    (l[2] ? inAcc : inRej).push(l);
  }

  function section(title, acc, rej, dir){
    const renderList = (arr) => arr.length
      ? arr.map(l => renderLinkItem(l, dir === 'fwd' ? l[1] : l[0], 0, dir)).join('')
      : '<div class="empty">(none)</div>';
    return '<div class="section">'
      + '<h3>' + esc(title) + '</h3>'
      + '<div class="sub ok">Accepted (' + acc.length + ')</div>'
      + renderList(acc)
      + '<div class="sub no">Rejected (' + rej.length + ')</div>'
      + renderList(rej)
      + '</div>';
  }

  const agents = self.agents && self.agents.length
    ? ' <span class="ev-a">[' + esc(self.agents.join(', ')) + ']</span>' : '';
  const total = fwdIdx.length + backIdx.length;
  const accepted = outAcc.length + inAcc.length;

  modal.innerHTML =
    '<button class="close" onclick="closeModal()">×</button>'
    + '<h2>T' + self.t + ': ' + esc(self.desc) + agents + '</h2>'
    + '<div class="anchor">' + total + ' proposed links · ' + accepted + ' accepted · ' + (total - accepted) + ' rejected</div>'
    + '<div class="cols">'
    + section('Outgoing (this event → others)', outAcc, outRej, 'fwd')
    + section('Incoming (others → this event)', inAcc, inRej, 'back')
    + '</div>';
}

function summaryPotentialFor(kind){
  const bundle = (kind === 'chunked')
    ? window.DATA['ep' + curEp + '_chunked']
    : window.DATA['ep' + curEp + '_n' + curN];
  if (!bundle) return null;
  if (kind === 'chunked')   return bundle.potential;
  if (kind === 'oneshot')   return bundle.oneshot && bundle.oneshot.potential;
  if (kind === 'human')     return bundle.human   && bundle.human.potential;
  return null;
}

function sumKindLabel(kind){
  return {oneshot: 'GPT one-shot', chunked: 'GPT chunked', human: 'Human wiki'}[kind] || kind;
}

function openSummaryModal(sid, kind){
  const overlay = document.getElementById('overlay');
  const modal = document.getElementById('modal');
  const pot = summaryPotentialFor(kind);
  if (!pot) {
    modal.innerHTML = '<button class="close" onclick="closeModal()">×</button>'
      + '<div class="loading">No potential-links data available for this summary.</div>';
    overlay.classList.add('show');
    return;
  }
  const self = pot.byId[sid];
  if (!self) {
    modal.innerHTML = '<button class="close" onclick="closeModal()">×</button>'
      + '<div class="loading">Sentence not found.</div>';
    overlay.classList.add('show');
    return;
  }

  const outAcc = [], outRej = [], inAcc = [], inRej = [];
  for (const l of pot.links){
    if (l[0] === sid) (l[2] ? outAcc : outRej).push(l);
    if (l[1] === sid) (l[2] ? inAcc : inRej).push(l);
  }

  function renderOne(l, dir){
    const otherId = dir === 'fwd' ? l[1] : l[0];
    const other = pot.byId[otherId];
    if (!other) return '';
    const label = dir === 'fwd' ? '→' : '←';
    const cls = l[2] ? 'ok' : 'no';
    const reason = l[3];
    return '<div class="lnk ' + cls + '">'
      + '<a href="#t' + other.t + '" onclick="closeModal()">' + label + 'T' + other.t + '</a>: '
      + esc(other.text)
      + (reason ? '<div class="reason">' + esc(reason) + '</div>' : '')
      + '</div>';
  }

  function section(title, acc, rej, dir){
    const renderList = (arr) => arr.length
      ? arr.map(l => renderOne(l, dir)).join('')
      : '<div class="empty">(none)</div>';
    return '<div class="section">'
      + '<h3>' + esc(title) + '</h3>'
      + '<div class="sub ok">Accepted (' + acc.length + ')</div>' + renderList(acc)
      + '<div class="sub no">Rejected (' + rej.length + ')</div>' + renderList(rej)
      + '</div>';
  }

  const total = outAcc.length + outRej.length + inAcc.length + inRej.length;
  const accepted = outAcc.length + inAcc.length;

  modal.innerHTML =
    '<button class="close" onclick="closeModal()">×</button>'
    + '<h2>' + esc(sumKindLabel(kind)) + ' · ' + esc(sid) + ' (aligned T' + self.t + ')</h2>'
    + '<div style="margin-bottom:10px;padding:6px 8px;background:#0f1830;border-radius:4px">' + esc(self.text) + '</div>'
    + '<div class="anchor">' + total + ' proposed links · ' + accepted + ' accepted · ' + (total - accepted) + ' rejected</div>'
    + '<div class="cols">'
    + section('Outgoing (this sentence → others)', outAcc, outRej, 'fwd')
    + section('Incoming (others → this sentence)', inAcc, inRej, 'back')
    + '</div>';
  overlay.classList.add('show');
}

document.addEventListener('click', (e) => {
  const ev = e.target.closest('.ev[data-eid]');
  if (ev) {
    e.preventDefault();
    openEventModal(ev.dataset.eid);
    return;
  }
  const sev = e.target.closest('[data-sid][data-kind]');
  if (sev) {
    e.preventDefault();
    openSummaryModal(sev.dataset.sid, sev.dataset.kind);
    return;
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeModal();
});

document.getElementById('search').addEventListener('input', (e) => {
  searchQuery = e.target.value;
  render();
});

renderEpSelect();
renderNSelect();
render();
</script>
</body>
</html>
"""


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    for ep, run, Ns in EPISODES:
        ep_num = ep[-1]
        print(f"=== {ep} ===", flush=True)

        with open(f"{REPO}/outputs/{run}/graph_v2_filtered_{ep}.json") as f:
            fg = json.load(f)

        print("  base…", flush=True)
        base = build_base(ep, run)
        write_js(os.path.join(DATA_DIR, f"ep{ep_num}_base.js"),
                 f"ep{ep_num}_base", base)
        print(f"    {base['n_turns']} turns, "
              f"{base['n_events']}e, {base['n_links']}l", flush=True)

        print("  potential links (pre-filter)…", flush=True)
        pot = build_potential(ep, run)
        write_js(os.path.join(DATA_DIR, f"ep{ep_num}_potential.js"),
                 f"ep{ep_num}_potential", pot)
        print(f"    {pot['n_proposed']} proposed, "
              f"{pot['n_accepted']} accepted "
              f"({pot['n_proposed'] - pot['n_accepted']} rejected)",
              flush=True)

        print("  chunked (full ep)…", flush=True)
        ch = build_chunked(ep, run, fg)
        if ch is None:
            print("    MISSING; skipping", flush=True)
            ch_stub = {"n_sents": 0, "n_links": 0, "by_turn": {}}
            write_js(os.path.join(DATA_DIR, f"ep{ep_num}_chunked.js"),
                     f"ep{ep_num}_chunked", ch_stub)
        else:
            write_js(os.path.join(DATA_DIR, f"ep{ep_num}_chunked.js"),
                     f"ep{ep_num}_chunked", ch)
            print(f"    {ch['n_sents']} sents · {ch['n_links']} links · "
                  f"anchored to {len(ch['by_turn'])} turns", flush=True)

        for N in Ns:
            print(f"  N={N}: oneshot…", flush=True, end=" ")
            a1 = f"{REPO}/outputs/{run}/a1"
            one = build_summary_at_n(
                f"{a1}/sg_structured_{ep}_n{N}.json",
                f"{a1}/sg_filtered_{ep}_n{N}.json",
                f"{a1}/sg_structured_{ep}_n{N}_reasons.json",
                fg, N)
            print(f"{one['n_sents']}s", flush=True, end=" · ")

            print("human…", flush=True, end=" ")
            hu = build_summary_at_n(
                f"{a1}/sg_structured_{ep}_human_n{N}.json",
                f"{a1}/sg_filtered_{ep}_human_n{N}.json",
                f"{a1}/sg_structured_{ep}_human_n{N}_reasons.json",
                fg, N)
            if hu is None:
                print("MISSING", flush=True)
                hu = {"n_sents": 0, "n_links": 0, "by_turn": {}, "potential": None}
            else:
                print(f"{hu['n_sents']}s", flush=True)

            bundle = {"N": N, "oneshot": one, "human": hu}
            write_js(os.path.join(DATA_DIR, f"ep{ep_num}_n{N}.js"),
                     f"ep{ep_num}_n{N}", bundle)

    html_path = os.path.join(OUT, "viz.html")
    with open(html_path, "w") as f:
        f.write(HTML_TEMPLATE)
    print(f"\nWrote: {html_path}")


if __name__ == "__main__":
    main()

import os
import json
import numpy as np
import requests
import hashlib
from shared import OPENAI_KEY, CACHE_DIR, FatalAPIError, _check_fatal_error

def _cache_key_emb(text):
    blob = json.dumps({"model": "text-embedding-3-small", "input": text}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()

def get_embedding(text):
    key = _cache_key_emb(text)
    path = os.path.join(CACHE_DIR, f"emb_{key}.json")
    if os.path.exists(path):
        return json.load(open(path))
        
    payload = {"model": "text-embedding-3-small", "input": text}
    for a in range(3):
        try:
            r = requests.post("https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                json=payload, timeout=60)
            res = r.json()
            _check_fatal_error(res, status_code=r.status_code)
            emb = res["data"][0]["embedding"]
            with open(path, "w") as f:
                json.dump(emb, f)
            return emb
        except Exception as e:
            if a < 2: continue
            raise FatalAPIError(f"Embedding failed: {e}")

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_turn_blocks(transcript, block_size=10):
    turns = transcript["TURNS"]
    blocks = []
    for i in range(0, len(turns), block_size):
        chunk = turns[i:i+block_size]
        text = "\n".join(f"{t['NAMES'][0]}: {' '.join(t['UTTERANCES'])}" for t in chunk)
        blocks.append({"start": i, "end": i + len(chunk), "text": text})
    return blocks

def segment_by_semantic_shift(transcript, threshold=0.6, block_size=10):
    blocks = get_turn_blocks(transcript, block_size)
    embeddings = [get_embedding(b["text"]) for b in blocks]
    
    boundaries = [0]
    for i in range(len(embeddings) - 1):
        sim = cosine_similarity(embeddings[i], embeddings[i+1])
        if sim < threshold:
            boundaries.append(blocks[i+1]["start"])
            
    boundaries.append(len(transcript["TURNS"]))
    return sorted(list(set(boundaries)))

def segment_by_speaker_density(transcript, window_size=15, min_speakers=2):
    turns = transcript["TURNS"]
    boundaries = [0]
    
    # We look for "DM Monologues" or scene-setting moments where only 1 speaker (DM) is talking for a while
    for i in range(0, len(turns), window_size):
        chunk = turns[i:i+window_size]
        if not chunk: continue
        speakers = set(t["NAMES"][0] for t in chunk)
        if len(speakers) < min_speakers:
            boundaries.append(i)
            
    boundaries.append(len(turns))
    return sorted(list(set(boundaries)))

def segment_combined(transcript, target_chunk_size=200):
    sem_bounds = set(segment_by_semantic_shift(transcript, threshold=0.65))
    spk_bounds = set(segment_by_speaker_density(transcript, window_size=20))
    
    # Combined boundaries favoring overlap
    all_bounds = sorted(list(sem_bounds.union(spk_bounds)))
    
    # Filter to prevent micro-chunks (enforce min chunk size ~150, max ~300)
    final_bounds = [0]
    for b in all_bounds:
        if b - final_bounds[-1] > 150:
            final_bounds.append(b)
            
    if len(transcript["TURNS"]) - final_bounds[-1] > 50:
        final_bounds.append(len(transcript["TURNS"]))
    else:
        final_bounds[-1] = len(transcript["TURNS"])
        
    return final_bounds

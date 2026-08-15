"""
Real-text bridge for the keyed ordering+selection watermark.

Everything proven so far assumed an "atom" is an exact opaque ID that either
survives a channel intact or does not. This module replaces that assumption
with real language and the one attack that actually threatens the scheme:

    take the bot's answer, run it through another LLM, "reword this".

Pipeline (the detector never sees the plan -- only the key + atom library):

  1. LIBRARY   per topic, an LLM emits ~30 distinct near-equal "atoms"
               (short tips). Embedded once on CPU (MiniLM). Each atom gets a
               stable string id "topic#idx" -- the key-independent identity the
               PRF keys on. This is the shared atom universe.

  2. ENCODE    watermark picks WHICH k of a pool of n library atoms appear
               (selection channel, select_atoms) and in WHICH order
               (ordering channel, encode_pairwise), keyed by (secret key, user
               codeword). An LLM then writes a natural answer expressing exactly
               those k points in that order (plan-then-write). The watermark
               lives in content decisions, not tokens, so it survives rewrites
               iff the *meaning* of each point survives.

  3. ATTACK    a second LLM call rewrites the answer: verbatim / light / heavy
               paraphrase / heavy+reorder (the last kills ordering on purpose).

  4. DECODE    from leaked text alone: split into units, embed, nearest-neighbor
               each to the library (cosine >= threshold, else reject), recover a
               set+order of atom ids, then run the EXISTING detect_selection /
               detect_pairwise on them. Canonicalization noise (paraphrase lands
               ~0.65-0.74, distinct atoms ~0.40-0.47) is the real, measured cost
               the ID simulation never paid.

Measured honestly: canonicalizer recall/precision vs threshold, and per-channel
+ fused detection z of the true user vs 99 synthetic innocents, before and after
paraphrase. API calls scale with messages, not users -- innocents are random
codewords scored over the same recovered votes in numpy.
"""

import os
import re
import json
import time
import math
import hashlib
import threading
import urllib.request
import urllib.error
import numpy as np

from . import ordering as oc
from . import selection as sc

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))          # .../src/colophon
ROOT = os.path.dirname(os.path.dirname(HERE))              # repo root (src/colophon -> src -> root)
CACHE_DIR = os.path.join(ROOT, "realtext_cache")           # git-ignored LLM/embedding cache
os.makedirs(CACHE_DIR, exist_ok=True)

L = 64                      # codeword length (matches the ID experiments)
N_USERS = 100
POOL_N, POOL_K = 14, 7      # 2x candidate surplus per the surplus-curve design
LIB_SIZE = 30               # atoms per topic
EMB_MODEL = "all-MiniLM-L6-v2"

TOPICS = {
    "sleep":  "how to sleep better and improve sleep quality",
    "energy": "how to lower a household's electricity and energy bills",
    "focus":  "how to improve focus and concentration while studying or working",
}

def _load_env():
    path = os.path.join(ROOT, ".env")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

_load_env()
OR_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OR_BASE = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OR_MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-oss-20b:nitro")


# ----------------------------------------------------------------------
# LLM client (OpenRouter chat completions) with a persistent disk cache
# ----------------------------------------------------------------------

_gen_cache_path = os.path.join(CACHE_DIR, "gen_cache.json")
_gen_cache = json.load(open(_gen_cache_path)) if os.path.exists(_gen_cache_path) else {}
_gen_lock = threading.Lock()
_api_calls = [0]

def _cache_key(system, user, max_tokens, temperature, tag, model):
    h = hashlib.sha256(
        f"{model}\x1f{tag}\x1f{temperature}\x1f{max_tokens}\x1f{system}\x1f{user}".encode()
    ).hexdigest()
    return h

def llm(user, system="You are a concise, helpful assistant.",
        max_tokens=600, temperature=0.4, tag="gen", model=None, reasoning_effort="low"):
    model = model or OR_MODEL
    key = _cache_key(system, user, max_tokens, temperature, tag, model)
    if key in _gen_cache:
        return _gen_cache[key]
    payload = {
        "model": model,
        "messages": ([{"role": "system", "content": system}] if system else [])
                    + [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    data = json.dumps(payload).encode()
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                OR_BASE.rstrip("/") + "/chat/completions", data=data,
                headers={"Authorization": f"Bearer {OR_KEY}",
                         "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                obj = json.loads(r.read())
            content = obj["choices"][0]["message"]["content"] or ""
            content = content.strip()
            if content:
                _api_calls[0] += 1
                with _gen_lock:
                    _gen_cache[key] = content
                    tmp = _gen_cache_path + f".tmp.{os.getpid()}"
                    with open(tmp, "w") as fh:
                        json.dump(_gen_cache, fh)
                    os.replace(tmp, _gen_cache_path)   # atomic; safe under concurrency
                return content
            last = "empty content"
        except (urllib.error.HTTPError, urllib.error.URLError, KeyError, TimeoutError) as e:
            last = repr(e)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM failed after retries: {last}")


# ----------------------------------------------------------------------
# Embedder (MiniLM, CPU) -- lazy singleton
# ----------------------------------------------------------------------

_embedders = {}

def get_embedder(name=EMB_MODEL):
    if name not in _embedders:
        from sentence_transformers import SentenceTransformer
        _embedders[name] = SentenceTransformer(name, device="cpu")
    return _embedders[name]

def embedder():
    return get_embedder(EMB_MODEL)

def embed_with(name, texts):
    m = get_embedder(name)
    if not texts:
        return np.zeros((0, m.get_sentence_embedding_dimension()), dtype=np.float32)
    return np.asarray(
        m.encode(list(texts), normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32)

def embed(texts):
    return embed_with(EMB_MODEL, texts)


# ----------------------------------------------------------------------
# Atom library (cached to disk)
# ----------------------------------------------------------------------

def _clean_line(s):
    s = s.strip()
    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", s)   # strip bullet / numbering
    s = re.sub(r"^\s*(?:tip|point)\s*\d*\s*[:.-]\s*", "", s, flags=re.I)
    return s.strip()

def build_library(topic_key, topic_desc):
    prompt = (
        f"Generate {LIB_SIZE + 10} distinct, concrete, practical tips about "
        f"{topic_desc}. Each tip must be a single standalone sentence of 8-16 "
        f"words, specific and non-overlapping. No numbering, no preamble, no "
        f"extra commentary. Output exactly one tip per line."
    )
    raw = llm(prompt, system="You are an expert writing a tip sheet.",
              max_tokens=900, temperature=0.6, tag=f"lib:{topic_key}")
    lines = [_clean_line(x) for x in raw.splitlines()]
    lines = [x for x in lines if len(x.split()) >= 5]
    # dedup near-duplicates by embedding so library atoms are genuinely distinct
    E = embed(lines)
    kept, kept_E = [], []
    for i, (t, e) in enumerate(zip(lines, E)):
        if kept and max(float(e @ ke) for ke in kept_E) > 0.82:
            continue
        kept.append(t)
        kept_E.append(e)
        if len(kept) >= LIB_SIZE:
            break
    return kept

def get_libraries():
    path = os.path.join(CACHE_DIR, "library.json")
    if os.path.exists(path):
        libs = json.load(open(path))
    else:
        libs = {tk: build_library(tk, td) for tk, td in TOPICS.items()}
        json.dump(libs, open(path, "w"), indent=1)
    # attach ids and embeddings
    atom_text, atom_ids_by_topic = {}, {}
    for tk, atoms in libs.items():
        ids = []
        for i, txt in enumerate(atoms):
            aid = f"{tk}#{i}"
            atom_text[aid] = txt
            ids.append(aid)
        atom_ids_by_topic[tk] = ids
    all_ids = [aid for tk in libs for aid in atom_ids_by_topic[tk]]
    all_emb = embed([atom_text[a] for a in all_ids])
    return libs, atom_text, atom_ids_by_topic, all_ids, all_emb


# ----------------------------------------------------------------------
# Encode: watermarked plan-then-write, and unwatermarked control
# ----------------------------------------------------------------------

def render_watermarked(topic_desc, ordered_texts):
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(ordered_texts))
    prompt = (
        f"A user asks for advice about {topic_desc}.\n"
        f"Write a short, natural, friendly answer that covers EXACTLY the "
        f"following points, in EXACTLY this order, rephrasing each in your own "
        f"words. Cover every point; do not add any new points; keep them in "
        f"order. Use a brief bulleted list, one bullet per point.\n\n{numbered}"
    )
    return llm(prompt, system="You are a helpful assistant giving practical advice.",
               max_tokens=700, temperature=0.5,
               tag="render:" + hashlib.sha256(numbered.encode()).hexdigest()[:12])

def render_natural(topic_desc, seed):
    prompt = (f"A user asks for advice about {topic_desc}. Write a short, natural, "
              f"friendly answer with a few practical tips as a brief bulleted list.")
    return llm(prompt, system="You are a helpful assistant giving practical advice.",
               max_tokens=700, temperature=0.8, tag=f"natural:{seed}")

def watermark_message(topic_key, topic_desc, atom_ids_by_topic, atom_text, cw, rng):
    pool = list(rng.choice(atom_ids_by_topic[topic_key], size=POOL_N, replace=False))
    chosen = sc.select_atoms(oc.KEY, pool, POOL_K, cw)
    ordered, _, _ = oc.encode_pairwise(oc.KEY, chosen, cw)
    text = render_watermarked(topic_desc, [atom_text[a] for a in ordered])
    return {"pool": pool, "chosen": chosen, "ordered": ordered, "text": text}


# ----------------------------------------------------------------------
# Attack: paraphrase the leaked text
# ----------------------------------------------------------------------

ATTACKS = {
    "verbatim": None,
    "light":   ("Lightly copy-edit the text below for grammar and flow. Keep the "
                "wording and order essentially the same. Return only the edited text.\n\n"),
    "heavy":   ("Rewrite the text below completely in your own words, as a different "
                "assistant would phrase it. Preserve ALL information and the order of "
                "points. Do not add or drop any point. Return only the rewritten text.\n\n"),
    "heavy_reorder": ("Rewrite the text below completely in your own words and feel free "
                "to present the points in a DIFFERENT order. Preserve all information; do "
                "not add or drop points. Return only the rewritten text.\n\n"),
}

def attack_text(text, mode):
    if ATTACKS[mode] is None:
        return text
    return llm(ATTACKS[mode] + text, system="You are a rewriting engine.",
               max_tokens=800, temperature=0.7,
               tag=f"atk:{mode}:" + hashlib.sha256(text.encode()).hexdigest()[:12])


# ----------------------------------------------------------------------
# Decode: recover atom ids from leaked text
# ----------------------------------------------------------------------

def split_units(text):
    units = []
    for line in text.splitlines():
        line = _clean_line(line)
        # further split long lines into sentences
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = s.strip()
            if len(s.split()) >= 4:
                units.append(s)
    return units

def decode_text(text, all_ids, all_emb, threshold):
    """Return ordered list of unique recovered atom ids (by first appearance)."""
    units = split_units(text)
    if not units:
        return []
    U = embed(units)
    sims = U @ all_emb.T                 # (units, atoms)
    best = sims.argmax(axis=1)
    bestsim = sims[np.arange(len(units)), best]
    ordered, seen = [], set()
    for u in range(len(units)):
        if bestsim[u] >= threshold:
            aid = all_ids[best[u]]
            if aid not in seen:
                seen.add(aid)
                ordered.append(aid)
    return ordered


# ----------------------------------------------------------------------
# Fidelity metrics
# ----------------------------------------------------------------------

def kendall_order(true_ids, rec_ids):
    """Order agreement on the atoms recovered AND truly included (in [-1,1])."""
    common = [a for a in rec_ids if a in set(true_ids)]
    if len(common) < 2:
        return None
    truepos = {a: i for i, a in enumerate(true_ids)}
    conc = disc = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            s = np.sign(truepos[a] - truepos[b])   # true relative order
            r = np.sign(i - j)                      # recovered relative order
            if s == r:
                conc += 1
            else:
                disc += 1
    n = conc + disc
    return (conc - disc) / n if n else None

def fidelity(true_ordered, rec_ordered):
    tset, rset = set(true_ordered), set(rec_ordered)
    recall = len(tset & rset) / len(tset) if tset else 0.0
    precision = len(tset & rset) / len(rset) if rset else 0.0
    return recall, precision, kendall_order(true_ordered, rec_ordered)


# ----------------------------------------------------------------------
# Fingerprint scoring reusing the existing channel detectors
# ----------------------------------------------------------------------

def channel_scores(codes, sessions_ids):
    """sessions_ids: list of recovered ordered id-lists (one per message).
    Returns per-user z for ordering, selection, and fused (max), plus vote counts."""
    B1, V1 = oc.session_votes(oc.KEY, sessions_ids, L)          # ordering pairs
    b2, v2 = [], []
    for ids in sessions_ids:
        b, v = sc.selection_votes(oc.KEY, ids, L)
        b2.append(b); v2.append(v)
    B2 = np.concatenate(b2) if b2 else np.array([], dtype=int)
    V2 = np.concatenate(v2) if v2 else np.array([], dtype=int)
    out = []
    for BIT, VOTE in ((B1, V1), (B2, V2)):
        tot = len(BIT)
        if tot == 0:
            out.append((np.zeros(len(codes)), 0))
            continue
        scores = (codes[:, BIT] == VOTE).sum(axis=1)
        z = (scores - tot / 2) / math.sqrt(tot / 4)
        out.append((z, tot))
    (z1, t1), (z2, t2) = out
    return {"ordering": (z1, t1), "selection": (z2, t2),
            "fused": (np.maximum(z1, z2), t1 + t2)}

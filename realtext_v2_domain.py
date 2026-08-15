"""
Multi-domain + held-out-attacker generalization.

Two critiques of the real-data result so far:
  (1) single content domain -- everything was the LifeProTips money/cooking/
      career/health cluster, so the "distinct pool" story could be an artifact
      of that one topic mix;
  (2) self-adjacency -- the attacker (llama-70b) and the local T5 paraphraser
      were the same families we tuned/calibrated against, so recall could be
      flattered by a familiar rewriter.

This script rebuilds a SECOND content domain from the SAME real corpus
(Reddit r/LifeProTips) but over completely different seed topics --
studying/learning, fitness/exercise, travel planning, gardening -- via the
existing k-center distinct-pool builder (this is our DIVERSE system, the one we
argue for). It then generates the standard 12-message watermarked session and
attacks it with a HELD-OUT attacker never used to build or calibrate anything:
OpenAI gpt-4o-mini, over [verbatim, heavy, aggr, aggr+reorder]. Detection is
bge-base canonicalization + the GUARD fusion of the ordering and selection
channels at a null-calibrated match threshold.

Question: does the same qualitative picture survive a new domain AND an unseen
attacker -- verbatim/heavy/aggr traced with margin, aggr+reorder borderline (it
deliberately destroys the ordering channel, leaving selection to carry it), and
zero false accusations against 100 innocent codewords over many null sessions?
"""

# ---- CRITICAL cache safety ---------------------------------------------------
import os, json
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_AGENT.json')
_shared = dict()
for _p in ('gen_cache.json', 'gen_cache_diverse.json'):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        _shared.update(json.load(open(_fp)))
rb._gen_cache = _shared
# -----------------------------------------------------------------------------

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from realtext_bridge import watermark_message, render_natural, N_USERS, L
from realtext_attack_sweep import run_attack, Z_TH, P_HEAVY, P_AGGR, P_AGGR_REORDER
from realtext_improve import decode_conf, detector_z
import realtext_v2_diverse as v2d
from realtext_v2_diverse import build_corpus, build_kcenter_library, make_lib_objects, \
    mean_within_topic_cosine

EMB = "BAAI/bge-base-en-v1.5"
M_MSGS = 12
U_STAR = 0
N_NULL = 6                    # null sessions x 100 innocent codewords each
HELD_OUT_ATTACKER = "openai/gpt-4o-mini"     # never used to build/calibrate

# ---- SECOND content domain: different LifeProTips seed topics ----------------
NEW_SEEDS = {
    "study":   "studying, learning, and effective note-taking",
    "fitness": "fitness, exercise, and physical training",
    "travel":  "travel planning, trips, and vacations",
    "garden":  "gardening, plants, and yard work",
}
TOPIC_KEYS = list(NEW_SEEDS)

# ---- held-out attack ladder (label, model, prompt, rounds) -------------------
LADDER = ["verbatim", "heavy", "aggr", "aggr+reorder"]
ATTACKS = {
    "verbatim":     (None,              None,           0),
    "heavy":        (HELD_OUT_ATTACKER, P_HEAVY,        1),
    "aggr":         (HELD_OUT_ATTACKER, P_AGGR,         1),
    "aggr+reorder": (HELD_OUT_ATTACKER, P_AGGR_REORDER, 1),
}


# ----------------------------------------------------------------------
# GUARD fusion of the two channels (task-specified)
# ----------------------------------------------------------------------

def guard_fuse(z):
    """z is detector_z output: {'ordering':(zo,no),'selection':(zs,ns),...}.
    Returns the per-user GUARD-fused z array (weighted-sqrt combination floored
    by each single channel, so it never underperforms either channel alone)."""
    zo, no = z["ordering"]
    zs, ns = z["selection"]
    if no and ns:
        comb = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        return np.maximum(np.maximum(comb, zo), zs)
    return zo if no else zs


# ----------------------------------------------------------------------
# Session + nulls in the NEW domain
# ----------------------------------------------------------------------

def build_session(atom_text, ids_by_topic):
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)
    msgs = []
    for m in range(M_MSGS):
        tk = TOPIC_KEYS[m % 4]
        msgs.append(watermark_message(tk, NEW_SEEDS[tk], ids_by_topic, atom_text, cw, rng))
    return codes, msgs


def null_texts(k=N_NULL):
    return [[render_natural(NEW_SEEDS[TOPIC_KEYS[(s + m) % 4]], seed=9000 + s * 30 + m)
             for m in range(M_MSGS)] for s in range(k)]


# ----------------------------------------------------------------------
# Null-calibrated decode threshold (keep null GUARD std <= cap)
# ----------------------------------------------------------------------

def calibrate_threshold(all_ids, lib_emb, codes, nulls, grid, cap=1.15):
    def null_guard_std(g):
        nz = np.concatenate([
            guard_fuse(detector_z(
                codes, [decode_conf(EMB, t, all_ids, lib_emb, g) for t in s],
                weighted=False))
            for s in nulls])
        return float(nz.std())
    best_th, best_std = float(grid[-1]), 1e9
    for g in grid:
        std = null_guard_std(float(g))
        if std < best_std:
            best_std, best_th = std, float(g)
        if std <= cap:
            print(f"  null-calibrated threshold = {float(g):.3f} "
                  f"(null guard std {std:.2f} <= cap {cap})")
            return float(g)
    print(f"  no threshold under cap; using min-std threshold = {best_th:.3f} "
          f"(null guard std {best_std:.2f})")
    return best_th


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    print("=" * 74)
    print("SECOND DOMAIN (study/fitness/travel/garden) + HELD-OUT attacker gpt-4o-mini")
    print("=" * 74)

    print("building streamed corpus (cached) ...")
    titles, emb = build_corpus()
    print(f"  corpus: {len(titles)} clean real tips, emb {emb.shape}")

    # k-center distinct-pool library over the NEW seed topics (our DIVERSE system)
    v2d.SEEDS = NEW_SEEDS            # monkeypatch so build_kcenter_library uses new seeds
    print("building k-center distinct-pool library over NEW seeds ...")
    lib = build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(lib)
    mean_cos, per_topic_cos = mean_within_topic_cosine(lib, atom_text, ids_by_topic)
    print(f"  library: {len(all_ids)} real tips across {len(lib)} NEW topics")
    print(f"  mean within-topic pairwise cosine = {mean_cos:.3f}  "
          f"({', '.join(f'{k}:{v:.3f}' for k, v in per_topic_cos.items())})")

    codes, msgs = build_session(atom_text, ids_by_topic)
    true_sets = [set(r["ordered"]) for r in msgs]
    print(f"  watermarked session ready ({M_MSGS} msgs)  api so far={rb._api_calls[0]}")

    print(f"attacking with HELD-OUT attacker {HELD_OUT_ATTACKER} ...")
    att = {}
    for lab in LADDER:
        att[lab] = [run_attack(r["text"], *ATTACKS[lab]) for r in msgs]
        print(f"    attacked: {lab:14s} (api so far {rb._api_calls[0]})")

    print(f"generating {N_NULL} null sessions in NEW domain ...")
    nulls = null_texts(N_NULL)
    print(f"  nulls ready  api so far={rb._api_calls[0]}")

    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    th = calibrate_threshold(all_ids, lib_emb, codes, nulls, grid)

    def dec(texts):
        return [decode_conf(EMB, t, all_ids, lib_emb, th) for t in texts]

    print("=" * 74)
    print("HELD-OUT ATTACKER on NEW DOMAIN (true user vs 99 innocents, GUARD fusion)")
    print("=" * 74)
    rows = {}
    for lab in LADDER:
        d = dec(att[lab])
        recall = float(np.mean([len({a for a, _ in dm} & ts) / len(ts)
                                for dm, ts in zip(d, true_sets)]))
        z = detector_z(codes, d, weighted=True)
        g = guard_fuse(z)
        zt = float(g[U_STAR])
        innoc = float(np.delete(g, U_STAR).max())
        rows[lab] = dict(recall=recall, z=zt, innoc=innoc,
                         zo=float(z["ordering"][0][U_STAR]), no=int(z["ordering"][1]),
                         zs=float(z["selection"][0][U_STAR]), ns=int(z["selection"][1]))
        acc = "ACCUSE" if zt > Z_TH else "------"
        print(f"  {lab:14s} recall={recall:.2f}  guard-z={zt:5.2f} "
              f"(ord {rows[lab]['zo']:4.1f}/sel {rows[lab]['zs']:4.1f}; "
              f"innoc {innoc:4.1f}) [{acc}]")

    # null: guard fusion, confidence-weighted, over all innocent codewords
    nz = np.concatenate([guard_fuse(detector_z(codes, dec(s), weighted=True))
                         for s in nulls])
    null_std = float(nz.std())
    null_mean = float(nz.mean())
    null_max = float(nz.max())
    false_acc = int((nz > Z_TH).sum())
    n_innoc_scores = int(nz.size)
    print(f"  null: guard mean={null_mean:+.2f} std={null_std:.2f}  "
          f"max-over-users={null_max:.1f}  "
          f"false accusations={false_acc}/{n_innoc_scores}")

    out = dict(domain="study/fitness/travel/garden (real LifeProTips)",
               attacker=HELD_OUT_ATTACKER, threshold=th,
               mean_within_topic_cosine=mean_cos, per_topic_cos=per_topic_cos,
               rows=rows, null_mean=null_mean, null_std=null_std, null_max=null_max,
               false_accusations=false_acc, n_innocent_scores=n_innoc_scores,
               api_calls=rb._api_calls[0])
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "domain_results.json"), "w"), indent=1)
    _figure(rows, null_std, false_acc, mean_cos, th)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return out


def _figure(rows, null_std, false_acc, mean_cos, th):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2))
    x = np.arange(len(LADDER))
    a = ax[0]
    a.bar(x, [rows[l]["z"] for l in LADDER], color="#0a7", label="true-user guard z")
    a.plot(x, [rows[l]["innoc"] for l in LADDER], "k:", lw=1, label="worst innocent")
    a.axhline(Z_TH, color="#c33", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=20, ha="right", fontsize=8)
    a.set_ylabel("guard-fused z (confidence-weighted)")
    a.set_title(f"NEW domain + held-out gpt-4o-mini\n(bge-base, th={th:.2f}, "
                f"pool cos {mean_cos:.2f})")
    a.legend(fontsize=8)
    b = ax[1]
    b.plot(x, [rows[l]["recall"] for l in LADDER], "o-", color="#59f",
           label="atom recall")
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=20, ha="right", fontsize=8)
    b.set_ylim(0, 1.05); b.set_ylabel("atom recall")
    b.set_title(f"Canonicalizer recall\n(null guard std {null_std:.2f}, "
                f"false accusations {false_acc})")
    b.legend(fontsize=8)
    fig.suptitle("Generalization: second real domain, unseen attacker", y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v2_domain.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


if __name__ == "__main__":
    main()

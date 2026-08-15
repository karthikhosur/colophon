"""
Detector/coding upgrades for the real-text traitor-tracing watermark, measured
independently and combined against the current best baseline (bge-base embedder +
confidence-weighted position-collapse detector, 12 messages, accuse line z=4.45).

Two upgrades:

(1) ADAPTIVE CHANNEL FUSION.  Baseline fuses the ordering and selection channels
    with fused = max(z_ordering, z_selection).  Max leaves signal on the table
    whenever BOTH channels are alive (it reports only the larger).  We replace it
    with an inverse-variance / SNR combination of the two per-user z's.  The
    channels use disjoint PRF namespaces, so under H0 z_o and z_s are independent
    N(0,1); therefore

        z_ivw = ( sqrt(n_o)*z_o + sqrt(n_s)*z_s ) / sqrt(n_o + n_s)

    (weights = effective vote count of each channel) is exactly N(0,1) under the
    null -- a Stouffer / inverse-variance meta-analytic combination.  To also
    "gracefully ignore a dead channel" (e.g. a reorder attack scrambles ordering
    but leaves many pair votes, so z_ivw would dilute the live channel), we use
    the GUARDED form

        z_adaptive = max( z_ivw, z_o, z_s )

    which is >= max(z_o, z_s) always (so never worse than baseline) and collapses
    to the live channel when the other is noise.  Its null is the max of three
    jointly-Gaussian N(0,1) variates -> sub-N(0,1) (std ~0.8, like baseline max),
    so it never inflates false accusations.  Both z_ivw and z_adaptive are
    reported; z_ivw's null std ~1.0 documents the exact-N(0,1) calibration.

(2) INNER REPETITION CODE (R=3).  Each logical codeword bit gets R=3 physical
    copies: the physical codeword is the tiled repetition of an L_log = L//R = 21
    bit logical codeword, so each atom's / pair's PRF position j in [0,L) carries
    logical bit (j % L_log).  Encoding is unchanged (it just uses a repetition
    codeword).  The detector pools the position-collapse net evidence across the R
    physical copies of each logical bit (soft / weighted majority) and scores the
    L_log-bit logical codewords.  This pools sparse per-atom evidence into fewer,
    more reliable bits -- the classic capacity-for-robustness trade: it helps when
    recall is low (heavy attacks) and costs a little when recall is high (there,
    64 reliable physical bits beat 21 logical ones).  Pooling keeps the detector
    exactly N(0,1) under H0 because logical codewords are independent fair coins.

Four variants, measured apples-to-apples in ONE script, on the synthetic 90-atom
library AND the real LifeProTips library, 12 messages, ladder
[verbatim, heavy-70b, aggr-70b, aggr-70b+reorder, aggr-70b x2, inject]:

    V1 baseline          : random L-bit codes,  fusion=max,      R=1
    V2 adaptive-only      : random L-bit codes,  fusion=guard,    R=1
    V3 repcode-only       : repetition codes,    fusion=max,      R=3
    V4 both               : repetition codes,    fusion=guard,    R=3

V1/V2 reuse the existing cached attack ladder (same texts).  V3/V4 re-encode with
repetition codewords (new watermark texts -> new run_attack calls, cached to an
agent-private file).  All decoding reuses realtext_improve.decode_conf; all vote
extraction reuses realtext_improve._ord_votes / _sel_votes.
"""

import os
import sys
import json
import math
import numpy as np

# ---- cache safety (agent-private write file, shared read cache) --------------
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_fusion.json")
_shared = os.path.join(rb.CACHE_DIR, "gen_cache.json")
_cache = json.load(open(_shared)) if os.path.exists(_shared) else {}
if os.path.exists(rb._gen_cache_path):
    _cache.update(json.load(open(rb._gen_cache_path)))
rb._gen_cache = _cache

from realtext_bridge import (
    watermark_message, get_libraries, render_natural, embed_with, N_USERS, L, TOPICS,
)
from realtext_attack_sweep import (
    build_watermarked, run_attack, ATTACK_LADDER, Z_TH, null_sessions as synth_nulls,
)
from realtext_improve import decode_conf, _ord_votes, _sel_votes
from realtext_realdata import build_lpt_library, SEEDS, EMB

LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
LABEL_SHORT = {"aggr-70b+reorder+inject": "inject"}
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}

R = 3
L_LOG = L // R                       # 64 // 3 = 21 logical bits
Z_TH = float(Z_TH)                   # 4.45
TH = {"synthetic": 0.725, "real": 0.45}   # previously calibrated match thresholds
RESULTS_JSON = os.path.join(rb.HERE, "realtext_v2_fusion_results.json")


# ---------------------------------------------------------------------------
# Generalized confidence-weighted position-collapse detector with rep-code pooling
# ---------------------------------------------------------------------------

def _wz_logical(codes_log, votes, L_phys, L_log):
    """Position-collapse z, pooling physical net evidence across the R copies of
    each logical bit.  L_log == L_phys reproduces the baseline detector exactly.
    E[z]=0, Var[z]=1 under H0 for any weights (logical bits are fair coins)."""
    if not votes:
        return np.zeros(len(codes_log)), 0
    net = np.zeros(L_phys)
    for bit, v, w in votes:
        net[bit] += w * (2 * v - 1)
    if L_log == L_phys:
        net_log = net
    else:
        net_log = np.zeros(L_log)
        np.add.at(net_log, np.arange(L_phys) % L_log, net)
    J = np.where(np.abs(net_log) > 1e-9)[0]
    if len(J) == 0:
        return np.zeros(len(codes_log)), 0
    Y = (net_log[J] > 0).astype(int)
    W = np.abs(net_log[J])
    agree = (codes_log[:, J] == Y).astype(float)
    A = agree @ W
    num = 2 * A - W.sum()
    den = math.sqrt((W ** 2).sum())
    return num / den, len(J)


def channels(codes_log, session, L_log, weighted=True):
    zo, no = _wz_logical(codes_log, _ord_votes(session, weighted), L, L_log)
    zs, ns = _wz_logical(codes_log, _sel_votes(session, weighted), L, L_log)
    return zo, no, zs, ns


def fuse(zo, no, zs, ns, mode):
    if mode == "max":
        return np.maximum(zo, zs)
    d = math.sqrt(no + ns)                      # = sqrt(w_o^2 + w_s^2), w=sqrt(n)
    if d == 0:
        return np.maximum(zo, zs)
    ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / d
    if mode == "ivw":
        return ivw
    if mode == "guard":                          # adaptive: never below either channel
        return np.maximum(np.maximum(ivw, zo), zs)
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Session building
# ---------------------------------------------------------------------------

def build_session(atom_text, ids_by_topic, topics, desc_map, cw, seed=7):
    rng = np.random.default_rng(seed)
    msgs = []
    for m in range(12):
        tk = topics[m % len(topics)]
        msgs.append(watermark_message(tk, desc_map[tk], ids_by_topic, atom_text, cw, rng))
    return msgs


def attack_sessions(msgs):
    return {lab: [run_attack(mm["text"], *ATT_BY_LABEL[lab][1:]) for mm in msgs]
            for lab in LADDER}


def decode_sessions(att, all_ids, lib_emb, th):
    return {lab: [decode_conf(EMB, t, all_ids, lib_emb, th) for t in att[lab]]
            for lab in LADDER}


def recall_of(dec, true_sets):
    return float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                          for d, ts in zip(dec, true_sets)]))


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_synthetic():
    libs, atom_text, ids_by_topic, all_ids, _ = get_libraries()
    lib_emb = embed_with(EMB, [atom_text[a] for a in all_ids])
    nulls = synth_nulls(10)
    return dict(name="synthetic", atom_text=atom_text, ids_by_topic=ids_by_topic,
                all_ids=all_ids, lib_emb=lib_emb, topics=list(TOPICS),
                desc_map=TOPICS, nulls=nulls, th=TH["synthetic"])


def load_real():
    lib = build_lpt_library()
    atom_text, ids_by_topic = {}, {}
    for tk, tips in lib.items():
        ids = []
        for i, t in enumerate(tips):
            aid = f"{tk}#{i}"
            atom_text[aid] = t
            ids.append(aid)
        ids_by_topic[tk] = ids
    all_ids = [a for tk in lib for a in ids_by_topic[tk]]
    lib_emb = embed_with(EMB, [atom_text[a] for a in all_ids])
    topics = list(SEEDS)
    nulls = [[render_natural(SEEDS[topics[(s + m) % len(topics)]], seed=9000 + s * 30 + m)
              for m in range(12)] for s in range(8)]
    return dict(name="real", atom_text=atom_text, ids_by_topic=ids_by_topic,
                all_ids=all_ids, lib_emb=lib_emb, topics=list(SEEDS),
                desc_map=SEEDS, nulls=nulls, th=TH["real"])


# ---------------------------------------------------------------------------
# Null calibration: fused std + false accusations for a set of fusion modes
# ---------------------------------------------------------------------------

def null_stats(ds, codes_log, L_log, modes):
    per_mode = {m: [] for m in modes}
    for sess in ds["nulls"]:
        dec = [decode_conf(EMB, t, ds["all_ids"], ds["lib_emb"], ds["th"]) for t in sess]
        zo, no, zs, ns = channels(codes_log, dec, L_log, weighted=True)
        for m in modes:
            per_mode[m].append(fuse(zo, no, zs, ns, m))
    out = {}
    for m in modes:
        arr = np.concatenate(per_mode[m])
        out[m] = dict(std=float(arr.std()), maxz=float(arr.max()),
                      false_acc=int((arr > Z_TH).sum()))
    return out


# ---------------------------------------------------------------------------
# Run one dataset
# ---------------------------------------------------------------------------

def run_dataset(ds, RES):
    name = ds["name"]
    print("=" * 78)
    print(f"DATASET: {name}   (match threshold={ds['th']}, {N_USERS} users, 12 msgs)")
    print("=" * 78)

    codes64 = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    codes21 = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L_LOG))
    u = 0
    cw_A = list(codes64[u])
    cw_B = list(np.tile(codes21[u], R + 1)[:L])       # tiled repetition codeword

    # ---- session A (random codeword) : reuse cached attacks --------------
    calls0 = rb._api_calls[0]
    msgsA = build_session(ds["atom_text"], ds["ids_by_topic"], ds["topics"],
                          ds["desc_map"], cw_A)
    attA = attack_sessions(msgsA)
    print(f"  session-A attacks: {rb._api_calls[0] - calls0} uncached calls (want 0)")
    decA = decode_sessions(attA, ds["all_ids"], ds["lib_emb"], ds["th"])
    trueA = [set(mm["ordered"]) for mm in msgsA]

    # ---- session B (repetition codeword) : new attacks -------------------
    calls1 = rb._api_calls[0]
    msgsB = build_session(ds["atom_text"], ds["ids_by_topic"], ds["topics"],
                          ds["desc_map"], cw_B)
    attB = attack_sessions(msgsB)
    print(f"  session-B (rep R={R}) attacks: {rb._api_calls[0] - calls1} uncached calls")
    decB = decode_sessions(attB, ds["all_ids"], ds["lib_emb"], ds["th"])
    trueB = [set(mm["ordered"]) for mm in msgsB]

    # ---- per-attack z for the four variants ------------------------------
    rows = {}
    print(f"\n  {'attack':22s} {'rec_A':>5s} {'z_o':>5s} {'z_s':>5s} | "
          f"{'V1max':>6s} {'V2adpt':>6s} {'ivw':>5s} | {'rec_B':>5s} "
          f"{'V3rep':>6s} {'V4both':>6s}")
    for lab in LADDER:
        zoA, noA, zsA, nsA = channels(codes64, decA[lab], L, weighted=True)
        v1 = float(fuse(zoA, noA, zsA, nsA, "max")[u])
        v2 = float(fuse(zoA, noA, zsA, nsA, "guard")[u])
        ivw = float(fuse(zoA, noA, zsA, nsA, "ivw")[u])
        recA = recall_of(decA[lab], trueA)

        zoB, noB, zsB, nsB = channels(codes21, decB[lab], L_LOG, weighted=True)
        v3 = float(fuse(zoB, noB, zsB, nsB, "max")[u])
        v4 = float(fuse(zoB, noB, zsB, nsB, "guard")[u])
        recB = recall_of(decB[lab], trueB)

        short = LABEL_SHORT.get(lab, lab)
        rows[short] = dict(
            recall_A=recA, z_o_A=float(zoA[u]), z_s_A=float(zsA[u]),
            n_o_A=int(noA), n_s_A=int(nsA),
            baseline_max=v1, adaptive_guard=v2, adaptive_ivw=ivw,
            recall_B=recB, z_o_B=float(zoB[u]), z_s_B=float(zsB[u]),
            n_o_B=int(noB), n_s_B=int(nsB),
            rep_max=v3, both_guard=v4)
        print(f"  {short:22s} {recA:5.2f} {zoA[u]:5.1f} {zsA[u]:5.1f} | "
              f"{v1:6.2f} {v2:6.2f} {ivw:5.2f} | {recB:5.2f} {v3:6.2f} {v4:6.2f}")

    # ---- null calibration ------------------------------------------------
    print("\n  null calibration (unwatermarked sessions):")
    null_phys = null_stats(ds, codes64, L, ["max", "ivw", "guard"])
    null_log = null_stats(ds, codes21, L_LOG, ["max", "guard"])
    for tag, d in (("phys max (V1 baseline) ", null_phys["max"]),
                   ("phys ivw (pure N(0,1)) ", null_phys["ivw"]),
                   ("phys guard (V2 adaptive)", null_phys["guard"]),
                   ("log  max (V3 repcode)  ", null_log["max"]),
                   ("log  guard (V4 both)   ", null_log["guard"])):
        print(f"    {tag}: std={d['std']:.2f}  max-over-users={d['maxz']:.1f}  "
              f"false_acc={d['false_acc']}")
    false_acc_total = sum(d["false_acc"] for d in
                          list(null_phys.values()) + list(null_log.values()))

    RES[name] = dict(threshold=ds["th"], rows=rows,
                     null_phys=null_phys, null_log=null_log,
                     false_acc_total=int(false_acc_total))
    json.dump(RES, open(RESULTS_JSON, "w"), indent=1)
    print(f"\n  saved -> {RESULTS_JSON}")
    return RES


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    RES = {}
    if os.path.exists(RESULTS_JSON):
        try:
            RES = json.load(open(RESULTS_JSON))
        except Exception:
            RES = {}
    if which in ("both", "real"):
        run_dataset(load_real(), RES)
    if which in ("both", "synthetic"):
        run_dataset(load_synthetic(), RES)
    print(f"\nTOTAL uncached API calls this run: {rb._api_calls[0]}")
    print("done.")


if __name__ == "__main__":
    main()

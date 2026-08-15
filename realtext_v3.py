"""
Combined improved system (v3) + empirical message-count closure.

Stacks the two confirmed wins from the ablations:
  * diverse k-center atom library (fixes near-duplicate sibling confusion)
  * adaptive GUARD fusion  z = max( inverse-variance(z_o,z_s), z_o, z_s )
    (never below either channel, never dilutes a dead one, stays calibrated)
on top of the bge-base + confidence-weighted position-collapse detector.

Then it finishes what the sequential ablation left partial: on REAL data under
the two attacks that evade a 12-message leak, it extends to 30 messages and
records the message index at which the true user actually crosses z=4.45 and
whether any innocent ever does.

Reuses the diverse ablation's cached corpus + generations (only messages 13-30
are new API).
"""

import os, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
# own cache, seeded from shared + the diverse ablation's cache (reuse msgs 1-12)
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_v3.json")
_seed = {}
for _p in ("gen_cache.json", "gen_cache_diverse.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        _seed.update(json.load(open(_fp)))
rb._gen_cache = _seed

from realtext_bridge import embed_with, watermark_message, render_natural, L, N_USERS
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z
from realtext_v2_diverse import (
    build_corpus, build_kcenter_library, make_lib_objects, mean_within_topic_cosine,
    SEEDS, EMB,
)

U_STAR, M_MSGS = 0, 12
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
ATT = {a[0]: a for a in ATTACK_LADDER}


def guard_fuse(zo, no, zs, ns):
    """Adaptive guarded inverse-variance fusion: never below either channel."""
    if no == 0:
        return zs
    if ns == 0:
        return zo
    ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
    return np.maximum(np.maximum(ivw, zo), zs)


def fused_pair(codes, session):
    """Return (max-fusion z-array, guard-fusion z-array)."""
    ch = detector_z(codes, session, weighted=True)
    zo, no = ch["ordering"]
    zs, ns = ch["selection"]
    return ch["fused"][0], guard_fuse(zo, no, zs, ns)


def make_session(atom_text, ids_by_topic, n_msgs):
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)
    topics = list(SEEDS)
    msgs = [watermark_message(topics[m % len(topics)], SEEDS[topics[m % len(topics)]],
                              ids_by_topic, atom_text, cw, rng) for m in range(n_msgs)]
    return codes, msgs


def null_sessions(k=8):
    topics = list(SEEDS)
    return [[render_natural(SEEDS[topics[(s + m) % len(topics)]], seed=9000 + s * 30 + m)
             for m in range(M_MSGS)] for s in range(k)]


def calib_threshold(all_ids, lib_emb, codes, nulls):
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    for g in grid:
        stds = [detector_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, g) for t in s],
                           weighted=False)["fused"][0] for s in nulls]
        if float(np.concatenate(stds).std()) <= 1.12:
            return float(g)
    return float(grid[-1])


def main():
    print("building diverse (k-center) library from cached corpus ...")
    titles, emb = build_corpus()
    lib = build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(lib)
    mc, _ = mean_within_topic_cosine(lib, atom_text, ids_by_topic)
    print(f"  diverse library: {len(all_ids)} atoms, within-topic mean cosine {mc:.3f}")

    nulls = null_sessions(8)

    # ---- PART 1: ladder at 12 msgs, max-fusion vs guard-fusion ----
    codes, msgs = make_session(atom_text, ids_by_topic, M_MSGS)
    true_sets = [set(r["ordered"]) for r in msgs]
    th = calib_threshold(all_ids, lib_emb, codes, nulls)
    print(f"  threshold={th:.3f}")
    print("=" * 72)
    print("PART 1 - improved system on real human tips (12 msgs)")
    print(f"{'attack':26s} {'recall':>6s} {'z(max)':>7s} {'z(guard)':>9s}  verdict")
    print("-" * 72)
    rows = {}
    for lab in LADDER:
        dec = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in
               (run_attack(r["text"], *ATT[lab][1:]) for r in msgs)]
        recall = float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                                for d, ts in zip(dec, true_sets)]))
        zmax, zguard = fused_pair(codes, dec)
        rows[lab] = dict(recall=recall, zmax=float(zmax[U_STAR]),
                         zguard=float(zguard[U_STAR]),
                         innoc=float(np.delete(zguard, U_STAR).max()))
        acc = "ACCUSE" if zguard[U_STAR] > Z_TH else "------"
        print(f"{lab:26s} {recall:6.2f} {zmax[U_STAR]:7.2f} {zguard[U_STAR]:9.2f}  [{acc}]")
    nz = np.concatenate([guard_fuse(*(lambda ch: (ch['ordering'][0], ch['ordering'][1],
                                                   ch['selection'][0], ch['selection'][1]))(
        detector_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, th) for t in s],
                   weighted=True))) for s in nulls])
    print(f"null (guard fusion): std={nz.std():.2f}  max={nz.max():.1f}  "
          f"false accusations={int((nz > Z_TH).sum())}")

    # ---- PART 2: sequential closure to 30 msgs ----
    print("=" * 72)
    print("PART 2 - sequential message-count closure (guard fusion)")
    N_SEQ = 30
    codesS, msgsS = make_session(atom_text, ids_by_topic, N_SEQ)
    seq = {}
    for lab in ("aggr-70b+reorder", "aggr-70b+reorder+inject"):
        att = [run_attack(r["text"], *ATT[lab][1:]) for r in msgsS]
        dec = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in att]
        curve, innoc_curve, crossing = [], [], None
        for m in range(1, N_SEQ + 1):
            _, zg = fused_pair(codesS, dec[:m])
            tz = float(zg[U_STAR]); iz = float(np.delete(zg, U_STAR).max())
            curve.append(tz); innoc_curve.append(iz)
            if crossing is None and tz > Z_TH:
                crossing = m
        seq[lab] = dict(curve=curve, innoc=innoc_curve, crossing=crossing,
                        max_innoc=float(max(innoc_curve)))
        print(f"  {lab:26s} crosses z=4.45 at message {crossing}; "
              f"z@30={curve[-1]:.1f}; max innocent ever={max(innoc_curve):.1f}")

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(LADDER)); w = 0.38
    a = ax[0]
    a.bar(x - w/2, [rows[l]["zmax"] for l in LADDER], w, color="#bbb", label="baseline fusion (max)")
    a.bar(x + w/2, [rows[l]["zguard"] for l in LADDER], w, color="#0a7", label="v3: diverse + guard fusion")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label="accuse z=4.45")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("true-user z (real human tips)")
    a.set_title("v3 improved system vs baseline (12 msgs, real data)")
    a.legend(fontsize=7)
    b = ax[1]
    for lab, col in (("aggr-70b+reorder", "#c33"), ("aggr-70b+reorder+inject", "#e80")):
        b.plot(range(1, N_SEQ + 1), seq[lab]["curve"], "o-", ms=3, color=col, label=lab)
    b.plot(range(1, N_SEQ + 1), seq["aggr-70b+reorder"]["innoc"], ":", color="#888",
           lw=1, label="worst innocent")
    b.axhline(Z_TH, color="k", ls="--", lw=1, label="accuse z=4.45")
    b.set_xlabel("messages observed"); b.set_ylabel("true-user z (guard fusion)")
    b.set_title("Empirical message-count closure on real data")
    b.legend(fontsize=7)
    fig.suptitle("Improved watermark (v3): stacked wins + measured message-count closure", y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v3.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")
    json.dump({"rows": rows, "threshold": th, "within_topic_cos": mc,
               "null_std": float(nz.std()), "sequential": seq,
               "api_calls": rb._api_calls[0]},
              open(os.path.join(rb.CACHE_DIR, "v3_results.json"), "w"), indent=1)
    print(f"API calls this run (uncached): {rb._api_calls[0]}")


if __name__ == "__main__":
    main()

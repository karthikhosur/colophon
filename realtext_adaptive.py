"""
Adaptive confidence calibration for the detector.

Last pass showed confidence weighting helps when the embedder is noisy but
HURTS when it's already clean, because the confidence function's scale was
hand-tuned and embedder-independent. Fix: learn a PER-EMBEDDER calibrated
probability that a match is correct,

    p_correct(cos1, margin) = logistic fit on labeled matches,

using free labels from the atom paraphrases (does each paraphrase's nearest
library atom equal its true atom?). Then weight each vote by p_correct.

Why this is "adaptive": for a strong embedder true matches sit at cos~1 with
big margins, so p_correct ~ 1 for real matches and the weighted detector
collapses to the hard detector (no signal discarded). For a weak embedder
p_correct varies, so ambiguous/noise matches are down-weighted automatically.
Goal: calibrated >= hard everywhere (never worse), better where noisy.

The weighted position-collapse z has E=0,Var=1 under H0 for ANY data-derived
weights, so the exact null is preserved.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
from realtext_bridge import get_libraries, split_units, embed_with
from realtext_attack_sweep import (
    ATTACK_LADDER, run_attack, build_watermarked, null_sessions, Z_TH,
)
from realtext_improve import (
    LADDER, ATT_BY_LABEL, ADAPTER_DIR, PARAPHRASE_CACHE, get_atom_paraphrases,
    train_adapter, _sel_votes, _ord_votes, _wz, detector_z,
)

U_STAR = 0
GRID = np.round(np.arange(0.30, 0.951, 0.025), 3)


# ----------------------------------------------------------------------
# Per-embedder calibrator: p_correct(cos1, margin)
# ----------------------------------------------------------------------

def fit_logreg(X, y, iters=800, lr=0.3):
    X = np.asarray(X, float); y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Xs.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Xs @ w))
        w -= lr * (Xs.T @ (p - y) / len(y))
    def predict(c1, margin):
        v = np.r_[(np.array([c1, margin]) - mu) / sd, 1.0]
        return float(1.0 / (1.0 + np.exp(-v @ w)))
    return predict


def build_calibrator(model, paraphrases, lib_ids, lib_emb):
    X, y = [], []
    for aid, paras in paraphrases.items():
        if not paras:
            continue
        E = embed_with(model, paras)
        sims = E @ lib_emb.T
        idx = np.argsort(-sims, axis=1)
        for r in range(len(paras)):
            c1, c2, c3 = (sims[r, idx[r, 0]], sims[r, idx[r, 1]], sims[r, idx[r, 2]])
            X.append([c1, c1 - c2]); y.append(1 if lib_ids[idx[r, 0]] == aid else 0)
            X.append([c2, c2 - c3]); y.append(1 if lib_ids[idx[r, 1]] == aid else 0)
    predict = fit_logreg(X, y)
    acc = float(np.mean(y))       # base rate of correct top-1 (embedder quality)
    return predict, acc


# ----------------------------------------------------------------------
# Decode with calibrated weights
# ----------------------------------------------------------------------

def decode_calibrated(model, text, lib_ids, lib_emb, th, calib):
    units = split_units(text)
    if not units:
        return []
    U = embed_with(model, units)
    sims = U @ lib_emb.T
    idx = np.argsort(-sims, axis=1)
    top1 = sims[np.arange(len(units)), idx[:, 0]]
    top2 = sims[np.arange(len(units)), idx[:, 1]]
    seen, order = {}, []
    for u in range(len(units)):
        if top1[u] >= th:
            w = calib(float(top1[u]), float(top1[u] - top2[u]))
            aid = lib_ids[idx[u, 0]]
            if aid not in seen:
                seen[aid] = w; order.append(aid)
            else:
                seen[aid] = max(seen[aid], w)
    return [(aid, float(seen[aid])) for aid in order]


def choose_threshold(model, lib_ids, lib_emb, codes, nulls, att):
    """Same protocol as before: max hard-detector mean z over non-evader attacks,
    subject to null hard-fused std <= 1.12."""
    def dec(texts, th):
        return [decode_calibrated(model, t, lib_ids, lib_emb, th, lambda a, b: 1.0)
                for t in texts]
    valid = []
    for th in GRID:
        stds = [detector_z(codes, dec(sess, th), weighted=False)["fused"][0]
                for sess in nulls]
        if float(np.concatenate(stds).std()) <= 1.12:
            valid.append(float(th))
    if not valid:
        valid = [float(GRID[-1])]
    cal = ["verbatim", "heavy-70b", "aggr-70b"]
    return max(valid, key=lambda th: np.mean(
        [detector_z(codes, dec(att[l], th), weighted=False)["fused"][0][U_STAR]
         for l in cal]))


def main():
    print("loading libraries + attacks (cached) ...")
    libs, atom_text, ids_by_topic, all_ids, all_emb0 = get_libraries()
    codes, u_star, msgs = build_watermarked(atom_text, ids_by_topic)
    globals()["U_STAR"] = u_star
    att = {lab: [run_attack(m["text"], *ATT_BY_LABEL[lab][1:]) for m in msgs]
           for lab in LADDER}
    nulls = null_sessions(10)
    true_sets = [set(m["ordered"]) for m in msgs]
    paraphrases = get_atom_paraphrases(atom_text, all_ids)
    adapter = train_adapter(atom_text, paraphrases)
    lib_texts = [atom_text[a] for a in all_ids]

    embedders = [("MiniLM (stock)", "all-MiniLM-L6-v2"),
                 ("bge-base (stock)", "BAAI/bge-base-en-v1.5"),
                 ("MiniLM (adapted)", adapter)]
    results = {}
    for ename, emodel in embedders:
        lib_emb = embed_with(emodel, lib_texts)
        calib, base_acc = build_calibrator(emodel, paraphrases, all_ids, lib_emb)
        th = choose_threshold(emodel, all_ids, lib_emb, codes, nulls, att)
        print("=" * 74)
        print(f"{ename}: threshold={th:.3f}  (top1-correct base rate {base_acc:.2f})")
        rows = {}
        for lab in LADDER:
            dec = [decode_calibrated(emodel, t, all_ids, lib_emb, th, calib)
                   for t in att[lab]]
            zc = detector_z(codes, dec, weighted=True)["fused"][0][u_star]
            zh = detector_z(codes, dec, weighted=False)["fused"][0][u_star]
            rows[lab] = dict(hard=float(zh), calib=float(zc))
            print(f"  {lab:24s} z_hard={zh:5.1f}  z_calib={zc:5.1f}  "
                  f"delta={zc-zh:+.1f}  [{'ACCUSE' if zc > Z_TH else '------'}]")
        nz = np.concatenate([detector_z(
            codes, [decode_calibrated(emodel, t, all_ids, lib_emb, th, calib)
                    for t in sess], weighted=True)["fused"][0] for sess in nulls])
        results[ename] = dict(threshold=th, rows=rows, null_std=float(nz.std()),
                              null_max=float(nz.max()))
        print(f"  null(calibrated): fused std={nz.std():.2f}  max-over-users={nz.max():.1f}")

    # consistency check: is calibrated >= hard everywhere?
    deltas = [results[e]["rows"][l]["calib"] - results[e]["rows"][l]["hard"]
              for e in results for l in LADDER]
    print("=" * 74)
    print(f"calibrated - hard: min={min(deltas):+.2f} mean={np.mean(deltas):+.2f} "
          f"max={max(deltas):+.2f}   (goal: min >= ~0)")

    _figure(results)
    json.dump(results, open(os.path.join(rb.CACHE_DIR, "adaptive_results.json"), "w"),
              indent=1)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")


def _figure(results):
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.6))
    x = np.arange(len(LADDER)); w = 0.26
    colors = {"MiniLM (stock)": "#c33", "bge-base (stock)": "#e80",
              "MiniLM (adapted)": "#0a7"}
    a = ax[0]
    for i, e in enumerate(results):
        vals = [results[e]["rows"][l]["calib"] for l in LADDER]
        a.bar(x + (i - 1) * w, vals, w, color=colors[e],
              label=f"{e} th{results[e]['threshold']:.2f}")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("true-user z (calibrated confidence, fused)")
    a.set_title("Detection z with per-embedder calibrated confidence")
    a.legend(fontsize=7)
    b = ax[1]
    for i, e in enumerate(results):
        d = [results[e]["rows"][l]["calib"] - results[e]["rows"][l]["hard"]
             for l in LADDER]
        b.plot(x, d, "o-", color=colors[e], label=e)
    b.axhline(0, color="k", lw=1)
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    b.set_ylabel("z(calibrated) - z(hard)")
    b.set_title("Calibrated confidence vs hard: consistency (>=0 = never worse)")
    b.legend(fontsize=8)
    fig.suptitle("Adaptive (per-embedder calibrated) confidence detection", y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_adaptive.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


if __name__ == "__main__":
    main()

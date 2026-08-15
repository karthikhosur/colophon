"""
Does a stronger canonicalizer push the break point out?

The attack sweep showed the ONLY vulnerability is aggressive strong-model
evasion (aggr-70b+reorder / x2), which evades because MiniLM's atom recall
drops to ~0.63. Here we swap the embedder (MiniLM -> mpnet -> bge-base) and
re-decode the SAME cached leaked texts -- zero new API calls, pure CPU.

Fairness: each embedder has a different cosine scale, so we do NOT hand-pick a
threshold. For each embedder we select the threshold from a grid as the LOWEST
value (max recall) that still keeps the unwatermarked null calibrated
(collapsed fused std <= 1.12) -- the honest deployment constraint. Then we
report hard-attack recall and true-user detection z at that operating point.

If mpnet/bge pull the evading attacks back above the z=4.45 accusation line,
the break point moved and the weakness was the embedder, not the scheme.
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
    ATTACK_LADDER, run_attack, build_watermarked, session_z, null_sessions,
    Z_TH, M_MSGS,
)

EMBEDDERS = [
    ("MiniLM",   "all-MiniLM-L6-v2"),
    ("mpnet",    "all-mpnet-base-v2"),
    ("bge-base", "BAAI/bge-base-en-v1.5"),
]
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
GRID = np.round(np.arange(0.30, 0.851, 0.025), 3)
NULL_STD_MAX = 1.12
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}


def unit_matches(name, text, lib_ids, lib_emb):
    """Per unit: (best cosine, best atom id) -- threshold-free precompute."""
    units = split_units(text)
    if not units:
        return []
    U = embed_with(name, units)
    sims = U @ lib_emb.T
    best = sims.argmax(axis=1)
    bestsim = sims[np.arange(len(units)), best]
    return list(zip([float(s) for s in bestsim], [lib_ids[b] for b in best]))


def recover(matches, th):
    ordered, seen = [], set()
    for s, aid in matches:
        if s >= th and aid not in seen:
            seen.add(aid)
            ordered.append(aid)
    return ordered


def main():
    print("loading libraries ...")
    libs, atom_text, ids_by_topic, all_ids, all_emb0 = get_libraries()
    codes, u_star, msgs = build_watermarked(atom_text, ids_by_topic)
    lib_texts = [atom_text[a] for a in all_ids]
    true_sets = [set(mm["ordered"]) for mm in msgs]

    # cached leaked texts per attack (no API), and cached null sessions
    att_texts = {}
    for label in LADDER:
        _, model, prompt, rounds = ATT_BY_LABEL[label]
        att_texts[label] = [run_attack(mm["text"], model, prompt, rounds) for mm in msgs]
    nulls = null_sessions(10)   # list of sessions (each 12 texts), cached

    summary = {}
    for ename, emodel in EMBEDDERS:
        print("=" * 74)
        print(f"embedder: {ename} ({emodel})")
        print("=" * 74)
        lib_emb = embed_with(emodel, lib_texts)

        # precompute matches (threshold-free)
        att_matches = {lab: [unit_matches(emodel, t, all_ids, lib_emb)
                             for t in att_texts[lab]] for lab in LADDER}
        null_matches = [[unit_matches(emodel, t, all_ids, lib_emb) for t in sess]
                        for sess in nulls]

        # per-threshold: z for each attack, and null std (for the valid-th set)
        def z_at(lab, th):
            ids = [recover(mm, th) for mm in att_matches[lab]]
            z = session_z(codes, ids, collapse=True)["fused"][0]
            recalls = [len(set(r) & ts) / len(ts)
                       for r, ts in zip([recover(mm, th) for mm in att_matches[lab]],
                                        true_sets)]
            return float(z[u_star]), float(np.delete(z, u_star).max()), float(np.mean(recalls))

        valid_th = []
        for th in GRID:
            stds = [session_z(codes, [recover(mm, th) for mm in sess_m],
                              collapse=True)["fused"][0] for sess_m in null_matches]
            if float(np.concatenate(stds).std()) <= NULL_STD_MAX:
                valid_th.append(float(th))

        # realistic threshold: maximizes mean z over NON-borderline attacks
        # (verbatim, heavy-70b, aggr-70b), calibrated WITHOUT peeking at evaders
        cal = ["verbatim", "heavy-70b", "aggr-70b"]
        th_real = max(valid_th, key=lambda th: np.mean([z_at(l, th)[0] for l in cal]))

        rows = {}
        for lab in LADDER:
            zr, innoc_r, rec_r = z_at(lab, th_real)
            # oracle: best z this embedder can reach over the valid-null grid
            oz = [(z_at(lab, th)[0], th) for th in valid_th]
            z_or, th_or = max(oz, key=lambda p: p[0])
            rows[lab] = dict(recall=rec_r, z=zr, innoc=innoc_r,
                             z_oracle=z_or, th_oracle=th_or)
        summary[ename] = dict(th_real=th_real, rows=rows)
        print(f"  realistic threshold={th_real:.3f}   (valid-null grid "
              f"{valid_th[0]:.2f}-{valid_th[-1]:.2f})")
        for lab in LADDER:
            r = rows[lab]
            mk = "ACCUSE" if r["z"] > Z_TH else "------"
            mo = "ACCUSE" if r["z_oracle"] > Z_TH else "------"
            print(f"    {lab:26s} recall={r['recall']:.2f}  z@real={r['z']:5.1f} [{mk}]"
                  f"   z_oracle={r['z_oracle']:5.1f}@th{r['th_oracle']:.2f} [{mo}]")

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.6))
    x = np.arange(len(LADDER))
    w = 0.26
    colors = {"MiniLM": "#c33", "mpnet": "#e80", "bge-base": "#0a7"}

    a = ax[0]
    for i, (ename, _) in enumerate(EMBEDDERS):
        vals = [summary[ename]["rows"][lab]["z"] for lab in LADDER]
        orc = [summary[ename]["rows"][lab]["z_oracle"] for lab in LADDER]
        a.bar(x + (i - 1) * w, vals, w, color=colors[ename],
              label=f"{ename} (th {summary[ename]['th_real']:.2f})")
        a.bar(x + (i - 1) * w, np.array(orc) - np.array(vals), w,
              bottom=vals, color=colors[ename], alpha=0.3)
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("true-user detection z (fused, collapsed)")
    a.set_title("Detection z per embedder (solid=calibrated, faint=best-case)")
    a.legend(fontsize=7)

    b = ax[1]
    for i, (ename, _) in enumerate(EMBEDDERS):
        vals = [summary[ename]["rows"][lab]["recall"] for lab in LADDER]
        b.plot(x, vals, "o-", color=colors[ename], label=ename)
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    b.set_ylim(0, 1.05)
    b.set_ylabel("atom recall")
    b.set_title("Canonicalizer recall per embedder")
    b.legend(fontsize=8)

    fig.suptitle("Stronger embedder vs the break point (same leaked texts, CPU-only)",
                 y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_embedder_sweep.png")
    fig.savefig(out, dpi=140)
    print(f"\nfigure saved -> {out}")
    json.dump(summary, open(os.path.join(rb.CACHE_DIR, "embedder_sweep.json"), "w"),
              indent=1)
    print(f"API calls this run (uncached): {rb._api_calls[0]}")


if __name__ == "__main__":
    main()

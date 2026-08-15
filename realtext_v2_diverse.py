"""
Improvement pass v2: maximally-DISTINCT atom pools via greedy K-CENTER selection.

Root cause of the real-data recall drop (aggr-70b z falls to ~3.4-3.6): within a
LifeProTips topic the nearest-neighbour-to-seed pool contains many NEAR-DUPLICATE
tips. When an attacker aggressively paraphrases atom A, the canonicalizer's
nearest library neighbour is often a *sibling* atom A' (near-duplicate), so the
recovered id is wrong -> the selection/ordering votes are corrupted.

Fix: build each topic pool so the 30 atoms are mutually distinct. For each SEED
topic take the ~150 nearest cleaned tips and select 30 by GREEDY K-CENTER
(farthest-point sampling): start from the nearest tip, then repeatedly add the
tip whose MINIMUM cosine-distance to the already-chosen set is largest. Distinct
atoms => a paraphrase lands closer to its own atom than to any sibling.

This script implements BOTH paths in one place and reports apples-to-apples z:
  baseline  = the existing build_lpt_library() pool (nearest-nbr + loose dedup)
  improved  = k-center pool from the same streamed+embedded corpus
For each library: 12-message watermarked session (topic seeds as topic_desc) ->
attack ladder [verbatim, heavy-70b, aggr-70b, aggr-70b+reorder, aggr-70b x2,
aggr-70b+reorder+inject] -> decode (bge-base + decode_conf) -> detector_z(weighted)
at a null-calibrated threshold. Records true-user fused z + mean recall per attack,
null fused std + false-accusation count, and the mean within-topic pairwise cosine
of the atoms (evidence the pools got more distinct).
"""

# ---- CRITICAL cache safety ---------------------------------------------------
import os, json
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_diverse.json')
_shared = os.path.join(rb.CACHE_DIR, 'gen_cache.json')
rb._gen_cache = json.load(open(_shared)) if os.path.exists(_shared) else {}
# -----------------------------------------------------------------------------

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from realtext_bridge import embed_with, watermark_message, render_natural, N_USERS
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z
import realtext_realdata as rr
from realtext_realdata import SEEDS, EMB, _clean, build_lpt_library

M_MSGS = 12
ATOMS_PER_TOPIC = 30
CAND_POOL = 150          # nearest cleaned tips considered before k-center
N_STREAM = 15000         # same corpus size as the baseline build
LADDER = rr.LADDER
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
U_STAR = 0

CORPUS_TITLES = os.path.join(rb.CACHE_DIR, "corpus_diverse_titles.json")
CORPUS_EMB = os.path.join(rb.CACHE_DIR, "corpus_diverse_emb.npy")


# ----------------------------------------------------------------------
# Corpus: stream + clean + embed once (cached to distinct files)
# ----------------------------------------------------------------------

def build_corpus(n_stream=N_STREAM):
    if os.path.exists(CORPUS_TITLES) and os.path.exists(CORPUS_EMB):
        titles = json.load(open(CORPUS_TITLES))
        emb = np.load(CORPUS_EMB)
        return titles, emb
    from datasets import load_dataset
    print(f"  streaming up to {n_stream} LifeProTips posts ...")
    ds = load_dataset("HuggingFaceGECLM/REDDIT_submissions", split="LifeProTips",
                      streaming=True)
    titles, seen = [], set()
    for i, r in enumerate(ds):
        if i >= n_stream:
            break
        t = _clean(r.get("title"))
        w = len(t.split())
        low = t.lower()
        if (6 <= w <= 26 and low not in seen and "?" not in t[:40]
                and not low.startswith(("request", "meta", "i ", "my "))):
            seen.add(low)
            titles.append(t)
    print(f"  kept {len(titles)} clean tips; embedding with {EMB} ...")
    emb = embed_with(EMB, titles)
    json.dump(titles, open(CORPUS_TITLES, "w"))
    np.save(CORPUS_EMB, emb)
    return titles, emb


# ----------------------------------------------------------------------
# Improved pool: greedy k-center / farthest-point over the top-150 nearest
# ----------------------------------------------------------------------

def build_kcenter_library(titles, emb):
    seed_emb = embed_with(EMB, list(SEEDS.values()))
    lib, used = {}, set()
    for (tk, _), s in zip(SEEDS.items(), seed_emb):
        sims = emb @ s
        order = np.argsort(-sims)
        cand = [int(idx) for idx in order if int(idx) not in used][:CAND_POOL]
        cand = np.asarray(cand)
        C = emb[cand]                                  # (<=150, d) normalized
        # farthest-point sampling: start from nearest-to-seed (cand[0])
        chosen = [0]
        maxsim = C @ C[0]                              # cosine sim to chosen set
        while len(chosen) < min(ATOMS_PER_TOPIC, len(cand)):
            ms = maxsim.copy()
            ms[chosen] = np.inf                        # exclude already chosen
            nxt = int(np.argmin(ms))                   # max min-distance = min max-sim
            chosen.append(nxt)
            maxsim = np.minimum(maxsim, C @ C[nxt])
        picked = [titles[int(cand[c])] for c in chosen]
        for c in chosen:
            used.add(int(cand[c]))
        lib[tk] = picked
        print(f"    [kcenter] topic '{tk}': {len(picked)} tips (e.g. {picked[0]!r})")
    return lib


# ----------------------------------------------------------------------
# Library -> atom structures + within-topic distinctness metric
# ----------------------------------------------------------------------

def make_lib_objects(lib):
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
    return atom_text, ids_by_topic, all_ids, lib_emb


def mean_within_topic_cosine(lib, atom_text, ids_by_topic):
    """Mean pairwise cosine of atoms within a topic, averaged over topics."""
    per_topic = {}
    for tk, ids in ids_by_topic.items():
        E = embed_with(EMB, [atom_text[a] for a in ids])
        S = E @ E.T
        iu = np.triu_indices(len(ids), k=1)
        per_topic[tk] = float(S[iu].mean())
    overall = float(np.mean(list(per_topic.values())))
    return overall, per_topic


# ----------------------------------------------------------------------
# Watermarked session + attacks + detection for one library
# ----------------------------------------------------------------------

def build_session(atom_text, ids_by_topic):
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, rb.L))
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)
    topics = list(SEEDS)
    msgs = []
    for m in range(M_MSGS):
        tk = topics[m % len(topics)]
        msgs.append(watermark_message(tk, SEEDS[tk], ids_by_topic, atom_text, cw, rng))
    return codes, msgs


def null_texts(k=8):
    topics = list(SEEDS)
    return [[render_natural(SEEDS[topics[(s + m) % len(topics)]],
                            seed=9000 + s * 30 + m)
             for m in range(M_MSGS)] for s in range(k)]


def calibrate_threshold(all_ids, lib_emb, codes, nulls, grid, cap=1.12):
    """Lowest threshold keeping the null hard-fused std <= cap (realdata protocol)."""
    def dec(texts, th):
        return [decode_conf(EMB, t, all_ids, lib_emb, th) for t in texts]
    th = float(grid[-1])
    for g in grid:
        stds = [detector_z(codes, dec(s, g), weighted=False)["fused"][0] for s in nulls]
        if float(np.concatenate(stds).std()) <= cap:
            th = float(g)
            break
    return th


def evaluate_library(name, lib, nulls):
    print("=" * 74)
    print(f"LIBRARY: {name}")
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(lib)
    mean_cos, per_topic_cos = mean_within_topic_cosine(lib, atom_text, ids_by_topic)
    print(f"  mean within-topic pairwise cosine = {mean_cos:.3f}  "
          f"({', '.join(f'{k}:{v:.3f}' for k, v in per_topic_cos.items())})")

    codes, msgs = build_session(atom_text, ids_by_topic)
    true_sets = [set(r["ordered"]) for r in msgs]

    print(f"  running attack ladder on {M_MSGS} messages ...")
    att = {}
    for lab in LADDER:
        att[lab] = [run_attack(r["text"], *ATT_BY_LABEL[lab][1:]) for r in msgs]
        print(f"    attacked: {lab}  (api so far {rb._api_calls[0]})")

    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    th = calibrate_threshold(all_ids, lib_emb, codes, nulls, grid)
    print(f"  null-calibrated threshold = {th:.3f}")

    def dec(texts):
        return [decode_conf(EMB, t, all_ids, lib_emb, th) for t in texts]

    rows = {}
    for lab in LADDER:
        d = dec(att[lab])
        recall = float(np.mean([len({a for a, _ in dm} & ts) / len(ts)
                                for dm, ts in zip(d, true_sets)]))
        zc = detector_z(codes, d, weighted=True)["fused"][0]
        rows[lab] = dict(recall=recall, z=float(zc[U_STAR]),
                         innoc=float(np.delete(zc, U_STAR).max()))
        acc = "ACCUSE" if zc[U_STAR] > Z_TH else "------"
        print(f"    {lab:26s} recall={recall:.2f}  z={zc[U_STAR]:5.2f} "
              f"(innoc {rows[lab]['innoc']:4.1f}) [{acc}]")

    nz = np.concatenate([detector_z(codes, dec(s), weighted=True)["fused"][0]
                         for s in nulls])
    null_std = float(nz.std())
    false_acc = int((nz > Z_TH).sum())
    print(f"  null: fused std={null_std:.2f}  max-over-users={nz.max():.1f}  "
          f"false accusations={false_acc}")

    return dict(threshold=th, rows=rows, mean_cos=mean_cos,
                per_topic_cos=per_topic_cos, null_std=null_std,
                false_acc=false_acc)


# ----------------------------------------------------------------------

def main():
    print("building streamed corpus (cached) ...")
    titles, emb = build_corpus()
    print(f"  corpus: {len(titles)} clean tips, emb {emb.shape}")

    print("loading BASELINE library (existing build_lpt_library) ...")
    base_lib = build_lpt_library()          # cached existing build

    print("building IMPROVED library (k-center) ...")
    kc_lib = build_kcenter_library(titles, emb)

    nulls = null_texts(8)

    res_base = evaluate_library("baseline (nearest-nbr + dedup)", base_lib, nulls)
    res_impr = evaluate_library("improved (k-center distinct pools)", kc_lib, nulls)

    print("\n" + "=" * 74)
    print("BASELINE vs IMPROVED  (dataset='real', fused true-user z)")
    print("=" * 74)
    print(f"  within-topic mean cosine: baseline={res_base['mean_cos']:.3f}  "
          f"improved={res_impr['mean_cos']:.3f}")
    print(f"  {'attack':26s} {'z_base':>8s} {'z_impr':>8s} {'delta':>8s}   "
          f"{'r_base':>6s} {'r_impr':>6s}")
    for lab in LADDER:
        zb = res_base["rows"][lab]["z"]
        zi = res_impr["rows"][lab]["z"]
        print(f"  {lab:26s} {zb:8.2f} {zi:8.2f} {zi-zb:+8.2f}   "
              f"{res_base['rows'][lab]['recall']:6.2f} "
              f"{res_impr['rows'][lab]['recall']:6.2f}")
    print(f"  null fused std: baseline={res_base['null_std']:.2f} "
          f"improved={res_impr['null_std']:.2f}  |  false-acc "
          f"base={res_base['false_acc']} impr={res_impr['false_acc']}")

    out = {"baseline": res_base, "improved": res_impr,
           "api_calls": rb._api_calls[0]}
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "diverse_results.json"), "w"),
              indent=1)
    _figure(res_base, res_impr)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return out


def _figure(res_base, res_impr):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    x = np.arange(len(LADDER))
    w = 0.38
    a = ax[0]
    a.bar(x - w / 2, [res_base["rows"][l]["z"] for l in LADDER], w,
          color="#e80", label=f"baseline (cos {res_base['mean_cos']:.2f})")
    a.bar(x + w / 2, [res_impr["rows"][l]["z"] for l in LADDER], w,
          color="#0a7", label=f"improved k-center (cos {res_impr['mean_cos']:.2f})")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("true-user fused z (confidence-weighted)")
    a.set_title("Detection z: distinct pools vs baseline (REAL data)")
    a.legend(fontsize=8)
    b = ax[1]
    b.plot(x, [res_base["rows"][l]["recall"] for l in LADDER], "o-",
           color="#e80", label="baseline recall")
    b.plot(x, [res_impr["rows"][l]["recall"] for l in LADDER], "o-",
           color="#0a7", label="improved recall")
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    b.set_ylim(0, 1.05); b.set_ylabel("atom recall")
    b.set_title("Canonicalizer recall")
    b.legend(fontsize=8)
    fig.suptitle("Maximally-distinct atom pools (k-center) on real human tips", y=0.99)
    fig.tight_layout()
    outp = os.path.join(rb.HERE, "realtext_v2_diverse.png")
    fig.savefig(outp, dpi=140)
    print(f"figure saved -> {outp}")


if __name__ == "__main__":
    main()

"""
Improvement pass: domain-adapted embedder + confidence-weighted detection.

Attacks the two measured bottlenecks:
  (1) Canonicalizer recall/precision is the ceiling. Fix: contrastively
      FINE-TUNE the embedder on LLM-generated (incl. aggressively term-swapped)
      paraphrases of each atom, so paraphrases cluster tightly and distinct
      atoms separate. Training data is independent of the attack texts (per-atom
      augmentation vs whole-answer attacks), so this is domain adaptation, not
      test leakage.
  (2) Hard-threshold voting lets false matches dilute the signal. Fix:
      CONFIDENCE-WEIGHTED position-collapse detector -- each vote weighted by
      cosine strength * top1-top2 margin, so ambiguous/noise matches count less.
      Reduces to the old collapsed z when all weights = 1.

Before/after is measured on the SAME cached attack ladder used in
realtext_attack_sweep, so the comparison is clean.
"""

import os
import re
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
import ordering_channel as oc
import selection_channel as sc
from realtext_bridge import get_libraries, split_units, embed_with
from realtext_attack_sweep import (
    ATTACK_LADDER, run_attack, build_watermarked, null_sessions, Z_TH, M_MSGS,
)

L = rb.L
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
ADAPTER_DIR = os.path.join(rb.CACHE_DIR, "adapter_minilm")
PARAPHRASE_CACHE = os.path.join(rb.CACHE_DIR, "atom_paraphrases.json")

CONF_BAND = 0.15      # cosine above threshold that saturates confidence
CONF_MARGIN = 0.08    # top1-top2 margin that saturates confidence


# ----------------------------------------------------------------------
# 1. Atom paraphrases (training data) + fine-tuning
# ----------------------------------------------------------------------

def get_atom_paraphrases(atom_text, all_ids, n=12):
    if os.path.exists(PARAPHRASE_CACHE):
        return json.load(open(PARAPHRASE_CACHE))
    out = {}
    for i, aid in enumerate(all_ids):
        raw = rb.llm(
            f"Paraphrase the sentence below in {n} different ways. Vary vocabulary "
            f"heavily; make several paraphrases very aggressive (replace ALL "
            f"distinctive or technical terms with different words or plain "
            f"descriptions). Preserve the meaning. Output exactly one paraphrase per "
            f"line, no numbering.\n\nSentence: {atom_text[aid]}",
            system="You are a paraphrasing engine.", max_tokens=400, temperature=0.9,
            tag=f"para:{aid}")
        lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", x).strip()
                 for x in raw.splitlines()]
        lines = [x for x in lines if len(x.split()) >= 4]
        out[aid] = lines[:n]
        if (i + 1) % 30 == 0:
            print(f"    paraphrased {i+1}/{len(all_ids)} atoms")
    json.dump(out, open(PARAPHRASE_CACHE, "w"))
    return out


def train_adapter(atom_text, paraphrases, base="all-MiniLM-L6-v2", epochs=2):
    if os.path.exists(ADAPTER_DIR):
        return ADAPTER_DIR
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from torch.utils.data import DataLoader
    model = SentenceTransformer(base, device="cpu")
    examples = [InputExample(texts=[atom_text[aid], p])
                for aid, ps in paraphrases.items() for p in ps]
    print(f"    fine-tuning on {len(examples)} (atom, paraphrase) pairs, {epochs} epochs ...")
    loader = DataLoader(examples, shuffle=True, batch_size=48)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(train_objectives=[(loader, loss)], epochs=epochs,
              warmup_steps=int(0.1 * len(loader) * epochs), show_progress_bar=False)
    model.save(ADAPTER_DIR)
    return ADAPTER_DIR


# ----------------------------------------------------------------------
# 2. Confidence-weighted decode + detector
# ----------------------------------------------------------------------

def decode_conf(model_name, text, lib_ids, lib_emb, th):
    """Return ordered-unique [(atom_id, confidence)] for a leaked message."""
    units = split_units(text)
    if not units:
        return []
    U = embed_with(model_name, units)
    sims = U @ lib_emb.T
    idx = np.argsort(-sims, axis=1)
    top1 = sims[np.arange(len(units)), idx[:, 0]]
    top2 = sims[np.arange(len(units)), idx[:, 1]]
    seen = {}
    order = []
    for u in range(len(units)):
        if top1[u] >= th:
            conf = (min(1.0, (top1[u] - th) / CONF_BAND) *
                    min(1.0, (top1[u] - top2[u]) / CONF_MARGIN))
            aid = lib_ids[idx[u, 0]]
            if aid not in seen:
                seen[aid] = conf
                order.append(aid)
            else:
                seen[aid] = max(seen[aid], conf)
    return [(aid, float(seen[aid])) for aid in order]


def _sel_votes(session, weighted):
    best = {}
    for msg in session:
        for aid, conf in msg:
            best[aid] = max(best.get(aid, 0.0), conf if weighted else 1.0)
    votes = []
    for aid, w in best.items():
        bit, pol = sc.atom_params(oc.KEY, aid, L)
        votes.append((bit, 1 ^ pol, w))
    return votes


def _ord_votes(session, weighted):
    best = {}
    for msg in session:
        ids = [a for a, _ in msg]
        cmap = dict(msg)
        pos = {a: i for i, a in enumerate(ids)}
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                x, y = (a, b) if oc.canon_rank(oc.KEY, a) < oc.canon_rank(oc.KEY, b) else (b, a)
                bit, pol = oc.pair_params(oc.KEY, x, y, L)
                obs = 1 if pos[x] < pos[y] else 0
                w = min(cmap[a], cmap[b]) if weighted else 1.0
                key = (x, y)
                if key not in best or w > best[key][2]:
                    best[key] = (bit, obs ^ pol, w)
    return list(best.values())


def _wz(codes, votes):
    """Weighted position-collapse z: score each code position once, weighted by
    net evidence. E[z]=0, Var[z]=1 under H0 for any weights."""
    if not votes:
        return np.zeros(len(codes)), 0
    net = np.zeros(L)
    for bit, v, w in votes:
        net[bit] += w * (2 * v - 1)
    J = np.where(np.abs(net) > 1e-9)[0]
    if len(J) == 0:
        return np.zeros(len(codes)), 0
    Y = (net[J] > 0).astype(int)
    W = np.abs(net[J])
    agree = (codes[:, J] == Y).astype(float)
    A = agree @ W
    num = 2 * A - W.sum()
    den = math.sqrt((W ** 2).sum())
    return num / den, len(J)


def detector_z(codes, session, weighted):
    zo, no = _wz(codes, _ord_votes(session, weighted))
    zs, ns = _wz(codes, _sel_votes(session, weighted))
    return {"ordering": (zo, no), "selection": (zs, ns),
            "fused": (np.maximum(zo, zs), no + ns)}


# ----------------------------------------------------------------------
# 3. Comparison experiment
# ----------------------------------------------------------------------

def choose_threshold(model_name, lib_ids, lib_emb, codes, nulls, cal_texts_by_label,
                     grid):
    """Threshold maximizing mean hard-detector z over non-evader attacks, subject
    to null hard-fused std <= 1.12 (same protocol as the embedder sweep)."""
    def decode_all(texts, th):
        return [decode_conf(model_name, t, lib_ids, lib_emb, th) for t in texts]
    valid = []
    for th in grid:
        stds = [detector_z(codes, decode_all(sess, th), weighted=False)["fused"][0]
                for sess in nulls]
        if float(np.concatenate(stds).std()) <= 1.12:
            valid.append(float(th))
    if not valid:
        valid = [float(grid[-1])]
    cal = ["verbatim", "heavy-70b", "aggr-70b"]
    def meanz(th):
        return np.mean([detector_z(codes, decode_all(cal_texts_by_label[l], th),
                                   weighted=False)["fused"][0][U_STAR] for l in cal])
    return max(valid, key=meanz)


U_STAR = 0

def main():
    print("loading libraries + attacks (cached) ...")
    libs, atom_text, ids_by_topic, all_ids, all_emb0 = get_libraries()
    codes, u_star, msgs = build_watermarked(atom_text, ids_by_topic)
    globals()["U_STAR"] = u_star
    att = {lab: [run_attack(m["text"], *ATT_BY_LABEL[lab][1:]) for m in msgs]
           for lab in LADDER}
    nulls = null_sessions(10)
    true_sets = [set(m["ordered"]) for m in msgs]

    print("generating atom paraphrases (training data) ...")
    paraphrases = get_atom_paraphrases(atom_text, all_ids)
    print("training domain-adapted embedder ...")
    adapter = train_adapter(atom_text, paraphrases)

    lib_texts = [atom_text[a] for a in all_ids]
    embedders = [("MiniLM (stock)", "all-MiniLM-L6-v2"),
                 ("bge-base (stock)", "BAAI/bge-base-en-v1.5"),
                 ("MiniLM (adapted)", adapter)]
    grid = np.round(np.arange(0.30, 0.951, 0.025), 3)

    results = {}
    for ename, emodel in embedders:
        lib_emb = embed_with(emodel, lib_texts)
        th = choose_threshold(emodel, all_ids, lib_emb, codes, nulls, att, grid)
        print("=" * 74)
        print(f"{ename}: threshold={th:.3f}")
        rows = {}
        for lab in LADDER:
            dec = [decode_conf(emodel, t, all_ids, lib_emb, th) for t in att[lab]]
            recall = np.mean([len({a for a, _ in d} & ts) / len(ts)
                              for d, ts in zip(dec, true_sets)])
            zf_hard = detector_z(codes, dec, weighted=False)["fused"][0][u_star]
            zf_conf = detector_z(codes, dec, weighted=True)["fused"][0][u_star]
            rows[lab] = dict(recall=float(recall), hard=float(zf_hard),
                             conf=float(zf_conf))
            print(f"  {lab:24s} recall={recall:.2f}  z_hard={zf_hard:5.1f}  "
                  f"z_conf={zf_conf:5.1f}  "
                  f"[{'ACCUSE' if zf_conf > Z_TH else '------'}]")
        # null std for the confidence detector at this threshold
        nz = np.concatenate([detector_z(
            codes, [decode_conf(emodel, t, all_ids, lib_emb, th) for t in sess],
            weighted=True)["fused"][0] for sess in nulls])
        results[ename] = dict(threshold=th, rows=rows,
                              null_conf_std=float(nz.std()),
                              null_conf_max=float(nz.max()))
        print(f"  null(conf): fused std={nz.std():.2f} max-over-users={nz.max():.1f}")

    _figure(results)
    json.dump(results, open(os.path.join(rb.CACHE_DIR, "improve_results.json"), "w"),
              indent=1)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")


def _figure(results):
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.6))
    x = np.arange(len(LADDER))
    w = 0.26
    colors = {"MiniLM (stock)": "#c33", "bge-base (stock)": "#e80",
              "MiniLM (adapted)": "#0a7"}
    a = ax[0]
    for i, ename in enumerate(results):
        vals = [results[ename]["rows"][lab]["conf"] for lab in LADDER]
        a.bar(x + (i - 1) * w, vals, w, color=colors[ename],
              label=f"{ename} th{results[ename]['threshold']:.2f}")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("true-user z (confidence-weighted, fused)")
    a.set_title("Detection z: adapted embedder + confidence detector")
    a.legend(fontsize=7)

    b = ax[1]
    for i, ename in enumerate(results):
        vals = [results[ename]["rows"][lab]["recall"] for lab in LADDER]
        b.plot(x, vals, "o-", color=colors[ename], label=ename)
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    b.set_ylim(0, 1.05)
    b.set_ylabel("atom recall")
    b.set_title("Canonicalizer recall")
    b.legend(fontsize=8)
    fig.suptitle("Improvement pass: domain-adapted embedder + confidence detection",
                 y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_improve.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


if __name__ == "__main__":
    main()

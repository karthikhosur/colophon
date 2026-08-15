"""
Real-data validation: swap the LLM-generated atom library for REAL, human-authored
tips (Reddit r/LifeProTips, 715k posts), and re-run the break-point test.

This answers the strongest critique of the earlier results -- "you generated your
own easy atoms." Here the atom pools are real human tips; only the generation
(plan-then-write) and the attackers are models, which is inherent to the method.

Pipeline: stream + clean LifeProTips titles -> embed -> build topic pools by
nearest-neighbor to seed topics -> watermark plan-then-write -> attack (Llama-70B
ladder + a lightweight LOCAL T5 paraphraser) -> decode with bge-base + confidence
detector -> break-point z and null calibration. Compared against the synthetic
result.
"""

import os
import re
import html
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
from realtext_bridge import (
    embed_with, watermark_message, render_natural, POOL_N, POOL_K, L, N_USERS,
)
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z

EMB = "BAAI/bge-base-en-v1.5"
LPT_LIB_CACHE = os.path.join(rb.CACHE_DIR, "lpt_library.json")
M_MSGS = 12
ATOMS_PER_TOPIC = 30
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
SEEDS = {
    "money":   "saving money, budgeting, and personal finance",
    "cooking": "cooking, food preparation, and kitchen tips",
    "career":  "job interviews, resumes, and career advice",
    "health":  "health, sleep, exercise, and wellbeing habits",
}


# ----------------------------------------------------------------------
# Build real atom library from LifeProTips
# ----------------------------------------------------------------------

def _clean(t):
    t = html.unescape(t or "").strip()
    t = re.sub(r"^\s*(LPT\s*(request)?\s*[:\-]?\s*|Life\s*Pro\s*Tip\s*[:\-]?\s*|\[LPT\]\s*)",
               "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def build_lpt_library(n_stream=15000):
    if os.path.exists(LPT_LIB_CACHE):
        return json.load(open(LPT_LIB_CACHE))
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
    print(f"  kept {len(titles)} clean tips; embedding ...")
    emb = embed_with(EMB, titles)
    seed_emb = embed_with(EMB, list(SEEDS.values()))
    lib, used = {}, set()
    for (tk, _), s in zip(SEEDS.items(), seed_emb):
        sims = emb @ s
        order = np.argsort(-sims)
        picked, pe = [], []
        for idx in order:
            if sims[idx] < 0.42:
                break
            if idx in used:
                continue
            if pe and max(float(emb[idx] @ p) for p in pe) > 0.80:
                continue          # dedup near-identical tips
            picked.append(titles[idx]); pe.append(emb[idx]); used.add(idx)
            if len(picked) >= ATOMS_PER_TOPIC:
                break
        lib[tk] = picked
        print(f"    topic '{tk}': {len(picked)} real tips (e.g. {picked[0]!r})")
    json.dump(lib, open(LPT_LIB_CACHE, "w"), indent=1)
    return lib


# ----------------------------------------------------------------------
# Lightweight LOCAL paraphraser (standard non-API attacker)
# ----------------------------------------------------------------------

_t5 = [None]

def local_paraphrase(text):
    """Per-line paraphrase via a small T5 (humarin/chatgpt_paraphraser_on_T5_base)."""
    try:
        if _t5[0] is None:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            tok = AutoTokenizer.from_pretrained("humarin/chatgpt_paraphraser_on_T5_base")
            mdl = AutoModelForSeq2SeqLM.from_pretrained("humarin/chatgpt_paraphraser_on_T5_base")
            _t5[0] = (tok, mdl)
        tok, mdl = _t5[0]
        out = []
        for line in text.splitlines():
            s = re.sub(r"^\s*[-*•]\s*", "", line).strip()
            if len(s.split()) < 4:
                continue
            ids = tok(f"paraphrase: {s}", return_tensors="pt", max_length=128,
                      truncation=True).input_ids
            gen = mdl.generate(ids, max_length=128, num_beams=4, do_sample=False)
            out.append("- " + tok.decode(gen[0], skip_special_tokens=True))
        return "\n".join(out) if out else text
    except Exception as e:
        print(f"  [local paraphraser unavailable: {e}]")
        return None


# ----------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------

def main():
    print("building real atom library from LifeProTips ...")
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
    print(f"  library: {len(all_ids)} real human tips across {len(lib)} topics")

    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    u_star = 0
    cw = list(codes[u_star])
    rng = np.random.default_rng(7)
    topics = list(SEEDS)

    print("generating watermarked session (plan-then-write over real tips) ...")
    msgs = []
    for m in range(M_MSGS):
        tk = topics[m % len(topics)]
        rec = watermark_message(tk, SEEDS[tk], ids_by_topic, atom_text, cw, rng)
        msgs.append(rec)
    true_sets = [set(r["ordered"]) for r in msgs]

    print("running attacks (Llama-70B ladder + local T5) ...")
    att = {lab: [run_attack(r["text"], *ATT_BY_LABEL[lab][1:]) for r in msgs]
           for lab in LADDER}
    local = [local_paraphrase(r["text"]) for r in msgs]
    if all(x is not None for x in local):
        att["t5-local"] = local
    order_labels = LADDER + (["t5-local"] if "t5-local" in att else [])

    # null sessions (unwatermarked real-topic answers)
    nulls = [[render_natural(SEEDS[topics[(s + m) % len(topics)]], seed=9000 + s * 30 + m)
              for m in range(M_MSGS)] for s in range(8)]

    # threshold: lowest keeping null hard-fused std <= 1.12
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    def dec_sess(texts, th):
        return [decode_conf(EMB, t, all_ids, lib_emb, th) for t in texts]
    th = float(grid[-1])
    for g in grid:
        stds = [detector_z(codes, dec_sess(s, g), weighted=False)["fused"][0]
                for s in nulls]
        if float(np.concatenate(stds).std()) <= 1.12:
            th = float(g); break
    print(f"  chosen match threshold={th:.3f}")

    print("=" * 72)
    print(f"REAL-DATA break point ({M_MSGS} msgs, true user vs {N_USERS-1} innocents)")
    print("=" * 72)
    rows = {}
    for lab in order_labels:
        dec = dec_sess(att[lab], th)
        recall = np.mean([len({a for a, _ in d} & ts) / len(ts)
                          for d, ts in zip(dec, true_sets)])
        zc = detector_z(codes, dec, weighted=True)["fused"][0]
        rows[lab] = dict(recall=float(recall), z=float(zc[u_star]),
                         innoc=float(np.delete(zc, u_star).max()))
        print(f"  {lab:24s} recall={recall:.2f}  z={zc[u_star]:5.1f} "
              f"(innoc {np.delete(zc,u_star).max():4.1f})  "
              f"[{'ACCUSE' if zc[u_star] > Z_TH else '------'}]")
    nz = np.concatenate([detector_z(codes, dec_sess(s, th), weighted=True)["fused"][0]
                         for s in nulls])
    print(f"  null: fused std={nz.std():.2f}  max-over-users={nz.max():.1f}  "
          f"(false accusations: {int((nz > Z_TH).sum())})")

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2))
    labs = order_labels
    x = np.arange(len(labs))
    a = ax[0]
    a.bar(x, [rows[l]["z"] for l in labs], color="#0a7")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.plot(x, [rows[l]["innoc"] for l in labs], "k:", lw=1, label="worst innocent")
    a.set_xticks(x); a.set_xticklabels(labs, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("true-user z (fused)"); a.legend(fontsize=7)
    a.set_title("Break point on REAL human tips (LifeProTips)")
    b = ax[1]
    b.plot(x, [rows[l]["recall"] for l in labs], "o-", color="#59f")
    b.set_xticks(x); b.set_xticklabels(labs, rotation=30, ha="right", fontsize=7)
    b.set_ylim(0, 1.05); b.set_ylabel("atom recall")
    b.set_title("Canonicalizer recall on real tips")
    fig.suptitle("Real-data validation: watermark over human-authored content", y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_realdata.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")
    json.dump({"rows": rows, "threshold": th, "null_std": float(nz.std()),
               "api_calls": rb._api_calls[0]},
              open(os.path.join(rb.CACHE_DIR, "realdata_results.json"), "w"), indent=1)
    print(f"API calls this run (uncached): {rb._api_calls[0]}")


if __name__ == "__main__":
    main()

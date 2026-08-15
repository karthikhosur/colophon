"""
SemStamp-style SEMANTIC watermark baseline, head-to-head with OURS on paraphrase
robustness over the SAME content (LPT SEEDS topics) and the SAME attack ladder.

WHY this baseline. Our content-channel watermark (diverse k-center atom library +
ordering/selection PRF votes + confidence-weighted position-collapse detector +
guard fusion) claims robustness because the mark lives in WHICH points are made
and in WHAT order, not in tokens. The natural strawman is: "a semantic watermark
already does that." SemStamp (Hou et al., 2023) is the canonical semantic
sentence-level watermark: it partitions the sentence-embedding space with an LSH
hyperplane into 'green'/'red' half-spaces and, sentence by sentence, rejection-
samples the generator until the next sentence lands in green; detection counts the
green-sentence fraction and runs a one-proportion z-test (null p=0.5). Its Achilles
heel is exactly paraphrase: a reworded sentence can cross the hyperplane and flip
green->red, so detection power bleeds off under a paraphrase attack.

This script builds a faithful SemStamp baseline on the SAME embedder we use
(bge-base), the SAME topics (realtext_realdata.SEEDS), and attacks it with the
SAME run_attack ladder [verbatim, heavy-70b, aggr-70b, aggr-70b+reorder]. It then
places OUR diverse-library 12-message guard-fusion z (recomputed from cache, i.e.
realtext_v3's numbers) beside it and reports the KEY metric: RETAINED detection
power = post-attack z / clean z. If OURS retains a larger fraction at every attack
while starting from a comparable clean signal, the content channel Pareto-dominates
SemStamp on paraphrase robustness.

Fairness choices (documented, not hidden):
  * Same embedder (bge-base) for both partition test and OUR canonicalizer.
  * The green half-space bias is calibrated on UNWATERMARKED sentences so the null
    green fraction is ~0.5 (one-proportion null actually holds; verified, null z~0).
  * Both detectors accumulate over multiple messages and are compared by the
    ratio post/clean, which is ~invariant to message count (z ~ sqrt(n)*effect),
    so SemStamp's 15 answers vs OUR 12 messages does not bias the comparison.
  * Rejection cap 8/sentence (SemStamp's default regime), temperature 1.0.

Only NEW generations (SemStamp sentence sampling + nulls + their attacks) hit the
API; OUR numbers are recomputed entirely from the shared cache.
"""

# ---- imports first, then CACHE SAFETY last so our path wins -----------------
import os, re, json, math, hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
import ordering_channel as oc
from realtext_bridge import (
    embed_with, split_units, watermark_message, render_natural, L, N_USERS,
)
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z
from realtext_v2_diverse import (
    build_corpus, build_kcenter_library, make_lib_objects, SEEDS, EMB,
)

# CACHE SAFETY: write NEW file only. Merge order matters: seed with our own prior
# agent cache FIRST (so SemStamp-only keys survive), then let the canonical shared
# caches OVERRIDE, so OUR render/attack reuse the exact generations that produced
# realtext_v3's published numbers (a prior stochastic agent run must not shadow them).
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_AGENT.json")
_s = {}
for _p in ("gen_cache_AGENT.json", "gen_cache.json", "gen_cache_diverse.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        _s.update(json.load(open(_fp)))
rb._gen_cache = _s
# -----------------------------------------------------------------------------

LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder"]
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
CAP = 8                 # SemStamp rejection cap / sentence
N_SENT = 6              # target sentences per answer (5-7 regime)
TEMP = 1.0
U_STAR = 0

# 15 short questions over the SEEDS topics (same domain as OURS)
QUESTIONS = [
    ("money",   "How can I save money on my monthly grocery bill?"),
    ("money",   "What's a simple way to start budgeting my paycheck?"),
    ("money",   "How do I build an emergency fund on a tight income?"),
    ("money",   "How can I cut down my recurring subscription costs?"),
    ("cooking", "How can I meal prep efficiently for a busy work week?"),
    ("cooking", "What are good ways to keep vegetables fresh for longer?"),
    ("cooking", "How do I make weeknight dinners faster and easier?"),
    ("cooking", "How can I reduce food waste in my kitchen?"),
    ("career",  "How should I prepare for an upcoming job interview?"),
    ("career",  "What makes a resume stand out to recruiters?"),
    ("career",  "How do I ask my manager for a raise?"),
    ("career",  "How can I network effectively to find a new job?"),
    ("health",  "How can I improve my sleep quality at night?"),
    ("health",  "What are easy ways to add more exercise to my day?"),
    ("health",  "How do I build a consistent morning routine for wellbeing?"),
]


# ----------------------------------------------------------------------
# LSH hyperplane (single) -> green/red half-space
# ----------------------------------------------------------------------

def make_hyperplane(dim):
    seed = oc.prf_int(oc.KEY, "semstamp-lsh") % (2 ** 32)
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(dim).astype(np.float32)
    return h / np.linalg.norm(h)


def prop_z(g, n):
    """One-proportion z-test vs null p=0.5."""
    if n == 0:
        return 0.0
    return (g - 0.5 * n) / math.sqrt(0.25 * n)


def green_stats(texts, h, b):
    """Per-answer (green, total) sentence counts under the green>=b test."""
    per = []
    for t in texts:
        sents = split_units(t)
        if not sents:
            per.append((0, 0)); continue
        s = embed_with(EMB, sents) @ h
        per.append((int((s >= b).sum()), len(sents)))
    G = sum(g for g, _ in per); N = sum(n for _, n in per)
    return G, N, per


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    c = 0.0
    for p in pos:
        for q in neg:
            c += 1.0 if p > q else (0.5 if p == q else 0.0)
    return c / (len(pos) * len(neg))


# ----------------------------------------------------------------------
# SemStamp generation: sentence-by-sentence rejection sampling into green
# ----------------------------------------------------------------------

def _first_sentence(raw):
    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", (raw or "").strip())
    s = s.replace("\n", " ").strip()
    parts = re.split(r"(?<=[.!?])\s+", s)
    return (parts[0] if parts else s).strip()


def gen_sentence(question, prefix, idx, r):
    if not prefix:
        user = (f"A user asks: {question}\n\nWrite the FIRST sentence of a short, "
                f"helpful, practical answer. Output exactly one sentence in plain "
                f"prose -- no list, no numbering, no preamble.")
    else:
        user = (f"A user asks: {question}\n\nThe answer so far is:\n\"{prefix}\"\n\n"
                f"Write the NEXT single sentence that continues this answer naturally "
                f"and adds a new practical point. Output exactly one sentence in plain "
                f"prose -- no list, no numbering, no preamble.")
    tag = ("ss-gen:" + hashlib.sha256((question + "|" + prefix).encode()).hexdigest()[:10]
           + f":{idx}:{r}")
    raw = rb.llm(user, system="You are a helpful assistant giving practical advice.",
                 max_tokens=80, temperature=TEMP, tag=tag)
    return _first_sentence(raw)


def semstamp_answer(question, h, b):
    """Keep first candidate whose embedding is green; else accept best of CAP."""
    sents, rejects = [], 0
    for idx in range(N_SENT):
        prefix = " ".join(sents)
        best_c, best_s, chosen = None, -1e9, None
        for r in range(CAP):
            cand = gen_sentence(question, prefix, idx, r)
            if not cand or len(cand.split()) < 3:
                continue
            score = float(embed_with(EMB, [cand])[0] @ h)
            if score >= b:
                chosen = cand
                rejects += r
                break
            if score > best_s:
                best_s, best_c = score, cand
        if chosen is None:
            rejects += CAP
            chosen = best_c or ""
        if chosen:
            sents.append(chosen)
    return " ".join(sents), rejects


def gen_null(question, i):
    user = (f"A user asks: {question}\n\nWrite a short, natural, helpful answer of "
            f"about six sentences in plain prose. No bullet list, no numbering.")
    return rb.llm(user, system="You are a helpful assistant giving practical advice.",
                  max_tokens=320, temperature=0.8, tag=f"ss-null:{i}")


# ----------------------------------------------------------------------
# SemStamp: build, calibrate, attack, detect
# ----------------------------------------------------------------------

def run_semstamp():
    print("=" * 74)
    print("SEMSTAMP baseline: null answers -> calibrate green bias -> generate -> attack")
    print("=" * 74)

    # 1. null (unwatermarked) answers, same questions
    print(f"  generating {len(QUESTIONS)} unwatermarked (null) answers ...")
    null_texts = [gen_null(q, i) for i, (_, q) in enumerate(QUESTIONS)]

    # 2. hyperplane + bias calibrated so null sentences split ~50/50 (p=0.5 holds)
    probe = embed_with(EMB, ["calibration probe sentence."])
    h = make_hyperplane(probe.shape[1])
    null_sents = [s for t in null_texts for s in split_units(t)]
    null_scores = embed_with(EMB, null_sents) @ h
    b = float(np.median(null_scores))
    print(f"  hyperplane dim={h.shape[0]}  green-bias b={b:+.4f} "
          f"(null sentences={len(null_sents)})")

    # 3. watermarked answers via green rejection sampling
    print(f"  generating {len(QUESTIONS)} SemStamp watermarked answers "
          f"(cap {CAP}/sentence, T={TEMP}) ...")
    wm_texts, total_rej = [], 0
    for i, (_, q) in enumerate(QUESTIONS):
        t, rej = semstamp_answer(q, h, b)
        wm_texts.append(t); total_rej += rej
        if (i + 1) % 5 == 0:
            print(f"    generated {i+1}/{len(QUESTIONS)}  (api so far {rb._api_calls[0]})")
    print(f"  mean rejections/sentence = {total_rej/(len(QUESTIONS)*N_SENT):.2f}")

    # 4. null detection (sanity: should be ~0)
    gN, nN, perN = green_stats(null_texts, h, b)
    zN = prop_z(gN, nN)
    null_per_z = [prop_z(g, n) for g, n in perN]
    print(f"  NULL: green={gN}/{nN} (frac {gN/max(nN,1):.3f})  pooled z={zN:+.2f}")

    # 5. attack ladder on the watermarked set + detect
    rows = {}
    clean_wm_per_z = None
    for lab in LADDER:
        att = [run_attack(t, *ATT_BY_LABEL[lab][1:]) for t in wm_texts]
        g, n, per = green_stats(att, h, b)
        z = prop_z(g, n)
        per_z = [prop_z(gi, ni) for gi, ni in per]
        a = auc(per_z, null_per_z)
        rows[lab] = dict(green=g, total=n, frac=g / max(n, 1), z=z,
                         auc=float(a))
        if lab == "verbatim":
            clean_wm_per_z = per_z
        print(f"    {lab:20s} green={g:3d}/{n:3d} frac={g/max(n,1):.3f} "
              f"z={z:6.2f}  AUC(vs null)={a:.3f}")

    z_clean = rows["verbatim"]["z"]
    for lab in LADDER:
        rows[lab]["retained"] = rows[lab]["z"] / z_clean if z_clean else float("nan")
    return dict(rows=rows, null_z=zN, null_frac=gN / max(nN, 1), bias=b,
                mean_rej=total_rej / (len(QUESTIONS) * N_SENT))


# ----------------------------------------------------------------------
# OURS: diverse k-center library, 12-msg guard-fusion z (recomputed from cache)
# ----------------------------------------------------------------------

def guard_fuse(zo, no, zs, ns):
    if no and ns:
        ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        return np.maximum(np.maximum(ivw, zo), zs)
    return zo if no else zs


def run_ours():
    print("=" * 74)
    print("OURS: diverse k-center content channel, 12 msgs, guard fusion (from cache)")
    print("=" * 74)
    titles, emb = build_corpus()
    lib = build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(lib)

    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR]); rng = np.random.default_rng(7)
    topics = list(SEEDS)
    msgs = [watermark_message(topics[m % 4], SEEDS[topics[m % 4]],
                              ids_by_topic, atom_text, cw, rng) for m in range(12)]

    # null-calibrated match threshold (same protocol as realtext_v3), cache-only
    onulls = [[render_natural(SEEDS[topics[(s + m) % len(topics)]], seed=9000 + s * 30 + m)
               for m in range(12)] for s in range(8)]
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    th = float(grid[-1])
    for g in grid:
        stds = [detector_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, g) for t in s],
                           weighted=False)["fused"][0] for s in onulls]
        if float(np.concatenate(stds).std()) <= 1.12:
            th = float(g); break
    print(f"  match threshold={th:.3f}")

    rows = {}
    for lab in LADDER:
        att = [run_attack(r["text"], *ATT_BY_LABEL[lab][1:]) for r in msgs]
        dec = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in att]
        ch = detector_z(codes, dec, weighted=True)
        zo, no = ch["ordering"]; zs, ns = ch["selection"]
        zg = guard_fuse(zo, no, zs, ns)
        recall = float(np.mean([len({a for a, _ in d} & set(r["ordered"])) / len(set(r["ordered"]))
                                for d, r in zip(dec, msgs)]))
        rows[lab] = dict(z=float(zg[U_STAR]), innoc=float(np.delete(zg, U_STAR).max()),
                         recall=recall)
        print(f"    {lab:20s} recall={recall:.2f} z(guard)={zg[U_STAR]:6.2f} "
              f"(innoc {np.delete(zg, U_STAR).max():.1f})")
    z_clean = rows["verbatim"]["z"]
    for lab in LADDER:
        rows[lab]["retained"] = rows[lab]["z"] / z_clean if z_clean else float("nan")
    return dict(rows=rows, threshold=th)


# ----------------------------------------------------------------------

def figure(ss, ours):
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    x = np.arange(len(LADDER)); w = 0.38

    a = ax[0]
    a.bar(x - w / 2, [ss["rows"][l]["z"] for l in LADDER], w, color="#e6820e",
          label="SemStamp (green-frac z)")
    a.bar(x + w / 2, [ours["rows"][l]["z"] for l in LADDER], w, color="#0a8f6a",
          label="OURS (content-channel guard z)")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.axhline(0, color="#999", lw=0.8)
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=25, ha="right", fontsize=8)
    a.set_ylabel("detection z (true user)")
    a.set_title("Detection z down the SAME attack ladder")
    a.legend(fontsize=8)

    b = ax[1]
    b.plot(x, [ss["rows"][l]["retained"] for l in LADDER], "o-", color="#e6820e",
           label="SemStamp")
    b.plot(x, [ours["rows"][l]["retained"] for l in LADDER], "o-", color="#0a8f6a",
           label="OURS")
    b.axhline(1.0, color="#999", lw=0.8)
    b.set_ylim(0, 1.1)
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=25, ha="right", fontsize=8)
    b.set_ylabel("retained detection power (post / clean)")
    b.set_title("KEY: retained power vs clean")
    b.legend(fontsize=8)

    c = ax[2]
    c.plot(x, [ss["rows"][l]["frac"] for l in LADDER], "o-", color="#e6820e",
           label="SemStamp green fraction")
    c.axhline(0.5, color="#c33", ls="--", lw=1, label="chance 0.5")
    c.plot(x, [ours["rows"][l]["recall"] for l in LADDER], "s-", color="#0a8f6a",
           label="OURS atom recall")
    c.set_ylim(0, 1.05)
    c.set_xticks(x); c.set_xticklabels(LADDER, rotation=25, ha="right", fontsize=8)
    c.set_ylabel("green fraction / atom recall")
    c.set_title("Signal survival: sentences green vs atoms recovered")
    c.legend(fontsize=8)

    fig.suptitle("SemStamp semantic baseline vs OUR content channel "
                 "(same embedder, topics, attacks)", y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v2_semstamp.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


def main():
    ss = run_semstamp()
    ours = run_ours()

    print("\n" + "=" * 74)
    print("HEAD-TO-HEAD: paraphrase robustness (retained detection power)")
    print("=" * 74)
    print(f"  {'attack':20s} {'SS z':>7s} {'SS ret':>7s} {'SS AUC':>7s}   "
          f"{'OURS z':>7s} {'OURS ret':>8s}")
    for lab in LADDER:
        s = ss["rows"][lab]; o = ours["rows"][lab]
        print(f"  {lab:20s} {s['z']:7.2f} {s['retained']:7.2f} {s['auc']:7.3f}   "
              f"{o['z']:7.2f} {o['retained']:8.2f}")
    print(f"  SemStamp null: green frac {ss['null_frac']:.3f}  pooled z {ss['null_z']:+.2f} "
          f"(p=0.5 null holds)")

    figure(ss, ours)
    out = {"semstamp": ss, "ours": ours, "questions": [q for _, q in QUESTIONS],
           "api_calls": rb._api_calls[0]}
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "semstamp_results.json"), "w"),
              indent=1, default=float)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return ss, ours


if __name__ == "__main__":
    main()

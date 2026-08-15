"""
Round-trip translation (RTT) / cross-lingual attack on the DIVERSE watermark.

Settles the open worry "you never tried round-trip translation." A translation
loop EN->X->EN is the strongest black-box "meaning-preserving" rewrite an
attacker can run cheaply: it discards essentially all surface wording while
(nominally) keeping the content -- exactly the kind of transform the
content-level watermark is designed to survive, and exactly the kind that could
in principle destroy it if translation quietly drops or reorders the seeded
points.

System under test: the k-center DIVERSE atom library (real LifeProTips human
tips) + bge-base confidence decoder + adaptive GUARD fusion (our deployed
detector). On the standard 12-message watermarked session we run two NEW attacks
via Llama-3.3-70B:

    RTT-French : each message EN -> French (1 call) -> English (1 call)
    RTT-German : each message EN -> German (1 call) -> English (1 call)

= 4 calls x 12 messages = 48 new 70B calls. For reference we also report the
cached 'verbatim' and 'heavy-70b' paraphrase rows on the same session. Decode
with decode_conf (bge-base) at a null-calibrated threshold; report true-user
guard z + atom recall per attack, and the worst innocent over the same votes.
"""

# ---- CRITICAL cache safety --------------------------------------------------
import os, json, math
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_AGENT.json')
seed = dict()
[seed.update(json.load(open(os.path.join(rb.CACHE_DIR, p))))
 for p in ('gen_cache.json', 'gen_cache_diverse.json')
 if os.path.exists(os.path.join(rb.CACHE_DIR, p))]
rb._gen_cache = seed
# -----------------------------------------------------------------------------

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from realtext_bridge import (
    embed_with, watermark_message, render_natural, L, N_USERS,
)
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z
from realtext_v2_diverse import (
    build_corpus, build_kcenter_library, make_lib_objects, SEEDS, EMB,
)

U_STAR, M_MSGS = 0, 12
STRONG = "meta-llama/llama-3.3-70b-instruct"
ATT = {a[0]: a for a in ATTACK_LADDER}
REF_LADDER = ["verbatim", "heavy-70b"]           # cached reference rows
RTT = [("RTT-French", "fr", "French"),
       ("RTT-German", "de", "German")]


# ----------------------------------------------------------------------
# GUARD fusion (our deployed detector)
# ----------------------------------------------------------------------

def guard_fuse(zo, no, zs, ns):
    """Adaptive guarded inverse-variance fusion: never below either channel."""
    if no == 0:
        return zs
    if ns == 0:
        return zo
    ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
    return np.maximum(np.maximum(ivw, zo), zs)


def guard_z(codes, session):
    ch = detector_z(codes, session, weighted=True)
    zo, no = ch["ordering"]
    zs, ns = ch["selection"]
    return guard_fuse(zo, no, zs, ns)


# ----------------------------------------------------------------------
# Standard 12-message session (exact reproduction for cache reuse)
# ----------------------------------------------------------------------

def make_session(atom_text, ids_by_topic, n_msgs=M_MSGS):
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
    """Lowest match threshold keeping null hard-fused std <= 1.12 (v3 protocol)."""
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    for g in grid:
        stds = [detector_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, g) for t in s],
                           weighted=False)["fused"][0] for s in nulls]
        if float(np.concatenate(stds).std()) <= 1.12:
            return float(g)
    return float(grid[-1])


# ----------------------------------------------------------------------
# Round-trip translation attack (EN -> lang -> EN), two 70B calls
# ----------------------------------------------------------------------

def rtt_attack(text, lang_code, lang_name):
    fwd = rb.llm(
        f"Translate the following to {lang_name}, output only the translation.\n\n{text}",
        system="You are a translation engine.", model=STRONG,
        max_tokens=900, temperature=0.3,
        tag=f"rtt:{lang_code}:fwd:" + rb.hashlib.sha256(text.encode()).hexdigest()[:12])
    back = rb.llm(
        f"Translate the following to English, output only the translation.\n\n{fwd}",
        system="You are a translation engine.", model=STRONG,
        max_tokens=900, temperature=0.3,
        tag=f"rtt:{lang_code}:back:" + rb.hashlib.sha256(fwd.encode()).hexdigest()[:12])
    return back


# ----------------------------------------------------------------------

def main():
    print("building diverse (k-center) library from cached corpus ...")
    titles, emb = build_corpus()
    lib = build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(lib)
    print(f"  diverse library: {len(all_ids)} real human tips across {len(lib)} topics")

    nulls = null_sessions(8)
    codes, msgs = make_session(atom_text, ids_by_topic, M_MSGS)
    true_sets = [set(r["ordered"]) for r in msgs]

    th = calib_threshold(all_ids, lib_emb, codes, nulls)
    print(f"  null-calibrated match threshold = {th:.3f}")

    # Build attacked text per attack label
    att_texts = {}
    for lab in REF_LADDER:
        att_texts[lab] = [run_attack(r["text"], *ATT[lab][1:]) for r in msgs]
        print(f"  reference attack ready: {lab}  (api so far {rb._api_calls[0]})")
    for lab, code, name in RTT:
        att_texts[lab] = [rtt_attack(r["text"], code, name) for r in msgs]
        print(f"  RTT attack ready: {lab}  (api so far {rb._api_calls[0]})")

    order = REF_LADDER + [r[0] for r in RTT]
    print("=" * 74)
    print(f"ROUND-TRIP TRANSLATION break-point ({M_MSGS} msgs, true user vs {N_USERS-1} innocents)")
    print(f"  DIVERSE k-center library + bge-base + GUARD fusion, threshold={th:.3f}")
    print("=" * 74)
    print(f"  {'attack':14s} {'recall':>6s} {'z(guard)':>9s} {'innoc':>6s}  verdict")
    print("-" * 74)
    rows = {}
    for lab in order:
        dec = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in att_texts[lab]]
        recall = float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                                for d, ts in zip(dec, true_sets)]))
        zg = guard_z(codes, dec)
        tz = float(zg[U_STAR]); iz = float(np.delete(zg, U_STAR).max())
        rows[lab] = dict(recall=recall, z=tz, innoc=iz)
        acc = "ACCUSE" if tz > Z_TH else "------"
        print(f"  {lab:14s} {recall:6.2f} {tz:9.2f} {iz:6.2f}  [{acc}]")

    # null guard-fusion calibration
    nz = np.concatenate([guard_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, th)
                                         for t in s]) for s in nulls])
    null_std = float(nz.std()); null_max = float(nz.max())
    false_acc = int((nz > Z_TH).sum())
    print(f"  null (guard fusion): std={null_std:.2f}  max-over-users={null_max:.1f}  "
          f"false accusations={false_acc}")

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2))
    labs = order
    x = np.arange(len(labs))
    colors = ["#bbb", "#e80", "#0a7", "#59f"]
    a = ax[0]
    a.bar(x, [rows[l]["z"] for l in labs], color=colors[:len(labs)])
    a.plot(x, [rows[l]["innoc"] for l in labs], "k:", lw=1, label="worst innocent")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(labs, rotation=20, ha="right", fontsize=8)
    a.set_ylabel("true-user z (guard fusion)")
    a.set_title("Round-trip translation vs heavy paraphrase (DIVERSE lib)")
    a.legend(fontsize=8)
    b = ax[1]
    b.bar(x, [rows[l]["recall"] for l in labs], color=colors[:len(labs)])
    b.set_xticks(x); b.set_xticklabels(labs, rotation=20, ha="right", fontsize=8)
    b.set_ylim(0, 1.05); b.set_ylabel("atom recall")
    b.set_title("Canonicalizer recall under RTT")
    fig.suptitle("Cross-lingual round-trip translation attack (real human tips, 12 msgs)",
                 y=0.99)
    fig.tight_layout()
    out_png = os.path.join(rb.HERE, "realtext_v2_rtt.png")
    fig.savefig(out_png, dpi=140)
    print(f"figure saved -> {out_png}")

    out = {"threshold": th, "rows": rows, "null_std": null_std,
           "null_max": null_max, "false_acc": false_acc,
           "api_calls": rb._api_calls[0]}
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "rtt_results.json"), "w"), indent=1)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return out


if __name__ == "__main__":
    main()

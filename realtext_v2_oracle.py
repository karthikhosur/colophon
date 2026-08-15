"""
Oracle-canonicalizer ablation: is aggressive-attacker evasion channel-erasure
or recognizer-limited?

The canonicalizer (nearest-library-neighbour recognizer) is an untrained heuristic
and the measured pipeline ceiling. When an aggressive 70B paraphrase drops the
deployed GUARD-fused true-user z below the accusation line, we cannot tell from
the detection number alone WHY: did the attacker actually ERASE the watermark
content (channel-limited, fundamental), or did the content survive but the
recognizer mis-mapped the paraphrased atoms (recognizer-limited, fixable)?

This ablation separates the two by scoring the SAME watermarked session under two
decoders and the SAME GUARD-fused detector:

  (a) REAL  = decode_conf(bge-base, attacked_text, ...) at the null-calibrated
              threshold -- the deployed recognizer, warts and all.
  (b) ORACLE= decode each message straight to its TRUE intended atoms in the
              intended order (confidence 1.0) -- the channel with PERFECT
              recognition, i.e. an upper bound that assumes all content survived.

Per attack: guard z(real), guard z(oracle), gap, and attribution:
  z(oracle) >> Z_TH while z(real) < Z_TH  ->  RECOGNIZER-LIMITED (fixable)
  z(oracle) also low                      ->  CHANNEL-LIMITED  (fundamental)

HONESTY: the ORACLE is only well-defined when the attack PRESERVES content, so we
restrict the ladder to content-preserving attacks [verbatim, heavy-70b, aggr-70b,
aggr-70b x2]. For reorder/inject attacks the intended atom set/order is altered,
so a clean "intended atoms" oracle is ill-defined -- those are deliberately
excluded from the oracle comparison.

Run on the DIVERSE k-center library (the system under test) AND on the SYNTHETIC
library (rb.get_libraries) for comparison, both with GUARD fusion.
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- reuse (do NOT reimplement) -------------------------------------------------
import realtext_bridge as rb
from realtext_bridge import embed_with, watermark_message, N_USERS, L
from realtext_attack_sweep import (
    run_attack, ATTACK_LADDER, Z_TH, build_watermarked, null_sessions,
)
from realtext_improve import decode_conf, detector_z
from realtext_realdata import SEEDS, EMB
import realtext_v2_diverse as v2d   # build_corpus / build_kcenter_library / make_lib_objects
#                                    (its import also flips rb cache -> we override below)

# ---- CRITICAL cache safety (AFTER imports so v2d's own reset does not win) ------
# NOTE: the DIVERSE llama-3.3-70b "aggr-70b" attack texts were never persisted in
# the two shared caches, so a fresh run regenerates them at temperature 0.8 (i.e.
# nondeterministically). We therefore ALSO seed from our own AGENT cache: the first
# run pins ONE real attack realization there (exactly how every other script caches
# its attacks), and every subsequent run reads it back -> stable, reproducible z.
import os, json
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_AGENT.json')
_seed = dict()
[_seed.update(json.load(open(os.path.join(rb.CACHE_DIR, p))))
 for p in ('gen_cache.json', 'gen_cache_diverse.json', 'gen_cache_AGENT.json')
 if os.path.exists(os.path.join(rb.CACHE_DIR, p))]
rb._gen_cache = _seed
# -------------------------------------------------------------------------------

ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
# content-PRESERVING ladder only (oracle is well-defined)
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b x2"]
U_STAR = 0
M_MSGS = 12
GRID = np.round(np.arange(0.45, 0.86, 0.025), 3)


# ----------------------------------------------------------------------
# GUARD fusion (our deployed detector)
# ----------------------------------------------------------------------

def guard_z(codes, session):
    """GUARD-fused per-user z from the confidence-weighted channel detector.
    guard = max( sqrt(no)*zo+sqrt(ns)*zs)/sqrt(no+ns), zo, zs )  when both live,
    else the single live channel."""
    ch = detector_z(codes, session, weighted=True)
    zo, no = ch["ordering"]
    zs, ns = ch["selection"]
    if no > 0 and ns > 0:
        comb = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        g = np.maximum(np.maximum(comb, zo), zs)
    elif no > 0:
        g = zo
    elif ns > 0:
        g = zs
    else:
        g = np.zeros(len(codes))
    return g, int(no), int(ns)


def attribute(z_real, z_oracle):
    if z_real > Z_TH:
        return "OK (both accuse)"
    if z_oracle > Z_TH:
        return "RECOGNIZER-LIMITED"
    return "CHANNEL-LIMITED"


# ----------------------------------------------------------------------
# Null-calibrated deployed threshold (lowest th keeping null hard-fused std<=cap)
# ----------------------------------------------------------------------

def calibrate(all_ids, lib_emb, codes, nulls, cap=1.12):
    def dec(texts, th):
        return [decode_conf(EMB, t, all_ids, lib_emb, th) for t in texts]
    th = float(GRID[-1])
    for g in GRID:
        stds = [detector_z(codes, dec(s, g), weighted=False)["fused"][0] for s in nulls]
        if float(np.concatenate(stds).std()) <= cap:
            th = float(g)
            break
    return th


# ----------------------------------------------------------------------
# One library: build session, attack, REAL vs ORACLE guard z
# ----------------------------------------------------------------------

def evaluate(name, atom_text, ids_by_topic, all_ids, codes, msgs, nulls):
    print("=" * 78)
    print(f"LIBRARY: {name}   ({len(all_ids)} atoms, {len(ids_by_topic)} topics)")
    lib_emb = embed_with(EMB, [atom_text[a] for a in all_ids])
    true_sets = [set(m["ordered"]) for m in msgs]

    th = calibrate(all_ids, lib_emb, codes, nulls)
    print(f"  null-calibrated deployed threshold = {th:.3f}")

    # ORACLE session: intended atoms, intended order, confidence 1.0 (attack-independent)
    oracle_session = [[(aid, 1.0) for aid in m["ordered"]] for m in msgs]
    g_or, no_o, ns_o = guard_z(codes, oracle_session)
    z_oracle = float(g_or[U_STAR])
    innoc_or = float(np.delete(g_or, U_STAR).max())
    print(f"  ORACLE guard z (true user) = {z_oracle:5.2f}  "
          f"(no={no_o} ns={ns_o}, worst innocent {innoc_or:4.1f})  "
          f"-- perfect-recognition ceiling, same for every content-preserving attack")

    rows = {}
    for lab in LADDER:
        att_texts = [run_attack(m["text"], *ATT_BY_LABEL[lab][1:]) for m in msgs]
        dec = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in att_texts]
        recall = float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                                for d, ts in zip(dec, true_sets)]))
        g_re, no_r, ns_r = guard_z(codes, dec)
        z_real = float(g_re[U_STAR])
        innoc_re = float(np.delete(g_re, U_STAR).max())
        gap = z_oracle - z_real
        attr = attribute(z_real, z_oracle)
        rows[lab] = dict(z_real=z_real, z_oracle=z_oracle, gap=gap, recall=recall,
                         innoc_real=innoc_re, no=no_r, ns=ns_r, attr=attr)
        acc_r = "ACCUSE" if z_real > Z_TH else "EVADE "
        print(f"  {lab:14s} recall={recall:.2f} | z_real={z_real:5.2f}[{acc_r}] "
              f"z_oracle={z_oracle:5.2f} gap={gap:+5.2f} | innoc_real={innoc_re:4.1f} "
              f"-> {attr}")

    # null behaviour under GUARD fusion (honesty on calibration of the fused stat)
    nz = np.concatenate([guard_z(codes,
                                 [decode_conf(EMB, t, all_ids, lib_emb, th) for t in s])[0]
                         for s in nulls])
    null_std, null_max, false_acc = float(nz.std()), float(nz.max()), int((nz > Z_TH).sum())
    print(f"  null(guard): std={null_std:.2f} max-over-users={null_max:.1f} "
          f"false-accusations={false_acc}")

    return dict(threshold=th, z_oracle=z_oracle, innoc_oracle=innoc_or,
                no_oracle=no_o, ns_oracle=ns_o, rows=rows,
                null_std=null_std, null_max=null_max, false_acc=false_acc)


# ----------------------------------------------------------------------

def main():
    # ---- DIVERSE k-center library (THE system under test) -----------------------
    print("building streamed corpus (cached) ...")
    titles, emb = v2d.build_corpus()
    print(f"  corpus: {len(titles)} tips, emb {emb.shape}")
    print("building DIVERSE k-center library ...")
    kc_lib = v2d.build_kcenter_library(titles, emb)
    d_text, d_ids_by_topic, d_all_ids, _d_emb = v2d.make_lib_objects(kc_lib)
    d_codes, d_msgs = v2d.build_session(d_text, d_ids_by_topic)   # standard SEEDS session
    d_nulls = v2d.null_texts(8)
    res_div = evaluate("DIVERSE k-center (system under test)",
                       d_text, d_ids_by_topic, d_all_ids, d_codes, d_msgs, d_nulls)

    # ---- SYNTHETIC library (rb.get_libraries) for comparison --------------------
    print("\nloading SYNTHETIC library (rb.get_libraries, cached) ...")
    libs, s_text, s_ids_by_topic, s_all_ids, _s_emb = rb.get_libraries()
    s_codes, _u, s_msgs = build_watermarked(s_text, s_ids_by_topic)  # cached synthetic session
    s_nulls = null_sessions(8)
    res_syn = evaluate("SYNTHETIC (rb.get_libraries)",
                       s_text, s_ids_by_topic, s_all_ids, s_codes, s_msgs, s_nulls)

    # ---- summary ---------------------------------------------------------------
    print("\n" + "=" * 78)
    print("ORACLE-CANONICALIZER ABLATION  (GUARD-fused true-user z, Z_TH=%.2f)" % Z_TH)
    print("=" * 78)
    for name, res in (("DIVERSE", res_div), ("SYNTHETIC", res_syn)):
        print(f"\n{name}  (threshold {res['threshold']:.3f}, "
              f"oracle ceiling z={res['z_oracle']:.2f})")
        print(f"  {'attack':14s} {'recall':>6s} {'z_real':>7s} {'z_oracle':>8s} "
              f"{'gap':>6s}   attribution")
        for lab in LADDER:
            r = res["rows"][lab]
            print(f"  {lab:14s} {r['recall']:6.2f} {r['z_real']:7.2f} "
                  f"{r['z_oracle']:8.2f} {r['gap']:+6.2f}   {r['attr']}")

    out = {"diverse": res_div, "synthetic": res_syn, "Z_TH": Z_TH,
           "ladder": LADDER, "api_calls": rb._api_calls[0]}
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "oracle_results.json"), "w"), indent=1)
    _figure(res_div, res_syn)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return out


def _figure(res_div, res_syn):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    x = np.arange(len(LADDER))
    w = 0.38
    for a, (name, res) in zip(ax, (("DIVERSE k-center (system under test)", res_div),
                                   ("SYNTHETIC (rb.get_libraries)", res_syn))):
        zr = [res["rows"][l]["z_real"] for l in LADDER]
        zo = [res["rows"][l]["z_oracle"] for l in LADDER]
        a.bar(x - w / 2, zr, w, color="#c33", label="z_real (deployed recognizer)")
        a.bar(x + w / 2, zo, w, color="#0a7", label="z_oracle (perfect recognition)")
        a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
        for i, l in enumerate(LADDER):
            a.text(i, max(zr[i], zo[i]) + 0.15,
                   res["rows"][l]["attr"].split()[0].split("-")[0][:4].lower(),
                   ha="center", fontsize=6, color="#444")
        a.set_xticks(x)
        a.set_xticklabels(LADDER, rotation=25, ha="right", fontsize=8)
        a.set_title(f"{name}\n(th {res['threshold']:.2f})", fontsize=9)
        a.legend(fontsize=7)
    ax[0].set_ylabel("GUARD-fused true-user z")
    fig.suptitle("Oracle-canonicalizer ablation: recognizer-limited vs channel-limited "
                 "(content-preserving attacks)", y=0.99, fontsize=11)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v2_oracle.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


if __name__ == "__main__":
    main()

"""
Multi-seed / bootstrap CONFIDENCE INTERVALS on OUR diverse-library (k-center)
real-data break point, with GUARD FUSION.

Motivation (reviewer critique addressed):  the headline real-data result is a
single watermarked session scored against ONE N=100 codebook -> point estimates
for a security-critical rate, with no CIs.  This script converts those point
estimates into CI'd rates by resampling ONLY the CHEAP randomness -- no LLM
regeneration, no re-embedding of new attack texts.  Everything below reuses the
already-generated + already-attacked + already-decoded 12-message session.

Two cheap randomness sources are resampled (task spec):

  (1) CODEBOOK / true-index redraw (>=200 seeds).  The 99 innocent codewords are
      i.i.d. fair coins independent of the messages, so we can redraw the whole
      N=100 codebook (true codeword placed at a random index) for free.  This
      moves the WORST-INNOCENT z (and thus the accusation margin).  The true-user
      z is invariant to this draw (it depends only on the fixed true codeword and
      the fixed decoded votes), which is exactly why a codebook-only redraw cannot
      by itself put a CI on the *rate* -- hence (2).

  (2) MESSAGE bootstrap (>=500 resamples).  Resample the 12 decoded messages with
      replacement and re-run the EXACT confidence-weighted position-collapse
      detector (realtext_improve._ord_votes/_sel_votes semantics: per-pair /
      per-atom max-weight session dedup) on the resampled multiset.  This moves
      the TRUE-USER z, the worst-innocent z, and the margin.

  COMBINED: each joint resample redraws BOTH (fresh codebook + fresh 12-message
  bootstrap) so the 95% CIs on true-z, worst-innocent-z and the margin propagate
  both variance sources.  The empirical ACCUSATION RATE = fraction of joint
  resamples with true-user GUARD z > Z_TH (=4.45), reported with a Wilson 95% CI.

Detector = guard fusion:
    guard = max( (sqrt(no)*zo + sqrt(ns)*zs)/sqrt(no+ns), zo, zs )   [both alive]
          = zo (or zs) if only one channel has votes.
(zo,zs = per-channel confidence-weighted collapse z; no,ns = active positions.)

Attacks: ['verbatim','heavy-70b','aggr-70b','aggr-70b+reorder','aggr-70b x2',
'aggr-70b+reorder+inject'] at 12 messages.  All attack texts are served from the
shared gen caches -> 0 uncached API calls expected.
"""

import os
import sys
import json
import math
import numpy as np

# ---- CRITICAL cache safety (read shared caches, write agent-private) ---------
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_AGENT.json")
_merged = dict()
for _p in ("gen_cache.json", "gen_cache_diverse.json", "gen_cache_AGENT.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        try:
            _merged.update(json.load(open(_fp)))
        except Exception:
            pass
rb._gen_cache = _merged
# -----------------------------------------------------------------------------

import ordering_channel as oc
import selection_channel as sc
from realtext_bridge import watermark_message, N_USERS, L
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf
from realtext_realdata import SEEDS, EMB
from realtext_v2_diverse import build_corpus, build_kcenter_library, make_lib_objects

Z_TH = float(Z_TH)                                   # 4.45
TH = 0.45                                            # OUR diverse-library match threshold
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
U_STAR = 0

RESULTS_JSON = os.path.join(rb.CACHE_DIR, "ci_results.json")

# resample sizes (can be shrunk for a smoke run: `python realtext_v2_ci.py smoke`)
S_CODEBOOK = 500        # >=200 : codebook/true-index redraw (fixed full session)
B_BOOT     = 1000       # >=500 : message bootstrap (fixed canonical codebook)
R_JOINT    = 3000       # combined: fresh codebook + fresh bootstrap each draw
if len(sys.argv) > 1 and sys.argv[1] == "smoke":
    S_CODEBOOK, B_BOOT, R_JOINT = 60, 120, 200

MASTER_SEED = 20260813


# ---------------------------------------------------------------------------
# Per-message KEYED vote extraction (so bootstrap merges reproduce the exact
# session-level max-weight dedup of realtext_improve._ord_votes / _sel_votes).
# ---------------------------------------------------------------------------

def ord_votes_keyed(msg):
    """{(x,y): (bit, obs^pol, w)} for one decoded message [(aid,conf),...]."""
    ids = [a for a, _ in msg]
    cmap = dict(msg)
    pos = {a: i for i, a in enumerate(ids)}
    out = {}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            x, y = (a, b) if oc.canon_rank(oc.KEY, a) < oc.canon_rank(oc.KEY, b) else (b, a)
            bit, pol = oc.pair_params(oc.KEY, x, y, L)
            obs = 1 if pos[x] < pos[y] else 0
            out[(x, y)] = (bit, obs ^ pol, min(cmap[a], cmap[b]))
    return out


def sel_votes_keyed(msg):
    """{aid: (bit, 1^pol, conf)} for one decoded message."""
    out = {}
    for aid, conf in msg:
        bit, pol = sc.atom_params(oc.KEY, aid, L)
        out[aid] = (bit, 1 ^ pol, conf)
    return out


def merge_channel(dicts_list, idxs):
    """Session-level max-weight dedup over the multiset of chosen messages."""
    best = {}
    for m in idxs:
        for k, ent in dicts_list[m].items():
            cur = best.get(k)
            if cur is None or ent[2] > cur[2]:
                best[k] = ent
    return best


def channel_params(best):
    """dict->(J, Y, W, n, denom) collapsed-position channel, or None if empty."""
    if not best:
        return None
    net = np.zeros(L)
    for bit, val, w in best.values():
        net[bit] += w * (2 * val - 1)
    J = np.where(np.abs(net) > 1e-9)[0]
    if len(J) == 0:
        return None
    Y = (net[J] > 0).astype(int)
    W = np.abs(net[J])
    return J, Y, W, len(J), math.sqrt(float((W ** 2).sum()))


def score_channel(C, ch):
    """Confidence-weighted collapse z for every codeword row of C (M,L)."""
    if ch is None:
        return np.zeros(len(C))
    J, Y, W, n, denom = ch
    A = (C[:, J] == Y).astype(float) @ W
    return (2 * A - W.sum()) / denom


def guard(C, ch_o, ch_s):
    zo = score_channel(C, ch_o)
    zs = score_channel(C, ch_s)
    no = ch_o[3] if ch_o else 0
    ns = ch_s[3] if ch_s else 0
    if no and ns:
        ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        return np.maximum(np.maximum(ivw, zo), zs)
    if no:
        return zo
    if ns:
        return zs
    return np.zeros(len(C))


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def pctl_ci(arr, lo=2.5, hi=97.5):
    a = np.asarray(arr, dtype=float)
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ---------------------------------------------------------------------------
# Build OUR diverse system + reproduce the standard session + attacks + decode
# ---------------------------------------------------------------------------

def prepare():
    print("building diverse (k-center) library from cached corpus ...")
    titles, emb = build_corpus()
    lib = build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(lib)

    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = np.asarray(codes[U_STAR], dtype=int)
    rng = np.random.default_rng(7)
    topics = list(SEEDS)
    msgs = [watermark_message(topics[m % 4], SEEDS[topics[m % 4]],
                              ids_by_topic, atom_text, cw.tolist(), rng)
            for m in range(12)]
    true_sets = [set(r["ordered"]) for r in msgs]

    # Attacks on the fixed session (reused from cache when present; any missing
    # generations are produced ONCE here, concurrently, then frozen for all
    # resampling below).  Generation is part of reproducing OUR base session; the
    # CI resampling itself makes NO further API calls.
    from concurrent.futures import ThreadPoolExecutor
    calls0 = rb._api_calls[0]
    att = {lab: [None] * 12 for lab in LADDER}
    jobs = [(lab, i, m["text"]) for lab in LADDER for i, m in enumerate(msgs)]

    def _do(job):
        lab, i, text = job
        return lab, i, run_attack(text, *ATT_BY_LABEL[lab][1:])

    with ThreadPoolExecutor(max_workers=8) as ex:
        for lab, i, res in ex.map(_do, jobs):
            att[lab][i] = res
    print(f"  attack ladder: {rb._api_calls[0] - calls0} uncached API calls "
          f"(base-session generation; 0 during resampling)", flush=True)

    dec = {lab: [decode_conf(EMB, t, all_ids, lib_emb, TH) for t in att[lab]]
           for lab in LADDER}

    # per-attack recall (context) + per-message keyed vote dicts
    ORD, SEL, recall = {}, {}, {}
    for lab in LADDER:
        ORD[lab] = [ord_votes_keyed(m) for m in dec[lab]]
        SEL[lab] = [sel_votes_keyed(m) for m in dec[lab]]
        recall[lab] = float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                                     for d, ts in zip(dec[lab], true_sets)]))
    return codes, cw, ORD, SEL, recall


# ---------------------------------------------------------------------------
# Resampling analyses per attack
# ---------------------------------------------------------------------------

def full_session_point(cw, ORD_lab, SEL_lab, innoc_codes):
    """Point estimate on the full 12-message session for one attack."""
    idxs = list(range(12))
    ch_o = channel_params(merge_channel(ORD_lab, idxs))
    ch_s = channel_params(merge_channel(SEL_lab, idxs))
    true_z = float(guard(cw[None, :], ch_o, ch_s)[0])
    innoc = guard(innoc_codes, ch_o, ch_s)
    return true_z, ch_o, ch_s, float(innoc.max())


def analyze_attack(lab, cw, ORD_lab, SEL_lab, base_codes, rng):
    N_INNOC = N_USERS - 1
    innoc_fixed = np.delete(base_codes, U_STAR, axis=0)     # 99 canonical innocents

    # ---- point estimate (full session, canonical codebook) ------------------
    true_pt, ch_o_full, ch_s_full, innoc_pt = full_session_point(
        cw, ORD_lab, SEL_lab, innoc_fixed)
    margin_pt = true_pt - innoc_pt

    # ---- (1) codebook-only redraw (>=200 seeds), fixed full session ----------
    #      true-z is invariant here; worst-innocent varies.
    wi_cb = np.empty(S_CODEBOOK)
    for s in range(S_CODEBOOK):
        C = rng.integers(0, 2, size=(N_INNOC, L))          # fresh 99 innocents
        wi_cb[s] = guard(C, ch_o_full, ch_s_full).max()

    # ---- (2) message bootstrap (>=500), fixed canonical codebook -------------
    tz_bs = np.empty(B_BOOT)
    wi_bs = np.empty(B_BOOT)
    cw2 = cw[None, :]
    for b in range(B_BOOT):
        idxs = rng.integers(0, 12, size=12)
        ch_o = channel_params(merge_channel(ORD_lab, idxs))
        ch_s = channel_params(merge_channel(SEL_lab, idxs))
        tz_bs[b] = guard(cw2, ch_o, ch_s)[0]
        wi_bs[b] = guard(innoc_fixed, ch_o, ch_s).max()

    # ---- combined: fresh codebook + fresh bootstrap each draw ----------------
    tz = np.empty(R_JOINT)
    wi = np.empty(R_JOINT)
    for r in range(R_JOINT):
        idxs = rng.integers(0, 12, size=12)
        ch_o = channel_params(merge_channel(ORD_lab, idxs))
        ch_s = channel_params(merge_channel(SEL_lab, idxs))
        C = rng.integers(0, 2, size=(N_INNOC, L))
        tz[r] = guard(cw2, ch_o, ch_s)[0]
        wi[r] = guard(C, ch_o, ch_s).max()
    mg = tz - wi

    tz_ci = pctl_ci(tz)
    wi_ci = pctl_ci(wi)
    mg_ci = pctl_ci(mg)
    k_acc = int((tz > Z_TH).sum())
    acc_rate = k_acc / R_JOINT
    acc_ci = wilson(k_acc, R_JOINT)

    res = dict(
        recall=None,                       # filled by caller
        # point estimates (single session, canonical codebook)
        true_z_point=true_pt, worst_innoc_point=innoc_pt, margin_point=margin_pt,
        # combined CIs (both variance sources)
        true_z_mean=float(tz.mean()), true_z_ci_lo=tz_ci[0], true_z_ci_hi=tz_ci[1],
        worst_innoc_mean=float(wi.mean()), worst_innoc_ci_lo=wi_ci[0],
        worst_innoc_ci_hi=wi_ci[1],
        margin_mean=float(mg.mean()), margin_ci_lo=mg_ci[0], margin_ci_hi=mg_ci[1],
        # accusation rate (true guard z > Z_TH) over combined resamples + Wilson
        accuse_rate=float(acc_rate), accuse_k=k_acc, accuse_n=R_JOINT,
        accuse_ci_lo=float(acc_ci[0]), accuse_ci_hi=float(acc_ci[1]),
        margin_pos_rate=float((mg > 0).mean()),
        # marginal analyses (documented separately)
        cb_worst_innoc_mean=float(wi_cb.mean()),
        cb_worst_innoc_ci=list(pctl_ci(wi_cb)),
        bs_true_z_mean=float(tz_bs.mean()), bs_true_z_ci=list(pctl_ci(tz_bs)),
        bs_accuse_rate=float((tz_bs > Z_TH).mean()),
        bs_worst_innoc_mean=float(wi_bs.mean()), bs_worst_innoc_ci=list(pctl_ci(wi_bs)),
    )
    return res


# ---------------------------------------------------------------------------

def main():
    codes, cw, ORD, SEL, recall = prepare()
    rng = np.random.default_rng(MASTER_SEED)

    print("=" * 92)
    print(f"MULTI-SEED CI on OUR diverse (k-center) system  |  guard fusion  |  "
          f"12 msgs  |  N={N_USERS}  |  Z_TH={Z_TH}")
    print(f"  codebook seeds={S_CODEBOOK}  message bootstraps={B_BOOT}  "
          f"combined joint resamples={R_JOINT}")
    print("=" * 92)

    RES = {}
    hdr = (f"  {'attack':26s} {'rec':>4s} | {'true-z':>7s} "
           f"[{'lo':>6s},{'hi':>6s}] | {'w.innoc':>7s} [{'lo':>5s},{'hi':>5s}] | "
           f"{'margin':>7s} [{'lo':>6s},{'hi':>6s}] | {'accuse':>6s} "
           f"[{'lo':>5s},{'hi':>5s}]")
    print(hdr)
    for lab in LADDER:
        res = analyze_attack(lab, cw, ORD[lab], SEL[lab], codes, rng)
        res["recall"] = recall[lab]
        RES[lab] = res
        print(f"  {lab:26s} {recall[lab]:4.2f} | "
              f"{res['true_z_mean']:7.2f} [{res['true_z_ci_lo']:6.2f},"
              f"{res['true_z_ci_hi']:6.2f}] | "
              f"{res['worst_innoc_mean']:7.2f} [{res['worst_innoc_ci_lo']:5.2f},"
              f"{res['worst_innoc_ci_hi']:5.2f}] | "
              f"{res['margin_mean']:7.2f} [{res['margin_ci_lo']:6.2f},"
              f"{res['margin_ci_hi']:6.2f}] | "
              f"{res['accuse_rate']:6.3f} [{res['accuse_ci_lo']:5.3f},"
              f"{res['accuse_ci_hi']:5.3f}]")

    print("\n  point estimates (single session, canonical codebook, guard fusion):")
    for lab in LADDER:
        r = RES[lab]
        print(f"    {lab:26s} true-z={r['true_z_point']:6.2f}  "
              f"worst-innoc={r['worst_innoc_point']:5.2f}  "
              f"margin={r['margin_point']:6.2f}  "
              f"[accuse point: {'YES' if r['true_z_point'] > Z_TH else 'no'}]")

    print("\n  marginal source (1) codebook-only redraw, full session (true-z fixed):")
    for lab in LADDER:
        r = RES[lab]
        print(f"    {lab:26s} worst-innoc mean={r['cb_worst_innoc_mean']:5.2f} "
              f"CI[{r['cb_worst_innoc_ci'][0]:5.2f},{r['cb_worst_innoc_ci'][1]:5.2f}]")
    print("  marginal source (2) message bootstrap, canonical codebook:")
    for lab in LADDER:
        r = RES[lab]
        print(f"    {lab:26s} true-z mean={r['bs_true_z_mean']:6.2f} "
              f"CI[{r['bs_true_z_ci'][0]:6.2f},{r['bs_true_z_ci'][1]:6.2f}]  "
              f"accuse-rate={r['bs_accuse_rate']:.3f}")

    out = dict(system="diverse-kcenter", fusion="guard", threshold=TH, Z_TH=Z_TH,
               n_users=N_USERS, m_msgs=12,
               S_codebook=S_CODEBOOK, B_bootstrap=B_BOOT, R_joint=R_JOINT,
               attacks=RES, api_calls=rb._api_calls[0])
    json.dump(out, open(RESULTS_JSON, "w"), indent=1)
    print(f"\n  saved -> {RESULTS_JSON}")
    try:
        _figure(RES)
    except Exception as e:
        print(f"  [figure skipped: {e}]")
    print(f"  uncached API calls this run: {rb._api_calls[0]}")
    return RES


def _figure(RES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(LADDER))
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4))

    a = ax[0]
    tz = np.array([RES[l]["true_z_mean"] for l in LADDER])
    tlo = np.array([RES[l]["true_z_ci_lo"] for l in LADDER])
    thi = np.array([RES[l]["true_z_ci_hi"] for l in LADDER])
    wi = np.array([RES[l]["worst_innoc_mean"] for l in LADDER])
    wlo = np.array([RES[l]["worst_innoc_ci_lo"] for l in LADDER])
    whi = np.array([RES[l]["worst_innoc_ci_hi"] for l in LADDER])
    a.errorbar(x, tz, yerr=np.clip([tz - tlo, thi - tz], 0, None), fmt="o-",
               color="#0a7", capsize=4, lw=1.8, label="true-user guard z (95% CI)")
    a.errorbar(x, wi, yerr=np.clip([wi - wlo, whi - wi], 0, None), fmt="s--",
               color="#c33", capsize=4, lw=1.2, label="worst-innocent z (95% CI)")
    a.axhline(Z_TH, color="k", ls=":", lw=1.2, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("guard-fused z")
    a.set_title("Break-point z with 95% CIs (codebook + message resampling)")
    a.legend(fontsize=8)

    b = ax[1]
    ar = np.array([RES[l]["accuse_rate"] for l in LADDER])
    alo = np.array([RES[l]["accuse_ci_lo"] for l in LADDER])
    ahi = np.array([RES[l]["accuse_ci_hi"] for l in LADDER])
    b.bar(x, ar, color="#59f", width=0.6)
    b.errorbar(x, ar, yerr=np.clip([ar - alo, ahi - ar], 0, None), fmt="none",
               ecolor="k", capsize=4, lw=1.2)
    for xi, r in zip(x, ar):
        b.text(xi, min(r + 0.03, 1.0), f"{r:.2f}", ha="center", fontsize=7)
    b.set_ylim(0, 1.08)
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    b.set_ylabel("P(true guard z > Z_TH)  [Wilson 95% CI]")
    b.set_title("Empirical accusation rate per attack")
    fig.suptitle("OUR diverse (k-center) system: CI'd break point, guard fusion, 12 msgs",
                 y=0.99)
    fig.tight_layout()
    outp = os.path.join(rb.HERE, "realtext_v2_ci.png")
    fig.savefig(outp, dpi=140)
    print(f"  figure saved -> {outp}")


if __name__ == "__main__":
    main()

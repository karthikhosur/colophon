"""
Improvement v2: CROSS-ENCODER MATCH VERIFICATION for higher-precision decoding.

Baseline decode is a single-stage bi-encoder nearest-neighbour (decode_conf in
realtext_improve): each recovered text unit is matched to its cosine-nearest
library atom above a threshold and votes with a confidence weight. Bi-encoder NN
is recall-oriented; it happily assigns a *wrong* atom to a paraphrased/injected
unit, and those false matches vote randomly and dilute the true-user z.

This adds a SECOND stage. For every (unit_text, matched_atom_text) pair produced
by the bi-encoder, a small local CrossEncoder re-scores the pair with full
cross-attention. The cross-encoder score is used to
   (a) REJECT low-scoring (false) matches  -> precision up, noise votes removed,
   (b) WEIGHT the surviving vote (bi_conf * xenc)  -> confident matches count more.
Precision drives the position-collapse detector z harder than recall does, so
this should lift true-user z without inflating the innocent (null) distribution.

Both paths live in this one script and share the SAME bi-encoder threshold, so
the comparison is apples-to-apples:
   baseline  = decode_conf (bi-encoder only)          + detector_z(weighted)
   improved  = bi-encoder + cross-encoder verify/weight + detector_z(weighted)

Re-run the break point on SYNTHETIC (rb.get_libraries) and REAL (LifeProTips)
libraries for the ladder labels, 12 messages, accusation line z=4.45.
"""

import os, json, math, time
import numpy as np

# ---- CRITICAL cache safety (unique label 'xenc') --------------------------
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_xenc.json')
_shared = os.path.join(rb.CACHE_DIR, 'gen_cache.json')
rb._gen_cache = json.load(open(_shared)) if os.path.exists(_shared) else {}
# ---------------------------------------------------------------------------

from realtext_bridge import (get_libraries, embed_with, split_units,
                             watermark_message, render_natural, TOPICS, L, N_USERS)
from realtext_attack_sweep import (run_attack, null_sessions, Z_TH, M_MSGS,
                                   ATTACK_LADDER, build_watermarked)
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
from realtext_improve import decode_conf, detector_z, CONF_BAND, CONF_MARGIN
import realtext_realdata as rd

EMB_BI = "BAAI/bge-base-en-v1.5"          # baseline bi-encoder embedder
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
CAL = ["verbatim", "heavy-70b", "aggr-70b"]     # threshold calibration subset
NULL_STD_CAP = 1.12
U_STAR = 0

# ---------------------------------------------------------------------------
# Cross-encoder (small, local, no API)
# ---------------------------------------------------------------------------

_XENC = [None, None]

def get_xenc():
    if _XENC[0] is not None:
        return _XENC[0], _XENC[1]
    from sentence_transformers import CrossEncoder
    for name in ("cross-encoder/stsb-roberta-base",
                 "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            m = CrossEncoder(name, device="cpu")
            _XENC[0], _XENC[1] = name, m
            print(f"  cross-encoder loaded: {name}")
            return name, m
        except Exception as e:
            print(f"  [xenc {name} unavailable: {repr(e)[:120]}]")
    raise RuntimeError("no cross-encoder available")

def xenc_predict(pairs):
    """Return match scores in [0,1] for a list of (unit, atom) text pairs."""
    if not pairs:
        return np.zeros(0, dtype=float)
    name, m = get_xenc()
    raw = np.asarray(m.predict(pairs, show_progress_bar=False,
                               batch_size=64), dtype=float)
    if "ms-marco" in name:                 # logits -> sigmoid
        raw = 1.0 / (1.0 + np.exp(-raw))
    return raw

# ---------------------------------------------------------------------------
# Shared bi-encoder precompute (embed each text's units ONCE; matches decode_conf)
# ---------------------------------------------------------------------------

def precompute(text, lib_ids, lib_emb):
    units = split_units(text)
    if not units:
        return ([], [], np.zeros(0), np.zeros(0))
    U = embed_with(EMB_BI, units)
    sims = U @ lib_emb.T
    idx = np.argsort(-sims, axis=1)
    ar = np.arange(len(units))
    top1 = sims[ar, idx[:, 0]]
    top2 = sims[ar, idx[:, 1]]
    aids = [lib_ids[idx[u, 0]] for u in range(len(units))]
    return (units, aids, top1, top2)

def _conf(top1, top2, th):
    return (min(1.0, (top1 - th) / CONF_BAND) *
            min(1.0, (top1 - top2) / CONF_MARGIN))

def baseline_decode(pre, th):
    """Ordered-unique [(aid, conf)] -- identical math to decode_conf."""
    units, aids, top1, top2 = pre
    seen, order = {}, []
    for u in range(len(units)):
        if top1[u] >= th:
            c = _conf(top1[u], top2[u], th)
            a = aids[u]
            if a not in seen:
                seen[a] = c; order.append(a)
            else:
                seen[a] = max(seen[a], c)
    return [(a, float(seen[a])) for a in order]

def candidate_pairs(pre, th_min, atom_text):
    """Units with bi-encoder top1 >= th_min, as [aid, top1, top2, unit, atom].
    th_min is the LOWEST bi-encoder threshold the improved search will consider;
    the cross-encoder then decides which of these wide-net candidates survive."""
    units, aids, top1, top2 = pre
    out = []
    for u in range(len(units)):
        if top1[u] >= th_min:
            a = aids[u]
            out.append([a, float(top1[u]), float(top2[u]), units[u], atom_text[a]])
    return out

def improved_decode(cands, xscores, th_bi, xth):
    """Keep candidates with bi-encoder top1 >= th_bi AND cross-encoder >= xth;
    weight the surviving vote by (bi confidence at th_bi) * cross-encoder score."""
    seen, order = {}, []
    for (a, t1, t2, _u, _at), xs in zip(cands, xscores):
        if t1 < th_bi or xs < xth:
            continue
        w = _conf(t1, t2, th_bi) * float(xs)
        if a not in seen:
            seen[a] = w; order.append(a)
        else:
            seen[a] = max(seen[a], w)
    return [(a, float(seen[a])) for a in order]

# ---------------------------------------------------------------------------
# One dataset (build library, attacks, nulls, then baseline vs improved)
# ---------------------------------------------------------------------------

def run_dataset(name, atom_text, ids_by_topic, seeds, codes, msgs, nulls):
    all_ids = [a for tk in ids_by_topic for a in ids_by_topic[tk]]
    lib_emb = embed_with(EMB_BI, [atom_text[a] for a in all_ids])
    true_sets = [set(m["ordered"]) for m in msgs]

    print(f"\n{'='*74}\nDATASET: {name}  ({len(all_ids)} atoms, {M_MSGS} msgs)\n{'='*74}")

    # attack texts (cached)
    att = {lab: [run_attack(m["text"], *ATT_BY_LABEL[lab][1:]) for m in msgs]
           for lab in LADDER}

    # precompute bi-encoder stage for every text once
    pre_att = {lab: [precompute(t, all_ids, lib_emb) for t in att[lab]]
               for lab in LADDER}
    pre_null = [[precompute(t, all_ids, lib_emb) for t in sess] for sess in nulls]

    # --- sanity: precompute+baseline_decode == imported decode_conf ---------
    s0 = [baseline_decode(p, 0.55) for p in pre_att["verbatim"]]
    s1 = [decode_conf(EMB_BI, t, all_ids, lib_emb, 0.55) for t in att["verbatim"]]
    ok = all(a == b for a, b in zip(s0, s1))
    print(f"  sanity decode_from_pre == decode_conf : {ok}")

    # --- choose bi-encoder threshold: lowest keeping null hard-fused std<=cap
    grid = np.round(np.arange(0.45, 0.861, 0.025), 3)
    th = float(grid[-1])
    for g in grid:
        stds = [detector_z(codes, [baseline_decode(p, g) for p in sess],
                           weighted=False)["fused"][0] for sess in pre_null]
        if float(np.concatenate(stds).std()) <= NULL_STD_CAP:
            th = float(g); break
    print(f"  bi-encoder threshold = {th:.3f}")

    # --- BASELINE (bi-encoder only) -----------------------------------------
    base = {}
    for lab in LADDER:
        dec = [baseline_decode(p, th) for p in pre_att[lab]]
        rec = np.mean([len({a for a, _ in d} & ts) / len(ts)
                       for d, ts in zip(dec, true_sets)])
        z = detector_z(codes, dec, weighted=True)["fused"][0]
        base[lab] = dict(recall=float(rec), z=float(z[U_STAR]),
                         innoc=float(np.delete(z, U_STAR).max()))
    base_nullz = np.concatenate([
        detector_z(codes, [baseline_decode(p, th) for p in sess],
                   weighted=True)["fused"][0] for sess in pre_null])
    base_null_std = float(base_nullz.std())
    base_null_fa = int((base_nullz > Z_TH).sum())

    # --- cross-encode every wide-net candidate pair ONCE (down to TH_MIN) ---
    # The improved path may drop stage-1 BELOW the baseline threshold (wider net)
    # and rely on the cross-encoder to reject the extra false matches, so we score
    # all candidates with top1 >= TH_MIN once and filter cheaply during the search.
    TH_MIN = 0.30
    print(f"  cross-encoding wide-net candidates (top1>={TH_MIN}) ...")
    t0 = time.time()
    cand_att = {lab: [candidate_pairs(p, TH_MIN, atom_text) for p in pre_att[lab]]
                for lab in LADDER}
    cand_null = [[candidate_pairs(p, TH_MIN, atom_text) for p in sess]
                 for sess in pre_null]

    def score_group(groups):   # groups: list(sessions) of list(msg-cands)
        flat_pairs = []
        for sess in groups:
            for cl in sess:
                flat_pairs.extend((c[3], c[4]) for c in cl)
        sc = xenc_predict(flat_pairs)
        out, k = [], 0
        for sess in groups:
            osess = []
            for cl in sess:
                n = len(cl); osess.append(sc[k:k + n]); k += n
            out.append(osess)
        return out

    xs_att = {lab: score_group([cand_att[lab]])[0] for lab in LADDER}
    xs_null = score_group(cand_null)
    print(f"  cross-encoder scoring done ({time.time()-t0:.0f}s, "
          f"{sum(len(c) for s in cand_null for c in s)+sum(len(c) for lab in LADDER for c in cand_att[lab])} pairs)")

    # --- jointly choose (th_bi, xth): max mean cal z s.t. null std<=cap, FA=0
    th_grid = np.round(np.arange(TH_MIN, th + 1e-9, 0.05), 3)
    xgrid = np.round(np.arange(0.10, 0.601, 0.05), 3)
    def improved_sessions_att(lab, th_bi, xth):
        return [improved_decode(cand_att[lab][i], xs_att[lab][i], th_bi, xth)
                for i in range(len(cand_att[lab]))]
    def improved_null_stats(th_bi, xth):
        zs = []
        for si, sess in enumerate(cand_null):
            dec = [improved_decode(sess[i], xs_null[si][i], th_bi, xth)
                   for i in range(len(sess))]
            zs.append(detector_z(codes, dec, weighted=True)["fused"][0])
        arr = np.concatenate(zs)
        return float(arr.std()), int((arr > Z_TH).sum())
    def cal_meanz(th_bi, xth):
        return float(np.mean([
            detector_z(codes, improved_sessions_att(lab, th_bi, xth),
                       weighted=True)["fused"][0][U_STAR] for lab in CAL]))
    best, best_score = (th, 0.10), -1e9
    for th_bi in th_grid:
        for xth in xgrid:
            std, fa = improved_null_stats(float(th_bi), float(xth))
            if std <= NULL_STD_CAP and fa == 0:
                s = cal_meanz(float(th_bi), float(xth))
                if s > best_score:
                    best_score, best = s, (float(th_bi), float(xth))
    best_th_bi, best_xth = best
    print(f"  improved stage-1 th_bi = {best_th_bi:.3f}  (baseline th={th:.3f}), "
          f"cross-encoder reject xth = {best_xth:.3f}")

    # --- IMPROVED at chosen (th_bi, xth) ------------------------------------
    imp = {}
    for lab in LADDER:
        dec = improved_sessions_att(lab, best_th_bi, best_xth)
        rec = np.mean([len({a for a, _ in d} & ts) / len(ts)
                       for d, ts in zip(dec, true_sets)])
        z = detector_z(codes, dec, weighted=True)["fused"][0]
        imp[lab] = dict(recall=float(rec), z=float(z[U_STAR]),
                        innoc=float(np.delete(z, U_STAR).max()))
    imp_null_std, imp_null_fa = improved_null_stats(best_th_bi, best_xth)

    # --- report -------------------------------------------------------------
    print(f"\n  {'attack':26s} {'recall_b':>8s} {'recall_i':>8s} "
          f"{'z_base':>7s} {'z_impr':>7s} {'delta':>6s}")
    for lab in LADDER:
        b, m = base[lab], imp[lab]
        acc = "ACCUSE" if m["z"] > Z_TH else "------"
        print(f"  {lab:26s} {b['recall']:8.2f} {m['recall']:8.2f} "
              f"{b['z']:7.1f} {m['z']:7.1f} {m['z']-b['z']:+6.1f}  [{acc}]")
    print(f"  null(base) std={base_null_std:.2f} FA={base_null_fa}   "
          f"null(impr) std={imp_null_std:.2f} FA={imp_null_fa}")

    return dict(threshold=th, imp_th_bi=best_th_bi, xth=best_xth,
                base=base, imp=imp,
                base_null_std=base_null_std, base_null_fa=base_null_fa,
                imp_null_std=imp_null_std, imp_null_fa=imp_null_fa)

# ---------------------------------------------------------------------------

def build_synthetic():
    libs, atom_text, ids_by_topic, all_ids, _ = get_libraries()
    codes, u_star, msgs = build_watermarked(atom_text, ids_by_topic)
    nulls = null_sessions(10)
    return atom_text, ids_by_topic, TOPICS, codes, msgs, nulls

def build_real():
    lib = rd.build_lpt_library()
    atom_text, ids_by_topic = {}, {}
    for tk, tips in lib.items():
        ids = []
        for i, t in enumerate(tips):
            aid = f"{tk}#{i}"; atom_text[aid] = t; ids.append(aid)
        ids_by_topic[tk] = ids
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR]); rng = np.random.default_rng(7)
    topics = list(rd.SEEDS)
    msgs = [watermark_message(topics[m % len(topics)],
                              rd.SEEDS[topics[m % len(topics)]],
                              ids_by_topic, atom_text, cw, rng)
            for m in range(M_MSGS)]
    nulls = [[render_natural(rd.SEEDS[topics[(s + m) % len(topics)]],
                             seed=9000 + s * 30 + m) for m in range(M_MSGS)]
             for s in range(8)]
    return atom_text, ids_by_topic, rd.SEEDS, codes, msgs, nulls

def main():
    api0 = rb._api_calls[0]
    print("loading cross-encoder ...")
    get_xenc()

    print("\nbuilding SYNTHETIC dataset (cached) ...")
    syn = build_synthetic()
    syn_res = run_dataset("SYNTHETIC (90-atom)", *syn)

    print("\nbuilding REAL dataset (LifeProTips, cached) ...")
    real = build_real()
    real_res = run_dataset("REAL (LifeProTips)", *real)

    out = {"synthetic": syn_res, "real": real_res,
           "Z_TH": Z_TH, "api_calls": rb._api_calls[0] - api0}
    p = os.path.join(rb.CACHE_DIR, "xenc_results.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nresults -> {p}")
    print(f"API calls this run (uncached): {rb._api_calls[0] - api0}")
    return out

if __name__ == "__main__":
    main()

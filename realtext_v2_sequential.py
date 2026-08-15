"""
realtext_v2_sequential.py

Empirically VERIFY THE MESSAGE-COUNT CLOSURE on REAL data (LifeProTips),
replacing the sqrt(n) extrapolation with a direct anytime-valid measurement.

The 12-message leak is EVADED (true-user fused z < 4.45) by exactly two attacks:
    'aggr-70b+reorder'          (12-msg z ~ 3.40)
    'aggr-70b+reorder+inject'   (12-msg z ~ 3.41)
The report extrapolated "need ~18-21 messages" from z(m) = z(12)*sqrt(m/12).
Here we generate up to 30 watermarked messages, attack each, decode with the
frozen bge-base + confidence detector, and run a SEQUENTIAL detector: after each
message m=1..30 we recompute the true-user fused z on the growing session and the
max innocent z over the other 99 users.

  BASELINE path  : sqrt(n) extrapolation  z_extrap(m) = z(12) * sqrt(m/12)
  IMPROVED path  : MEASURED true-user fused z(m) on the growing decoded session
Both are computed in this one script for an apples-to-apples comparison.

Records: first m where measured z crosses Z_TH=4.45 and STAYS above; family-wise
check that no innocent ever crosses 4.45 across the whole trajectory; and (bonus)
a mixture e-value trajectory via ordering_channel.log_e_value on collapsed votes.
"""

# ---- CRITICAL cache safety (unique agent label 'seq') -----------------------
import os, json, realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_seq.json')
_shared = os.path.join(rb.CACHE_DIR, 'gen_cache.json')
rb._gen_cache = json.load(open(_shared)) if os.path.exists(_shared) else {}
# -----------------------------------------------------------------------------

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ordering_channel as oc
import selection_channel as sc
from realtext_bridge import embed_with, watermark_message, render_natural, L, N_USERS
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z
from realtext_realdata import build_lpt_library, EMB, SEEDS, M_MSGS

ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}

M_MAX = 30                      # generate/attack up to 30 messages
U_STAR = 0
EVADERS = ["aggr-70b+reorder", "aggr-70b+reorder+inject"]
KEY = oc.KEY


# ----------------------------------------------------------------------
# Library + watermarked messages (replicates realtext_realdata EXACTLY for
# the first 12 messages so those generations/attacks hit the shared cache).
# ----------------------------------------------------------------------

def build():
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

    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)                 # same seed as realdata
    topics = list(SEEDS)
    msgs = []
    for m in range(M_MAX):
        tk = topics[m % len(topics)]               # same rotation as realdata
        msgs.append(watermark_message(tk, SEEDS[tk], ids_by_topic, atom_text, cw, rng))
    return codes, atom_text, ids_by_topic, all_ids, lib_emb, msgs


# ----------------------------------------------------------------------
# Threshold: identical protocol to realtext_realdata (lowest grid point
# keeping null hard-fused std <= 1.12). All null generations are cached.
# ----------------------------------------------------------------------

def choose_threshold(codes, all_ids, lib_emb):
    topics = list(SEEDS)
    nulls = [[render_natural(SEEDS[topics[(s + m) % len(topics)]], seed=9000 + s * 30 + m)
              for m in range(M_MSGS)] for s in range(8)]
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    th = float(grid[-1])
    for g in grid:
        stds = [detector_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, g) for t in s],
                           weighted=False)["fused"][0] for s in nulls]
        if float(np.concatenate(stds).std()) <= 1.12:
            th = float(g); break
    nz = np.concatenate([detector_z(codes,
            [decode_conf(EMB, t, all_ids, lib_emb, th) for t in s],
            weighted=True)["fused"][0] for s in nulls])
    return th, float(nz.std()), int((nz > Z_TH).sum())


# ----------------------------------------------------------------------
# Bonus: collapsed mixture e-value for the true user on the growing session.
# Collapse each PRF position to its majority symbol (decorrelates recurring
# atoms/pairs), then log_e_value(A,T) is a valid anytime e-process under H0.
# Fuse ordering & selection by averaging the two e-values (avg of e-values
# is an e-value). Also track the worst innocent e-value.
# ----------------------------------------------------------------------

def _collapse(bits, votes):
    net = np.zeros(L)
    if len(bits):
        np.add.at(net, np.asarray(bits, int), 2 * np.asarray(votes, int) - 1)
    J = np.where(net != 0)[0]
    Y = (net[J] > 0).astype(int)
    return J, Y

def evalue_step(codes, session_ids):
    B1, V1 = oc.session_votes(KEY, session_ids, L)
    b2, v2 = [], []
    for ids in session_ids:
        b, v = sc.selection_votes(KEY, ids, L)
        b2.append(b); v2.append(v)
    B2 = np.concatenate(b2) if b2 else np.array([], int)
    V2 = np.concatenate(v2) if v2 else np.array([], int)
    chan_e = []
    for BIT, VOT in ((B1, V1), (B2, V2)):
        J, Y = _collapse(BIT, VOT)
        T = len(J)
        if T == 0:
            chan_e.append(np.ones(len(codes)))           # e-value 1 = no evidence
            continue
        agree = (codes[:, J] == Y).sum(axis=1)           # A per user
        chan_e.append(np.array([math.exp(oc.log_e_value(int(a), T)) for a in agree]))
    fused = 0.5 * (chan_e[0] + chan_e[1])                # avg of e-values is an e-value
    logE_true = float(np.log(fused[U_STAR]))
    logE_innoc = float(np.log(np.delete(fused, U_STAR).max()))
    return logE_true, logE_innoc


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def first_stable_cross(zs, th):
    """Smallest 1-indexed m such that zs[m-1..end] are all >= th."""
    n = len(zs)
    for i in range(n):
        if all(zs[j] >= th for j in range(i, n)):
            return i + 1
    return None

def main():
    print("building LPT library + 30 watermarked messages ...")
    codes, atom_text, ids_by_topic, all_ids, lib_emb, msgs = build()
    print(f"  library {len(all_ids)} real tips; generated {len(msgs)} messages")

    th, null_std, null_fa = choose_threshold(codes, all_ids, lib_emb)
    print(f"  match threshold={th:.3f}  null fused std={null_std:.2f}  "
          f"null false-accusations={null_fa}")

    results = []
    per_attack = {}
    fam_false = 0
    for lab in EVADERS:
        print("=" * 74)
        print(f"ATTACK {lab}: attacking {M_MAX} messages (70B; cached where possible)")
        att_texts = [run_attack(m["text"], *ATT_BY_LABEL[lab][1:]) for m in msgs]
        decoded = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in att_texts]

        z_true, z_innoc, logE_t, logE_i = [], [], [], []
        for m in range(1, M_MAX + 1):
            zf = detector_z(codes, decoded[:m], weighted=True)["fused"][0]
            z_true.append(float(zf[U_STAR]))
            z_innoc.append(float(np.delete(zf, U_STAR).max()))
            sess_ids = [[a for a, _ in msg] for msg in decoded[:m]]
            lt, li = evalue_step(codes, sess_ids)
            logE_t.append(lt); logE_i.append(li)

        z12 = z_true[11]                                   # measured 12-msg anchor
        m_pred = 12.0 * (Z_TH / z12) ** 2 if z12 > 0 else float("inf")
        extrap = [z12 * math.sqrt(m / 12.0) for m in range(1, M_MAX + 1)]
        m_meas = first_stable_cross(z_true, Z_TH)
        max_innoc = max(z_innoc)
        crossed = m_meas is not None
        if max_innoc > Z_TH:
            fam_false += 1

        # e-value crossings (single-null alpha=.05 -> 20; family-wise ~99*2 -> ~3960)
        e_thr_single, e_thr_fam = 20.0, 1.0 / (0.05 / (2 * (N_USERS - 1)))
        def _ecross(logs, thr):
            lt_ = math.log(thr)
            for i in range(len(logs)):
                if all(logs[j] >= lt_ for j in range(i, len(logs))):
                    return i + 1
            return None
        m_e_single = _ecross(logE_t, e_thr_single)
        m_e_fam = _ecross(logE_t, e_thr_fam)

        print(f"  12-msg z (evading)     = {z12:.2f}")
        print(f"  sqrt(n) PREDICTED m*   = {m_pred:.1f}  (extrapolation)")
        print(f"  MEASURED m* (z stays>= {Z_TH}) = {m_meas}")
        print(f"  z@30 measured={z_true[-1]:.2f}  extrap={extrap[-1]:.2f}")
        print(f"  worst innocent z over m=1..30 = {max_innoc:.2f}  "
              f"({'NO false accusation' if max_innoc <= Z_TH else 'FALSE ACCUSATION!'})")
        print(f"  bonus e-value: logE_true@30={logE_t[-1]:.1f}  "
              f"m*(E>=20)={m_e_single}  m*(E>=fam {e_thr_fam:.0f})={m_e_fam}  "
              f"worst innoc logE@30={logE_i[-1]:.2f}")

        per_attack[lab] = dict(z_true=z_true, z_innoc=z_innoc, extrap=extrap,
                               logE_t=logE_t, logE_i=logE_i, z12=z12,
                               m_pred=m_pred, m_meas=m_meas, max_innoc=max_innoc,
                               m_e_single=m_e_single, m_e_fam=m_e_fam)

        # ---- results array ----
        # summary row (m=30): baseline=extrapolated, improved=measured
        results.append(dict(attack=lab, dataset="LifeProTips",
                            z_baseline=round(extrap[-1], 3),
                            z_improved=round(z_true[-1], 3),
                            delta=round(z_true[-1] - extrap[-1], 3),
                            accused_improved=bool(crossed)))
        # trajectory rows: baseline=sqrt-extrapolation, improved=measured
        for m in (1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30):
            results.append(dict(attack=f"{lab}@m{m:02d}", dataset="LifeProTips",
                                z_baseline=round(extrap[m - 1], 3),
                                z_improved=round(z_true[m - 1], 3),
                                delta=round(z_true[m - 1] - extrap[m - 1], 3),
                                accused_improved=bool(z_true[m - 1] >= Z_TH)))

    _figure(per_attack, th)
    out = dict(threshold=th, null_std=null_std, null_false=null_fa,
               family_false_accusations=fam_false,
               per_attack={k: {kk: vv for kk, vv in v.items()} for k, v in per_attack.items()},
               api_calls=rb._api_calls[0])
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "v2_sequential_results.json"), "w"),
              indent=1)
    print("\n" + "=" * 74)
    print(f"family-wise false accusations across ALL m and both attacks: {fam_false}")
    print(f"API calls this run (uncached): {rb._api_calls[0]}")
    return results, per_attack, th, null_std, null_fa, fam_false


def _figure(per_attack, th):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    xs = np.arange(1, M_MAX + 1)
    cols = {"aggr-70b+reorder": "#0a7", "aggr-70b+reorder+inject": "#e80"}
    a = ax[0]
    for lab, d in per_attack.items():
        a.plot(xs, d["z_true"], "o-", ms=3, color=cols[lab], label=f"{lab} (measured)")
        a.plot(xs, d["extrap"], "--", lw=1, color=cols[lab],
               label=f"{lab} sqrt(n) extrap")
        a.plot(xs, d["z_innoc"], ":", lw=1, color=cols[lab])
        if d["m_meas"]:
            a.axvline(d["m_meas"], color=cols[lab], lw=0.8, alpha=0.5)
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xlabel("messages accumulated (m)")
    a.set_ylabel("true-user fused z (dotted = worst innocent)")
    a.set_title("Measured message-count closure vs sqrt(n) extrapolation")
    a.legend(fontsize=6.5)
    b = ax[1]
    for lab, d in per_attack.items():
        b.plot(xs, d["logE_t"], "o-", ms=3, color=cols[lab], label=f"{lab} logE true")
        b.plot(xs, d["logE_i"], ":", lw=1, color=cols[lab])
    b.axhline(math.log(20), color="gray", ls="--", lw=1, label="E=20 (a=.05)")
    b.set_xlabel("messages accumulated (m)")
    b.set_ylabel("log mixture e-value (dotted = worst innocent)")
    b.set_title("Bonus: anytime-valid mixture e-value trajectory")
    b.legend(fontsize=7)
    fig.suptitle("Anytime-valid message-count closure on REAL data (LifeProTips)", y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v2_sequential.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


if __name__ == "__main__":
    main()

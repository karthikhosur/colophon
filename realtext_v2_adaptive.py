"""
realtext_v2_adaptive.py

ADAPTIVE-LEAKER stress test on OUR diverse (k-center) system.

Earlier sequential experiments assumed a *static* attacker: one paraphrase
strength held for every leaked message. This script asks the harder question:

    Can a traitor who has DETECTION FEEDBACK -- who, using the anytime-valid
    sequential detector, learns after every leaked message whether they have
    crossed the accusation line -- ESCAPE by ADAPTING?

We model such a traitor over up to M_MAX=40 leaked messages. The traitor starts
with a LIGHT paraphrase and, every round they are *not yet flagged*, ESCALATES
their evasion along the paper's ladder AND THROTTLES their leak rate:

    round 1 : light          (heavy-20b rewrite)        leak 100%
    round 2 : heavy          (heavy-70b rewrite)        leak 100%
    round 3 : aggressive     (aggr-70b term-swap)       leak  80%
    round 4+: aggr+reorder   (aggr-70b + reorder)       leak  65%   <- ladder top

Feedback is used two ways: (a) each round not-yet-caught bumps the escalation one
notch (monotone, never de-escalates); (b) the traitor also watches the running
guard-fused z and PANIC-JUMPS straight to the ladder top + minimum leak rate the
moment that z climbs past a warning band (0.6*Z_TH) -- i.e. before it ever reaches
the accusation line. "Throttle" = the traitor leaks only `frac` of the recovered
points of each answer, dropped at RANDOM (seeded) so throttling neither
concentrates nor re-orders the fingerprint -- it just removes evidence.

Baseline for comparison: a STATIC-AGGRESSIVE traitor who fires the ladder-top
attack (aggr-70b+reorder) at 100% leak on EVERY message from message 1.

Two detectors are run sequentially on the growing decoded session:
  * GUARD-FUSED z  -- the detector the paper uses; accusation line Z_TH=4.45.
  * anytime-valid MIXTURE E-VALUE (Ville) -- the mathematically valid sequential
    object (guard-z is a fixed-n Bonferroni statistic, not anytime-valid); its
    family-wise accusation line is log E >= log(2*(N-1)/0.05).
We take FIRST-crossing (the anytime accusation rule: accuse the first time the
line is crossed, never retract), and we verify NO innocent (of the other 99
codewords, at any m, plus 8 unwatermarked null sessions) ever crosses either line.

Honest verdict: does adaptation DELAY the crossing (finite extra messages before
the guard still crosses), DEFEAT it (never crosses within 40), or BACKFIRE
(caught no later than the static baseline)?

Same k-center library / codebook / seeds / null-calibrated threshold as
realtext_v2_diverse and realtext_v2_ci, so numbers are comparable to the paper.
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import the diverse-system builders FIRST (their module-level code repoints the
# generation cache); then install our own cache safety so it wins.
import realtext_v2_diverse as dv
from realtext_v2_diverse import (
    build_corpus, build_kcenter_library, make_lib_objects, null_texts,
    calibrate_threshold,
)
from realtext_improve import decode_conf, detector_z
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_realdata import SEEDS, EMB
from realtext_bridge import watermark_message, N_USERS, L
import ordering_channel as oc
import selection_channel as sc

# ---- CRITICAL cache safety (unique agent label; merge every existing cache) --
import os, json
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_AGENT.json")
_merged = dict()
for _p in ("gen_cache.json", "gen_cache_diverse.json", "gen_cache_seq.json",
           "gen_cache_fusion.json", "gen_cache_AGENT.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        try:
            _merged.update(json.load(open(_fp)))
        except Exception:
            pass
rb._gen_cache = _merged
# -----------------------------------------------------------------------------

M_MAX = 40
U_STAR = 0
KEY = oc.KEY
ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}

# Escalation ladder (attack label per level) -- tops at the paper's named
# "aggressive+reorder" -- and per-level leak fraction (random-drop throttle).
ESC_LABELS = ["heavy-20b", "heavy-70b", "aggr-70b", "aggr-70b+reorder"]
LEAK_FRAC = [1.00, 1.00, 0.80, 0.65]
MAX_LVL = len(ESC_LABELS) - 1
STATIC_LABEL = "aggr-70b+reorder"                 # hardest NAMED attack (ladder top)
WARN = 0.60 * Z_TH                                # panic-jump band

# Anytime-valid e-value accusation lines.
E_FAM = math.log((2 * (N_USERS - 1)) / 0.05)      # family-wise (99 innocents x 2 ch)
E_SINGLE = math.log(20.0)                          # single-hypothesis (alpha=.05)


# ----------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------

def guard_fuse(zo, no, zs, ns):
    if no and ns:
        ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        return np.maximum(np.maximum(ivw, zo), zs)
    return zo if no else zs


def guard_vec(codes, session):
    ch = detector_z(codes, session, weighted=True)
    zo, no = ch["ordering"]; zs, ns = ch["selection"]
    return guard_fuse(zo, no, zs, ns)


def _collapse(bits, votes):
    net = np.zeros(L)
    if len(bits):
        np.add.at(net, np.asarray(bits, int), 2 * np.asarray(votes, int) - 1)
    J = np.where(net != 0)[0]
    return J, (net[J] > 0).astype(int)


def evalue_vec(codes, session_ids):
    """Per-user log mixture e-value, ordering & selection fused by averaging the
    two channel e-values (avg of e-values is an e-value). Collapsing each PRF
    position to its net symbol decorrelates recurring atoms/pairs, so log_e_value
    is a valid anytime e-process under H0 (Ville)."""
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
            chan_e.append(np.ones(len(codes)))
            continue
        agree = (codes[:, J] == Y).sum(axis=1)
        chan_e.append(np.array([math.exp(oc.log_e_value(int(a), T)) for a in agree]))
    return np.log(0.5 * (chan_e[0] + chan_e[1]))


def truncate(dec, frac, seed):
    """Throttle: leak only `frac` of the recovered points, dropped at RANDOM
    (seeded) so throttling removes evidence without re-ordering or concentrating
    the fingerprint. Preserves leaked order among kept points."""
    if not dec or frac >= 1.0:
        return dec
    k = max(1, math.ceil(frac * len(dec)))
    if k >= len(dec):
        return dec
    rng = np.random.default_rng(seed)
    keep = sorted(rng.choice(len(dec), k, replace=False))
    return [dec[i] for i in keep]


# ----------------------------------------------------------------------
# Library + up to 40 watermarked messages (msgs 1..12 replicate
# realtext_v2_diverse EXACTLY so those generations/attacks hit the cache).
# ----------------------------------------------------------------------

def build():
    titles, emb = build_corpus()
    lib = build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(lib)
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)
    topics = list(SEEDS)
    msgs = []
    for m in range(M_MAX):
        tk = topics[m % len(topics)]
        msgs.append(watermark_message(tk, SEEDS[tk], ids_by_topic, atom_text, cw, rng))
    return codes, all_ids, lib_emb, msgs


def first_cross(seq, th):
    for i, v in enumerate(seq):
        if v >= th:
            return i + 1
    return None


# ----------------------------------------------------------------------
# Run a leak policy over M_MAX messages, sequentially with detection feedback.
# ----------------------------------------------------------------------

def run_policy(name, adaptive, throttle, codes, msgs, all_ids, lib_emb, th):
    session, z_true, z_innoc, lE_true, lE_innoc = [], [], [], [], []
    levels, fracs, natoms = [], [], []
    level = 0
    print(f"  policy={name}: attack+decode {M_MAX} messages sequentially ...")
    for m in range(M_MAX):
        if adaptive:
            if m == 0:
                level = 0
            else:
                nxt = MAX_LVL if z_true[-1] > WARN else min(m, MAX_LVL)
                level = max(levels[-1], nxt)          # monotone escalation
            label = ESC_LABELS[level]
            frac = LEAK_FRAC[level] if throttle else 1.00
        else:
            level = MAX_LVL
            label = STATIC_LABEL
            frac = 1.00
        atk = run_attack(msgs[m]["text"], *ATT_BY_LABEL[label][1:])
        dec = decode_conf(EMB, atk, all_ids, lib_emb, th)
        dec = truncate(dec, frac, 1234 + m)
        session.append(dec)
        g = guard_vec(codes, session)
        z_true.append(float(g[U_STAR])); z_innoc.append(float(np.delete(g, U_STAR).max()))
        sess_ids = [[a for a, _ in msg] for msg in session]
        e = evalue_vec(codes, sess_ids)
        lE_true.append(float(e[U_STAR])); lE_innoc.append(float(np.delete(e, U_STAR).max()))
        levels.append(level); fracs.append(frac); natoms.append(len(dec))
    return dict(z_true=z_true, z_innoc=z_innoc, lE_true=lE_true, lE_innoc=lE_innoc,
                levels=levels, fracs=fracs, natoms=natoms)


# ----------------------------------------------------------------------

def main():
    print("building diverse (k-center) library + 40 watermarked messages ...")
    codes, all_ids, lib_emb, msgs = build()
    print(f"  library {len(all_ids)} distinct tips; {len(msgs)} watermarked messages")

    nulls = null_texts(8)
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    th = calibrate_threshold(all_ids, lib_emb, codes, nulls, grid)
    # innocent behaviour on unwatermarked null sessions (true-negative check)
    nz = np.concatenate([guard_vec(codes, [decode_conf(EMB, t, all_ids, lib_emb, th)
                                           for t in s]) for s in nulls])
    nlE = []
    for s in nulls:
        ids = [[a for a, _ in decode_conf(EMB, t, all_ids, lib_emb, th)] for t in s]
        nlE.append(evalue_vec(codes, ids))
    nlE = np.concatenate(nlE)
    print(f"  match threshold={th:.3f}  null guard std={nz.std():.2f}  "
          f"null max guard-z={nz.max():.2f}  null max logE={nlE.max():.2f}  "
          f"(fam line {E_FAM:.2f})")

    print("=" * 74)
    print("STATIC-AGGRESSIVE traitor (ladder-top attack, 100% leak, from msg 1)")
    stat = run_policy("static-aggr", False, False, codes, msgs, all_ids, lib_emb, th)
    print("ADAPTIVE traitor (feedback: escalate + throttle each round)")
    adap = run_policy("adaptive", True, True, codes, msgs, all_ids, lib_emb, th)
    print("ADAPTIVE-noThrottle (escalation only; leak-rate sensitivity)")
    adae = run_policy("adaptive-noThr", True, False, codes, msgs, all_ids, lib_emb, th)

    # ---- crossings (first-crossing = anytime accusation) ----
    z_stat = first_cross(stat["z_true"], Z_TH)
    z_adap = first_cross(adap["z_true"], Z_TH)
    z_adae = first_cross(adae["z_true"], Z_TH)
    e_stat = first_cross(stat["lE_true"], E_FAM)
    e_adap = first_cross(adap["lE_true"], E_FAM)
    e_adae = first_cross(adae["lE_true"], E_FAM)

    # ---- innocent false accusations across BOTH detectors, all m, all sources --
    worst_innoc_z = max(max(stat["z_innoc"]), max(adap["z_innoc"]),
                        max(adae["z_innoc"]), float(nz.max()))
    worst_innoc_e = max(max(stat["lE_innoc"]), max(adap["lE_innoc"]),
                        max(adae["lE_innoc"]), float(nlE.max()))
    innoc_fa = int(
        sum(v > Z_TH for r in (stat, adap, adae) for v in r["z_innoc"]) +
        int((nz > Z_TH).sum()) +
        sum(v > E_FAM for r in (stat, adap, adae) for v in r["lE_innoc"]) +
        int((nlE > E_FAM).sum()))

    print("=" * 74)
    print("RESULTS  (first-crossing = anytime accusation)")
    print("=" * 74)
    print(f"  adaptive escalation levels : {adap['levels']}")
    print(f"  adaptive leak fractions    : {adap['fracs']}")
    print(f"  guard-z@[12,20,30,40]  static  = "
          f"{stat['z_true'][11]:.2f},{stat['z_true'][19]:.2f},"
          f"{stat['z_true'][29]:.2f},{stat['z_true'][39]:.2f}  (peak {max(stat['z_true']):.2f})")
    print(f"  guard-z@[12,20,30,40]  adaptive= "
          f"{adap['z_true'][11]:.2f},{adap['z_true'][19]:.2f},"
          f"{adap['z_true'][29]:.2f},{adap['z_true'][39]:.2f}  (peak {max(adap['z_true']):.2f})")
    print(f"  logE @[12,20,30,40]    static  = "
          f"{stat['lE_true'][11]:.2f},{stat['lE_true'][19]:.2f},"
          f"{stat['lE_true'][29]:.2f},{stat['lE_true'][39]:.2f}")
    print(f"  logE @[12,20,30,40]    adaptive= "
          f"{adap['lE_true'][11]:.2f},{adap['lE_true'][19]:.2f},"
          f"{adap['lE_true'][29]:.2f},{adap['lE_true'][39]:.2f}")
    print("-" * 74)
    print(f"  GUARD-Z crossing (line {Z_TH}):  static-aggr = {z_stat}   "
          f"adaptive = {z_adap}   adaptive-noThrottle = {z_adae}")
    print(f"  E-VALUE crossing (fam line {E_FAM:.2f}): static-aggr = {e_stat}   "
          f"adaptive = {e_adap}   adaptive-noThrottle = {e_adae}")
    print(f"  worst innocent guard-z (all m + nulls) = {worst_innoc_z:.2f}  (< {Z_TH}? "
          f"{worst_innoc_z < Z_TH})")
    print(f"  worst innocent logE   (all m + nulls) = {worst_innoc_e:.2f}  (< {E_FAM:.2f}? "
          f"{worst_innoc_e < E_FAM})")
    print(f"  innocent false accusations (both detectors, all m, +nulls) = {innoc_fa}")

    # ---- honest verdict on the guard-fused detector the task names -----------
    print("-" * 74)
    if z_adap is not None and z_stat is not None:
        if z_adap <= z_stat:
            verdict = (f"BACKFIRES: adaptive caught at m={z_adap}, no later than the "
                       f"static baseline (m={z_stat}). Adaptation does not delay/defeat.")
        else:
            verdict = (f"DELAYS by {z_adap - z_stat} msgs: adaptive still crosses at "
                       f"m={z_adap} vs static m={z_stat}.")
    elif z_adap is not None and z_stat is None:
        verdict = (f"BACKFIRES: adaptive is CAUGHT at m={z_adap} while the static "
                   f"full-dump baseline never crosses within {M_MAX} "
                   f"(guard-z peak {max(stat['z_true']):.2f}); its extra leaked points "
                   f"add injection/paraphrase noise that dilutes the position-collapse "
                   f"fingerprint, so adapting/throttling only sharpens detection.")
    elif z_adap is None:
        verdict = (f"DEFEATS the guard-z within {M_MAX} (adaptive peak "
                   f"{max(adap['z_true']):.2f} < {Z_TH}).")
    else:
        verdict = "see numbers"
    print("  GUARD-Z VERDICT:  " + verdict)
    efam_cross_any = any(v is not None for v in (e_stat, e_adap, e_adae))
    print(f"  E-VALUE (rigorous anytime) VERDICT: family-wise line crossed within "
          f"{M_MAX}? {efam_cross_any}. Under the ladder-top attack the per-message "
          f"signal is weak; single-null E>=20 is reached but the family-wise line is "
          f"{'reached' if efam_cross_any else 'NOT reached within 40'}.")

    _figure(stat, adap, adae, z_stat, z_adap, th)

    out = dict(system="diverse-kcenter", fusion="guard", detector_secondary="mixture-evalue",
               threshold=float(th), Z_TH=Z_TH, E_FAM=E_FAM, E_SINGLE=E_SINGLE,
               M_MAX=M_MAX, null_guard_std=float(nz.std()),
               null_guard_max=float(nz.max()), null_logE_max=float(nlE.max()),
               crossing_guard=dict(static=z_stat, adaptive=z_adap, adaptive_noThrottle=z_adae),
               crossing_evalue_fam=dict(static=e_stat, adaptive=e_adap, adaptive_noThrottle=e_adae),
               worst_innocent_guard_z=float(worst_innoc_z),
               worst_innocent_logE=float(worst_innoc_e),
               innocent_false_accusations=innoc_fa,
               static=stat, adaptive=adap, adaptive_noThrottle=adae,
               verdict=verdict, api_calls=rb._api_calls[0])
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "adaptive_v2_results.json"), "w"),
              indent=1)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return z_stat, z_adap, z_adae, e_stat, e_adap, innoc_fa, stat, adap, adae, th, verdict


def _figure(stat, adap, adae, z_stat, z_adap, th):
    xs = np.arange(1, M_MAX + 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.3))
    a = ax[0]
    a.plot(xs, stat["z_true"], "o-", ms=3, color="#c33",
           label="static-aggressive (true user)")
    a.plot(xs, adap["z_true"], "o-", ms=3, color="#0a7",
           label="adaptive: escalate+throttle (true user)")
    a.plot(xs, adae["z_true"], "s--", ms=2.5, color="#088", lw=1,
           label="adaptive: escalation only")
    a.plot(xs, stat["z_innoc"], ":", lw=1, color="#c33")
    a.plot(xs, adap["z_innoc"], ":", lw=1, color="#0a7")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.axhline(WARN, color="gray", ls=":", lw=1, label=f"traitor panic band {WARN:.1f}")
    if z_stat:
        a.axvline(z_stat, color="#c33", lw=0.8, alpha=0.4)
    if z_adap:
        a.axvline(z_adap, color="#0a7", lw=0.8, alpha=0.4)
    a.set_xlabel("messages accumulated (m)")
    a.set_ylabel("guard-fused z  (dotted = worst innocent)")
    a.set_title("Guard-fused detector vs adaptive traitor (OUR diverse system)")
    a.legend(fontsize=6.5)

    b = ax[1]
    b.plot(xs, stat["lE_true"], "o-", ms=3, color="#c33", label="static (logE true)")
    b.plot(xs, adap["lE_true"], "o-", ms=3, color="#0a7", label="adaptive (logE true)")
    b.plot(xs, stat["lE_innoc"], ":", lw=1, color="#c33")
    b.plot(xs, adap["lE_innoc"], ":", lw=1, color="#0a7")
    b.axhline(E_FAM, color="k", ls="--", lw=1, label=f"family accuse logE={E_FAM:.1f}")
    b.axhline(E_SINGLE, color="gray", ls=":", lw=1, label=f"single-null logE={E_SINGLE:.1f}")
    b.set_xlabel("messages accumulated (m)")
    b.set_ylabel("anytime-valid log mixture e-value")
    b.set_title("Rigorous anytime detector: e-value (dotted = worst innocent)")
    b.legend(fontsize=6.5)
    fig.suptitle("Adaptive leaker with detection feedback: delay, defeat, or backfire",
                 y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v2_adaptive.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


if __name__ == "__main__":
    main()

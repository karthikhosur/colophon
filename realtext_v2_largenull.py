"""
Deployment-scale null / family-wise-error study for the guard-fused detector.

PURE SIMULATION -- no API, no models, no embeddings.  This script settles two
reviewer objections about the deployed traitor-tracing detector:

  OBJECTION 1 ("the exact null is std=1, but you observe std 0.8-0.9").
      Resolution: the *per-channel* collapsed z IS exactly N(0,1) (std=1).  The
      0.8-0.9 that gets observed is the GUARD-FUSED statistic, which is a maximum
      of three correlated N(0,1) variates -- max(z_o, z_s, z_ivw) -- and a max is
      sub-Gaussian: mean > 0 and std < 1.  So 0.8-0.9 is not a misspecified null,
      it is the correct null of the guard-max.  We reproduce both numbers.

  OBJECTION 2 ("multiple testing across N innocent users is uncontrolled").
      Resolution: the guard is a max of K=3 marginally-N(0,1) statistics, so a
      Bonferroni threshold t = Phi^{-1}(1 - alpha/(K*N)) bounds the family-wise
      false-accusation rate by union bound:
          P(any of N users' guard > t) <= sum_u P(guard_u > t)
                                       <= sum_u sum_{k=1..3} P(N(0,1) > t)
                                        = 3N * alpha/(3N) = alpha.
      We measure the EMPIRICAL family-wise error at deployment scale
      (N up to 1e6) and show it stays at or below alpha for every N -- in fact
      well below, because the guard-max is sub-Gaussian and its 3 components are
      correlated, making the union bound conservative.

Null model (exact, faithful to the deployed detector):
  * Each innocent user has an L=64-bit codeword of fair coins.
  * A session collapses to D_o distinct ordering positions and D_s distinct
    selection positions; under H0 each position's observed collapsed bit is a
    fair coin drawn independently of every codeword.
  * For user u the per-channel collapsed z is
        z = (2 * sum_j agree_j - D) / sqrt(D),   agree_j = 1{code == obs-bit}.
    Because obs-bits are independent fair coins, agree_j ~ Bernoulli(1/2) and the
    D sign contributions (2*agree-1) are i.i.d. +-1.  Hence, EXACTLY,
        z = (2*Binomial(D,1/2) - D)/sqrt(D),   E[z]=0, Var[z]=1,
    which we sample directly (Binomial) so 1e6 users x thousands of sessions is
    cheap.  The two channels use disjoint PRF namespaces, so z_o _|_ z_s.

  Guard fusion (the deployed statistic):
        z_ivw  = (sqrt(D_o) z_o + sqrt(D_s) z_s) / sqrt(D_o + D_s)   (Stouffer)
        guard  = max(z_ivw, z_o, z_s).
  z_ivw is an orthonormal linear combination of two independent N(0,1)'s, hence
  itself exactly N(0,1) but correlated with each channel (corr = sqrt(D./sum)).

Two position-count regimes are studied:
  spec     D_o ~ U[150,250], D_s ~ U[60,90]   (the ranges named in the brief)
  matched  D_o ~ U[ 55, 64], D_s ~ U[27,42]   (the deployed detector's actual
                                               collapsed counts, capped at L=64;
                                               see realtext_v2_fusion_results.json
                                               n_o~55-64, n_s~27-42)
Both regimes give the identical qualitative picture; conclusions are regime-free.

Writes: realtext_v2_largenull.png, realtext_v2_largenull_results.json
"""

import os
import json
import math
import time
import statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- cache safety (defensive; this script makes NO gen-cache calls) ----------
import realtext_bridge as rb  # noqa: E402
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_AGENT.json")
_seed = dict()
for _p in ("gen_cache.json", "gen_cache_diverse.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        _seed.update(json.load(open(_fp)))
rb._gen_cache = _seed

from realtext_bridge import L, N_USERS  # noqa: E402   (L=64, N_USERS=100)
from realtext_attack_sweep import Z_TH  # noqa: E402   (=4.45)

K_GUARDS = 3                      # guard = max of 3 marginally-N(0,1) statistics
_ND = statistics.NormalDist()

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "realtext_v2_largenull.png")
JSON_OUT = os.path.join(HERE, "realtext_v2_largenull_results.json")

REGIMES = {
    "spec":    dict(Do=(150, 251), Ds=(60, 91)),   # brief-requested ranges
    "matched": dict(Do=(55, 65),   Ds=(27, 43)),   # deployed collapsed counts (<=L)
}


def bonferroni_t(alpha, N, K=K_GUARDS):
    """t = Phi^{-1}(1 - alpha/(K N)); tail-safe (no 1 - q cancellation)."""
    q = alpha / (K * N)
    return -_ND.inv_cdf(q)


def wilson_upper(k, n, z=1.959963984540054):
    """Upper 95% Wilson bound for a binomial rate (useful when k is small/zero)."""
    if n == 0:
        return 1.0
    p = k / n
    d = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return center + half


# ---------------------------------------------------------------------------
# Streaming moment accumulator (exact mean/std over a huge sample, no cancel.)
# ---------------------------------------------------------------------------
class Moments:
    def __init__(self):
        self.n = 0
        self.s = 0.0      # sum
        self.ss = 0.0     # sum of squares

    def add(self, arr):
        self.n += arr.size
        self.s += float(arr.sum())
        self.ss += float(np.dot(arr, arr))

    @property
    def mean(self):
        return self.s / self.n if self.n else float("nan")

    @property
    def std(self):
        if self.n == 0:
            return float("nan")
        v = self.ss / self.n - self.mean ** 2
        return math.sqrt(max(v, 0.0))


# ---------------------------------------------------------------------------
# One simulation pass for a population of N innocent users over S sessions.
# Returns per-session max guard z (for FWER) + streaming moments of every stat.
# The observed collapsed bits are irrelevant to the distribution (flipping a
# symmetric i.i.d. +-1 sequence by a fixed sign pattern is distribution-free),
# so we sample the agree-counts directly as Binomial(D, 1/2) -- exact null.
# ---------------------------------------------------------------------------
def simulate(N, S, regime, rng, moments=None, keep_sample=0):
    Do_lo, Do_hi = REGIMES[regime]["Do"]
    Ds_lo, Ds_hi = REGIMES[regime]["Ds"]
    N = int(N)
    sess_max_guard = np.empty(S)
    sess_max_ivw = np.empty(S)          # per-channel(pooled) session max, for contrast
    samp_chan, samp_guard = [], []      # optional stored samples for the histogram
    for s in range(S):
        Do = int(rng.integers(Do_lo, Do_hi))
        Ds = int(rng.integers(Ds_lo, Ds_hi))
        zo = (2.0 * rng.binomial(Do, 0.5, N) - Do) / math.sqrt(Do)
        zs = (2.0 * rng.binomial(Ds, 0.5, N) - Ds) / math.sqrt(Ds)
        zivw = (math.sqrt(Do) * zo + math.sqrt(Ds) * zs) / math.sqrt(Do + Ds)
        guard = np.maximum(np.maximum(zivw, zo), zs)
        sess_max_guard[s] = guard.max()
        sess_max_ivw[s] = zivw.max()
        if moments is not None:
            moments["ord"].add(zo)
            moments["sel"].add(zs)
            moments["ivw"].add(zivw)
            moments["guard"].add(guard)
        if keep_sample and len(samp_chan) * N < keep_sample:
            samp_chan.append(zo.copy())
            samp_guard.append(guard.copy())
    sample = None
    if keep_sample:
        sample = (np.concatenate(samp_chan)[:keep_sample],
                  np.concatenate(samp_guard)[:keep_sample])
    return sess_max_guard, sess_max_ivw, sample


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    ALPHAS = [1e-2, 1e-3]
    # sessions per N: >= 2000 everywhere (brief minimum); more where cheap.
    SESSIONS = {int(1e3): 50000, int(1e4): 20000, int(1e5): 5000, int(1e6): 2000}
    NS_FULL = [int(1e3), int(1e4), int(1e5), int(1e6)]

    print("=" * 78)
    print("DEPLOYMENT-SCALE NULL / FWER STUDY  (pure simulation, L=%d, K=%d guards)"
          % (L, K_GUARDS))
    print("  deployed accuse line Z_TH = %.2f ; reference N_USERS = %d" % (Z_TH, N_USERS))
    print("=" * 78)

    results = {"meta": dict(L=L, K_guards=K_GUARDS, Z_TH=float(Z_TH),
                            alphas=ALPHAS, sessions=SESSIONS, regimes=REGIMES)}

    # ---- global (N-invariant) moment accumulators, PRIMARY regime = spec -----
    mom = {k: Moments() for k in ("ord", "sel", "ivw", "guard")}

    # ================= PRIMARY REGIME: spec =================================
    print("\n[spec regime]  D_o~U[150,250], D_s~U[60,90]")
    fwer = {}                      # fwer[N][alpha] = empirical rate
    thresholds = {}
    naive = {}                     # K=1 (per-user single test) contrast
    max_over_users = {}            # empirical max session-max guard
    hist_sample = None

    for N in NS_FULL:
        S = SESSIONS[N]
        rng = np.random.default_rng(1234 + N)
        keep = 2_000_000 if N == int(1e4) else 0     # one representative histogram
        ts = time.time()
        smg, smivw, sample = simulate(N, S, "spec", rng, moments=mom, keep_sample=keep)
        if sample is not None:
            hist_sample = sample
        fwer[N] = {}
        naive[N] = {}
        thresholds[N] = {}
        max_over_users[N] = float(smg.max())
        for a in ALPHAS:
            t = bonferroni_t(a, N, K_GUARDS)
            t_naive = bonferroni_t(a, N, 1)          # K=1: treat guard as one test
            k_exc = int((smg > t).sum())
            k_exc_naive = int((smg > t_naive).sum())
            fwer[N][a] = dict(t=float(t), exceed=k_exc, sessions=S,
                              emp=k_exc / S, wilson_upper=wilson_upper(k_exc, S),
                              target=a, controlled=bool(k_exc / S <= a))
            naive[N][a] = dict(t=float(t_naive), exceed=k_exc_naive,
                               emp=k_exc_naive / S)
            thresholds[N][a] = float(t)
        print("  N=%-8d S=%-6d  maxguard=%.2f | " % (N, S, smg.max())
              + " ; ".join("a=%.0e t=%.3f FWER=%.2e(<=%.0e:%s)"
                           % (a, fwer[N][a]["t"], fwer[N][a]["emp"], a,
                              "Y" if fwer[N][a]["controlled"] else "N")
                           for a in ALPHAS)
              + "  [%.1fs]" % (time.time() - ts))

    # ---- moment decomposition (spec regime, pooled over all N above) --------
    print("\n  per-channel vs guard NULL moments (spec, huge pooled sample):")
    moment_table = {}
    for k, lab in (("ord", "ordering channel z"), ("sel", "selection channel z"),
                   ("ivw", "ivw pooled z (Stouffer)"), ("guard", "guard = max of 3")):
        moment_table[k] = dict(mean=mom[k].mean, std=mom[k].std, n=mom[k].n)
        print("    %-26s  mean=%+.4f  std=%.4f   (n=%.2e)"
              % (lab, mom[k].mean, mom[k].std, mom[k].n))
    per_channel_std = mom["ivw"].std          # exact-N(0,1) per-channel calibration
    guard_std = mom["guard"].std

    results["spec"] = dict(fwer=fwer, naive_K1=naive, thresholds=thresholds,
                           max_over_users=max_over_users, moments=moment_table)

    # ================= CROSS-CHECK REGIME: matched (<=L) ====================
    print("\n[matched regime]  D_o~U[55,64], D_s~U[27,42]  (deployed collapsed counts)")
    mom_m = {k: Moments() for k in ("ord", "sel", "ivw", "guard")}
    fwer_m = {}
    Nm = int(1e5)
    rng = np.random.default_rng(99)
    smg_m, _, _ = simulate(Nm, SESSIONS[Nm], "matched", rng, moments=mom_m)
    fwer_m[Nm] = {}
    for a in ALPHAS:
        t = bonferroni_t(a, Nm, K_GUARDS)
        k_exc = int((smg_m > t).sum())
        fwer_m[Nm][a] = dict(t=float(t), exceed=k_exc, sessions=SESSIONS[Nm],
                             emp=k_exc / SESSIONS[Nm],
                             wilson_upper=wilson_upper(k_exc, SESSIONS[Nm]),
                             target=a, controlled=bool(k_exc / SESSIONS[Nm] <= a))
    mm_table = {k: dict(mean=mom_m[k].mean, std=mom_m[k].std, n=mom_m[k].n)
                for k in mom_m}
    print("    ivw(per-channel) std=%.4f  guard std=%.4f  (mean guard=%+.4f)"
          % (mom_m["ivw"].std, mom_m["guard"].std, mom_m["guard"].mean))
    for a in ALPHAS:
        print("    N=1e5 a=%.0e  t=%.3f  FWER=%.2e (<=%.0e: %s)"
              % (a, fwer_m[Nm][a]["t"], fwer_m[Nm][a]["emp"], a,
                 "Y" if fwer_m[Nm][a]["controlled"] else "N"))
    results["matched"] = dict(fwer=fwer_m, moments=mm_table)

    # ---------------------------------------------------------------- figure
    _figure(hist_sample, per_channel_std, guard_std, mom, fwer, naive, ALPHAS, NS_FULL)
    results["figure"] = FIG
    json.dump(results, open(JSON_OUT, "w"), indent=1)
    print("\nsaved -> %s\nsaved -> %s" % (FIG, JSON_OUT))
    print("total wall time: %.1fs" % (time.time() - t0))

    # ---- console summary table ---------------------------------------------
    print("\n" + "=" * 78)
    print("FAMILY-WISE FALSE-ACCUSATION RATE  (spec regime, Bonferroni K=3)")
    print("=" * 78)
    print("  %-9s %-8s %-8s %-9s %-11s %-10s %s"
          % ("N", "alpha", "thresh", "sessions", "empFWER", "target", "controlled?"))
    for N in NS_FULL:
        for a in ALPHAS:
            r = fwer[N][a]
            print("  %-9.0e %-8.0e %-8.3f %-9d %-11.2e %-10.0e %s"
                  % (N, a, r["t"], r["sessions"], r["emp"], a,
                     "YES" if r["controlled"] else "NO"))
    print("\nper-channel null std (ivw, exact N(0,1)) = %.4f" % per_channel_std)
    print("guard-fused null std                     = %.4f  (mean %+.4f)"
          % (guard_std, mom["guard"].mean))
    return results, per_channel_std, guard_std, mom, fwer, fwer_m


def _figure(hist_sample, per_channel_std, guard_std, mom, fwer, naive, ALPHAS, NS):
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # --- Panel A: per-channel z vs guard z histograms, N(0,1) reference ------
    a = ax[0]
    xs = np.linspace(-4.5, 5.5, 400)
    phi = np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi)
    if hist_sample is not None:
        zc, zg = hist_sample
        a.hist(zc, bins=140, density=True, color="#3b7", alpha=0.55,
               label="per-channel z  (std=%.3f)" % zc.std())
        a.hist(zg, bins=140, density=True, color="#c33", alpha=0.55,
               label="guard z = max of 3  (std=%.3f)" % zg.std())
    a.plot(xs, phi, "k-", lw=1.6, label="N(0,1) reference")
    a.axvline(0, color="#3b7", ls=":", lw=1)
    a.axvline(mom["guard"].mean, color="#c33", ls=":", lw=1)
    a.set_title("Null: per-channel z is exact N(0,1);\nguard-max is sub-Gaussian "
                "(mean>0, std<1)")
    a.set_xlabel("z"); a.set_ylabel("density"); a.legend(fontsize=8)
    a.text(0.02, 0.97, "explains observed 0.8-0.9\nas the guard-max, not a\n"
           "misspecified null",
           transform=a.transAxes, va="top", fontsize=8,
           bbox=dict(boxstyle="round", fc="#ffe", ec="#cc9"))

    # --- Panel B: empirical FWER vs N, with target lines ---------------------
    b = ax[1]
    colors = {ALPHAS[0]: "#06c", ALPHAS[1]: "#e60"}
    for al in ALPHAS:
        ys = [max(fwer[N][al]["emp"], 1e-6) for N in NS]  # floor for log plot
        up = [fwer[N][al]["wilson_upper"] for N in NS]
        b.plot(NS, ys, "o-", color=colors[al], label="empirical FWER (a=%.0e)" % al)
        b.plot(NS, up, "^--", color=colors[al], alpha=0.5, ms=5,
               label="95%% Wilson upper (a=%.0e)" % al)
        b.axhline(al, color=colors[al], ls=":", lw=1.4,
                  label="target a=%.0e" % al)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_ylim(5e-7, 3e-2)
    b.set_xlabel("innocent population N"); b.set_ylabel("family-wise false-accusation rate")
    b.set_title("FWER controlled at scale:\nempirical <= target for every N")
    b.legend(fontsize=7, loc="lower left")

    # --- Panel C: moment decomposition bars ----------------------------------
    c = ax[2]
    keys = ["ord", "sel", "ivw", "guard"]
    labs = ["ordering\nchannel", "selection\nchannel", "ivw pooled\n(Stouffer)",
            "GUARD\nmax(3)"]
    stds = [mom[k].std for k in keys]
    means = [mom[k].mean for k in keys]
    x = np.arange(len(keys))
    bars = c.bar(x, stds, 0.6, color=["#3b7", "#3b7", "#39c", "#c33"], alpha=0.85)
    c.axhline(1.0, color="k", ls="--", lw=1.2, label="std = 1.0 (exact N(0,1))")
    for xi, m, s in zip(x, means, stds):
        c.text(xi, s + 0.015, "mean\n%+.3f" % m, ha="center", va="bottom", fontsize=8)
    c.set_xticks(x); c.set_xticklabels(labs, fontsize=8)
    c.set_ylim(0, 1.15)
    c.set_ylabel("null std")
    c.set_title("Per-channel vs guard moment decomposition\n(std=1 exactly; guard "
                "shrinks to ~%.2f)" % guard_std)
    c.legend(fontsize=8, loc="lower left")

    fig.suptitle("Deployment-scale null & family-wise-error control for the "
                 "guard-fused detector (pure simulation, N up to 1e6)", y=1.00,
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG, dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    main()

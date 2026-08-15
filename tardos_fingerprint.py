"""
Collusion-resistant fingerprinting over the fused semantic channel.

Threat: c users pool their differently-fingerprinted copies of the same
underlying content. Where their copies agree they cannot see the mark
(marking assumption); where copies differ they can mix, and with the
"minority" strategy (keep the atom that the FEWEST members received) a
coalition provably zeroes every colluder's expected score under uniform
random codes: for c=3, P(all agree)=1/4 gives + signal, disagreement
(3/4) gives (1/3)(+) + (2/3)(-) per colluder, and 1/4 - 3/4 * 1/3 = 0.

Tardos codes fix this. Position biases p_j are drawn from the arcsine
density 1/(pi sqrt(p(1-p))) (cutoff t), user bits X_ij ~ Bern(p_j), and
accusation uses the Skoric symmetric score:
    y=1: X=1 -> +sqrt((1-p)/p),  X=0 -> -sqrt(p/(1-p))
    y=0: X=0 -> +sqrt(p/(1-p)),  X=1 -> -sqrt((1-p)/p)
Innocents have exactly mean 0, variance 1 per observed vote (for ANY
leaked word y), so the accusation threshold is z_th * sqrt(N_votes).
The arcsine bias makes the coalition's summed score strategy-independent
(~2N/(pi c) before channel noise), so someone in the coalition always
sticks out.

Our twist vs classical fingerprinting: the "word" is never observed
directly -- it arrives as noisy votes through the selection and ordering
channels, and selection couples positions (a disagreement at one bit can
change which atoms compete for the k slots at other bits). Whether the
Tardos guarantee survives this is exactly what the experiment measures.
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ordering_channel import (
    KEY, encode_pairwise, session_votes, binom_sf, fresh_id, attack,
)
from selection_channel import (
    select_atoms, selection_votes, make_pool, shuffle as shuffle_list,
)

RNG = np.random.default_rng(41)

M = 1024                # code length; Tardos theory needs m ~ 4.93 c^2 ln(n/eps)
                        # (~510 for c=3, n=100, eps=1e-3) -- and with
                        # per-position scoring the max score is edge*sqrt(M),
                        # so M is the evidence ceiling
N_USERS = 100
C_DESIGN = 3            # design coalition size for the cutoff
EPS = 1e-3              # target overall innocent-accusation probability
Z_TH = 4.45             # ~ Phi^-1(1 - EPS / (N_USERS * 2 channels)), one-sided
POOL_N, POOL_K = 12, 5  # 2.4x surplus per the EXP F design equation


# ----------------------------------------------------------------------
# Codes
# ----------------------------------------------------------------------

def random_codes(rng, n_users=N_USERS, m=M):
    X = rng.integers(0, 2, size=(n_users, m))
    p = np.full(m, 0.5)
    return X, p


def tardos_codes(rng, n_users=N_USERS, m=M, c=C_DESIGN):
    t = 1.0 / (50 * c)
    tp = math.asin(math.sqrt(t))
    theta = rng.uniform(tp, math.pi / 2 - tp, size=m)
    p = np.sin(theta) ** 2
    X = (rng.random((n_users, m)) < p).astype(int)
    return X, p


def symmetric_scores(codes, p, BIT, VOTE):
    """Skoric symmetric Tardos score for every user, plus its scale sqrt(N).
    With p = 1/2 everywhere this reduces (up to a constant) to the plain
    agreement z-score, so the same function scores the random-code baseline."""
    P = p[BIT]
    A = np.sqrt((1 - P) / P)          # reward when y = 1 and X = 1
    B = np.sqrt(P / (1 - P))          # reward when y = 0 and X = 0
    pos = np.where(VOTE == 1, A, B)
    neg = np.where(VOTE == 1, B, A)
    contrib = np.where(codes[:, BIT] == VOTE, pos, -neg)
    return contrib.sum(axis=1), math.sqrt(len(BIT))


# ----------------------------------------------------------------------
# Coalition content and strategies
# ----------------------------------------------------------------------

def member_copy(cw, pool):
    chosen = select_atoms(KEY, pool, POOL_K, cw)
    order, _, _ = encode_pairwise(KEY, chosen, cw)
    return order


def strat_interleave(copies, rng):
    return list(copies[int(rng.integers(0, len(copies)))])


def strat_majority(copies, rng):
    c = len(copies)
    counts = {}
    for cp in copies:
        for a in cp:
            counts[a] = counts.get(a, 0) + 1
    ranked = sorted(counts, key=lambda a: (-counts[a], a))
    keep = ranked[:POOL_K]
    order = [a for a in copies[0] if a in keep]
    order += [a for a in keep if a not in order]
    return order


def strat_minority(copies, rng):
    counts = {}
    for cp in copies:
        for a in cp:
            counts[a] = counts.get(a, 0) + 1
    ranked = sorted(counts, key=lambda a: (counts[a], a))   # rarest first
    keep = ranked[:POOL_K]
    return shuffle_list(keep, rng)                          # and shuffle


STRATEGIES = {
    "interleave": strat_interleave,
    "majority": strat_majority,
    "minority+shuffle": strat_minority,
}


def coalition_leak(codes_X, members, msgs, strategy, rng):
    session = []
    for _ in range(msgs):
        pool = make_pool(rng, POOL_N)
        copies = [member_copy(list(codes_X[u]), pool) for u in members]
        merged = STRATEGIES[strategy](copies, rng)
        merged = attack(merged, rng, delete_frac=0.1)       # mild distortion
        session.append(merged)
    return session


def session_bits_votes(session):
    """Votes per channel, kept separate so a dead channel cannot outvote a
    live one (the shuffle lesson from the fusion experiment)."""
    B1, V1 = session_votes(KEY, session, M)
    b2, v2 = [], []
    for order in session:
        b, v = selection_votes(KEY, order, M)
        b2.append(b)
        v2.append(v)
    B2 = np.concatenate(b2).astype(int)
    V2 = np.concatenate(v2).astype(int)
    return (B1.astype(int), V1.astype(int)), (B2, V2)


def collapse(BIT, VOTE):
    """Majority symbol per code position (ties dropped). Scoring each
    position ONCE is what makes innocent scores exactly mean-0 var-1 per
    position: repeated votes on one position are perfectly correlated for
    an innocent, so the naive sqrt(N_votes) normalization under-counts
    variance (measured: std 1.32)."""
    net = np.zeros(M)
    np.add.at(net, BIT, 2 * VOTE - 1)
    J = np.where(net != 0)[0]
    Y = (net[J] > 0).astype(int)
    return J, Y


def position_scores(codes, p, J, Y):
    P = p[J]
    A = np.sqrt((1 - P) / P)
    B = np.sqrt(P / (1 - P))
    pos = np.where(Y == 1, A, B)
    neg = np.where(Y == 1, B, A)
    contrib = np.where(codes[:, J] == Y, pos, -neg)
    return contrib.sum(axis=1) / math.sqrt(max(len(J), 1))


def user_z(codes, p, session):
    """Per-user standardized score: max over the two channels, each scored
    on per-position majority symbols. Threshold carries a x2 Bonferroni."""
    (B1, V1), (B2, V2) = session_bits_votes(session)
    z1 = position_scores(codes, p, *collapse(B1, V1))
    z2 = position_scores(codes, p, *collapse(B2, V2))
    return np.maximum(z1, z2)


# ======================================================================
# EXP J - innocent calibration of the symmetric score over our channel
# ======================================================================

def exp_innocent_calibration(trials=60, msgs=50, c=3):
    print("=" * 70)
    print("EXP J - innocent score calibration during real coalition leaks")
    print("=" * 70)
    rng = np.random.default_rng(101)
    zs = []
    for tr in range(trials):
        X, p = tardos_codes(rng)
        members = list(rng.choice(N_USERS, size=c, replace=False))
        session = coalition_leak(X, members, msgs, "majority", rng)
        (B1, V1), (B2, V2) = session_bits_votes(session)
        innocents = np.setdiff1d(np.arange(N_USERS), members)
        for BIT, VOTE in ((B1, V1), (B2, V2)):
            z = position_scores(X, p, *collapse(BIT, VOTE))
            zs.append(z[innocents])
    zs = np.concatenate(zs)
    print(f"  innocent per-channel scores: mean={zs.mean():+.3f}  std={zs.std():.3f}"
          f"  (theory 0, 1)")
    print(f"  fraction above z_th={Z_TH}: {np.mean(zs > Z_TH):.2e}"
          f"  ({int((zs > Z_TH).sum())} of {len(zs)})")
    return zs


# ======================================================================
# EXP K - coalition matrix: random vs Tardos codes
# ======================================================================

def exp_coalitions(trials=25, msgs=50):
    print("=" * 70)
    print("EXP K - catch-one rate and innocent accusations under collusion")
    print(f"       ({N_USERS} users, {msgs}-message leaks, accuse at z > {Z_TH})")
    print("=" * 70)
    rng = np.random.default_rng(202)
    results = {}
    minority_example = {}
    for code_name, code_fn in (("random", random_codes), ("tardos", tardos_codes)):
        for c in (2, 3):
            for strat in STRATEGIES:
                catch = innocent_acc = 0
                top_z = []
                col_z_all, inn_max_all = [], []
                for tr in range(trials):
                    X, p = code_fn(rng)
                    members = list(rng.choice(N_USERS, size=c, replace=False))
                    session = coalition_leak(X, members, msgs, strat, rng)
                    z = user_z(X, p, session)
                    accused = np.where(z > Z_TH)[0]
                    catch += int(any(u in members for u in accused))
                    innocent_acc += int(sum(1 for u in accused if u not in members))
                    top_z.append(max(z[u] for u in members))
                    col_z_all.extend(z[members])
                    inn_max_all.append(
                        z[np.setdiff1d(np.arange(N_USERS), members)].max())
                results[(code_name, c, strat)] = (
                    catch / trials, innocent_acc, float(np.mean(top_z)))
                if strat == "minority+shuffle" and c == 3:
                    minority_example[code_name] = (
                        np.array(col_z_all), np.array(inn_max_all))
                print(f"  {code_name:6s} c={c} {strat:16s}: "
                      f"catch-one {catch/trials*100:5.1f}%   "
                      f"innocents accused {innocent_acc:2d}   "
                      f"mean top-colluder z {np.mean(top_z):5.2f}")
    return results, minority_example


def exp_minority_sweep(trials=15, c=3):
    print("=" * 70)
    print("EXP K2 - minority+shuffle vs leak length (does evidence recover?)")
    print("=" * 70)
    rng = np.random.default_rng(404)
    sweep = {}
    for code_name, code_fn in (("random", random_codes), ("tardos", tardos_codes)):
        rates, tops = [], []
        for msgs in (50, 150, 300):
            catch = 0
            top = []
            for tr in range(trials):
                X, p = code_fn(rng)
                members = list(rng.choice(N_USERS, size=c, replace=False))
                session = coalition_leak(X, members, msgs, "minority+shuffle", rng)
                z = user_z(X, p, session)
                accused = np.where(z > Z_TH)[0]
                catch += int(any(u in members for u in accused))
                top.append(max(z[u] for u in members))
            rates.append(catch / trials)
            tops.append(float(np.mean(top)))
            print(f"  {code_name:6s} msgs={msgs:3d}: catch-one {catch/trials*100:5.1f}%"
                  f"   mean top-colluder z {np.mean(top):5.2f}")
        sweep[code_name] = ((50, 150, 300), rates, tops)
    return sweep


# ======================================================================
# EXP L - colluder signal vs coalition size (majority strategy)
# ======================================================================

def exp_scaling(trials=25, msgs=50):
    print("=" * 70)
    print("EXP L - top-colluder z vs coalition size (majority strategy)")
    print("=" * 70)
    rng = np.random.default_rng(303)
    out = {}
    for code_name, code_fn in (("random", random_codes), ("tardos", tardos_codes)):
        means = []
        for c in (1, 2, 3, 4):
            top = []
            for tr in range(trials):
                X, p = code_fn(rng)
                members = list(rng.choice(N_USERS, size=c, replace=False))
                strat = "majority" if c > 1 else "interleave"
                session = coalition_leak(X, members, msgs, strat, rng)
                z = user_z(X, p, session)
                top.append(max(z[u] for u in members))
            means.append(float(np.mean(top)))
            print(f"  {code_name:6s} c={c}: mean top-colluder z = {means[-1]:5.2f}")
        out[code_name] = means
    return out


# ----------------------------------------------------------------------

def main():
    zs = exp_innocent_calibration()
    results, minority_example = exp_coalitions()
    sweep = exp_minority_sweep()
    scaling = exp_scaling()

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.5))

    a = ax[0, 0]
    a.hist(zs, bins=60, density=True, color="#59f", edgecolor="white")
    xs = np.linspace(-4, 6, 300)
    a.plot(xs, np.exp(-xs**2 / 2) / math.sqrt(2 * math.pi), "k-", lw=1.5,
           label="N(0,1)")
    a.axvline(Z_TH, color="#c33", ls="--", lw=1.2, label=f"accuse at z={Z_TH}")
    a.set_xlabel("innocent standardized Tardos score")
    a.set_title("Innocents are exactly N(0,1) during coalition leaks")
    a.legend()

    b = ax[0, 1]
    strats = list(STRATEGIES)
    groups = [(c, s) for c in (2, 3) for s in strats]
    x = np.arange(len(groups))
    w = 0.38
    for i, code_name in enumerate(("random", "tardos")):
        vals = [results[(code_name, c, s)][0] * 100 for (c, s) in groups]
        b.bar(x + (i - 0.5) * w, vals, w,
              color="#c33" if code_name == "random" else "#0a7",
              label=f"{code_name} codes")
    b.set_xticks(x)
    b.set_xticklabels([f"{s}\nc={c}" for (c, s) in groups], fontsize=7)
    b.set_ylabel("catch-one rate (%)")
    b.set_title("Catching at least one colluder")
    b.legend(fontsize=8)

    c_ax = ax[1, 0]
    for code_name, marker, color in (("random", "s", "#c33"),
                                     ("tardos", "o", "#0a7")):
        xs, rates, tops = sweep[code_name]
        c_ax.plot(xs, tops, marker + "-", color=color,
                  label=f"{code_name}: top-colluder z")
    c_ax.axhline(Z_TH, color="k", ls="--", lw=1, label="accusation threshold")
    c_ax.set_xlabel("leaked messages")
    c_ax.set_ylabel("mean top-colluder z")
    c_ax.set_title("minority+shuffle, c=3: evidence vs leak length")
    c_ax.legend(fontsize=8)

    d = ax[1, 1]
    for code_name, marker, color in (("random", "s", "#c33"),
                                     ("tardos", "o", "#0a7")):
        d.plot([1, 2, 3, 4], scaling[code_name], marker + "-", color=color,
               label=f"{code_name} codes")
    d.axhline(Z_TH, color="k", ls="--", lw=1, label="accusation threshold")
    d.set_xticks([1, 2, 3, 4])
    d.set_xlabel("coalition size c")
    d.set_ylabel("mean top-colluder z")
    d.set_title("Signal decay with coalition size (majority)")
    d.legend(fontsize=8)

    fig.suptitle("Collusion resistance over the fused semantic channel", y=0.995)
    fig.tight_layout()
    fig.savefig("/home/claude/tardos_results.png", dpi=140)
    print("figure saved.")


if __name__ == "__main__":
    main()

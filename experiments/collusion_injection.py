"""
Collusion under INJECTION: violating Tardos's marking assumption on the
fused semantic channel.

Classical fingerprinting (and colophon.tardos.py here) assumes the
*marking assumption*: at a code position, the coalition can only emit a
symbol that at least one member actually received. Under that restricted
"digit" model the arcsine-biased Tardos code is provably traceable -- the
coalition's summed score is strategy-independent (~2N/(pi c)), so someone
always sticks out (the 'majority' and 'minority+shuffle' strategies).

An injecting coalition breaks that assumption. On the semantic channel a
message is a *set of content atoms*; each atom id deterministically maps
(via the PRF) to one code position and a polarity, so INCLUDING an atom
casts a vote there. A coalition can therefore:
    (a) INJECT distractor atoms that NO member ever received -- fresh ids
        that vote on random positions with random polarity, i.e. arbitrary
        symbols at positions the coalition never legitimately touched, and
    (b) DROP the atoms all members share -- exactly the marking-protected
        positions carrying the cleanest trace signal (an erasure).
Together (a)+(b) are precisely the "erasure / arbitrary-symbol" model that
Tardos theory warns degrades tracing.

This script reuses colophon.tardos.py's codes (random vs Tardos),
symmetric Skoric scoring, and the two-channel majority-collapse detector,
adds a new 'inject' colluder strategy, and measures for c=3, random vs
Tardos:
    - catch-one rate (>=1 true colluder above z_th),
    - mean top-colluder z (evidence on the strongest member),
    - innocent false-accusation count (must stay ~0),
vs the two marking-assumption-respecting strategies, and vs leak length
and injection intensity. Runs on the fast ID-sim channel (no API).
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from colophon.ordering import fresh_id, attack
from colophon.selection import make_pool, shuffle as shuffle_list
from colophon.tardos import (
    N_USERS, Z_TH, POOL_N, POOL_K,
    random_codes, tardos_codes,
    member_copy, user_z,
    strat_majority, strat_minority,
)

import os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root

# ----------------------------------------------------------------------
# NEW colluder strategy: injection (marking-assumption violation)
# ----------------------------------------------------------------------

def make_inject_strategy(n_inject=6, drop_shared=False):
    """Return a strat_fn(copies, rng).

    Base = the UNION/merge of the coalition's atoms (every atom any member
    received). At n_inject=0, drop_shared=False this is just the merge, which
    respects the marking assumption and Tardos traces it -- it is the baseline
    the injection degrades FROM.

    (a) inject `n_inject` fresh distractor atoms no member received -> arbitrary
        symbols cast at random code positions (the marking-assumption violation);
    (b) drop_shared additionally erases the atoms EVERY member shares -> removes
        the marking-protected positions carrying the cleanest trace (erasure).
    """
    def strat_inject(copies, rng):
        c = len(copies)
        counts = {}
        for cp in copies:
            for a in set(cp):
                counts[a] = counts.get(a, 0) + 1
        union = list(counts.keys())
        if drop_shared:
            kept = [a for a in union if counts[a] < c]     # erase the all-agree atoms
            if len(kept) < 2:                              # never emit a degenerate list
                kept = union[:2] if len(union) >= 2 else list(union)
        else:
            kept = list(union)                             # emit the full merge
        injected = [fresh_id(rng) for _ in range(n_inject)]  # atoms nobody received
        return shuffle_list(kept + injected, rng)
    return strat_inject


# ----------------------------------------------------------------------
# Coalition leak driver (own copy so we can pass a strategy function and
# vary injection; identical channel/attack to colophon.tardos)
# ----------------------------------------------------------------------

def coalition_leak_fn(codes_X, members, msgs, strat_fn, rng):
    session = []
    for _ in range(msgs):
        pool = make_pool(rng, POOL_N)
        copies = [member_copy(list(codes_X[u]), pool) for u in members]
        merged = strat_fn(copies, rng)
        merged = attack(merged, rng, delete_frac=0.1)      # same mild distortion as baseline
        session.append(merged)
    return session


def eval_config(code_fn, strat_fn, c, trials, msgs, seed):
    """Return (catch_one_rate, innocent_accusations, mean_top_colluder_z,
    mean_best_innocent_z)."""
    rng = np.random.default_rng(seed)
    catch = 0
    innocent_acc = 0
    top_z = []
    inn_top = []
    all_idx = np.arange(N_USERS)
    for _ in range(trials):
        X, p = code_fn(rng)
        members = list(rng.choice(N_USERS, size=c, replace=False))
        session = coalition_leak_fn(X, members, msgs, strat_fn, rng)
        z = user_z(X, p, session)
        accused = np.where(z > Z_TH)[0]
        catch += int(any(u in members for u in accused))
        innocent_acc += int(sum(1 for u in accused if u not in members))
        top_z.append(max(z[u] for u in members))
        innocents = np.setdiff1d(all_idx, members)
        inn_top.append(float(z[innocents].max()))
    return (catch / trials, innocent_acc,
            float(np.mean(top_z)), float(np.mean(inn_top)))


CODES = (("random", random_codes), ("tardos", tardos_codes))


# ======================================================================
# EXP 1 - strategy matrix at fixed leak length (c=3)
# ======================================================================

def exp_matrix(trials=20, msgs=50, c=3, n_inject=6):
    print("=" * 74)
    print(f"EXP 1 - c={c} strategy matrix over the fused channel  "
          f"({N_USERS} users, {msgs} msgs, accuse z>{Z_TH})")
    print(f"        inject = merge + {n_inject} distractor atoms/msg; "
          f"inject+erase also drops shared atoms (marking assumption VIOLATED)")
    print("=" * 74)
    strategies = {
        "majority":         strat_majority,          # respects marking assumption
        "minority+shuffle": strat_minority,          # respects marking assumption
        "inject":           make_inject_strategy(n_inject=n_inject, drop_shared=False),
        "inject+erase":     make_inject_strategy(n_inject=n_inject, drop_shared=True),
    }
    out = {}
    for code_name, code_fn in CODES:
        for sname, sfn in strategies.items():
            seed = 900 + hash((code_name, sname)) % 1000
            rate, inn, tz, iz = eval_config(code_fn, sfn, c, trials, msgs, seed)
            out[(code_name, sname)] = (rate, inn, tz, iz)
            print(f"  {code_name:6s} {sname:16s}: catch-one {rate*100:5.1f}%   "
                  f"innocents accused {inn:2d}   top-colluder z {tz:5.2f}   "
                  f"best-innocent z {iz:4.2f}")
    return out


# ======================================================================
# EXP 2 - inject vs leak length (does more evidence recover the trace?)
# ======================================================================

def exp_length(trials=12, c=3, n_inject=6, lengths=(50, 150, 300)):
    print("=" * 74)
    print(f"EXP 2 - inject strategy vs leak length (c={c}, {n_inject} injected/msg)")
    print("=" * 74)
    sweep = {}
    for code_name, code_fn in CODES:
        rates, tops = [], []
        sfn = make_inject_strategy(n_inject=n_inject, drop_shared=False)
        for msgs in lengths:
            rate, inn, tz, iz = eval_config(
                code_fn, sfn, c, trials, msgs, seed=1300 + msgs)
            rates.append(rate)
            tops.append(tz)
            print(f"  {code_name:6s} msgs={msgs:3d}: catch-one {rate*100:5.1f}%   "
                  f"innocents {inn:2d}   top-colluder z {tz:5.2f}")
        sweep[code_name] = (list(lengths), rates, tops)
    return sweep


# ======================================================================
# EXP 3 - injection intensity sweep (BY HOW MUCH does it degrade?)
# ======================================================================

def exp_intensity(trials=15, c=3, msgs=80, injects=(0, 3, 6, 10, 16)):
    print("=" * 74)
    print(f"EXP 3 - degradation vs injection intensity (c={c}, {msgs} msgs)")
    print("        n_inject=0 == the caught union/merge baseline; sweep adds distractors")
    print("=" * 74)
    sweep = {}
    for code_name, code_fn in CODES:
        rates, tops = [], []
        for ninj in injects:
            sfn = make_inject_strategy(n_inject=ninj, drop_shared=False)
            rate, inn, tz, iz = eval_config(
                code_fn, sfn, c, trials, msgs, seed=1700 + ninj)
            rates.append(rate)
            tops.append(tz)
            print(f"  {code_name:6s} inject={ninj:2d}: catch-one {rate*100:5.1f}%   "
                  f"innocents {inn:2d}   top-colluder z {tz:5.2f}")
        sweep[code_name] = (list(injects), rates, tops)
    return sweep


# ----------------------------------------------------------------------

def main():
    matrix = exp_matrix()
    length = exp_length()
    intensity = exp_intensity()

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # panel A: strategy matrix, top-colluder z
    a = ax[0]
    strats = ["majority", "minority+shuffle", "inject", "inject+erase"]
    x = np.arange(len(strats))
    w = 0.38
    for i, code_name in enumerate(("random", "tardos")):
        vals = [matrix[(code_name, s)][2] for s in strats]
        a.bar(x + (i - 0.5) * w, vals, w,
              color="#c33" if code_name == "random" else "#0a7",
              label=f"{code_name} codes")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x)
    a.set_xticklabels(strats, fontsize=8, rotation=12, ha="right")
    a.set_ylabel("mean top-colluder z")
    a.set_title("Top-colluder evidence by strategy (c=3)")
    a.legend(fontsize=8)

    # panel B: inject vs leak length
    b = ax[1]
    for code_name, marker, color in (("random", "s", "#c33"),
                                     ("tardos", "o", "#0a7")):
        xs, rates, tops = length[code_name]
        b.plot(xs, tops, marker + "-", color=color, label=f"{code_name}")
    b.axhline(Z_TH, color="k", ls="--", lw=1, label="threshold")
    b.set_xlabel("leaked messages")
    b.set_ylabel("mean top-colluder z")
    b.set_title("Injection vs leak length")
    b.legend(fontsize=8)

    # panel C: injection intensity
    c_ax = ax[2]
    for code_name, marker, color in (("random", "s", "#c33"),
                                     ("tardos", "o", "#0a7")):
        xs, rates, tops = intensity[code_name]
        c_ax.plot(xs, tops, marker + "-", color=color, label=f"{code_name}")
    c_ax.axhline(Z_TH, color="k", ls="--", lw=1, label="threshold")
    c_ax.set_xlabel("distractor atoms injected / message")
    c_ax.set_ylabel("mean top-colluder z")
    c_ax.set_title("Degradation vs injection intensity")
    c_ax.legend(fontsize=8)

    fig.suptitle("Collusion under injection: marking-assumption violation on the "
                 "fused semantic channel", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{HERE}/collusion_injection.png", dpi=140,
                bbox_inches="tight")
    print("figure saved.")
    return matrix, length, intensity


if __name__ == "__main__":
    main()

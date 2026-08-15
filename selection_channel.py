"""
Selection-channel watermark + fusion with the ordering channel.

The selection channel embeds the fingerprint in WHICH content atoms appear
(k chosen from a candidate pool of n near-equal atoms), not their order.
By construction it is immune to shuffling -- the attack that erases the
ordering channel for free on unordered lists.

Mechanism (mirrors the pairwise channel's whitening):
  per atom: bit_idx = PRF(key,"sel_bit",id) % L, pol = PRF(key,"sel_pol",id)
  greenness for codeword c: g_c(id) = c[bit_idx] XOR pol
  encoder: include the k atoms with g_c = 1 first (keyed tiebreak).
  detector: each observed atom votes c[bit_idx] = 1 XOR pol.

Exact null (same theorem as ordering): under ANY key-independent selection
process -- popularity, salience, another model's tastes, even another
watermark under a different key -- pol is an independent fair coin per atom,
so g_c'(id) is iid Bernoulli(1/2). Tested adversarially below.

H1 rate has a closed form: with iid fair-coin greenness in the pool,
  p1(n, k) = E[min(Binomial(n, 1/2), k)] / k
which is the "surplus curve": no surplus (n = k) => 0.5 (no channel);
n = 2k => ~0.87; n -> inf => 1.

Fusion: ordering and selection use disjoint PRF namespaces, so their
evidence streams are independent fair coins under H0; the product of the
two mixture e-processes is itself an e-process (Ville's inequality holds),
giving one anytime-valid fused detector.
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ordering_channel import (
    KEY, prf_int, encode_pairwise, detect_pairwise, session_votes,
    log_e_value, binom_sf, fresh_id, natural_order, attack,
)

RNG = np.random.default_rng(21)
FOREIGN_KEY = b"some-other-bot-entirely"


# ----------------------------------------------------------------------
# Selection channel
# ----------------------------------------------------------------------

def atom_params(key, atom_id, L):
    return prf_int(key, "sel_bit", atom_id) % L, prf_int(key, "sel_pol", atom_id) % 2


def green(key, atom_id, codeword):
    bit_idx, pol = atom_params(key, atom_id, len(codeword))
    return int(codeword[bit_idx]) ^ pol


def select_atoms(key, pool, k, codeword):
    """Keyed selection: green atoms first, deterministic keyed tiebreak.
    (A real system would additionally enforce a utility-gap constraint so
    only near-equal candidates are eligible; in this simulation all pool
    atoms are equal-utility by construction.)"""
    ranked = sorted(
        pool,
        key=lambda a: (-green(key, a, codeword), prf_int(key, "sel_tie", a)),
    )
    return ranked[:k]


def detect_selection(key, atoms, codeword):
    agree = 0
    for a in set(atoms):
        agree += green(key, a, codeword)
    return agree, len(set(atoms))


def selection_votes(key, atoms, L):
    bits, votes = [], []
    for a in set(atoms):
        bit_idx, pol = atom_params(key, a, L)
        bits.append(bit_idx)
        votes.append(1 ^ pol)          # inclusion is evidence c[bit_idx] = 1^pol
    return np.array(bits, dtype=int), np.array(votes, dtype=int)


def p1_theory(n, k):
    e = 0.0
    for g in range(n + 1):
        e += math.comb(n, g) / 2.0**n * min(g, k)
    return e / k


# ----------------------------------------------------------------------
# Pools, selectors, attacks
# ----------------------------------------------------------------------

def make_pool(rng, n):
    return [fresh_id(rng) for _ in range(n)]


def dilute(order, rng, add):
    out = list(order)
    for _ in range(add):
        out.insert(int(rng.integers(0, len(out) + 1)), fresh_id(rng))
    return out


def shuffle(order, rng):
    out = list(order)
    rng.shuffle(out)
    return out


# ======================================================================
# EXP F - the surplus curve
# ======================================================================

def exp_surplus(k=5, trials=400):
    print("=" * 70)
    print("EXP F - selection power vs candidate surplus (k = 5 included)")
    print("=" * 70)
    L = 64
    ns = [5, 6, 7, 8, 10, 12, 15, 20]
    emp, theo = [], []
    for n in ns:
        agree = total = 0
        for _ in range(trials):
            cw = list(RNG.integers(0, 2, size=L))
            chosen = select_atoms(KEY, make_pool(RNG, n), k, cw)
            a, t = detect_selection(KEY, chosen, cw)
            agree += a
            total += t
        emp.append(agree / total)
        theo.append(p1_theory(n, k))
        print(f"  n={n:2d} (surplus {n/k:.1f}x): green rate empirical={emp[-1]:.3f}"
              f"  theory={theo[-1]:.3f}")
    return np.array(ns) / k, emp, theo


# ======================================================================
# EXP G - adversarial null: key-independent selectors must sit at 1/2
# ======================================================================

def exp_adversarial_null(sessions=3000, msgs=10, n=10, k=5):
    print("=" * 70)
    print("EXP G - adversarial null calibration (key-independent selectors)")
    print("=" * 70)
    L = 64

    def sel_popular(pool, rng):
        pops = rng.zipf(2.0, size=len(pool))
        order = np.argsort(-pops, kind="stable")
        return [pool[i] for i in order[:k]]

    def sel_sorted(pool, rng):
        return sorted(pool)[:k]

    def sel_foreign(pool, rng):
        cw = list(rng.integers(0, 2, size=L))
        return select_atoms(FOREIGN_KEY, pool, k, cw)

    results = {}
    for name, sel in [("popularity (Zipf)", sel_popular),
                      ("string-sorted", sel_sorted),
                      ("foreign-key watermark", sel_foreign)]:
        rates, pvals = [], []
        for _ in range(sessions):
            cw = list(RNG.integers(0, 2, size=L))    # our candidate codeword
            agree = total = 0
            for _ in range(msgs):
                chosen = sel(make_pool(RNG, n), RNG)
                a, t = detect_selection(KEY, chosen, cw)
                agree += a
                total += t
            rates.append(agree / total)
            pvals.append(binom_sf(agree, total))
        pvals = np.array(pvals)
        results[name] = (float(np.mean(rates)), pvals)
        print(f"  {name:22s}: green rate {np.mean(rates):.4f}  "
              f"FPR@0.05={np.mean(pvals < 0.05):.4f}  "
              f"FPR@0.001={np.mean(pvals < 0.001):.4f}")
    return results


# ======================================================================
# EXP H - attack matrix: ordering vs selection vs fused e-process
# ======================================================================

def scenario_apply(order, rng, scen):
    out = list(order)
    if scen.get("delete", 0) or scen.get("id_noise", 0):
        out = attack(out, rng, delete_frac=scen.get("delete", 0.0),
                     n_swaps=0, id_noise=scen.get("id_noise", 0.0))
    if scen.get("dilute", 0):
        out = dilute(out, rng, scen["dilute"])
    if scen.get("shuffle"):
        out = shuffle(out, rng)
    return out


SCENARIOS = {
    "no attack":      dict(),
    "shuffle only":   dict(shuffle=True),
    "delete 30%":     dict(delete=0.3),
    "dilute +3":      dict(dilute=3),
    "everything":     dict(shuffle=True, delete=0.2, dilute=2, id_noise=0.1),
}


def exp_attack_matrix(trials=50, max_msgs=30, n=10, k=5, alpha=1e-3):
    print("=" * 70)
    print("EXP H - attack matrix, median messages to detect @ FPR 1e-3")
    print("       (n=10 candidates, k=5 included per message)")
    print("=" * 70)
    L = 64
    thresh = math.log(1 / alpha)
    table = {}
    for scen_name, scen in SCENARIOS.items():
        crossings = {"ordering": [], "selection": [], "fused": []}
        for tr in range(trials):
            cw = list(RNG.integers(0, 2, size=L))
            Ao = To = As = Ts = 0
            hit = {ch: None for ch in crossings}
            for m in range(max_msgs):
                chosen = select_atoms(KEY, make_pool(RNG, n), k, cw)
                order, _, _ = encode_pairwise(KEY, chosen, cw)
                order = scenario_apply(order, RNG, scen)
                a, t = detect_pairwise(KEY, order, cw)
                Ao += a; To += t
                a, t = detect_selection(KEY, order, cw)
                As += a; Ts += t
                eo, es = log_e_value(Ao, To), log_e_value(As, Ts)
                # average (not product) of e-values: still an e-process by
                # Markov, and immune to one dead channel dragging the fusion
                ef = float(np.logaddexp(eo, es) - math.log(2))
                vals = {"ordering": eo, "selection": es, "fused": ef}
                for ch, v in vals.items():
                    if hit[ch] is None and v >= thresh:
                        hit[ch] = m + 1
            for ch in crossings:
                crossings[ch].append(hit[ch])
        row = {}
        for ch, cr in crossings.items():
            hits = [c for c in cr if c is not None]
            det = len(hits) / trials
            med = int(np.median(hits)) if hits else None
            row[ch] = (det, med)
        table[scen_name] = row
        cells = "  ".join(
            f"{ch}: " + (f"{row[ch][1]:>2d} msgs ({row[ch][0]*100:.0f}%)"
                         if row[ch][1] else "not detected")
            for ch in ("ordering", "selection", "fused"))
        print(f"  {scen_name:14s} {cells}")
    return table


# ======================================================================
# EXP I - fused fingerprinting under the "everything" attack
# ======================================================================

def exp_fused_fingerprint(trials=40, n_users=100, msgs=25, n=10, k=5, alpha=1e-3):
    print("=" * 70)
    print("EXP I - fused fingerprinting: 100 users, 'everything' attack, 25 msgs")
    print("=" * 70)
    L = 64
    urng = np.random.default_rng(31)
    codes = urng.integers(0, 2, size=(n_users, L))
    scen = SCENARIOS["everything"]
    bonf = alpha / (n_users * 2)          # users x channels

    def channel_z_and_p(session):
        """Per-user z and p for each channel separately; fusing by max-z
        keeps a shuffled (dead) ordering channel from diluting selection."""
        B1, V1 = session_votes(KEY, session, L)
        b2, v2 = [], []
        for order in session:
            b, v = selection_votes(KEY, order, L)
            b2.append(b); v2.append(v)
        B2, V2 = np.concatenate(b2), np.concatenate(v2)
        out = []
        for BIT, VOTE in ((B1, V1), (B2, V2)):
            total = len(BIT)
            scores = (codes[:, BIT] == VOTE).sum(axis=1)
            z = (scores - total / 2) / math.sqrt(total / 4)
            p = np.array([binom_sf(int(s), total) for s in scores])
            out.append((z, p))
        (z1, p1), (z2, p2) = out
        return np.maximum(z1, z2), np.minimum(p1, p2)

    correct = accused = 0
    margins = []
    example = None
    for tr in range(trials):
        u_star = int(RNG.integers(0, n_users))
        cw = list(codes[u_star])
        session = []
        for _ in range(msgs):
            chosen = select_atoms(KEY, make_pool(RNG, n), k, cw)
            order, _, _ = encode_pairwise(KEY, chosen, cw)
            session.append(scenario_apply(order, RNG, scen))
        z, p = channel_z_and_p(session)
        top = int(np.argmax(z))
        correct += int(top == u_star)
        inn = np.delete(z, u_star)
        margins.append(z[u_star] - inn.max())
        if top == u_star and p[top] < bonf:
            accused += 1
        if example is None:
            example = (np.sort(z)[::-1], z[u_star])
    # clean control: popularity-selected, naturally ordered sessions
    false_acc = 0
    for tr in range(trials):
        session = []
        for _ in range(msgs):
            pool = make_pool(RNG, n)
            pops = RNG.zipf(2.0, size=n)
            chosen = [pool[i] for i in np.argsort(-pops, kind="stable")[:k]]
            session.append(natural_order(chosen))
        _, p = channel_z_and_p(session)
        false_acc += int(p.min() < bonf)
    print(f"  argmax accuracy: {correct}/{trials}")
    print(f"  confident accusations (Bonferroni p < {bonf:.0e}): {accused}/{trials}")
    print(f"  mean z-margin over best innocent: {np.mean(margins):.1f}")
    print(f"  false accusations on {trials} clean sessions: {false_acc}")
    return example


# ----------------------------------------------------------------------

def main():
    surplus_x, emp, theo = exp_surplus()
    null_results = exp_adversarial_null()
    table = exp_attack_matrix()
    example = exp_fused_fingerprint()

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.5))

    a = ax[0, 0]
    a.plot(surplus_x, theo, "-", color="#888", lw=2, label="theory  E[min(Bin,k)]/k")
    a.plot(surplus_x, emp, "o", color="#0a7", label="empirical")
    a.axhline(0.5, color="gray", ls=":", lw=1)
    a.set_xlabel("candidate surplus  n / k")
    a.set_ylabel("green rate among included atoms")
    a.set_title("The surplus curve: where the selection channel works")
    a.legend()

    b = ax[0, 1]
    chans = ["ordering", "selection", "fused"]
    colors = {"ordering": "#c33", "selection": "#59f", "fused": "#0a7"}
    scen_names = list(SCENARIOS)
    x = np.arange(len(scen_names))
    w = 0.26
    cap = 32
    for i, ch in enumerate(chans):
        vals, labels = [], []
        for s in scen_names:
            det, med = table[s][ch]
            vals.append(med if med else cap)
            labels.append("" if med else "x")
        bars = b.bar(x + (i - 1) * w, vals, w, color=colors[ch], label=ch)
        for rect, lab in zip(bars, labels):
            if lab:
                b.text(rect.get_x() + rect.get_width() / 2, cap + 0.4, "not\ndet.",
                       ha="center", va="bottom", fontsize=7, color=colors[ch])
    b.set_xticks(x)
    b.set_xticklabels(scen_names, rotation=20, ha="right", fontsize=8)
    b.set_ylabel("median messages to detect")
    b.set_title("Attack matrix: no zero-cost erasure of the fused mark")
    b.legend(fontsize=8)

    c = ax[1, 0]
    names = list(null_results)
    rates = [null_results[nm][0] for nm in names]
    c.bar(range(len(names)), rates, color="#59f")
    c.axhline(0.5, color="k", ls="--", lw=1, label="exact null = 0.5")
    c.set_xticks(range(len(names)))
    c.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    c.set_ylim(0.45, 0.55)
    c.set_ylabel("green rate under our key")
    c.set_title("Adversarial nulls: key-independent selectors sit at 1/2")
    c.legend()

    d = ax[1, 1]
    zsorted, zstar = example
    d.bar(range(len(zsorted)), zsorted, color="#bbb", width=1.0)
    d.bar([int(np.argmax(zsorted == zstar))], [zstar], color="#0a7", width=1.0,
          label="true leaker")
    d.set_xlabel("users (sorted by score)")
    d.set_ylabel("detection z-score")
    d.set_title("Fused fingerprint: 'everything' attack, 25 msgs")
    d.legend()

    fig.suptitle("Selection channel + fusion - second experiment", y=0.995)
    fig.tight_layout()
    fig.savefig("/home/claude/selection_channel_results.png", dpi=140)
    print("figure saved.")


if __name__ == "__main__":
    main()

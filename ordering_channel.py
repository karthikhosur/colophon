"""
Ordering-channel watermark prototype.

Embeds a per-user fingerprint into the ORDER of near-equal content items
(list points, examples, tips) emitted by a chatbot, keyed by a secret key.

Two channels are implemented and compared:
  1. PAIRWISE channel (robust): each unordered item pair votes on one bit of
     the user's codeword. Encoder brute-forces the permutation maximizing
     satisfied pairs. Deletion-robust and self-synchronizing (pair params
     depend only on the two item ids + key).
  2. LEHMER channel (max capacity, fragile): the whole permutation index
     (factorial number system) carries floor(log2 k!) bits. Any set change
     desynchronizes it -- included as the capacity/robustness baseline.

Key theoretical property (verified empirically below): the canonical
reference order is HMAC(key, item_id)-sorted, i.e. pseudorandom. Any
key-independent "natural" ordering (alphabetical, importance, chronology)
is therefore a uniform random permutation in the keyed frame, and the
per-pair polarity bits whiten transitivity dependence, so under H0 each
pair agreement is an independent fair coin => EXACT binomial null.
"""

import hmac
import hashlib
import math
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEY = b"owner-secret-key-2026"
RNG = np.random.default_rng(7)

# ----------------------------------------------------------------------
# PRF utilities
# ----------------------------------------------------------------------

def prf_int(key, *parts):
    msg = b"\x1f".join(str(p).encode() for p in parts)
    return int.from_bytes(hmac.new(key, msg, hashlib.sha256).digest()[:8], "big")


def canon_rank(key, item_id):
    return prf_int(key, "canon", item_id)


def pair_params(key, x, y, L):
    """x, y must already be in canonical order (rank x < rank y)."""
    return prf_int(key, "bitidx", x, y) % L, prf_int(key, "pol", x, y) % 2


# ----------------------------------------------------------------------
# Pairwise channel
# ----------------------------------------------------------------------

_PERM_CACHE = {}

def perm_tables(k):
    if k not in _PERM_CACHE:
        P = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
        POS = np.argsort(P, axis=1)          # POS[p, item] = rank of item in perm p
        _PERM_CACHE[k] = (P, POS)
    return _PERM_CACHE[k]


def encode_pairwise(key, items, codeword):
    """Return (ordered items, satisfied pairs, total pairs)."""
    k = len(items)
    L = len(codeword)
    ranks = {it: canon_rank(key, it) for it in items}
    I, J, D = [], [], []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = items[i], items[j]
            x, y = (a, b) if ranks[a] < ranks[b] else (b, a)
            bit_idx, pol = pair_params(key, x, y, L)
            desired = codeword[bit_idx] ^ pol            # 1 => x before y
            I.append(items.index(x))
            J.append(items.index(y))
            D.append(desired)
    I, J, D = np.array(I), np.array(J), np.array(D)
    P, POS = perm_tables(k)
    sat = ((POS[:, I] < POS[:, J]).astype(np.int64) == D).sum(axis=1)
    best = int(np.argmax(sat))
    return [items[idx] for idx in P[best]], int(sat[best]), len(I)


def detect_pairwise(key, observed_order, codeword, votes=None):
    """Return (agreements, total pairs); optionally accumulate per-bit votes."""
    L = len(codeword)
    items = list(observed_order)
    ranks = {it: canon_rank(key, it) for it in items}
    pos = {it: n for n, it in enumerate(items)}
    agree = total = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            x, y = (a, b) if ranks[a] < ranks[b] else (b, a)
            bit_idx, pol = pair_params(key, x, y, L)
            desired = codeword[bit_idx] ^ pol
            obs = 1 if pos[x] < pos[y] else 0
            agree += int(obs == desired)
            total += 1
            if votes is not None:
                votes[bit_idx][obs ^ pol] += 1           # vote for codeword bit value
    return agree, total


def session_votes(key, orders, L):
    """Extract (bit_index, vote) for every pair in every message once, so all
    user codewords can be scored with one numpy comparison."""
    bits, votes = [], []
    for order in orders:
        items = list(order)
        ranks = {it: canon_rank(key, it) for it in items}
        pos = {it: n for n, it in enumerate(items)}
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                x, y = (a, b) if ranks[a] < ranks[b] else (b, a)
                bit_idx, pol = pair_params(key, x, y, L)
                obs = 1 if pos[x] < pos[y] else 0
                bits.append(bit_idx)
                votes.append(obs ^ pol)
    return np.array(bits), np.array(votes)


_QGRID = np.linspace(0.5 + 1e-4, 1 - 1e-4, 400)
_DQ = _QGRID[1] - _QGRID[0]

def log_e_value(A, T):
    """Anytime-valid mixture e-process for H0: agreement rate = 1/2, against
    H1: rate q > 1/2, with uniform prior on q in (1/2, 1). Valid at every
    stopping time by Ville's inequality; no assumed effect size."""
    if T == 0:
        return 0.0
    ll = A * np.log(_QGRID / 0.5) + (T - A) * np.log((1 - _QGRID) / 0.5)
    m = ll.max()
    return float(m + np.log(np.exp(ll - m).sum() * _DQ * 2.0))


# ----------------------------------------------------------------------
# Lehmer channel
# ----------------------------------------------------------------------

def index_to_perm(m, sorted_items):
    items = list(sorted_items)
    out = []
    for i in range(len(items), 0, -1):
        f = math.factorial(i - 1)
        d, m = divmod(m, f)
        out.append(items.pop(d))
    return out


def perm_to_index(order, sorted_items):
    items = list(sorted_items)
    m = 0
    for it in order:
        d = items.index(it)
        m = m * len(items) + d
        items.pop(d)
    return m


def lehmer_bits(k):
    return int(math.floor(math.log2(math.factorial(k))))


def encode_lehmer(key, items, codeword):
    k = len(items)
    Lb = lehmer_bits(k)
    sorted_items = sorted(items, key=lambda it: canon_rank(key, it))
    salt = prf_int(key, "lehmer", *sorted_items)
    start = salt % len(codeword)
    payload = 0
    for t in range(Lb):
        payload = (payload << 1) | int(codeword[(start + t) % len(codeword)])
    target = (payload + salt) % (1 << Lb)
    return index_to_perm(target, sorted_items)


def detect_lehmer(key, observed_order, codeword):
    k = len(observed_order)
    if k < 2:
        return 0, 0
    Lb = lehmer_bits(k)
    sorted_items = sorted(observed_order, key=lambda it: canon_rank(key, it))
    salt = prf_int(key, "lehmer", *sorted_items)
    m = perm_to_index(list(observed_order), sorted_items)
    rec = (m - salt) % (1 << Lb)
    start = salt % len(codeword)
    agree = 0
    for t in range(Lb):
        bit = (rec >> (Lb - 1 - t)) & 1
        agree += int(bit == int(codeword[(start + t) % len(codeword)]))
    return agree, Lb


# ----------------------------------------------------------------------
# Sessions, natural ordering, attacks
# ----------------------------------------------------------------------

def fresh_id(rng):
    return str(int(rng.integers(0, 10**9)))


def make_session(rng, n_msgs, kmin=5, kmax=7):
    return [
        [fresh_id(rng) for _ in range(int(rng.integers(kmin, kmax + 1)))]
        for _ in range(n_msgs)
    ]


def natural_order(items):
    """A key-independent deterministic ordering (stand-in for e.g. alphabetical
    or importance order that unwatermarked text would use)."""
    return sorted(items)


def attack(order, rng, delete_frac=0.0, n_swaps=0, id_noise=0.0):
    out = [it for it in order if rng.random() > delete_frac]
    if len(out) < 2:
        out = list(order[:2])
    out = [fresh_id(rng) if rng.random() < id_noise else it for it in out]
    for _ in range(n_swaps):
        if len(out) >= 2:
            i = int(rng.integers(0, len(out) - 1))
            out[i], out[i + 1] = out[i + 1], out[i]
    return out


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

_SF_CACHE = {}

def binom_sf(x, n):
    """P[Bin(n, 1/2) >= x], exact."""
    if n not in _SF_CACHE:
        pmf = np.array([math.comb(n, i) for i in range(n + 1)], dtype=float)
        pmf /= 2.0 ** n
        _SF_CACHE[n] = np.concatenate([np.cumsum(pmf[::-1])[::-1], [0.0]])
    x = max(0, min(x, n + 1))
    return float(_SF_CACHE[n][x])


# ======================================================================
# Experiments
# ======================================================================

def exp_encoder_rate():
    print("=" * 70)
    print("EXP A - encoder satisfaction rate p1 and capacity per list")
    print("=" * 70)
    L = 64
    pooled_a = pooled_t = 0
    for k in range(4, 8):
        a_tot = t_tot = 0
        for _ in range(300):
            items = [fresh_id(RNG) for _ in range(k)]
            cw = list(RNG.integers(0, 2, size=L))
            _, a, t = encode_pairwise(KEY, items, cw)
            a_tot += a
            t_tot += t
        pooled_a += a_tot
        pooled_t += t_tot
        print(f"  k={k}: pairs={k*(k-1)//2:2d}  p1={a_tot/t_tot:.3f}   "
              f"(Lehmer capacity {lehmer_bits(k)} bits/list)")
    p1 = pooled_a / pooled_t
    print(f"  pooled p1 = {p1:.3f}")
    return p1


def exp_null_calibration(n_sessions=5000, msgs=10):
    print("=" * 70)
    print("EXP B - null calibration (unwatermarked, alphabetical order)")
    print("=" * 70)
    L = 64
    pvals = []
    pair_rate_num = pair_rate_den = 0
    for _ in range(n_sessions):
        cw = list(RNG.integers(0, 2, size=L))     # arbitrary candidate codeword
        agree = total = 0
        for items in make_session(RNG, msgs):
            a, t = detect_pairwise(KEY, natural_order(items), cw)
            agree += a
            total += t
        pair_rate_num += agree
        pair_rate_den += total
        pvals.append(binom_sf(agree, total))
    pvals = np.array(pvals)
    print(f"  per-pair agreement under H0: {pair_rate_num/pair_rate_den:.4f}  (theory 0.5000)")
    for alpha in (0.05, 0.01, 0.001):
        print(f"  empirical FPR at alpha={alpha}: {np.mean(pvals < alpha):.4f}")
    print(f"  mean p-value: {pvals.mean():.3f}  (theory ~0.5)")
    return pvals


def exp_robustness(p1, trials=40, msgs=10):
    print("=" * 70)
    print("EXP C - robustness to item deletion (pairwise vs Lehmer)")
    print("=" * 70)
    L = 64
    fracs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    pw_rate, lh_rate, pw_z = [], [], []
    for f in fracs:
        pa = pt = la = lt = 0
        for _ in range(trials):
            cw = list(RNG.integers(0, 2, size=L))
            for items in make_session(RNG, msgs):
                order_p, _, _ = encode_pairwise(KEY, items, cw)
                order_l = encode_lehmer(KEY, items, cw)
                att_p = attack(order_p, RNG, delete_frac=f)
                att_l = attack(order_l, RNG, delete_frac=f)
                a, t = detect_pairwise(KEY, att_p, cw)
                pa += a; pt += t
                a, t = detect_lehmer(KEY, att_l, cw)
                la += a; lt += t
        pw_rate.append(pa / pt)
        lh_rate.append(la / lt if lt else 0.5)
        n_sess = pt / trials
        z = (pa / pt - 0.5) * 2 * math.sqrt(n_sess)
        pw_z.append(z)
        print(f"  delete={f:.1f}: pairwise agree={pa/pt:.3f} "
              f"(per-session z~{z:4.1f})   Lehmer bit-match={la/lt if lt else 0.5:.3f}")
    return fracs, pw_rate, lh_rate


def exp_sequential(trials=60, max_msgs=25, alpha=1e-3):
    print("=" * 70)
    print("EXP D - anytime-valid sequential detection (mixture e-process)")
    print("=" * 70)
    L = 64
    thresh = math.log(1 / alpha)
    scenarios = {
        "honest leak": dict(delete_frac=0.0, n_swaps=0, id_noise=0.0),
        "attacked leak": dict(delete_frac=0.2, n_swaps=2, id_noise=0.1),
        "null (not ours)": None,
    }
    trajs = {}
    for name, att in scenarios.items():
        T = np.zeros((trials, max_msgs))
        cross = []
        for tr in range(trials):
            cw = list(RNG.integers(0, 2, size=L))
            A = tot = 0
            hit = None
            for m, items in enumerate(make_session(RNG, max_msgs)):
                if att is None:
                    order = natural_order(items)
                else:
                    order, _, _ = encode_pairwise(KEY, items, cw)
                    order = attack(order, RNG, **att)
                a, t = detect_pairwise(KEY, order, cw)
                A += a
                tot += t
                val = log_e_value(A, tot)
                T[tr, m] = val
                if hit is None and val >= thresh:
                    hit = m + 1
            cross.append(hit)
        trajs[name] = T
        hits = [c for c in cross if c is not None]
        rate = len(hits) / trials
        med = int(np.median(hits)) if hits else None
        print(f"  {name:16s}: detected {rate*100:5.1f}% within {max_msgs} msgs"
              + (f", median msgs-to-detect = {med}" if med else ""))
    return trajs, thresh


def exp_fingerprint(trials=40, n_users=100, alpha=1e-3):
    print("=" * 70)
    print("EXP E - fingerprinting: which of 100 users leaked?")
    print("=" * 70)
    L = 64
    urng = np.random.default_rng(11)
    codes = urng.integers(0, 2, size=(n_users, L))
    hard_attack = dict(delete_frac=0.2, n_swaps=2, id_noise=0.1)
    conditions = {
        "honest, 12 msgs": (12, None),
        "attacked, 12 msgs": (12, hard_attack),
        "attacked, 30 msgs": (30, hard_attack),
    }
    example = None
    for label, (msgs, att) in conditions.items():
        correct = accused_ok = 0
        margins = []
        for tr in range(trials):
            u_star = int(RNG.integers(0, n_users))
            cw = list(codes[u_star])
            session = []
            for items in make_session(RNG, msgs):
                order, _, _ = encode_pairwise(KEY, items, cw)
                if att is not None:
                    order = attack(order, RNG, **att)
                session.append(order)
            BIT, VOTE = session_votes(KEY, session, L)
            total = len(BIT)
            scores = (codes[:, BIT] == VOTE).sum(axis=1)
            z = (scores - total / 2) / math.sqrt(total / 4)
            top = int(np.argmax(scores))
            correct += int(top == u_star)
            inn = np.delete(z, u_star)
            margins.append(z[u_star] - inn.max())
            if top == u_star and binom_sf(int(scores[top]), total) < alpha / n_users:
                accused_ok += 1
            if label == "attacked, 30 msgs" and example is None:
                example = (np.sort(z)[::-1], z[u_star])
        print(f"  {label:18s}: argmax accuracy {correct}/{trials}, "
              f"confident accusations {accused_ok}/{trials}, "
              f"mean z-margin over best innocent {np.mean(margins):.1f}")
    # false accusation control on clean (unwatermarked) sessions
    false_acc = 0
    for tr in range(trials):
        session = [natural_order(items) for items in make_session(RNG, 30)]
        BIT, VOTE = session_votes(KEY, session, L)
        total = len(BIT)
        scores = (codes[:, BIT] == VOTE).sum(axis=1)
        worst = min(binom_sf(int(s), total) for s in scores)
        false_acc += int(worst < alpha / n_users)
    print(f"  false accusations on {trials} clean 30-msg sessions "
          f"(p < {alpha/n_users:.0e} Bonferroni): {false_acc}")
    return example


# ----------------------------------------------------------------------

def main():
    p1 = exp_encoder_rate()
    pvals = exp_null_calibration()
    fracs, pw_rate, lh_rate = exp_robustness(p1)
    trajs, thresh = exp_sequential()
    example = exp_fingerprint()

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))

    a = ax[0, 0]
    a.plot(fracs, pw_rate, "o-", color="#0a7", label="pairwise channel")
    a.plot(fracs, lh_rate, "s--", color="#c33", label="Lehmer channel")
    a.axhline(0.5, color="gray", lw=1, ls=":", label="chance (H0)")
    a.set_xlabel("fraction of items deleted by attacker")
    a.set_ylabel("agreement rate with key")
    a.set_title("Robustness to deletion")
    a.legend()

    b = ax[0, 1]
    colors = {"honest leak": "#0a7", "attacked leak": "#e80", "null (not ours)": "#888"}
    for name, T in trajs.items():
        x = np.arange(1, T.shape[1] + 1)
        for row in T[:15]:
            b.plot(x, row, color=colors[name], alpha=0.12, lw=0.8)
        b.plot(x, T.mean(axis=0), color=colors[name], lw=2.2, label=name)
    b.axhline(thresh, color="k", ls="--", lw=1, label="detect @ FPR 1e-3")
    b.set_xlabel("leaked messages observed")
    b.set_ylabel("log e-value (anytime-valid)")
    b.set_title("Sequential detection across a leaked session")
    b.legend(fontsize=8)

    c = ax[1, 0]
    zsorted, zstar = example
    c.bar(range(len(zsorted)), zsorted, color="#bbb", width=1.0)
    c.bar([int(np.argmax(zsorted == zstar))], [zstar], color="#0a7", width=1.0,
          label="true leaker")
    c.set_xlabel("users (sorted by score)")
    c.set_ylabel("detection z-score")
    c.set_title("Fingerprinting: 100 users, attacked 30-msg leak")
    c.legend()

    d = ax[1, 1]
    d.hist(pvals, bins=20, color="#59f", edgecolor="white")
    d.set_xlabel("p-value on unwatermarked sessions")
    d.set_ylabel("count")
    d.set_title("Null calibration: p-values are uniform (exact test)")

    fig.suptitle("Keyed ordering-channel watermark - first experiment", y=0.995)
    fig.tight_layout()
    fig.savefig("/home/claude/ordering_channel_results.png", dpi=140)
    print("figure saved.")


if __name__ == "__main__":
    main()

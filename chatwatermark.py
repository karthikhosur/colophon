"""
chatwatermark - keyed, paraphrase-robust traitor-tracing for chatbot text.

Consolidates the validated pieces of the research prototype into one library
with an encode() / accuse() API. The watermark is a per-user codeword embedded
in CONTENT decisions (not token logits), readable only with the owner's secret
key:

  * SELECTION channel  which of a pool of near-equal content atoms appear.
                       Immune to reordering/shuffling by construction.
  * ORDERING channel   the order of the chosen atoms (pairwise, PRF-whitened).
                       Adds power when order survives; dies gracefully under
                       reorder while selection carries on.

Both are keyed by an HMAC-PRF so that under ANY key-independent process the
detector statistic is an EXACT fair coin => a distribution-free null. Detection
uses POSITION-COLLAPSE scoring (score each code position once) so that atoms
recurring across a session don't inflate the innocent variance. The two channels
fuse by max-z with a x2 Bonferroni.

Robustness to paraphrase comes from an embedding CANONICALIZER: leaked text is
split into units, embedded, and nearest-neighbor matched back to the atom
library, so a reworded point still maps to the same atom id.

Validated on real LLM text vs a real 70B paraphrase attacker (see the
realtext_* experiments). Honest scope: casual/verbatim/collusion leaks are
caught for free; a skilled aggressive paraphrase of a *short* leak can evade
(z ~3.5-4.2 vs a 4.45 accusation line) at a measurable content-quality cost --
push it back with more messages (z grows ~sqrt(#messages)) or a
higher-precision embedder. Not unremovable; no text watermark is.

Dependencies: numpy (required); sentence-transformers (optional, only if you
use the default embedder). The generating LLM and any paraphraser are injected
as callables -- the library is provider-agnostic.
"""

from __future__ import annotations

import hmac
import math
import hashlib
import itertools
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

__all__ = ["ChatWatermark", "AccuseResult", "Detection"]

# Sensible per-embedder match thresholds (calibrate_threshold overrides these).
DEFAULT_THRESHOLDS = {
    "all-MiniLM-L6-v2": 0.55,
    "all-mpnet-base-v2": 0.50,
    "BAAI/bge-base-en-v1.5": 0.70,
    "BAAI/bge-large-en-v1.5": 0.72,
}


# ----------------------------------------------------------------------
# PRF utilities
# ----------------------------------------------------------------------

def _prf_int(key: bytes, *parts) -> int:
    msg = b"\x1f".join(str(p).encode() for p in parts)
    return int.from_bytes(hmac.new(key, msg, hashlib.sha256).digest()[:8], "big")


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------

@dataclass
class Detection:
    """Single-user verification ('is this leaked text mine, from user u?')."""
    user_id: int
    z_fused: float
    z_ordering: float
    z_selection: float
    p_value: float
    is_match: bool
    n_votes: int


@dataclass
class AccuseResult:
    """Multi-user traitor tracing ('which enrolled user leaked this?')."""
    top_user: int
    z_fused: float
    p_value: float
    accused: bool
    per_user_z: np.ndarray = field(repr=False)
    channels: dict = field(default_factory=dict, repr=False)

    def ranked(self, n: int = 5):
        order = np.argsort(self.per_user_z)[::-1][:n]
        return [(int(u), float(self.per_user_z[u])) for u in order]


# ----------------------------------------------------------------------
# The watermark
# ----------------------------------------------------------------------

class ChatWatermark:
    def __init__(
        self,
        secret_key: bytes,
        *,
        codeword_len: int = 256,
        n_users: int = 1000,
        embedder: str | object = "BAAI/bge-base-en-v1.5",
        match_threshold: float | None = None,
        code: str = "tardos",             # "tardos" (collusion-resistant) or "random"
        collusion_size: int = 3,
        seed: int = 0,
    ):
        if not isinstance(secret_key, (bytes, bytearray)):
            raise TypeError("secret_key must be bytes")
        self.key = bytes(secret_key)
        self.L = int(codeword_len)
        self.n_users = int(n_users)
        self._rng = np.random.default_rng(seed)

        # --- codebook -------------------------------------------------
        if code == "tardos":
            self.codes, self.p = _tardos_codes(self._rng, n_users, self.L, collusion_size)
        elif code == "random":
            self.codes = self._rng.integers(0, 2, size=(n_users, self.L))
            self.p = np.full(self.L, 0.5)
        else:
            raise ValueError("code must be 'tardos' or 'random'")

        # --- embedder -------------------------------------------------
        self._embed_name = embedder if isinstance(embedder, str) else None
        self._embedder = None if isinstance(embedder, str) else embedder
        if match_threshold is None:
            match_threshold = DEFAULT_THRESHOLDS.get(self._embed_name, 0.55)
        self.match_threshold = float(match_threshold)

        # --- atom library ---------------------------------------------
        self._atom_text: dict[str, str] = {}
        self._atom_ids: list[str] = []
        self._atom_emb: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self._embed_name, device="cpu")
        if callable(getattr(self._embedder, "encode", None)):
            if not len(texts):
                dim = self._embedder.get_sentence_embedding_dimension()
                return np.zeros((0, dim), dtype=np.float32)
            return np.asarray(
                self._embedder.encode(list(texts), normalize_embeddings=True,
                                      show_progress_bar=False), dtype=np.float32)
        # embedder is a plain callable(texts) -> ndarray (assumed L2-normalized)
        arr = np.asarray(self._embedder(list(texts)), dtype=np.float32)
        return arr

    # ------------------------------------------------------------------
    # Atom library
    # ------------------------------------------------------------------

    def add_atoms(self, atoms: Iterable[str], namespace: str = "") -> list[str]:
        """Register near-equal content atoms (short standalone phrases). Returns
        their stable canonical ids. The id -- not the text -- is what the PRF
        keys on, so the detector recovers the same id from paraphrased text via
        embedding nearest-neighbor."""
        new_ids = []
        base = len(self._atom_ids)
        for i, txt in enumerate(atoms):
            aid = f"{namespace}#{base + i}" if namespace else f"#{base + i}"
            self._atom_text[aid] = txt
            self._atom_ids.append(aid)
            new_ids.append(aid)
        # (re)embed the whole library so ids and rows stay aligned
        self._atom_emb = self._embed([self._atom_text[a] for a in self._atom_ids])
        return new_ids

    def atom_text(self, aid: str) -> str:
        return self._atom_text[aid]

    def select_diverse(self, candidates: Sequence[str], k: int) -> list[str]:
        """Pick k maximally-DISTINCT atoms from a larger candidate list via greedy
        k-center (farthest-point sampling) over their embeddings. Registering a
        mutually-distinct pool is a measured win: near-duplicate atoms let a
        paraphrase of one collapse onto a sibling, corrupting votes. Use this to
        build each topic's pool before add_atoms(). Returns the chosen texts."""
        cands = list(candidates)
        if k >= len(cands):
            return cands
        E = self._embed(cands)                       # L2-normalized rows
        chosen = [0]                                 # arbitrary anchor
        maxsim = E @ E[0]
        while len(chosen) < k:
            ms = maxsim.copy()
            ms[chosen] = np.inf                      # exclude chosen
            nxt = int(np.argmin(ms))                 # max min-distance = min max-sim
            chosen.append(nxt)
            maxsim = np.minimum(maxsim, E @ E[nxt])
        return [cands[c] for c in chosen]

    # ------------------------------------------------------------------
    # Channel primitives
    # ------------------------------------------------------------------

    def _green(self, atom_id: str, codeword: np.ndarray) -> int:
        bit = _prf_int(self.key, "sel_bit", atom_id) % self.L
        pol = _prf_int(self.key, "sel_pol", atom_id) % 2
        return int(codeword[bit]) ^ pol

    def _selection_vote(self, atom_id: str):
        bit = _prf_int(self.key, "sel_bit", atom_id) % self.L
        pol = _prf_int(self.key, "sel_pol", atom_id) % 2
        return bit, 1 ^ pol

    def _canon_rank(self, atom_id: str) -> int:
        return _prf_int(self.key, "canon", atom_id)

    def _pair_params(self, x: str, y: str):
        """x, y already in canonical order."""
        return (_prf_int(self.key, "bitidx", x, y) % self.L,
                _prf_int(self.key, "pol", x, y) % 2)

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

    def select_and_order(self, user_id: int, candidate_atom_ids: Sequence[str],
                         k: int) -> list[str]:
        """Return k atom ids chosen (selection channel) and ordered (ordering
        channel) to carry user_id's codeword. `candidate_atom_ids` is the pool of
        near-equal, equally-appropriate atoms for this response (surplus n>k is
        what gives the selection channel power; n>=2k recommended)."""
        cw = self.codes[user_id]
        pool = list(candidate_atom_ids)
        if k > len(pool):
            raise ValueError("k exceeds candidate pool size")
        # selection: green atoms first, deterministic keyed tiebreak
        chosen = sorted(pool, key=lambda a: (-self._green(a, cw),
                                             _prf_int(self.key, "sel_tie", a)))[:k]
        # ordering: permutation maximizing satisfied pairwise constraints
        return self._encode_order(chosen, cw)

    def _encode_order(self, items: list[str], cw: np.ndarray) -> list[str]:
        k = len(items)
        if k < 2:
            return list(items)
        constraints = []  # (i, j, desired)  desired=1 => item i before item j
        for i in range(k):
            for j in range(i + 1, k):
                a, b = items[i], items[j]
                x, y = (a, b) if self._canon_rank(a) < self._canon_rank(b) else (b, a)
                bit, pol = self._pair_params(x, y)
                desired = int(cw[bit]) ^ pol            # 1 => x before y
                xi, yi = items.index(x), items.index(y)
                constraints.append((xi, yi, desired))
        if k <= 8:
            best, best_sat = None, -1
            for perm in itertools.permutations(range(k)):
                pos = {p: r for r, p in enumerate(perm)}
                sat = sum((pos[i] < pos[j]) == bool(d) for i, j, d in constraints)
                if sat > best_sat:
                    best_sat, best = sat, perm
            return [items[p] for p in best]
        # greedy fallback for large k: score-sort by satisfied outgoing constraints
        want_before = {}
        for i, j, d in constraints:
            a, b = (i, j) if d else (j, i)
            want_before[(a, b)] = want_before.get((a, b), 0) + 1
        score = [0] * k
        for (a, b), c in want_before.items():
            score[a] += c
            score[b] -= c
        return [items[p] for p in sorted(range(k), key=lambda p: -score[p])]

    def generate(self, user_id: int, candidate_atom_ids: Sequence[str], k: int,
                 render_fn: Callable[[list[str]], str]) -> str:
        """Plan-then-write: pick+order atoms, then hand the ordered atom TEXTS to
        your LLM via render_fn(ordered_texts) -> str. render_fn must express each
        point, in order, in natural language (rephrasing is fine and desired)."""
        ordered = self.select_and_order(user_id, candidate_atom_ids, k)
        return render_fn([self._atom_text[a] for a in ordered])

    # ------------------------------------------------------------------
    # Decode / canonicalize
    # ------------------------------------------------------------------

    @staticmethod
    def _split_units(text: str) -> list[str]:
        units = []
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line.strip())
            for s in re.split(r"(?<=[.!?])\s+", line):
                s = s.strip()
                if len(s.split()) >= 4:
                    units.append(s)
        return units

    def recover_atoms(self, text: str, threshold: float | None = None) -> list[str]:
        """Canonicalize leaked text -> ordered unique atom ids (by first
        appearance). Units matching no atom above threshold are dropped."""
        if self._atom_emb is None or not len(self._atom_ids):
            raise RuntimeError("no atoms registered; call add_atoms() first")
        th = self.match_threshold if threshold is None else threshold
        units = self._split_units(text)
        if not units:
            return []
        U = self._embed(units)
        sims = U @ self._atom_emb.T
        best = sims.argmax(axis=1)
        bestsim = sims[np.arange(len(units)), best]
        ordered, seen = [], set()
        for u in range(len(units)):
            if bestsim[u] >= th:
                aid = self._atom_ids[best[u]]
                if aid not in seen:
                    seen.add(aid)
                    ordered.append(aid)
        return ordered

    # ------------------------------------------------------------------
    # Scoring (position-collapse; exact null)
    # ------------------------------------------------------------------

    def _session_votes(self, sessions_atom_ids: Sequence[Sequence[str]]):
        """Collect per-position votes for both channels across a whole session."""
        sel_bit, sel_vote = [], []
        ord_bit, ord_vote = [], []
        for ids in sessions_atom_ids:
            ids = list(ids)
            for a in set(ids):
                b, v = self._selection_vote(a)
                sel_bit.append(b); sel_vote.append(v)
            pos = {a: i for i, a in enumerate(ids)}
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = ids[i], ids[j]
                    x, y = (a, b) if self._canon_rank(a) < self._canon_rank(b) else (b, a)
                    bit, pol = self._pair_params(x, y)
                    obs = 1 if pos[x] < pos[y] else 0
                    ord_bit.append(bit); ord_vote.append(obs ^ pol)
        return ((np.array(ord_bit, int), np.array(ord_vote, int)),
                (np.array(sel_bit, int), np.array(sel_vote, int)))

    def _collapsed_scores(self, BIT: np.ndarray, VOTE: np.ndarray):
        """Score each code position once on its majority symbol. For Tardos codes
        uses the Skoric symmetric score; for p=1/2 this reduces to agreement z.
        Innocents are ~N(0,1) regardless of how often atoms/pairs recur."""
        if len(BIT) == 0:
            return np.zeros(self.n_users), 0
        net = np.zeros(self.L)
        np.add.at(net, BIT, 2 * VOTE - 1)
        J = np.where(net != 0)[0]
        n = len(J)
        if n == 0:
            return np.zeros(self.n_users), 0
        Y = (net[J] > 0).astype(int)
        P = self.p[J]
        A = np.sqrt((1 - P) / P)               # reward y=1 & X=1
        B = np.sqrt(P / (1 - P))               # reward y=0 & X=0
        pos = np.where(Y == 1, A, B)
        neg = np.where(Y == 1, B, A)
        contrib = np.where(self.codes[:, J] == Y, pos, -neg)
        # standardize: innocent per-position score has mean 0, var 1
        return contrib.sum(axis=1) / math.sqrt(n), n

    def _channel_z(self, sessions_atom_ids):
        (ob, ov), (sb, sv) = self._session_votes(sessions_atom_ids)
        zo, no = self._collapsed_scores(ob, ov)
        zs, ns = self._collapsed_scores(sb, sv)
        # adaptive GUARD fusion: max( inverse-variance(Stouffer), z_o, z_s ).
        # ivw is algebraically the pooled-vote binomial z (exact N(0,1) null);
        # the guarded max never dilutes a dead channel and is controlled by a
        # K=3-guard Bonferroni threshold (see accuse/verify). Empirically 0 FA.
        if no and ns:
            ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
            fused = np.maximum(np.maximum(ivw, zo), zs)
        elif no:
            fused = zo
        else:
            fused = zs
        return {"ordering": (zo, no), "selection": (zs, ns),
                "fused": (fused, no + ns)}

    # number of fused guards (ivw, ordering, selection) for Bonferroni control
    _N_GUARDS = 3

    # ------------------------------------------------------------------
    # Public detection API
    # ------------------------------------------------------------------

    def accuse(self, leaked_texts: str | Sequence[str], alpha: float = 1e-3,
               already_atoms: bool = False) -> AccuseResult:
        """Which enrolled user leaked these messages? Pass raw text(s); returns
        the top suspect, fused z, Bonferroni-corrected p, and an accusation
        decision at family-wise error `alpha` (over n_users x 2 channels)."""
        sessions = self._as_sessions(leaked_texts, already_atoms)
        ch = self._channel_z(sessions)
        zf = ch["fused"][0]
        top = int(np.argmax(zf))
        z_th = _z_threshold(alpha, self.n_users * self._N_GUARDS)
        p = _z_to_p(float(zf[top])) * self.n_users * self._N_GUARDS
        return AccuseResult(
            top_user=top, z_fused=float(zf[top]), p_value=min(1.0, p),
            accused=bool(zf[top] > z_th), per_user_z=zf,
            channels={k: (v[0], v[1]) for k, v in ch.items()})

    def verify(self, leaked_texts: str | Sequence[str], user_id: int,
               alpha: float = 1e-3, already_atoms: bool = False) -> Detection:
        """Owner check: is this leak watermarked for a *specific* user_id?"""
        sessions = self._as_sessions(leaked_texts, already_atoms)
        ch = self._channel_z(sessions)
        zf = float(ch["fused"][0][user_id])
        z_th = _z_threshold(alpha, self._N_GUARDS)     # 3 guards, single user
        return Detection(
            user_id=user_id, z_fused=zf,
            z_ordering=float(ch["ordering"][0][user_id]),
            z_selection=float(ch["selection"][0][user_id]),
            p_value=min(1.0, _z_to_p(zf) * self._N_GUARDS),
            is_match=bool(zf > z_th),
            n_votes=int(ch["fused"][1]))

    def calibrate_threshold(self, unwatermarked_texts: Sequence[str],
                            grid=None, target_std: float = 1.12) -> float:
        """Pick the match threshold from unwatermarked (null) text: the lowest
        value that keeps the innocent fused-z std <= target_std. Sets and returns
        it. Provide a representative sample of your bot's normal output."""
        grid = np.round(np.arange(0.30, 0.86, 0.025), 3) if grid is None else grid
        chosen = float(grid[-1])
        for th in grid:
            sessions = [self.recover_atoms(t, threshold=th) for t in unwatermarked_texts]
            z = self._channel_z(sessions)["fused"][0]
            if float(z.std()) <= target_std:
                chosen = float(th)
                break
        self.match_threshold = chosen
        return chosen

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _as_sessions(self, leaked, already_atoms):
        if already_atoms:
            if leaked and isinstance(leaked[0], (list, tuple)):
                return [list(x) for x in leaked]
            return [list(leaked)]
        if isinstance(leaked, str):
            leaked = [leaked]
        return [self.recover_atoms(t) for t in leaked]


# ----------------------------------------------------------------------
# Tardos codes + statistics
# ----------------------------------------------------------------------

def _tardos_codes(rng, n_users, m, c):
    t = 1.0 / (50 * max(c, 1))
    tp = math.asin(math.sqrt(t))
    theta = rng.uniform(tp, math.pi / 2 - tp, size=m)
    p = np.sin(theta) ** 2
    X = (rng.random((n_users, m)) < p).astype(int)
    return X, p


def _z_to_p(z: float) -> float:
    """One-sided normal tail P[Z >= z]."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def _z_threshold(alpha: float, n_tests: int) -> float:
    """One-sided z for family-wise error alpha over n_tests (Bonferroni)."""
    target = alpha / n_tests
    lo, hi = 0.0, 15.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _z_to_p(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi

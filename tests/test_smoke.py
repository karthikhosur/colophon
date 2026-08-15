"""Offline smoke tests for the Colophon library.

These exercise the real encode -> score -> accuse path with NO network and NO
model download, using a deterministic hash-based stand-in for the sentence
embedder. They assert the three properties the scheme is built on:

  1. a watermarked session traces back to the true user (and is accused),
  2. an innocent / unwatermarked session is NOT accused, and
  3. the embedding canonicalizer recovers the planted atoms from rendered text.
"""
import hashlib

import numpy as np
import pytest

from colophon import Colophon, AccuseResult, Detection


def fake_embedder(texts):
    """Deterministic, L2-normalized embeddings: identical text -> identical
    vector; distinct text -> near-orthogonal. Enough to canonicalize exact
    matches without downloading a real model."""
    rows = []
    for t in texts:
        seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big")
        v = np.random.default_rng(seed).standard_normal(128)
        v /= np.linalg.norm(v) or 1.0
        rows.append(v)
    return np.asarray(rows, dtype=np.float32)


def make_wm(n_users=100, n_atoms=28, code="random", seed=0):
    # code="random" (uncorrelated codewords) is the right regime for tracing a
    # single leaker; Tardos codes are correlated by design and target collusion,
    # so they need larger scale to single out one user. Mirrors examples/quickstart.
    wm = Colophon(secret_key=b"unit-test-key-v1", codeword_len=128,
                  n_users=n_users, embedder=fake_embedder, code=code, seed=seed)
    atoms = [f"distinct content atom number {i} describing an equally good tip"
             for i in range(n_atoms)]
    ids = wm.add_atoms(atoms, namespace="t")
    return wm, ids


def _session_for(wm, ids, user, n_msgs=10, k=7, pool_n=16, seed=123):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_msgs):
        pool = list(rng.choice(ids, size=pool_n, replace=False))
        out.append(wm.select_and_order(user, pool, k))   # returns atom ids
    return out


def test_traces_true_user():
    wm, ids = make_wm()
    true_user = 7
    sessions = _session_for(wm, ids, true_user)
    res = wm.accuse(sessions, already_atoms=True)
    assert isinstance(res, AccuseResult)
    assert res.top_user == true_user
    assert res.accused, f"true user not accused (z={res.z_fused:.2f})"


def test_owner_verify_distinguishes_users():
    wm, ids = make_wm()
    true_user = 7
    sessions = _session_for(wm, ids, true_user)
    d_true = wm.verify(sessions, true_user, already_atoms=True)
    d_other = wm.verify(sessions, 42, already_atoms=True)
    assert isinstance(d_true, Detection)
    assert d_true.is_match
    assert not d_other.is_match
    assert d_true.z_fused > d_other.z_fused


def test_unwatermarked_not_accused():
    wm, ids = make_wm()
    rng = np.random.default_rng(11)
    sessions = []                      # random selection, unkeyed order = innocent
    for _ in range(12):
        pool = list(rng.choice(ids, size=14, replace=False))
        sessions.append(list(rng.choice(pool, size=7, replace=False)))
    res = wm.accuse(sessions, already_atoms=True)
    assert not res.accused, f"innocent session falsely accused (z={res.z_fused:.2f})"


def test_recover_atoms_from_rendered_text():
    wm, ids = make_wm()
    ordered = wm.select_and_order(3, ids[:14], k=7)
    rendered = "\n".join(wm.atom_text(a) for a in ordered)   # one atom per line
    recovered = wm.recover_atoms(rendered)
    assert recovered == ordered, "canonicalizer did not recover the planted atoms in order"


def test_tardos_codebook_shape():
    wm, _ = make_wm(n_users=40, code="tardos")
    assert wm.codes.shape == (40, 128)
    assert set(np.unique(wm.codes)).issubset({0, 1})
    assert wm.p.shape == (128,)
    assert (wm.p > 0).all() and (wm.p < 1).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

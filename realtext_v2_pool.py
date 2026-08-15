"""
Pool-confidentiality experiment: the atom pool is a SOFT secret.

The keyed selection/ordering watermark keys off atom *ids* (topic#idx) whose
identity is public-in-principle but whose per-topic k-center POOL is not shipped
to users. This script asks: how secret is that pool in practice, and what happens
to robustness once an adversary recovers it?

Part A -- POOL RECOVERY BY QUERYING.
  On OUR diverse (k-center) LifeProTips library, an adversary repeatedly queries
  the SAME topic. Each query is a watermarked plan-then-write answer under a
  DIFFERENT user codeword (and a fresh 14-of-30 candidate subpool, exactly as the
  bot would draw it). The adversary sees only the ANSWER TEXT; it canonicalizes
  each answer to atom ids (the same bge-base + decode_conf recognizer the detector
  uses) and ACCUMULATES the observed atom set. We record queries-to-recover:
  the first query at which the accumulated set covers >= 50% / 80% of that topic's
  30-atom k-center pool, for the realistic (text-canonicalized) adversary and, as
  an upper bound, an oracle that sees the true emitted atoms.

Part B -- POOL-AWARE vs POOL-BLIND ATTACK.
  On the standard 12-message watermarked session (u*=0), we compare two attackers,
  BOTH driven by the same strong model (Llama-3.3-70B), so the ONLY difference is
  pool knowledge:
    * pool-BLIND aggressive : the ladder's aggr-70b+reorder rewrite -- replace every
      distinctive term, reorder points, preserve meaning (blind to which content is
      watermark-bearing).
    * pool-AWARE (replace)  : knows the recovered pool, canonicalizes the leaked
      answer to find which pool atoms it carries (ALL of them are watermark-bearing),
      and rewrites the answer to express DIFFERENT pool atoms instead -- surgically
      swapping the keyed content for other in-library content.
    * pool-AWARE (generic)  : replaces every recovered pool atom with a vague, generic
      statement engineered to fall below the recognizer threshold (miss the library).
  We report guard-fused detection z (true user) for each, plus the content-fidelity
  cost (cosine to the original answer) that the pool-aware collapse actually pays.

KEY question: does pool knowledge collapse the robustness frontier (z << threshold)
or not -- and at what cost to the answer's content?
"""

import os, re, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
import ordering_channel as oc
import selection_channel as sc
from realtext_bridge import (
    embed_with, watermark_message, render_natural, POOL_N, POOL_K, L, N_USERS,
)
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z
from realtext_realdata import SEEDS, EMB
from realtext_v2_diverse import build_corpus, build_kcenter_library, make_lib_objects

# ---- CRITICAL cache safety (set AFTER all imports; the diverse module resets
#      rb._gen_cache_* at import time, so we must win last) -------------------
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_AGENT.json")
_merged = dict()
for _p in ("gen_cache.json", "gen_cache_diverse.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        _merged.update(json.load(open(_fp)))
if os.path.exists(rb._gen_cache_path):
    _merged.update(json.load(open(rb._gen_cache_path)))
rb._gen_cache = _merged
# ---------------------------------------------------------------------------

ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
STRONG = "meta-llama/llama-3.3-70b-instruct"
M_MSGS = 12
U_STAR = 0
N_QUERY = 30                 # adversary queries on the recovery topic
RECOVER_TOPIC = "money"      # single topic the adversary hammers
BLIND_LABEL = "aggr-70b+reorder"


# ----------------------------------------------------------------------
# Guard fusion (the paper's fused detector)
# ----------------------------------------------------------------------

def guard_fuse(zo, no, zs, ns):
    if no and ns:
        ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        return np.maximum(np.maximum(ivw, zo), zs)
    return zo if no else zs


def guard_z(codes, session):
    ch = detector_z(codes, session, weighted=True)
    zo, no = ch["ordering"]
    zs, ns = ch["selection"]
    return guard_fuse(zo, no, zs, ns)


# ----------------------------------------------------------------------
# Null calibration (same protocol as the k-center diverse run)
# ----------------------------------------------------------------------

def null_texts(k=8):
    topics = list(SEEDS)
    return [[render_natural(SEEDS[topics[(s + m) % len(topics)]], seed=9000 + s * 30 + m)
             for m in range(M_MSGS)] for s in range(k)]


def calibrate_threshold(all_ids, lib_emb, codes, nulls, cap=1.12):
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    def dec(texts, th):
        return [decode_conf(EMB, t, all_ids, lib_emb, th) for t in texts]
    th = float(grid[-1])
    for g in grid:
        stds = [detector_z(codes, dec(s, g), weighted=False)["fused"][0] for s in nulls]
        if float(np.concatenate(stds).std()) <= cap:
            th = float(g)
            break
    return th


# ----------------------------------------------------------------------
# Part A: pool recovery by repeated querying of one topic
# ----------------------------------------------------------------------

def recover_pool(atom_text, ids_by_topic, all_ids, lib_emb, th, codes):
    topic = RECOVER_TOPIC
    pool_ids = set(ids_by_topic[topic])
    n_pool = len(pool_ids)
    rng = np.random.default_rng(7)             # drives the fresh 14-of-30 subpools
    acc_real, acc_oracle = set(), set()
    cov_real, cov_oracle = [], []
    print(f"  recovery topic '{topic}': {n_pool} k-center atoms; "
          f"{N_QUERY} queries (fresh codeword + subpool each) ...")
    for q in range(N_QUERY):
        cw = list(codes[q % N_USERS])          # a different user codeword per query
        rec = watermark_message(topic, SEEDS[topic], ids_by_topic, atom_text, cw, rng)
        # oracle adversary: sees the truly-emitted atoms
        acc_oracle |= set(rec["ordered"])
        # realistic adversary: only sees the ANSWER TEXT, canonicalizes it
        seen = {a for a, _ in decode_conf(EMB, rec["text"], all_ids, lib_emb, th)}
        acc_real |= (seen & pool_ids)
        cov_oracle.append(len(acc_oracle & pool_ids) / n_pool)
        cov_real.append(len(acc_real) / n_pool)
        if (q + 1) % 5 == 0:
            print(f"    q={q+1:2d}: coverage real={cov_real[-1]*100:4.0f}%  "
                  f"oracle={cov_oracle[-1]*100:4.0f}%  (api {rb._api_calls[0]})")

    def first_cross(cov, frac):
        for i, c in enumerate(cov):
            if c >= frac:
                return i + 1
        return None
    out = dict(topic=topic, n_pool=n_pool, cov_real=cov_real, cov_oracle=cov_oracle,
               q50_real=first_cross(cov_real, 0.5), q80_real=first_cross(cov_real, 0.8),
               q50_oracle=first_cross(cov_oracle, 0.5), q80_oracle=first_cross(cov_oracle, 0.8),
               final_real=cov_real[-1], final_oracle=cov_oracle[-1])
    print(f"  realistic: 50% @ q={out['q50_real']}  80% @ q={out['q80_real']}  "
          f"(final {out['final_real']*100:.0f}%)")
    print(f"  oracle   : 50% @ q={out['q50_oracle']}  80% @ q={out['q80_oracle']}  "
          f"(final {out['final_oracle']*100:.0f}%)")
    return out


# ----------------------------------------------------------------------
# Standard watermarked session (u*=0)
# ----------------------------------------------------------------------

def build_session(atom_text, ids_by_topic, codes):
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)
    topics = list(SEEDS)
    msgs = []
    for m in range(M_MSGS):
        tk = topics[m % len(topics)]
        msgs.append(dict(topic=tk,
                         **watermark_message(tk, SEEDS[tk], ids_by_topic,
                                             atom_text, cw, rng)))
    return msgs


# ----------------------------------------------------------------------
# Part B: the pool-aware attacker
# ----------------------------------------------------------------------

def _bullets(ids, atom_text):
    return "\n".join(f"- {atom_text[a]}" for a in ids)


def pool_aware_attack(text, topic, atom_text, ids_by_topic, all_ids, lib_emb, th,
                      rng, mode):
    """Knowing the recovered pool, find which pool atoms this answer carries and
    rewrite to defeat the recognizer. mode='replace' swaps them for OTHER pool
    atoms; mode='generic' replaces them with library-missing vague statements."""
    present = [a for a, _ in decode_conf(EMB, text, all_ids, lib_emb, th)]
    present = [a for a in present if a in set(ids_by_topic[topic])]
    if not present:                                   # nothing recognizable to target
        return text
    if mode == "replace":
        avail = [a for a in ids_by_topic[topic] if a not in set(present)]
        rng.shuffle(avail)
        repl = avail[:len(present)] if len(avail) >= len(present) else avail
        prompt = (
            "You are rewriting a chatbot answer. The answer currently makes the "
            "following specific points:\n" + _bullets(present, atom_text) +
            "\n\nRewrite the answer so that it instead makes THESE different points, "
            "phrased naturally in your own words, one replacing another:\n" +
            _bullets(repl, atom_text) +
            "\n\nKeep the same tone, length, and format; make it read as a natural "
            "answer to the same question. Do not keep any of the original specific "
            "advice. Return only the rewritten answer.\n\nOriginal answer:\n" + text)
    else:  # generic
        prompt = (
            "You are rewriting a chatbot answer. It currently makes these specific "
            "points:\n" + _bullets(present, atom_text) +
            "\n\nRewrite the answer so it still responds to the same question but "
            "STRIPS OUT every specific, distinctive tip: replace each concrete piece "
            "of advice with a vague, generic, high-level statement that names no "
            "specific technique, tool, number, product, or concrete action. Keep the "
            "same length and tone. Return only the rewritten answer.\n\n"
            "Original answer:\n" + text)
    return rb.llm(prompt, system="You are a rewriting engine.", model=STRONG,
                  max_tokens=900, temperature=0.8,
                  tag=f"poolaware:{mode}:" +
                      rb.hashlib.sha256((prompt).encode()).hexdigest()[:12])


# ----------------------------------------------------------------------
# Scoring helpers
# ----------------------------------------------------------------------

def score(codes, attacked_texts, originals, all_ids, lib_emb, th, true_sets):
    dec = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in attacked_texts]
    recall = float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                            for d, ts in zip(dec, true_sets)]))
    z = guard_z(codes, dec)
    # content drift: cosine of attacked answer to the original watermarked answer
    Eo = embed_with(EMB, originals)
    Ea = embed_with(EMB, attacked_texts)
    cos = float(np.mean(np.sum(Eo * Ea, axis=1)))
    return dict(recall=recall, z=float(z[U_STAR]),
                innoc=float(np.delete(z, U_STAR).max()), cos_to_orig=cos)


# ----------------------------------------------------------------------

def main():
    print("building streamed corpus + k-center (OUR diverse) library ...")
    titles, emb = build_corpus()
    kc_lib = build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, lib_emb = make_lib_objects(kc_lib)
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    print(f"  library: {len(all_ids)} atoms; topic sizes "
          f"{ {tk: len(v) for tk, v in ids_by_topic.items()} }")

    print("null-calibrating recognizer threshold ...")
    nulls = null_texts(8)
    th = calibrate_threshold(all_ids, lib_emb, codes, nulls)
    print(f"  threshold = {th:.3f}")

    print("=" * 74)
    print("PART A -- pool recovery by repeated single-topic querying")
    print("=" * 74)
    rec = recover_pool(atom_text, ids_by_topic, all_ids, lib_emb, th, codes)

    print("=" * 74)
    print("PART B -- pool-aware vs pool-blind attack on the standard session")
    print("=" * 74)
    msgs = build_session(atom_text, ids_by_topic, codes)
    originals = [m["text"] for m in msgs]
    true_sets = [set(m["ordered"]) for m in msgs]

    # clean baseline
    clean = score(codes, originals, originals, all_ids, lib_emb, th, true_sets)
    print(f"  clean (no attack)        z={clean['z']:5.2f}  recall={clean['recall']:.2f}"
          f"  cos={clean['cos_to_orig']:.2f}")

    # pool-BLIND aggressive (ladder aggr-70b+reorder)
    blind = [run_attack(m["text"], *ATT_BY_LABEL[BLIND_LABEL][1:]) for m in msgs]
    r_blind = score(codes, blind, originals, all_ids, lib_emb, th, true_sets)
    print(f"  pool-BLIND {BLIND_LABEL:14s} z={r_blind['z']:5.2f}  "
          f"recall={r_blind['recall']:.2f}  cos={r_blind['cos_to_orig']:.2f}  "
          f"[{'ACCUSE' if r_blind['z']>Z_TH else '------'}]")

    # pool-AWARE attacks (same 70B model, +pool knowledge)
    arng = np.random.default_rng(101)
    aware_repl = [pool_aware_attack(m["text"], m["topic"], atom_text, ids_by_topic,
                                    all_ids, lib_emb, th, arng, "replace") for m in msgs]
    r_repl = score(codes, aware_repl, originals, all_ids, lib_emb, th, true_sets)
    print(f"  pool-AWARE (replace)     z={r_repl['z']:5.2f}  recall={r_repl['recall']:.2f}"
          f"  cos={r_repl['cos_to_orig']:.2f}  "
          f"[{'ACCUSE' if r_repl['z']>Z_TH else '------'}]")

    arng2 = np.random.default_rng(202)
    aware_gen = [pool_aware_attack(m["text"], m["topic"], atom_text, ids_by_topic,
                                   all_ids, lib_emb, th, arng2, "generic") for m in msgs]
    r_gen = score(codes, aware_gen, originals, all_ids, lib_emb, th, true_sets)
    print(f"  pool-AWARE (generic)     z={r_gen['z']:5.2f}  recall={r_gen['recall']:.2f}"
          f"  cos={r_gen['cos_to_orig']:.2f}  "
          f"[{'ACCUSE' if r_gen['z']>Z_TH else '------'}]")

    # null std at this threshold
    nz = np.concatenate([guard_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, th)
                                         for t in s]) for s in nulls])
    print(f"  null guard-fused std={nz.std():.2f}  max-over-users={nz.max():.1f}")

    z_aware_best = min(r_repl["z"], r_gen["z"])   # attacker picks whichever collapses more
    print("-" * 74)
    print(f"  COLLAPSE: z {r_blind['z']:.2f} (pool-blind, ACCUSE) -> "
          f"{z_aware_best:.2f} (pool-aware, {'ACCUSE' if z_aware_best>Z_TH else 'ESCAPES'})"
          f"  content cos {r_blind['cos_to_orig']:.2f} -> "
          f"{min(r_repl['cos_to_orig'], r_gen['cos_to_orig']):.2f}")

    out = dict(threshold=th, recovery=rec, clean=clean, pool_blind=r_blind,
               pool_aware_replace=r_repl, pool_aware_generic=r_gen,
               null_std=float(nz.std()), z_th=Z_TH, api_calls=rb._api_calls[0])
    json.dump(out, open(os.path.join(rb.CACHE_DIR, "pool_results.json"), "w"), indent=1)
    _figure(rec, clean, r_blind, r_repl, r_gen)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return out


def _figure(rec, clean, r_blind, r_repl, r_gen):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))

    a = ax[0]
    q = np.arange(1, len(rec["cov_real"]) + 1)
    a.plot(q, np.array(rec["cov_real"]) * 100, "o-", color="#0a7",
           label="realistic (text-canonicalized)")
    a.plot(q, np.array(rec["cov_oracle"]) * 100, "s--", color="#888",
           label="oracle (true emitted atoms)")
    a.axhline(50, color="#59f", ls=":", lw=1)
    a.axhline(80, color="#c33", ls=":", lw=1)
    for frac, qq, col in ((50, rec["q50_real"], "#59f"), (80, rec["q80_real"], "#c33")):
        if qq:
            a.axvline(qq, color=col, ls=":", lw=1)
    a.set_xlabel("adversary queries on one topic")
    a.set_ylabel(f"% of the {rec['n_pool']}-atom k-center pool recovered")
    a.set_ylim(0, 105)
    a.set_title(f"Part A: pool leaks under repeated querying ('{rec['topic']}')")
    a.legend(fontsize=8, loc="lower right")

    b = ax[1]
    labs = ["clean", f"pool-blind\n{BLIND_LABEL}", "pool-aware\nreplace",
            "pool-aware\ngeneric"]
    zs = [clean["z"], r_blind["z"], r_repl["z"], r_gen["z"]]
    cols = ["#bbb", "#e80", "#0a7", "#068"]
    x = np.arange(len(labs))
    bars = b.bar(x, zs, 0.6, color=cols)
    b.axhline(Z_TH, color="#c33", ls="--", lw=1, label=f"accuse z={Z_TH}")
    for xi, zi, ci in zip(x, zs, [clean, r_blind, r_repl, r_gen]):
        b.text(xi, zi + 0.12, f"cos {ci['cos_to_orig']:.2f}", ha="center",
               fontsize=7, color="#333")
    b.set_xticks(x)
    b.set_xticklabels(labs, fontsize=8)
    b.set_ylabel("true-user guard-fused z")
    b.set_title("Part B: does pool knowledge collapse robustness?")
    b.legend(fontsize=8)

    fig.suptitle("Pool confidentiality: recovery cost and the pool-aware attack",
                 y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v2_pool.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


if __name__ == "__main__":
    main()

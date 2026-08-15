"""
Stronger-recognizer frontier: how far can the canonicalizer move the break point?

The oracle ablation (realtext_v2_oracle) showed that when an aggressive 70B
paraphrase drops the GUARD-fused true-user z below the accusation line, the loss is
usually RECOGNIZER-LIMITED (the watermark content survives, but the untrained
nearest-library-neighbour recognizer mis-maps paraphrased atoms) rather than
CHANNEL-LIMITED. If that finding is real, a STRONGER embedder used as the
canonicalizer should recover more atoms and push the deployed z UP -- especially
for the borderline attacks (aggr-70b+reorder sits at guard z ~3.65 with bge-base,
just under Z_TH = 4.45).

This script swaps the bge-base canonicalizer for stronger recognizers and
re-measures the EXACT same cached attacked session on OUR diverse k-center LPT
library, apples-to-apples:

  * bge-base   (BAAI/bge-base-en-v1.5, 768-d)   -- the deployed baseline, recomputed
  * bge-large  (BAAI/bge-large-en-v1.5, 1024-d) -- stronger, same family, no prefix
  * e5-large-v2(intfloat/e5-large-v2, 1024-d)   -- stronger, ASYMMETRIC: library
                atoms embedded as "passage: ...", decoded units as "query: ..."
                (handled via thin prefix-wrapper embedders; if it fails to load we
                simply skip it and report bge-base vs bge-large).

Everything else is held fixed: the SAME diverse library, the SAME 12-message
watermarked session, the SAME cached run_attack texts (no new attack API), the
SAME confidence-weighted decode_conf + GUARD-fused detector_z, and the SAME
null-calibration protocol (lowest match threshold keeping the null HARD-fused std
<= 1.12). Per embedder we report, for each of the 6 ladder attacks: GUARD-fused
true-user z, atom recall, worst-innocent z; plus the GUARD-fused null std (must
stay ~calibrated).

KEY question: does the stronger recognizer push aggr-70b+reorder toward / over
Z_TH = 4.45, confirming the oracle's 'recognizer-limited' attribution?
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- reuse (do NOT reimplement) -------------------------------------------------
import realtext_bridge as rb
from realtext_bridge import embed_with, N_USERS, L
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
import realtext_improve as ri
from realtext_improve import decode_conf, detector_z
from realtext_realdata import SEEDS, EMB          # EMB = 'BAAI/bge-base-en-v1.5'
import realtext_v2_diverse as v2d                  # THE diverse (k-center) system

# ---- CRITICAL cache safety (AFTER imports so v2d's own reset does not win) ------
# Merge the three shared caches so BOTH the cached diverse renders AND the cached
# attack realizations (content-preserving attacks were pinned in gen_cache_AGENT
# by the oracle run; reorder/inject attacks live in gen_cache_diverse) are found.
# We write any (there should be none) new generations to the AGENT cache.
import os, json
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_AGENT.json')
_seed = dict()
[_seed.update(json.load(open(os.path.join(rb.CACHE_DIR, p))))
 for p in ('gen_cache.json', 'gen_cache_diverse.json', 'gen_cache_AGENT.json')
 if os.path.exists(os.path.join(rb.CACHE_DIR, p))]
rb._gen_cache = _seed
# -------------------------------------------------------------------------------

# ---- memoise unit embeddings so re-decoding the same text across the threshold
#      grid does not re-embed on CPU (numerically identical; huge speedup for the
#      1024-d models). decode_conf reads embed_with from the realtext_improve
#      namespace, so we patch it there only.
_EMB_MEMO = {}
_ORIG_EMBED_WITH = rb.embed_with
def _memo_embed_with(name, texts):
    key = (name, tuple(texts))
    v = _EMB_MEMO.get(key)
    if v is None:
        v = _ORIG_EMBED_WITH(name, texts)
        _EMB_MEMO[key] = v
    return v
ri.embed_with = _memo_embed_with
# -------------------------------------------------------------------------------

ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}
LADDER = ["verbatim", "heavy-70b", "aggr-70b", "aggr-70b+reorder",
          "aggr-70b x2", "aggr-70b+reorder+inject"]
U_STAR = 0
M_MSGS = 12
GRID = np.round(np.arange(0.45, 0.951, 0.025), 3)   # wide enough for e5's higher cosines
NULL_CAP = 1.12


# ----------------------------------------------------------------------
# e5 asymmetric prefix wrappers (query: for decoded units, passage: for atoms)
# ----------------------------------------------------------------------

class _PrefixEmbedder:
    """Wraps a SentenceTransformer, prepending a fixed instruction prefix.
    Duck-types the two methods realtext_bridge.embed_with touches."""
    def __init__(self, st_model, prefix):
        self.st, self.prefix = st_model, prefix
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        return self.st.encode([self.prefix + t for t in texts],
                              normalize_embeddings=normalize_embeddings,
                              show_progress_bar=show_progress_bar)
    def get_sentence_embedding_dimension(self):
        return self.st.get_sentence_embedding_dimension()


def register_e5():
    """Load e5-large-v2 and register query/passage prefix embedders under
    'e5-query' / 'e5-passage' in rb's embedder cache. Returns True on success."""
    try:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("intfloat/e5-large-v2", device="cpu")
        rb._embedders["e5-query"] = _PrefixEmbedder(st, "query: ")
        rb._embedders["e5-passage"] = _PrefixEmbedder(st, "passage: ")
        return True
    except Exception as e:
        print(f"  [e5-large-v2 unavailable, skipping: {repr(e)[:160]}]")
        return False


# ----------------------------------------------------------------------
# GUARD fusion (our deployed detector) + null-calibrated threshold
# ----------------------------------------------------------------------

def guard_z(codes, session):
    ch = detector_z(codes, session, weighted=True)
    zo, no = ch["ordering"]
    zs, ns = ch["selection"]
    if no > 0 and ns > 0:
        comb = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        g = np.maximum(np.maximum(comb, zo), zs)
    elif no > 0:
        g = zo
    elif ns > 0:
        g = zs
    else:
        g = np.zeros(len(codes))
    return g, int(no), int(ns)


def calibrate(decode_model, all_ids, lib_emb, codes, nulls, cap=NULL_CAP):
    """Lowest match threshold keeping the null HARD-fused std <= cap."""
    def dec(texts, th):
        return [decode_conf(decode_model, t, all_ids, lib_emb, th) for t in texts]
    th = float(GRID[-1])
    for g in GRID:
        stds = [detector_z(codes, dec(s, float(g)), weighted=False)["fused"][0]
                for s in nulls]
        if float(np.concatenate(stds).std()) <= cap:
            th = float(g)
            break
    return th


# ----------------------------------------------------------------------
# Evaluate one canonicalizer
# ----------------------------------------------------------------------

def evaluate(name, decode_model, lib_emb, all_ids, codes, att, true_sets, nulls):
    print("=" * 78)
    print(f"CANONICALIZER: {name}   (dim {lib_emb.shape[1]})")
    th = calibrate(decode_model, all_ids, lib_emb, codes, nulls)
    print(f"  null-calibrated match threshold = {th:.3f}")

    rows = {}
    for lab in LADDER:
        dec = [decode_conf(decode_model, t, all_ids, lib_emb, th) for t in att[lab]]
        recall = float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                                for d, ts in zip(dec, true_sets)]))
        g, no, ns = guard_z(codes, dec)
        z = float(g[U_STAR])
        innoc = float(np.delete(g, U_STAR).max())
        rows[lab] = dict(z=z, recall=recall, innoc=innoc, no=no, ns=ns)
        acc = "ACCUSE" if z > Z_TH else "EVADE "
        print(f"    {lab:26s} recall={recall:.2f}  guard-z={z:5.2f} [{acc}] "
              f"(no={no} ns={ns}, worst innoc {innoc:4.1f})")

    # GUARD-fused null: must stay calibrated
    nz = np.concatenate([guard_z(
        codes, [decode_conf(decode_model, t, all_ids, lib_emb, th) for t in s])[0]
        for s in nulls])
    null_std, null_max = float(nz.std()), float(nz.max())
    false_acc = int((nz > Z_TH).sum())
    print(f"  null(guard): std={null_std:.2f}  max-over-users={null_max:.1f}  "
          f"false-accusations={false_acc}")
    return dict(threshold=th, rows=rows, null_std=null_std, null_max=null_max,
                false_acc=false_acc, dim=int(lib_emb.shape[1]))


# ----------------------------------------------------------------------

def main():
    # --- DIVERSE k-center library (the system under test) --------------
    print("building streamed corpus (cached) ...")
    titles, emb = v2d.build_corpus()
    print(f"  corpus: {len(titles)} tips, emb {emb.shape}")
    print("building DIVERSE k-center library ...")
    kc_lib = v2d.build_kcenter_library(titles, emb)
    atom_text, ids_by_topic, all_ids, _lib_emb_bge = v2d.make_lib_objects(kc_lib)
    codes, msgs = v2d.build_session(atom_text, ids_by_topic)   # standard SEEDS session
    nulls = v2d.null_texts(8)
    true_sets = [set(m["ordered"]) for m in msgs]
    lib_texts = [atom_text[a] for a in all_ids]
    print(f"  library: {len(all_ids)} atoms across {len(ids_by_topic)} topics; "
          f"{M_MSGS}-message watermarked session (u*={U_STAR})")

    # --- cached attack ladder (embedder-independent; no new attack API) -
    print("running cached attack ladder (run_attack) ...")
    att = {lab: [run_attack(m["text"], *ATT_BY_LABEL[lab][1:]) for m in msgs]
           for lab in LADDER}
    print(f"  attacks ready; API calls so far this run = {rb._api_calls[0]}")

    results = {}

    # baseline: bge-base (recompute here so the comparison is apples-to-apples)
    lib_base = _ORIG_EMBED_WITH(EMB, lib_texts)
    results["bge-base"] = evaluate("bge-base (deployed baseline)", EMB, lib_base,
                                   all_ids, codes, att, true_sets, nulls)

    # stronger: bge-large (same family, no prefix)
    lib_large = _ORIG_EMBED_WITH("BAAI/bge-large-en-v1.5", lib_texts)
    results["bge-large"] = evaluate("bge-large (stronger, 1024-d)",
                                    "BAAI/bge-large-en-v1.5", lib_large,
                                    all_ids, codes, att, true_sets, nulls)

    # stronger: e5-large-v2 (asymmetric query/passage prefixes), if it loads
    if register_e5():
        lib_e5 = _ORIG_EMBED_WITH("e5-passage", lib_texts)   # atoms = passages
        results["e5-large"] = evaluate("e5-large-v2 (stronger, 1024-d, q/p prefixes)",
                                       "e5-query", lib_e5,   # units decoded as queries
                                       all_ids, codes, att, true_sets, nulls)

    # --- summary ------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"STRONGER-RECOGNIZER FRONTIER  (GUARD-fused true-user z, Z_TH={Z_TH})")
    print("=" * 78)
    order = [k for k in ("bge-base", "bge-large", "e5-large") if k in results]
    hdr = "  {:26s}".format("attack") + "".join(f"{k:>12s}" for k in order)
    print(hdr)
    for lab in LADDER:
        line = f"  {lab:26s}" + "".join(
            f"{results[k]['rows'][lab]['z']:12.2f}" for k in order)
        print(line)
    print("  " + "-" * (26 + 12 * len(order)))
    print("  {:26s}".format("recall @ aggr-70b+reorder") + "".join(
        f"{results[k]['rows']['aggr-70b+reorder']['recall']:12.2f}" for k in order))
    print("  {:26s}".format("threshold") + "".join(
        f"{results[k]['threshold']:12.3f}" for k in order))
    print("  {:26s}".format("null guard std") + "".join(
        f"{results[k]['null_std']:12.2f}" for k in order))
    print("  {:26s}".format("false accusations") + "".join(
        f"{results[k]['false_acc']:12d}" for k in order))

    out = {"results": results, "order": order, "Z_TH": Z_TH, "ladder": LADDER,
           "api_calls": rb._api_calls[0]}
    json.dump(out, open(os.path.join(rb.CACHE_DIR,
              "stronger_recognizer_results.json"), "w"), indent=1)
    _figure(results, order)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return out


def _figure(results, order):
    colors = {"bge-base": "#e80", "bge-large": "#0a7", "e5-large": "#59f"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    x = np.arange(len(LADDER))
    w = 0.8 / len(order)
    a = ax[0]
    for i, k in enumerate(order):
        vals = [results[k]["rows"][l]["z"] for l in LADDER]
        a.bar(x + (i - (len(order) - 1) / 2) * w, vals, w, color=colors[k],
              label=f"{k} ({results[k]['dim']}-d, th{results[k]['threshold']:.2f})")
    a.axhline(Z_TH, color="k", ls="--", lw=1, label=f"accuse z={Z_TH}")
    a.set_xticks(x); a.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    a.set_ylabel("GUARD-fused true-user z")
    a.set_title("Detection z: stronger canonicalizer (REAL diverse LPT library)")
    a.legend(fontsize=7)
    b = ax[1]
    for k in order:
        vals = [results[k]["rows"][l]["recall"] for l in LADDER]
        b.plot(x, vals, "o-", color=colors[k], label=k)
    b.set_xticks(x); b.set_xticklabels(LADDER, rotation=30, ha="right", fontsize=7)
    b.set_ylim(0, 1.05); b.set_ylabel("atom recall")
    b.set_title("Canonicalizer recall")
    b.legend(fontsize=8)
    fig.suptitle("How far can a stronger recognizer move the break point?", y=0.99)
    fig.tight_layout()
    outp = os.path.join(rb.HERE, "realtext_v2_stronger_recognizer.png")
    fig.savefig(outp, dpi=140)
    print(f"figure saved -> {outp}")


if __name__ == "__main__":
    main()

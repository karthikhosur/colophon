"""
APPLICABILITY CORPUS STUDY -- the honest "addressable market" number.

Every break-point / detection result in this project is conditioned on the answer
containing >=6 roughly-interchangeable content points (the "atoms" the ordering +
selection channels ride on). That is a real scope limitation: it only fires on
how-to / advice / brainstorm / listy turns, not on factual lookups, single-solution
code, step-locked reasoning, or tightly-structured creative writing.

This script measures WHAT FRACTION OF REAL CHATBOT TURNS actually admit the
watermark, on a representative instruction dataset (Databricks Dolly-15k, which
ships a human category label per turn).

Method:
  * sample 25 real user instructions from each of Dolly's 8 categories (200 total,
    balanced so every category's fraction is estimated on 25 items);
  * ask gpt-oss-20b a strict yes/no classification per query -- "would an IDEAL
    answer naturally contain >=6 interchangeable, swappable content points?" --
    returning JSON {applicable, est_atoms, kind};
  * aggregate: per-category applicable fraction, est_atoms distribution, and the
    TRAFFIC-WEIGHTED applicable fraction (per-category fractions reweighted by
    Dolly's own natural category proportions) = the addressable fraction of traffic.

~200 cheap gpt-oss calls. Detector/library code is NOT exercised here; this is a
pure corpus-applicability measurement.
"""

# ---- cache safety (isolated agent cache, seeded read-only from existing caches) ----
import os, json
import realtext_bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, 'gen_cache_AGENT.json')
_seed = dict()
[_seed.update(json.load(open(os.path.join(rb.CACHE_DIR, p))))
 for p in ('gen_cache.json', 'gen_cache_diverse.json')
 if os.path.exists(os.path.join(rb.CACHE_DIR, p))]
rb._gen_cache = _seed
# ------------------------------------------------------------------------------------

import re
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset

PER_CAT = 25                 # balanced sample size per Dolly category
SEED = 20260813
MODEL = None                 # None -> rb default (openai/gpt-oss-20b:nitro), cheap
OUT_PNG = os.path.join(rb.HERE, "realtext_v2_applicability.png")
OUT_JSON = os.path.join(rb.CACHE_DIR, "applicability_results.json")

# coarse "watermarkable-shape" grouping of the human Dolly categories, purely for
# reader intuition (not used in any fraction computation).
SHAPE = {
    "brainstorming":          "listy / advice",
    "general_qa":             "advice / open",
    "open_qa":                "factual / explanatory",
    "creative_writing":       "creative",
    "classification":         "classification",
    "closed_qa":              "factual lookup",
    "information_extraction": "extraction",
    "summarization":          "summarization",
}

SYS = "You are a strict classifier that outputs only a single JSON object and nothing else."

def build_prompt(q):
    q = q.strip()
    if len(q) > 1500:
        q = q[:1500] + " ..."
    return (
        "A user sent the following query to an AI chatbot:\n\n"
        f'"""{q}"""\n\n'
        "Question: Would an IDEAL answer to this query naturally contain at least 6 "
        "roughly-interchangeable content points (tips, examples, options, or steps) "
        "that could be reordered or swapped for equally-good alternatives WITHOUT "
        "hurting the answer? Answer true only if there would genuinely be six or more "
        "such parallel, swappable points; answer false for short factual answers, "
        "single-solution problems, extraction/classification, or tightly-ordered "
        "content.\n\n"
        "Respond with ONLY a JSON object and nothing else:\n"
        '{"applicable": true or false, "est_atoms": <integer count of how many such '
        'interchangeable points the ideal answer would actually contain, 0 if none>, '
        '"kind": "<a 2-4 word description of the query type>"}'
    )

_JSON_RE = re.compile(r"\{.*?\}", re.S)
_BOOL_RE = re.compile(r'"?applicable"?\s*[:=]\s*(true|false)', re.I)
_ATOM_RE = re.compile(r'"?est_atoms"?\s*[:=]\s*(\d+)', re.I)
_KIND_RE = re.compile(r'"?kind"?\s*[:=]\s*"([^"]*)"', re.I)

def parse(txt):
    """Robustly recover (applicable:bool|None, est_atoms:int|None, kind:str)."""
    for m in _JSON_RE.finditer(txt):
        try:
            o = json.loads(m.group(0))
            if "applicable" in o:
                ap = o.get("applicable")
                ap = bool(ap) if isinstance(ap, bool) else (str(ap).lower() == "true")
                ea = o.get("est_atoms")
                try:
                    ea = int(ea)
                except (TypeError, ValueError):
                    ea = None
                return ap, ea, str(o.get("kind", "")).strip().lower()
        except json.JSONDecodeError:
            continue
    # regex fallback
    mb, ma, mk = _BOOL_RE.search(txt), _ATOM_RE.search(txt), _KIND_RE.search(txt)
    if mb:
        return (mb.group(1).lower() == "true",
                int(ma.group(1)) if ma else None,
                mk.group(1).strip().lower() if mk else "")
    return None, None, ""


def main():
    print("loading Databricks Dolly-15k ...")
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    cats = sorted(set(ds["category"]))
    cat_of = list(ds["category"])
    instr = list(ds["instruction"])
    N_total = len(instr)

    # natural traffic proportions (Dolly's own category mix) -> weights for the
    # traffic-weighted addressable fraction.
    nat_count = {c: cat_of.count(c) for c in cats}
    nat_prop = {c: nat_count[c] / N_total for c in cats}

    # balanced sample: PER_CAT per category
    rng = np.random.default_rng(SEED)
    idx_by_cat = {c: [i for i in range(N_total) if cat_of[i] == c] for c in cats}
    sample = []   # (idx, category, query)
    for c in cats:
        pool = idx_by_cat[c]
        pick = rng.choice(pool, size=min(PER_CAT, len(pool)), replace=False)
        for i in pick:
            sample.append((int(i), c, instr[i]))
    print(f"  sampled {len(sample)} queries ({PER_CAT}/category across {len(cats)} categories)")
    print(f"  Dolly natural mix: " + ", ".join(f"{c}={nat_prop[c]:.2f}" for c in cats))

    # classify (threaded; llm cache is lock-guarded)
    print(f"classifying {len(sample)} queries with gpt-oss-20b ...")
    def work(rec):
        _i, _c, q = rec
        raw = rb.llm(build_prompt(q), system=SYS, max_tokens=200,
                     temperature=0.0, tag="applic:v1", model=MODEL)
        return parse(raw), raw

    results = [None] * len(sample)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, out in enumerate(ex.map(work, sample)):
            results[k] = out
            if (k + 1) % 25 == 0:
                print(f"    {k+1}/{len(sample)} done")

    # assemble records
    records = []
    n_unparsed = 0
    for (i, c, q), ((ap, ea, kind), raw) in zip(sample, results):
        if ap is None:
            n_unparsed += 1
        records.append(dict(idx=i, category=c, shape=SHAPE.get(c, c),
                            query=q[:300], applicable=ap, est_atoms=ea, kind=kind))
    print(f"  parsed {len(records)-n_unparsed}/{len(records)} (unparsed: {n_unparsed})")

    # per-category applicable fraction (over parsed items only)
    per_cat = {}
    for c in cats:
        got = [r for r in records if r["category"] == c and r["applicable"] is not None]
        napp = sum(1 for r in got if r["applicable"])
        per_cat[c] = dict(n=len(got), n_applicable=napp,
                          frac=(napp / len(got) if got else float("nan")),
                          nat_prop=nat_prop[c])

    # overall fractions
    parsed = [r for r in records if r["applicable"] is not None]
    balanced_frac = np.mean([1.0 if r["applicable"] else 0.0 for r in parsed])
    # traffic-weighted: sum_c nat_prop_c * frac_c  (renormalize over categories that
    # produced >=1 parsed item, which is all of them here)
    wsum = sum(nat_prop[c] for c in cats if per_cat[c]["n"] > 0)
    traffic_frac = sum(nat_prop[c] * per_cat[c]["frac"]
                       for c in cats if per_cat[c]["n"] > 0) / wsum

    # est_atoms distribution among APPLICABLE items
    app_atoms = [r["est_atoms"] for r in parsed
                 if r["applicable"] and isinstance(r["est_atoms"], int)]
    all_atoms = [r["est_atoms"] for r in parsed if isinstance(r["est_atoms"], int)]
    med_atoms = float(np.median(app_atoms)) if app_atoms else float("nan")

    # Wilson 95% CI on the balanced fraction (n = parsed count)
    def wilson(p, n, z=1.96):
        if n == 0:
            return (float("nan"), float("nan"))
        d = 1 + z * z / n
        c = p + z * z / (2 * n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return ((c - h) / d, (c + h) / d)
    lo, hi = wilson(float(balanced_frac), len(parsed))

    # ------------------------------------------------------------------ report
    print("=" * 74)
    print("APPLICABILITY -- fraction of real chatbot turns that admit the watermark")
    print("=" * 74)
    order = sorted(cats, key=lambda c: -per_cat[c]["frac"])
    for c in order:
        pc = per_cat[c]
        print(f"  {c:24s} [{SHAPE.get(c,''):18s}] "
              f"applicable {pc['n_applicable']:2d}/{pc['n']:2d} = {pc['frac']:.2f}   "
              f"(traffic wt {pc['nat_prop']:.2f})")
    print("-" * 74)
    print(f"  balanced applicable fraction (200 balanced turns): {balanced_frac:.3f} "
          f"(95% CI {lo:.2f}-{hi:.2f})")
    print(f"  TRAFFIC-WEIGHTED applicable fraction (addressable): {traffic_frac:.3f}")
    print(f"  median est_atoms among applicable turns: {med_atoms:.1f}")
    print(f"  est_atoms>=6 among applicable: "
          f"{sum(1 for a in app_atoms if a>=6)}/{len(app_atoms)}")

    # ------------------------------------------------------------------ figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    a = ax[0]
    x = np.arange(len(order))
    fr = [per_cat[c]["frac"] for c in order]
    colors = ["#0a7" if f >= 0.5 else ("#e9a13b" if f >= 0.25 else "#d9534f") for f in fr]
    a.bar(x, fr, color=colors)
    a.axhline(traffic_frac, color="k", ls="--", lw=1.2,
              label=f"traffic-weighted = {traffic_frac:.2f}")
    for xi, f in zip(x, fr):
        a.text(xi, f + 0.02, f"{f:.2f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(x)
    a.set_xticklabels([f"{c}\n({SHAPE.get(c,'')})" for c in order],
                      rotation=35, ha="right", fontsize=7)
    a.set_ylim(0, 1.05)
    a.set_ylabel("fraction of turns watermark-applicable")
    a.set_title(f"Applicable fraction by Dolly category (n={PER_CAT}/cat)")
    a.legend(fontsize=8, loc="upper right")

    b = ax[1]
    if all_atoms:
        maxa = max(all_atoms)
        bins = np.arange(0, min(maxa, 20) + 2) - 0.5
        b.hist([r["est_atoms"] for r in parsed
                if r["applicable"] and isinstance(r["est_atoms"], int)],
               bins=bins, color="#0a7", alpha=0.85, label="applicable=true")
        b.hist([r["est_atoms"] for r in parsed
                if (not r["applicable"]) and isinstance(r["est_atoms"], int)],
               bins=bins, color="#d9534f", alpha=0.6, label="applicable=false")
    b.axvline(6, color="k", ls="--", lw=1.2, label="atom threshold = 6")
    b.set_xlabel("model's est_atoms (interchangeable points in ideal answer)")
    b.set_ylabel("query count")
    b.set_title("est_atoms distribution")
    b.legend(fontsize=8)

    fig.suptitle(
        f"Watermark applicability on real chatbot turns (Dolly-15k): "
        f"traffic-weighted {traffic_frac:.0%} addressable", y=0.99)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    print(f"figure saved -> {OUT_PNG}")

    # ------------------------------------------------------------------ json
    out = dict(
        dataset="databricks/databricks-dolly-15k",
        model=rb.OR_MODEL if MODEL is None else MODEL,
        per_cat_sample=PER_CAT, n_sampled=len(sample), n_parsed=len(parsed),
        n_unparsed=n_unparsed,
        balanced_applicable_fraction=float(balanced_frac),
        balanced_ci95=[float(lo), float(hi)],
        traffic_weighted_applicable_fraction=float(traffic_frac),
        median_est_atoms_applicable=med_atoms,
        natural_proportions=nat_prop,
        per_category={c: per_cat[c] for c in cats},
        est_atoms_hist_applicable=[int(a) for a in app_atoms],
        records=records,
        api_calls_uncached=rb._api_calls[0],
    )
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(f"json saved -> {OUT_JSON}")
    print(f"API calls this run (uncached): {rb._api_calls[0]}")
    return out


if __name__ == "__main__":
    main()

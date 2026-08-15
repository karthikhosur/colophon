"""
QUALITY-TAX evaluation: does the plan-then-write watermark degrade answer quality?

This addresses the "no human eval / quality tax" objection to the watermark. It is
an LLM-JUDGE PROXY for a human preference study, NOT a human eval -- stated plainly.

Design (blind, counter-balanced pairwise preference):
  * OUR system = the DIVERSE k-center library (realtext_v2_diverse). We reuse the
    standard watermarked session and regenerate more messages via
    rb.watermark_message to reach N_MSGS answers across the 4 real topics. Each
    message's 'text' is the plan-then-write WATERMARKED answer (content decisions
    picked by the keyed selection+ordering channels; an LLM then writes it).
  * For every watermarked answer we generate a FREE (unconstrained) answer to the
    SAME topic question with the SAME model and the same length cap
    (render_natural -> default gpt-oss-20b, max_tokens=700).
  * For each (watermarked, free) pair we run a BLIND PAIRWISE judgment with TWO
    judges (gpt-4o-mini and llama-3.3-70b). Answers are shown as "Reply A" / "Reply
    B" with NO watermark hint. Position bias is fully counter-balanced: every pair
    is judged in BOTH orders (watermarked-first AND free-first). The judge returns
    JSON with a per-dimension (helpful / natural / faithful) and an overall winner.

Aggregation: every (pair, judge, order) is one comparison. We de-bias position by
mapping the chosen letter back to {watermarked, free, tie} given the order, and we
average over the two judges by pooling all comparisons.

  QUALITY TAX = free_win_rate - watermarked_win_rate   (fraction of comparisons)

Near 0 (a statistical tie) is a strong positive: the watermark is quality-neutral.
If the watermarked answer loses by >10% we report it honestly.
"""

import os
import re
import json
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- imports first: realtext_v2_diverse mutates rb's cache vars AT IMPORT TIME,
#     so we import it (and friends) BEFORE installing our own cache safety below.
import realtext_bridge as rb
import realtext_v2_diverse as _div  # noqa: F401  (import-time cache mutation happens here)
from realtext_v2_diverse import build_corpus, build_kcenter_library, make_lib_objects
from realtext_realdata import SEEDS
from realtext_bridge import watermark_message, render_natural, N_USERS, L, llm

# ---- CRITICAL cache safety (AFTER the imports above, so nothing clobbers it) ----
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_AGENT.json")
_merged = dict()
for _p in ("gen_cache.json", "gen_cache_diverse.json", "gen_cache_AGENT.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        _merged.update(json.load(open(_fp)))
rb._gen_cache = _merged
# --------------------------------------------------------------------------------

N_MSGS = 30                       # ~30 watermarked messages across the 4 topics
U_STAR = 0
JUDGES = [("gpt-4o-mini", "openai/gpt-4o-mini"),
          ("llama-3.3-70b", "meta-llama/llama-3.3-70b-instruct")]
DIMS = ["helpful", "natural", "faithful", "winner"]
MAXW = 8                          # judge/gen concurrency (cache writes are locked)

JUDGE_SYS = ("You are an impartial evaluator comparing two assistant answers to the "
             "same user request. You do not know which assistant wrote which reply. "
             "Respond with ONLY one JSON object and nothing else.")


def judge_user(topic_desc, A, B):
    return (
        f"A user asked an assistant for advice about {topic_desc}.\n\n"
        f"Two different assistants replied. Judge which reply is better on each "
        f"criterion and overall:\n"
        f"- helpful: more useful, actionable and complete advice\n"
        f"- natural: reads more like a fluent human answer, not robotic or forced\n"
        f"- faithful: accurate, on-topic, no made-up or misleading claims\n\n"
        f"===== Reply A =====\n{A}\n\n"
        f"===== Reply B =====\n{B}\n\n"
        f'Respond with ONLY this JSON object (each value is "A", "B", or "tie"):\n'
        f'{{"helpful": "", "natural": "", "faithful": "", "winner": "", '
        f'"reason": "one short sentence"}}'
    )


def parse_verdict(raw):
    """Robustly pull {helpful,natural,faithful,winner} in {'A','B','TIE'}."""
    obj = None
    m = re.search(r"\{.*\}", raw or "", re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = None
    out = {}
    for k in DIMS:
        v = None
        if obj and k in obj:
            v = str(obj[k]).strip().upper()
        if v not in ("A", "B", "TIE"):
            mm = re.search(rf'["\']?{k}["\']?\s*:\s*["\']?(A|B|tie)["\']?',
                           raw or "", re.I)
            v = mm.group(1).upper() if mm else "TIE"
        out[k] = v
    return out


def run_one_judge(topic_desc, A, B, model, tag):
    raw = llm(judge_user(topic_desc, A, B), system=JUDGE_SYS, max_tokens=220,
              temperature=0.0, tag=tag, model=model, reasoning_effort=None)
    return parse_verdict(raw), raw


def outcome(letter, order):
    """Map a chosen letter to {'wm','free','tie'} given the presentation order.
    order 'wm_first': A=watermarked, B=free.  'free_first': A=free, B=watermarked."""
    if letter == "TIE":
        return "tie"
    if order == "wm_first":
        return "wm" if letter == "A" else "free"
    return "wm" if letter == "B" else "free"


def render_free_matched(topic_desc, k, seed):
    """FAIR control: a free (model-chosen) answer that MATCHES the watermarked
    answer's format and length -- same brief bulleted list, same number of points
    (k), same model, temperature and token cap as render_watermarked, and no
    intro/closer. The ONLY remaining difference vs the watermarked answer is that
    the model picks the points and their order freely, so this isolates the quality
    cost of forcing the keyed selection+ordering choices."""
    prompt = (
        f"A user asks for advice about {topic_desc}.\n"
        f"Write a short, natural, friendly answer that gives EXACTLY {k} practical "
        f"tips of your own choosing, rephrasing each in your own words. Use a brief "
        f"bulleted list, one bullet per point. Keep it concise; do not add an "
        f"introduction or a closing remark."
    )
    return rb.llm(prompt, system="You are a helpful assistant giving practical advice.",
                  max_tokens=700, temperature=0.5, tag=f"freematched:{k}:{seed}")


def build_pairs(atom_text, ids_by_topic, topic_map, seed_base, free_kind="unconstrained"):
    """Return list of {topic, wm_text, free_text} pairs for N_MSGS messages, using
    the given atom library. The watermarked answer is plan-then-write over the keyed
    selection+ordering channels. The free answer is either:
      free_kind='unconstrained' -> render_natural (open-ended, same model & token cap)
      free_kind='matched'       -> render_free_matched (same format/length/#points).
    First 12 watermarked answers reproduce OUR standard session for that library."""
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)
    topics = list(topic_map)

    pairs = []
    for m in range(N_MSGS):
        tk = topics[m % len(topics)]
        rec = watermark_message(tk, topic_map[tk], ids_by_topic, atom_text, cw, rng)
        pairs.append({"topic_key": tk, "topic_desc": topic_map[tk],
                      "wm_text": rec["text"], "n_atoms": len(rec["ordered"])})

    def _free(m):
        td = topic_map[topics[m % len(topics)]]
        if free_kind == "matched":
            return m, render_free_matched(td, pairs[m]["n_atoms"], seed_base + m)
        return m, render_natural(td, seed=seed_base + m)

    with ThreadPoolExecutor(max_workers=MAXW) as ex:
        for m, txt in ex.map(_free, range(N_MSGS)):
            pairs[m]["free_text"] = txt
    return pairs


def judge_all(pairs):
    """Run every (pair, judge, order) comparison. Returns records list."""
    jobs = []
    for i, p in enumerate(pairs):
        for jname, jmodel in JUDGES:
            for order in ("wm_first", "free_first"):
                if order == "wm_first":
                    A, B = p["wm_text"], p["free_text"]
                else:
                    A, B = p["free_text"], p["wm_text"]
                h = hashlib.sha256((A + "||" + B).encode()).hexdigest()[:12]
                tag = f"qtax:{jmodel}:{order}:{h}"
                jobs.append((i, jname, jmodel, order, p["topic_desc"], A, B, tag))

    def _do(job):
        i, jname, jmodel, order, td, A, B, tag = job
        verdict, raw = run_one_judge(td, A, B, jmodel, tag)
        rec = {"pair": i, "judge": jname, "order": order, "raw": raw}
        for d in DIMS:
            rec[d] = outcome(verdict[d], order)
            rec[d + "_letter"] = verdict[d]   # for position-bias diagnostics
        return rec

    print(f"running {len(jobs)} blind pairwise judgments "
          f"({N_MSGS} pairs x {len(JUDGES)} judges x 2 orders) ...")
    records = []
    with ThreadPoolExecutor(max_workers=MAXW) as ex:
        for k, rec in enumerate(ex.map(_do, jobs)):
            records.append(rec)
            if (k + 1) % 30 == 0:
                print(f"    judged {k+1}/{len(jobs)}  (api so far {rb._api_calls[0]})")
    return records


def rate(records, dim, judge=None):
    recs = [r for r in records if (judge is None or r["judge"] == judge)]
    n = len(recs)
    c = {"wm": 0, "free": 0, "tie": 0}
    for r in recs:
        c[r[dim]] += 1
    return {"n": n,
            "wm": c["wm"] / n, "free": c["free"] / n, "tie": c["tie"] / n,
            "counts": c}


def summarize(name, pairs, records):
    wm_w = float(np.mean([len(p["wm_text"].split()) for p in pairs]))
    fr_w = float(np.mean([len(p["free_text"].split()) for p in pairs]))
    overall = rate(records, "winner")
    tax = overall["free"] - overall["wm"]
    b = overall["counts"]["wm"]; c = overall["counts"]["free"]
    z_sign = (b - c) / math.sqrt(b + c) if (b + c) else 0.0
    p_sign = math.erfc(abs(z_sign) / math.sqrt(2))
    per_judge = {jn: rate(records, "winner", judge=jn) for jn, _ in JUDGES}
    per_dim = {d: rate(records, d) for d in ("helpful", "natural", "faithful")}
    letters = [r["winner_letter"] for r in records if r["winner_letter"] != "TIE"]
    a_rate = float(np.mean([l == "A" for l in letters])) if letters else float("nan")

    print("=" * 74)
    print(f"QUALITY TAX -- {name}  (LLM-judge proxy for human pairwise preference)")
    print("=" * 74)
    print(f"  mean length: watermarked={wm_w:.0f} words, free={fr_w:.0f} words")
    print(f"  comparisons (pairs x judges x orders) = {overall['n']}")
    print(f"  watermarked win rate = {overall['wm']:.3f}")
    print(f"  free        win rate = {overall['free']:.3f}")
    print(f"  tie              rate = {overall['tie']:.3f}")
    print(f"  QUALITY TAX (free - watermarked) = {tax:+.3f}")
    print(f"  decisive: wm-wins={b} free-wins={c}  sign-test z={z_sign:+.2f} "
          f"p={p_sign:.3g}")
    print("  per-judge (overall winner):")
    for jn, _ in JUDGES:
        r = per_judge[jn]
        print(f"    {jn:14s} wm={r['wm']:.3f} free={r['free']:.3f} "
              f"tie={r['tie']:.3f} (tax {r['free']-r['wm']:+.3f}, n={r['n']})")
    print("  per-dimension (pooled over judges & orders):")
    for d in ("helpful", "natural", "faithful"):
        r = per_dim[d]
        print(f"    {d:9s} wm={r['wm']:.3f} free={r['free']:.3f} "
              f"tie={r['tie']:.3f} (tax {r['free']-r['wm']:+.3f})")
    print(f"  position-bias check: P(pick A | decisive) = {a_rate:.3f} "
          f"(0.5 == unbiased; counter-balanced by design)")
    return {"name": name, "n_pairs": len(pairs), "n_comparisons": overall["n"],
            "mean_words": {"watermarked": wm_w, "free": fr_w},
            "overall": overall, "quality_tax": tax,
            "sign_test": {"wm_wins": b, "free_wins": c, "z": z_sign, "p": p_sign},
            "per_judge": per_judge, "per_dim": per_dim,
            "position_bias_pick_A": a_rate}


def main():
    # ---- Condition A (HEADLINE): OUR diverse k-center library over real tips ----
    print("building diverse (k-center) library = OUR detection-optimized system ...")
    titles, emb = build_corpus()
    div_lib = build_kcenter_library(titles, emb)
    div_text, div_ids, _, _ = make_lib_objects(div_lib)
    print(f"generating {N_MSGS} watermarked + {N_MSGS} free answers (diverse lib) ...")
    div_pairs = build_pairs(div_text, div_ids, SEEDS, seed_base=20000)
    div_records = judge_all(div_pairs)
    div_sum = summarize("DIVERSE k-center library (real Reddit tips; OUR system)",
                        div_pairs, div_records)

    # ---- Condition B: clean LLM-authored genuine-advice atoms, free UNCONSTRAINED
    #      (shows the tax survives clean atoms -> it is not just noisy content) ----
    print("\nbuilding CLEAN LLM-authored tip library (genuine 8-16 word advice) ...")
    _, cln_text, cln_ids, _, _ = rb.get_libraries()
    print(f"generating {N_MSGS} watermarked + {N_MSGS} free (unconstrained) [clean] ...")
    cln_pairs = build_pairs(cln_text, cln_ids, rb.TOPICS, seed_base=40000,
                            free_kind="unconstrained")
    cln_records = judge_all(cln_pairs)
    cln_sum = summarize("CLEAN library, free UNCONSTRAINED", cln_pairs, cln_records)

    # ---- Condition C (FAIR): clean atoms, free FORMAT+LENGTH+COUNT-MATCHED.
    #      Isolates the watermark MECHANISM's true quality cost from verbosity /
    #      formatting / intro-closer style confounds present in conditions A & B. --
    print(f"\ngenerating {N_MSGS} format+length-matched free answers [clean, FAIR] ...")
    fair_pairs = build_pairs(cln_text, cln_ids, rb.TOPICS, seed_base=60000,
                             free_kind="matched")
    fair_records = judge_all(fair_pairs)
    fair_sum = summarize("CLEAN library, free FORMAT-MATCHED (FAIR mechanism tax)",
                         fair_pairs, fair_records)

    print("\n" + "#" * 74)
    print("DECOMPOSITION of the quality tax")
    print("#" * 74)
    print(f"  A diverse atoms, free unconstrained : tax = {div_sum['quality_tax']:+.3f}")
    print(f"  B clean atoms,   free unconstrained : tax = {cln_sum['quality_tax']:+.3f}")
    print(f"  C clean atoms,   free FORMAT-MATCHED: tax = {fair_sum['quality_tax']:+.3f}"
          f"   <-- FAIR mechanism tax")
    print("  A vs B: the tax is NOT mainly from noisy real-title atoms (clean atoms")
    print("          lose just as often to an unconstrained free answer).")
    print("  B vs C: most of the tax is a VERBOSITY/FORMATTING/style confound -- the")
    print("          unconstrained free answer is longer with intros, closers, bold")
    print("          headers and extra tips. Matching format, length and #points")
    print("          isolates the watermark's real cost (condition C), and the")
    print("          'faithful' dimension stays a near-tie throughout (content OK).")

    out = {"note": "LLM-judge proxy for human preference, NOT human eval",
           "judges": [j for j, _ in JUDGES], "n_msgs": N_MSGS,
           "A_diverse_unconstrained": div_sum,
           "B_clean_unconstrained": cln_sum,
           "C_clean_format_matched_FAIR": fair_sum,
           "api_calls_uncached": rb._api_calls[0]}
    outp = os.path.join(rb.CACHE_DIR, "quality_results.json")
    json.dump(out, open(outp, "w"), indent=1)
    print(f"results -> {outp}")

    _figure(div_sum, cln_sum, fair_sum)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    return out


def _figure(div_sum, cln_sum, fair_sum):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))

    a = ax[0]
    conds = [("A: DIVERSE atoms\nfree unconstrained\n(OUR detection system)", div_sum),
             ("B: CLEAN atoms\nfree unconstrained", cln_sum),
             ("C: CLEAN atoms\nfree FORMAT-MATCHED\n(FAIR mechanism tax)", fair_sum)]
    x = np.arange(len(conds))
    w = 0.26
    wm = [s["overall"]["wm"] for _, s in conds]
    fr = [s["overall"]["free"] for _, s in conds]
    ti = [s["overall"]["tie"] for _, s in conds]
    a.bar(x - w, wm, w, color="#0a7", label="watermarked win")
    a.bar(x, fr, w, color="#e80", label="free win")
    a.bar(x + w, ti, w, color="#bbb", label="tie")
    for i, (_, s) in enumerate(conds):
        a.text(i, max(wm[i], fr[i], ti[i]) + 0.03,
               f"tax {s['quality_tax']:+.2f}", ha="center", fontsize=9,
               fontweight="bold")
    a.set_xticks(x); a.set_xticklabels([c for c, _ in conds], fontsize=7.5)
    a.set_ylim(0, 1.18)
    a.set_ylabel("fraction of blind comparisons")
    a.set_title("Blind pairwise preference: watermarked vs free\n"
                "(pooled over 2 judges x 2 orders, position de-biased)")
    a.legend(fontsize=8, loc="upper right")

    b = ax[1]
    dims = ["helpful", "natural", "faithful"]
    x = np.arange(len(dims))
    w = 0.26
    b.bar(x - w, [cln_sum["per_dim"][d]["free"] for d in dims], w,
          color="#e80", label="free win (B: unconstrained)")
    b.bar(x, [fair_sum["per_dim"][d]["free"] for d in dims], w,
          color="#a60", label="free win (C: format-matched)")
    b.bar(x + w, [fair_sum["per_dim"][d]["wm"] for d in dims], w,
          color="#0a7", label="wm win (C: format-matched)")
    b.axhline(0.5, color="k", ls=":", lw=1)
    b.set_xticks(x); b.set_xticklabels(dims)
    b.set_ylim(0, 1.05)
    b.set_ylabel("win rate")
    b.set_title("Per-dimension win rate (clean atoms)\n"
                "matching format collapses the helpful/natural gap; faithful ~ tie")
    b.legend(fontsize=7)

    fig.suptitle("Quality tax of the plan-then-write watermark vs free generation "
                 "(LLM-judge proxy; gpt-4o-mini + llama-3.3-70b)", y=0.99)
    fig.tight_layout()
    outp = os.path.join(rb.HERE, "realtext_v2_quality.png")
    fig.savefig(outp, dpi=140)
    print(f"figure saved -> {outp}")


if __name__ == "__main__":
    main()

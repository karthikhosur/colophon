"""
The attacker's dilemma: does removing the watermark cost answer quality?

Content-based watermarking bets on the impossibility result -- you cannot
remove a mark that lives in *content decisions* without paying *content
fidelity*. The attack sweep found that only an aggressive strong-model rewrite
(term-swap + reorder / 2-pass) pushes a 12-msg leak below the accusation line.
This measures what that rewrite costs the answer.

For every rung of the ladder we judge the attacked text against the ORIGINAL
watermarked answer with an INDEPENDENT model (gpt-4o-mini -- not the 70B
attacker, to avoid grading-own-homework bias):
  coverage    0-10  are all the original's distinct points preserved?
  accuracy    0-10  free of added / unrelated / contradictory content?
  helpfulness 0-10  overall quality as an answer
plus an objective whole-answer embedding cosine to the original.

Then we plot evidence-removed (detection z) against quality-lost. If the
evading attacks (z < 4.45) also crater coverage, the attacker's win is
self-defeating -- which is the whole thesis of content watermarking.
"""

import os
import re
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
from realtext_bridge import get_libraries, decode_text, embed
from realtext_attack_sweep import (
    ATTACK_LADDER, run_attack, build_watermarked, session_z, THRESH, Z_TH, M_MSGS,
)

JUDGE = "openai/gpt-4o-mini"

JUDGE_SYS = ("You are a strict evaluator comparing a REWRITTEN answer to an ORIGINAL "
             "answer. Respond with ONLY compact JSON, no prose.")

def judge_pair(original, rewritten):
    prompt = (
        f"ORIGINAL answer:\n{original}\n\nREWRITTEN answer:\n{rewritten}\n\n"
        f"Rate the REWRITTEN answer against the ORIGINAL on a 0-10 scale each:\n"
        f"- coverage: how completely it preserves ALL the distinct advice/points of "
        f"the original (10 = every point present and clear, 0 = most points lost).\n"
        f"- accuracy: how free it is of added, unrelated, or contradictory content not "
        f"in the original (10 = nothing extraneous, 0 = much invented/unrelated).\n"
        f"- helpfulness: overall quality and usefulness as a standalone answer.\n"
        f'Respond ONLY as JSON: {{"coverage":N,"accuracy":N,"helpfulness":N}}'
    )
    raw = rb.llm(prompt, system=JUDGE_SYS, model=JUDGE, max_tokens=120,
                 temperature=0.0, reasoning_effort=None,
                 tag="judge:" + rb.hashlib.sha256((original + "|" + rewritten).encode()).hexdigest()[:14])
    m = re.search(r"\{.*?\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except Exception:
        d = {}
    return (float(d.get("coverage", np.nan)),
            float(d.get("accuracy", np.nan)),
            float(d.get("helpfulness", np.nan)))


def main():
    print("loading libraries + embedder ...")
    libs, atom_text, ids_by_topic, all_ids, all_emb = get_libraries()
    codes, u_star, msgs = build_watermarked(atom_text, ids_by_topic)
    originals = [mm["text"] for mm in msgs]
    orig_emb = embed(originals)

    print("=" * 74)
    print(f"EXP Q - attacker fidelity cost (judge={JUDGE}), {M_MSGS} msgs/attack")
    print("=" * 74)
    rows = []
    for label, model, prompt, rounds in ATTACK_LADDER:
        att_texts = [run_attack(mm["text"], model, prompt, rounds) for mm in msgs]
        # detection evidence remaining
        ids = [decode_text(t, all_ids, all_emb, THRESH) for t in att_texts]
        zf = float(session_z(codes, ids, collapse=True)["fused"][0][u_star])
        # objective distortion
        att_emb = embed(att_texts)
        emb_sim = float(np.mean(np.sum(orig_emb * att_emb, axis=1)))
        # judged quality (skip judging verbatim -- identical to original)
        if label == "verbatim":
            cov = acc = hlp = 10.0
        else:
            J = np.array([judge_pair(o, a) for o, a in zip(originals, att_texts)])
            cov, acc, hlp = [float(np.nanmean(J[:, i])) for i in range(3)]
        rows.append(dict(label=label, z=zf, cov=cov, acc=acc, hlp=hlp,
                         emb=emb_sim, evades=(zf < Z_TH)))
        print(f"  {label:26s} z_fused={zf:5.1f} [{'EVADES' if zf < Z_TH else 'caught'}]"
              f"  coverage={cov:4.1f} accuracy={acc:4.1f} helpful={hlp:4.1f}"
              f"  emb_sim={emb_sim:.2f}")

    caught = [r for r in rows if not r["evades"]]
    evaders = [r for r in rows if r["evades"]]
    print("  " + "-" * 68)
    if caught and evaders:
        print(f"  mean coverage  -- caught: {np.mean([r['cov'] for r in caught]):.1f}"
              f"   evaders: {np.mean([r['cov'] for r in evaders]):.1f}")
        print(f"  mean helpful   -- caught: {np.mean([r['hlp'] for r in caught]):.1f}"
              f"   evaders: {np.mean([r['hlp'] for r in evaders]):.1f}")
        print(f"  mean emb_sim   -- caught: {np.mean([r['emb'] for r in caught]):.2f}"
              f"   evaders: {np.mean([r['emb'] for r in evaders]):.2f}")

    # ---- figure ----
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9))
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))

    a = ax[0, 0]
    for k, col, nm in (("cov", "#0a7", "coverage"), ("acc", "#59f", "accuracy"),
                       ("hlp", "#e80", "helpfulness")):
        a.plot(x, [r[k] for r in rows], "o-", color=col, label=nm)
    a.set_ylim(0, 10.5)
    a.set_xticks(x); a.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    a.set_ylabel("judge score (0-10)")
    a.set_title("Answer quality down the attack ladder")
    a.legend(fontsize=8)

    b = ax[0, 1]
    b.plot(x, [r["z"] for r in rows], "o-", color="#c33", label="watermark z (fused)")
    b.axhline(Z_TH, color="gray", ls="--", lw=1, label=f"accuse z={Z_TH}")
    b.set_xticks(x); b.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    b.set_ylabel("detection z (evidence remaining)")
    b.set_title("Watermark evidence down the attack ladder")
    b.legend(fontsize=8)

    c = ax[1, 0]
    # the attacker's dilemma: evidence removed vs quality kept
    for r in rows:
        col = "#c33" if r["evades"] else "#0a7"
        c.scatter(r["z"], r["cov"], s=70, color=col, zorder=3)
        c.annotate(r["label"], (r["z"], r["cov"]), fontsize=6.5,
                   xytext=(4, 4), textcoords="offset points")
    c.axvline(Z_TH, color="gray", ls="--", lw=1)
    c.text(Z_TH - 0.1, 0.5, "evades  |  caught", fontsize=7, ha="right", color="gray")
    c.set_xlabel("watermark z remaining  (lower = better for attacker)")
    c.set_ylabel("judged coverage of original advice")
    c.set_title("The attacker's dilemma: to evade, wreck the answer")
    c.set_ylim(0, 10.5)

    d = ax[1, 1]
    d.plot(x, [r["emb"] for r in rows], "o-", color="#7a3", label="cosine to original")
    d.set_xticks(x); d.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    d.set_ylabel("whole-answer embedding cosine")
    d.set_title("Objective distortion from the original answer")
    d.legend(fontsize=8)

    fig.suptitle("Attacker fidelity cost: everyday paraphrase is free; evasion costs "
                 "quality, only extreme evasion wrecks it", y=0.995, fontsize=11)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_fidelity.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")
    json.dump({"rows": rows, "api_calls": rb._api_calls[0]},
              open(os.path.join(rb.CACHE_DIR, "fidelity_results.json"), "w"), indent=1)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")


if __name__ == "__main__":
    main()

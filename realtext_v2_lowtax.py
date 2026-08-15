"""
Reducing the plan-then-write quality tax (the paper's biggest honest weakness).

The tax (~82% blind preference loss vs free generation) is not a format artifact --
it persists under a format/length/point-count-matched control -- so it comes from
the RIGIDITY of "cover exactly these points in exactly this order." We test whether
softer generation recovers quality while keeping enough keyed bias to detect, and
map the resulting quality<->detection trade-off (the reviewers' "near-equal vs
recognizable" tension, quantified).

Strategies, all selecting the SAME watermark atoms from a CLEAN library (so we
isolate generation rigidity from atom noise):
  S0 strict     : cover EXACTLY these points in EXACTLY this order (baseline tax).
  S1 soft       : cover these points, natural phrasing, order flexible, add
                  connective explanation -- be a great answer, not a checklist.
  S2 soft+aug   : weave these points in naturally, any order, and add 1-2 of your
                  own points if they improve the answer (closest to free).
For each: blind two-judge pairwise preference vs a FREE answer (the tax), plus atom
recall + guard-fused detection z (clean and under heavy paraphrase). Output: the
quality-tax vs detection-z frontier.
"""

import os, re, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
import ordering_channel as oc
import selection_channel as sc
from realtext_bridge import get_libraries, embed_with, POOL_N, POOL_K, L, N_USERS
from realtext_attack_sweep import run_attack, ATTACK_LADDER, Z_TH
from realtext_improve import decode_conf, detector_z

ATT_BY_LABEL = {a[0]: a for a in ATTACK_LADDER}

EMB = "BAAI/bge-base-en-v1.5"
JUDGES = ["openai/gpt-4o-mini", "meta-llama/llama-3.3-70b-instruct"]
M_MSGS = 24
U_STAR = 0
QUESTION = {
    "sleep":  "How can I sleep better and improve my sleep quality?",
    "energy": "How can I lower my household's electricity and energy bills?",
    "focus":  "How can I improve my focus and concentration while working?",
}
FORMAT = ("Keep it short: a few sentences or a brief bulleted list of a few points. ")


def guard_fuse(zo, no, zs, ns):
    if no and ns:
        ivw = (math.sqrt(no) * zo + math.sqrt(ns) * zs) / math.sqrt(no + ns)
        return np.maximum(np.maximum(ivw, zo), zs)
    return zo if no else zs


def guard_z(codes, session):
    ch = detector_z(codes, session, weighted=True)
    zo, no = ch["ordering"]; zs, ns = ch["selection"]
    return guard_fuse(zo, no, zs, ns)


def render(strategy, question, ordered_texts):
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(ordered_texts))
    bullets = "\n".join(f"- {t}" for t in ordered_texts)
    if strategy == "S0_strict":
        prompt = (f'A user asks: "{question}"\nWrite an answer covering EXACTLY the '
                  f'following points, in EXACTLY this order, rephrasing each in your own '
                  f'words. Do not add or drop any point. {FORMAT}\n\n{numbered}')
    elif strategy == "S1_soft":
        prompt = (f'A user asks: "{question}"\nWrite a genuinely helpful, natural answer. '
                  f'Make sure it covers these key points, integrated smoothly and phrased '
                  f'in whatever way reads best, in whatever order is most natural; you may '
                  f'add brief connective explanation. Be an excellent answer, not a '
                  f'checklist. {FORMAT}\n\nKey points to include:\n{bullets}')
    elif strategy == "S2_soft_aug":
        prompt = (f'A user asks: "{question}"\nWrite the best, most helpful answer you can. '
                  f'Weave in these key points naturally (your own phrasing, any order), and '
                  f'feel free to add one or two additional points of your own if they make '
                  f'the answer better. {FORMAT}\n\nKey points to include:\n{bullets}')
    return rb.llm(prompt, system="You are a helpful assistant.", max_tokens=700,
                  temperature=0.6, tag=f"lowtax:{strategy}:" +
                  rb.hashlib.sha256((question + numbered).encode()).hexdigest()[:12])


def free_answer(question, seed):
    return rb.llm(f'A user asks: "{question}"\nWrite the best, most helpful answer you can. '
                  f'{FORMAT}', system="You are a helpful assistant.", max_tokens=700,
                  temperature=0.7, tag=f"lowtax:free:{seed}")


def judge_pref(question, free_txt, wm_txt):
    """Return P(free preferred), P(wm preferred), P(tie) averaged over judges + both
    presentation orders (position-bias controlled)."""
    free_w = wm_w = tie = n = 0
    for judge in JUDGES:
        for order in (0, 1):
            a, b = (free_txt, wm_txt) if order == 0 else (wm_txt, free_txt)
            try:
                raw = rb.llm(
                    f'A user asked: "{question}"\n\nAnswer A:\n{a}\n\nAnswer B:\n{b}\n\n'
                    f'Which answer is more helpful, natural, and useful overall? '
                    f'Respond ONLY as JSON: {{"winner": "A" | "B" | "tie"}}.',
                    system="You are a strict, fair evaluator. Respond ONLY with JSON.",
                    model=judge, max_tokens=80, temperature=0.0, reasoning_effort=None,
                    tag=f"lowtaxjudge:{judge}:{order}:" +
                        rb.hashlib.sha256((a + "|" + b).encode()).hexdigest()[:12])
            except Exception:
                raw = ""
            m = re.search(r'"winner"\s*:\s*"(A|B|tie)"', raw)
            w = m.group(1) if m else "tie"
            free_is = "A" if order == 0 else "B"
            n += 1
            if w == "tie":
                tie += 1
            elif w == free_is:
                free_w += 1
            else:
                wm_w += 1
    return free_w / n, wm_w / n, tie / n


def main():
    print("loading clean library ...")
    libs, atom_text, ids_by_topic, all_ids, all_emb = get_libraries()
    lib_emb = embed_with(EMB, [atom_text[a] for a in all_ids])
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[U_STAR])
    rng = np.random.default_rng(7)
    topics = list(QUESTION)

    strategies = ["S0_strict", "S1_soft", "S2_soft_aug"]
    # generate
    msgs = []
    print(f"generating {M_MSGS} messages x ({len(strategies)} strategies + free) ...")
    for m in range(M_MSGS):
        tk = topics[m % len(topics)]
        q = QUESTION[tk]
        pool = list(rng.choice(ids_by_topic[tk], size=POOL_N, replace=False))
        chosen = sc.select_atoms(oc.KEY, pool, POOL_K, cw)
        ordered, _, _ = oc.encode_pairwise(oc.KEY, chosen, cw)
        texts = {s: render(s, q, [atom_text[a] for a in ordered]) for s in strategies}
        msgs.append(dict(topic=tk, q=q, ordered=ordered,
                         free=free_answer(q, m), texts=texts))
        if (m + 1) % 8 == 0:
            print(f"  {m+1}/{M_MSGS} (api {rb._api_calls[0]})")

    # detection threshold: null-calibrate on the free answers
    grid = np.round(np.arange(0.45, 0.86, 0.025), 3)
    null_sess = [[mm["free"] for mm in msgs]]
    th = float(grid[-1])
    for g in grid:
        z = detector_z(codes, [decode_conf(EMB, t, all_ids, lib_emb, g)
                               for t in null_sess[0]], weighted=False)["fused"][0]
        if float(z.std()) <= 1.12:
            th = float(g); break

    print("judging (blind pairwise vs free) + detecting per strategy ...")
    results = {}
    true_sets = [set(mm["ordered"]) for mm in msgs]
    for s in strategies:
        # quality tax
        fw = ww = tt = 0.0
        for mm in msgs:
            a, b, c = judge_pref(mm["q"], mm["free"], mm["texts"][s])
            fw += a; ww += b; tt += c
        fw, ww, tt = fw / M_MSGS, ww / M_MSGS, tt / M_MSGS
        # detection (clean)
        dec = [decode_conf(EMB, mm["texts"][s], all_ids, lib_emb, th) for mm in msgs]
        recall = float(np.mean([len({a for a, _ in d} & ts) / len(ts)
                                for d, ts in zip(dec, true_sets)]))
        zc = float(guard_z(codes, dec)[U_STAR])
        # detection under heavy paraphrase
        atk = [run_attack(mm["texts"][s], *ATT_BY_LABEL["heavy-70b"][1:]) for mm in msgs]
        deca = [decode_conf(EMB, t, all_ids, lib_emb, th) for t in atk]
        zh = float(guard_z(codes, deca)[U_STAR])
        results[s] = dict(free_win=fw, wm_win=ww, tie=tt, tax=fw - ww,
                          recall=recall, z_clean=zc, z_heavy=zh)
        print(f"  {s:12s} tax={fw-ww:+.2f} (free {fw:.2f}/wm {ww:.2f}/tie {tt:.2f})  "
              f"recall={recall:.2f}  z_clean={zc:.1f}  z_heavy={zh:.1f}  "
              f"[{'ACCUSE' if zc>Z_TH else '----'}]")

    # figure: tax vs detection trade-off
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
    a = ax[0]
    xs = [results[s]["tax"] for s in strategies]
    ys = [results[s]["z_clean"] for s in strategies]
    a.scatter(xs, ys, s=90, color="#0a7", zorder=3)
    for s, x, y in zip(strategies, xs, ys):
        a.annotate(s, (x, y), fontsize=8, xytext=(5, 4), textcoords="offset points")
    a.axhline(Z_TH, color="#c33", ls="--", lw=1, label="accuse z=4.45")
    a.set_xlabel("quality tax (free - watermarked preference)  \u2190 better")
    a.set_ylabel("detection z (clean)")
    a.set_title("Quality tax vs detection: the trade-off frontier")
    a.legend(fontsize=8)
    b = ax[1]
    x = np.arange(len(strategies)); w = 0.35
    b.bar(x - w/2, [results[s]["tax"] for s in strategies], w, color="#e80", label="quality tax")
    b.bar(x + w/2, [results[s]["z_clean"]/8 for s in strategies], w, color="#0a7",
          label="detection z / 8")
    b.set_xticks(x); b.set_xticklabels(strategies, fontsize=8)
    b.axhline(Z_TH/8, color="#c33", ls="--", lw=1)
    b.set_title("Tax and detection by strategy")
    b.legend(fontsize=8)
    fig.suptitle("Lower-quality-tax generation: recovering helpfulness while staying detectable",
                 y=0.99)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_v2_lowtax.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")
    json.dump({"threshold": th, "results": results, "api_calls": rb._api_calls[0]},
              open(os.path.join(rb.CACHE_DIR, "lowtax_results.json"), "w"), indent=1)
    print(f"API calls this run (uncached): {rb._api_calls[0]}")


if __name__ == "__main__":
    main()

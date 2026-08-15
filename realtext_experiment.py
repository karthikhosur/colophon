"""
Real-text validation of the ordering+selection watermark against a genuine
LLM paraphrase attack. Produces realtext_results.png and prints honest metrics.

Runs four leak conditions on a single watermarked user session:
  verbatim | light edit | heavy paraphrase | heavy paraphrase + reorder
plus an unwatermarked null. Measures (1) how well the canonicalizer recovers
atoms through each attack, and (2) whether the true user still separates from
99 synthetic innocents per channel and fused.
"""

import os
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
from realtext_bridge import (
    L, N_USERS, TOPICS, ATTACKS, get_libraries, watermark_message,
    render_natural, attack_text, decode_text, fidelity, channel_scores,
)

M_MSGS = 12
DEFAULT_THRESH = 0.55
THRESHES = [0.45, 0.50, 0.55, 0.60, 0.65]
CH_COLORS = {"ordering": "#c33", "selection": "#59f", "fused": "#0a7"}


def build_session(atom_text, ids_by_topic):
    """Watermarked session for the true user + an unwatermarked null session."""
    urng = np.random.default_rng(31)
    codes = urng.integers(0, 2, size=(N_USERS, L))
    u_star = 0
    cw = list(codes[u_star])
    rng = np.random.default_rng(7)
    topics = list(TOPICS)
    msgs = []
    for m in range(M_MSGS):
        tk = topics[m % len(topics)]
        rec = watermark_message(tk, TOPICS[tk], ids_by_topic, atom_text, cw, rng)
        msgs.append(rec)
        print(f"  gen msg {m+1}/{M_MSGS} [{tk}] "
              f"{len(rec['ordered'])} atoms -> {len(rec['text'])} chars")
    null_texts = []
    for m in range(M_MSGS):
        tk = topics[m % len(topics)]
        null_texts.append(render_natural(TOPICS[tk], seed=m))
    return codes, u_star, msgs, null_texts


def attacked_sessions(msgs):
    """text per attack mode per message (cached in the LLM layer)."""
    out = {}
    for mode in ATTACKS:
        out[mode] = []
        for i, mm in enumerate(msgs):
            out[mode].append(attack_text(mm["text"], mode))
        print(f"  attack '{mode}' done ({len(msgs)} msgs)")
    return out


def exp_fidelity(msgs, att, all_ids, all_emb):
    print("=" * 70)
    print("EXP M - canonicalizer fidelity vs match threshold")
    print("=" * 70)
    table = {}
    for mode in ("verbatim", "heavy", "heavy_reorder"):
        table[mode] = {}
        for th in THRESHES:
            recs, precs, taus = [], [], []
            for mm, text in zip(msgs, att[mode]):
                rec_ids = decode_text(text, all_ids, all_emb, th)
                r, p, tau = fidelity(mm["ordered"], rec_ids)
                recs.append(r); precs.append(p)
                if tau is not None:
                    taus.append(tau)
            table[mode][th] = (float(np.mean(recs)), float(np.mean(precs)),
                               float(np.mean(taus)) if taus else float("nan"))
        row = "  ".join(f"th{th}: R{table[mode][th][0]:.2f}/P{table[mode][th][1]:.2f}"
                        for th in THRESHES)
        print(f"  {mode:14s} {row}")
    return table


def exp_detection(codes, u_star, msgs, att, null_texts, all_ids, all_emb,
                  threshold=DEFAULT_THRESH):
    print("=" * 70)
    print(f"EXP N - detection survival (threshold={threshold}, {M_MSGS} msgs, "
          f"true user vs {N_USERS-1} innocents)")
    print("=" * 70)
    results = {}
    order_tau = {}
    for mode in ATTACKS:
        session_ids = [decode_text(t, all_ids, all_emb, threshold) for t in att[mode]]
        sc = channel_scores(codes, session_ids)
        taus = []
        for mm, ids in zip(msgs, session_ids):
            _, _, tau = fidelity(mm["ordered"], ids)
            if tau is not None:
                taus.append(tau)
        order_tau[mode] = float(np.mean(taus)) if taus else float("nan")
        row = {}
        for ch, (z, tot) in sc.items():
            zt = float(z[u_star])
            innocents = np.delete(z, u_star)
            row[ch] = (zt, float(innocents.max()), int(tot))
        results[mode] = row
        cells = "   ".join(
            f"{ch}: z*={row[ch][0]:5.1f} (innoc max {row[ch][1]:4.1f}, {row[ch][2]} votes)"
            for ch in ("ordering", "selection", "fused"))
        print(f"  {mode:14s} {cells}")
    # null: unwatermarked session scored under the true user's codeword
    null_ids = [decode_text(t, all_ids, all_emb, threshold) for t in null_texts]
    null_sc = channel_scores(codes, null_ids)
    print("  " + "-" * 66)
    ncells = "   ".join(
        f"{ch}: z*={float(null_sc[ch][0][u_star]):5.1f}"
        for ch in ("ordering", "selection", "fused"))
    print(f"  {'NULL (unwm)':14s} {ncells}   <- should sit near 0")
    results["_null"] = {ch: (float(null_sc[ch][0][u_star]),
                             float(np.delete(null_sc[ch][0], u_star).max()),
                             int(null_sc[ch][1])) for ch in null_sc}
    # fingerprint bars under heavy attack
    heavy_ids = [decode_text(t, all_ids, all_emb, threshold) for t in att["heavy"]]
    z_fused = channel_scores(codes, heavy_ids)["fused"][0]
    return results, order_tau, z_fused


def make_figure(fid_table, det_results, order_tau, z_fused, u_star):
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    # A: fidelity vs threshold
    a = ax[0, 0]
    for mode, style in (("verbatim", "o-"), ("heavy", "s-"), ("heavy_reorder", "^-")):
        R = [fid_table[mode][th][0] for th in THRESHES]
        P = [fid_table[mode][th][1] for th in THRESHES]
        a.plot(THRESHES, R, style, color="#0a7" if mode == "verbatim" else
               ("#e80" if mode == "heavy" else "#c33"), label=f"{mode} recall")
        a.plot(THRESHES, P, style, color="#0a7" if mode == "verbatim" else
               ("#e80" if mode == "heavy" else "#c33"), alpha=0.4)
    a.axvline(DEFAULT_THRESH, color="gray", ls=":", lw=1)
    a.set_xlabel("cosine match threshold")
    a.set_ylabel("recall (solid) / precision (faint)")
    a.set_title("Canonicalizer fidelity through paraphrase")
    a.legend(fontsize=7)

    # B: detection z per channel across attacks
    b = ax[0, 1]
    modes = ["verbatim", "light", "heavy", "heavy_reorder"]
    x = np.arange(len(modes))
    w = 0.26
    for i, ch in enumerate(("ordering", "selection", "fused")):
        vals = [det_results[m][ch][0] for m in modes]
        b.bar(x + (i - 1) * w, vals, w, color=CH_COLORS[ch], label=ch)
    innoc = max(max(det_results[m][ch][1] for ch in CH_COLORS) for m in modes)
    b.axhline(innoc, color="k", ls="--", lw=1, label="worst innocent")
    b.set_xticks(x); b.set_xticklabels(modes, rotation=15, ha="right", fontsize=8)
    b.set_ylabel("true-user detection z")
    b.set_title("Detection survival by attack")
    b.legend(fontsize=7)

    # C: order preservation (kendall tau) across attacks
    c = ax[1, 0]
    modes2 = ["verbatim", "light", "heavy", "heavy_reorder"]
    taus = [order_tau[m] for m in modes2]
    c.bar(range(len(modes2)), taus, color=["#0a7", "#7b7", "#e80", "#c33"])
    c.axhline(0, color="k", lw=1)
    c.set_xticks(range(len(modes2)))
    c.set_xticklabels(modes2, rotation=15, ha="right", fontsize=8)
    c.set_ylabel("order agreement (Kendall tau)")
    c.set_title("Ordering channel: order survives paraphrase but not reorder")

    # D: fingerprint under heavy attack
    d = ax[1, 1]
    order = np.argsort(z_fused)[::-1]
    ranks = z_fused[order]
    star_rank = int(np.where(order == u_star)[0][0])
    d.bar(range(len(ranks)), ranks, color="#bbb", width=1.0)
    d.bar([star_rank], [z_fused[u_star]], color="#0a7", width=1.0, label="true user")
    d.set_xlabel("users sorted by fused score")
    d.set_ylabel("fused detection z")
    d.set_title("Fingerprint: 100 users, heavy paraphrase")
    d.legend(fontsize=8)

    fig.suptitle("Real-text bridge: keyed watermark under a real LLM paraphrase attack",
                 y=0.995)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_results.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


def main():
    print("loading libraries + embedder ...")
    libs, atom_text, ids_by_topic, all_ids, all_emb = get_libraries()
    print(f"  {len(libs)} topics, {len(all_ids)} atoms total")
    print("building watermarked session (LLM plan-then-write) ...")
    codes, u_star, msgs, null_texts = build_session(atom_text, ids_by_topic)
    print("running paraphrase attacks ...")
    att = attacked_sessions(msgs)

    fid_table = exp_fidelity(msgs, att, all_ids, all_emb)
    det_results, order_tau, z_fused = exp_detection(
        codes, u_star, msgs, att, null_texts, all_ids, all_emb)

    make_figure(fid_table, det_results, order_tau, z_fused, u_star)
    json.dump({"fidelity": fid_table, "detection": det_results,
               "order_tau": order_tau, "api_calls": rb._api_calls[0]},
              open(os.path.join(rb.CACHE_DIR, "results.json"), "w"), indent=1)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")


if __name__ == "__main__":
    main()

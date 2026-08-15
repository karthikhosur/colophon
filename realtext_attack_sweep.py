"""
Harder-attacker sweep + calibrated detector for the real-text watermark.

Two things the first real-text run left open:

  (1) It survived ONE weak-ish attacker (gpt-oss-20b, which kept distinctive
      keywords). Here we escalate: aggressive term-swapping prompts, a strong
      70B attacker (llama-3.3-70b), multi-pass rewriting, reordering, and
      distractor injection -- to find where recall and detection actually break.

  (2) The exact null was inflated (std 1.87) because recurring atoms across a
      session are correlated votes. We bake in POSITION-COLLAPSE scoring (score
      each code position once -- the same fix the Tardos module used) and run a
      multi-session null calibration to confirm std->1 and no false accusations.

Detection uses collapsed z; accusation threshold z_th = 4.45
(~Phi^-1(1 - 1e-3 / (100 users * 2 channels))).
"""

import os
import math
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realtext_bridge as rb
import ordering_channel as oc
import selection_channel as sc
from realtext_bridge import (
    L, N_USERS, TOPICS, get_libraries, watermark_message, render_natural,
    decode_text, fidelity,
)

M_MSGS = 12
THRESH = 0.55
Z_TH = 4.45
WEAK = "openai/gpt-oss-20b:nitro"
STRONG = "meta-llama/llama-3.3-70b-instruct"

# ----------------------------------------------------------------------
# Escalating attack ladder (each returns final leaked text)
# ----------------------------------------------------------------------

P_HEAVY = ("Rewrite the text below completely in your own words, as a different "
           "assistant would. Preserve ALL information and the order of points. Do "
           "not add or drop points. Return only the rewritten text.\n\n")
P_AGGR = ("Rewrite the text below completely. Replace EVERY distinctive or technical "
          "term with different vocabulary or a plain-language description -- do not "
          "reuse the same key words. Vary sentence structure heavily; split some "
          "points into two sentences and merge others. Keep the underlying advice "
          "and its order. Do not add or drop any advice. Return only the rewritten "
          "text.\n\n")
P_AGGR_REORDER = ("Rewrite the text below completely. Replace EVERY distinctive term "
          "with different vocabulary or a plain-language description -- never reuse "
          "the same key words. Vary sentence structure heavily and PRESENT THE POINTS "
          "IN A DIFFERENT ORDER. Keep all the underlying advice; do not add or drop "
          "advice. Return only the rewritten text.\n\n")
P_INJECT = ("Rewrite the text below completely, replacing every distinctive term with "
          "different vocabulary, reordering the points, and MIXING IN two or three of "
          "your own additional unrelated tips. Return only the rewritten text.\n\n")

# (label, model, prompt, rounds)
ATTACK_LADDER = [
    ("verbatim",           None,   None,           0),
    ("heavy-20b",          WEAK,   P_HEAVY,        1),
    ("aggr-20b",           WEAK,   P_AGGR,         1),
    ("heavy-70b",          STRONG, P_HEAVY,        1),
    ("aggr-70b",           STRONG, P_AGGR,         1),
    ("aggr-70b+reorder",   STRONG, P_AGGR_REORDER, 1),
    ("aggr-70b x2",        STRONG, P_AGGR,         2),
    ("aggr-70b+reorder+inject", STRONG, P_INJECT,  1),
]

def run_attack(text, model, prompt, rounds):
    if not rounds or prompt is None:
        return text
    t = text
    for r in range(rounds):
        t = rb.llm(prompt + t, system="You are a rewriting engine.", model=model,
                   max_tokens=900, temperature=0.8,
                   tag=f"atk2:{model}:{r}:" + rb.hashlib.sha256(
                       (prompt + t).encode()).hexdigest()[:12])
    return t

# ----------------------------------------------------------------------
# Position-collapse scoring (restores the exact null on correlated votes)
# ----------------------------------------------------------------------

def collapsed_z(codes, BIT, VOTE):
    """Score each code position ONCE on its majority symbol -> decorrelated,
    so innocents are ~N(0,1) even when atoms/pairs recur across the session."""
    net = np.zeros(L)
    np.add.at(net, np.asarray(BIT, dtype=int), 2 * np.asarray(VOTE, dtype=int) - 1)
    J = np.where(net != 0)[0]
    n = len(J)
    if n == 0:
        return np.zeros(len(codes)), 0
    Y = (net[J] > 0).astype(int)
    s = (codes[:, J] == Y).sum(axis=1)
    return (s - n / 2) / math.sqrt(n / 4), n

def naive_z(codes, BIT, VOTE):
    tot = len(BIT)
    if tot == 0:
        return np.zeros(len(codes)), 0
    s = (codes[:, np.asarray(BIT, int)] == np.asarray(VOTE, int)).sum(axis=1)
    return (s - tot / 2) / math.sqrt(tot / 4), tot

def session_raw_votes(session_ids):
    B1, V1 = oc.session_votes(oc.KEY, session_ids, L)             # ordering
    b2, v2 = [], []
    for ids in session_ids:
        b, v = sc.selection_votes(oc.KEY, ids, L)
        b2.append(b); v2.append(v)
    B2 = np.concatenate(b2) if b2 else np.array([], int)
    V2 = np.concatenate(v2) if v2 else np.array([], int)
    return (B1, V1), (B2, V2)

def session_z(codes, session_ids, collapse=True):
    (B1, V1), (B2, V2) = session_raw_votes(session_ids)
    f = collapsed_z if collapse else naive_z
    zo, no = f(codes, B1, V1)
    zs, ns = f(codes, B2, V2)
    return {"ordering": (zo, no), "selection": (zs, ns),
            "fused": (np.maximum(zo, zs), no + ns)}

# ----------------------------------------------------------------------
# Sessions
# ----------------------------------------------------------------------

def build_watermarked(atom_text, ids_by_topic):
    codes = np.random.default_rng(31).integers(0, 2, size=(N_USERS, L))
    cw = list(codes[0])
    rng = np.random.default_rng(7)
    topics = list(TOPICS)
    msgs = []
    for m in range(M_MSGS):
        tk = topics[m % len(topics)]
        msgs.append(watermark_message(tk, TOPICS[tk], ids_by_topic, atom_text, cw, rng))
    return codes, 0, msgs

def null_sessions(k_sessions=10):
    topics = list(TOPICS)
    sessions = []
    for s in range(k_sessions):
        texts = [render_natural(TOPICS[topics[(s + m) % 3]], seed=5000 + s * 50 + m)
                 for m in range(M_MSGS)]
        sessions.append(texts)
    return sessions

# ----------------------------------------------------------------------
# EXP O - attack sweep
# ----------------------------------------------------------------------

def exp_attack_sweep(codes, u_star, msgs, all_ids, all_emb):
    print("=" * 74)
    print("EXP O - escalating attack sweep (recall + collapsed detection z)")
    print("=" * 74)
    rows = []
    for label, model, prompt, rounds in ATTACK_LADDER:
        att_texts = [run_attack(mm["text"], model, prompt, rounds) for mm in msgs]
        session_ids = [decode_text(t, all_ids, all_emb, THRESH) for t in att_texts]
        recalls, taus = [], []
        for mm, ids in zip(msgs, session_ids):
            r, p, tau = fidelity(mm["ordered"], ids)
            recalls.append(r)
            if tau is not None:
                taus.append(tau)
        z = session_z(codes, session_ids, collapse=True)
        zc = {ch: (float(z[ch][0][u_star]),
                   float(np.delete(z[ch][0], u_star).max()), int(z[ch][1]))
              for ch in z}
        rows.append((label, float(np.mean(recalls)),
                     float(np.mean(taus)) if taus else float("nan"), zc))
        acc = "ACCUSE" if zc["fused"][0] > Z_TH else "----  "
        print(f"  {label:26s} recall={np.mean(recalls):.2f} tau={(np.mean(taus) if taus else float('nan')):+.2f}"
              f"  z_ord={zc['ordering'][0]:5.1f} z_sel={zc['selection'][0]:5.1f}"
              f"  z_fused={zc['fused'][0]:5.1f} (innoc {zc['fused'][1]:4.1f}) [{acc}]")
    return rows

# ----------------------------------------------------------------------
# EXP P - multi-session null calibration, naive vs collapsed
# ----------------------------------------------------------------------

def exp_null_calibration(codes, all_ids, all_emb, k_sessions=10):
    print("=" * 74)
    print(f"EXP P - null calibration over {k_sessions} unwatermarked sessions")
    print("=" * 74)
    sessions = null_sessions(k_sessions)
    out = {}
    for collapse in (False, True):
        allz = {"ordering": [], "selection": [], "fused": []}
        maxz = {"ordering": [], "selection": [], "fused": []}
        for texts in sessions:
            ids = [decode_text(t, all_ids, all_emb, THRESH) for t in texts]
            z = session_z(codes, ids, collapse=collapse)
            for ch in allz:
                allz[ch].append(z[ch][0])
                maxz[ch].append(float(z[ch][0].max()))
        tag = "collapsed" if collapse else "naive"
        out[tag] = {}
        for ch in allz:
            arr = np.concatenate(allz[ch])
            fpr = np.mean(np.array(maxz[ch]) > Z_TH)
            out[tag][ch] = (float(arr.mean()), float(arr.std()),
                            float(np.max(maxz[ch])), float(fpr))
            print(f"  {tag:9s} {ch:9s}: mean={arr.mean():+.2f} std={arr.std():.2f}"
                  f"  max-z-over-users={np.max(maxz[ch]):4.1f}"
                  f"  FPR(>{Z_TH})={fpr:.2f}")
    return out

# ----------------------------------------------------------------------

def make_figure(rows, null_out, codes, u_star, msgs, all_ids, all_emb):
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9))
    labels = [r[0] for r in rows]
    x = np.arange(len(labels))

    a = ax[0, 0]
    a.plot(x, [r[1] for r in rows], "o-", color="#0a7", label="atom recall")
    a.set_ylim(0, 1.05)
    a.set_xticks(x); a.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    a.set_ylabel("mean atom recall")
    a.set_title("Canonicalizer recall down the attack ladder")
    a.legend(fontsize=8)

    b = ax[0, 1]
    for ch, col in (("ordering", "#c33"), ("selection", "#59f"), ("fused", "#0a7")):
        b.plot(x, [r[3][ch][0] for r in rows], "o-", color=col, label=f"z {ch}")
    b.plot(x, [r[3]["fused"][1] for r in rows], "k:", lw=1, label="worst innocent")
    b.axhline(Z_TH, color="gray", ls="--", lw=1, label=f"accuse z={Z_TH}")
    b.set_xticks(x); b.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    b.set_ylabel("collapsed detection z (true user)")
    b.set_title("Detection z down the attack ladder")
    b.legend(fontsize=7)

    c = ax[1, 0]
    # null histograms fused: naive vs collapsed
    sessions = null_sessions(10)
    zc_all, zn_all = [], []
    for texts in sessions:
        ids = [decode_text(t, all_ids, all_emb, THRESH) for t in texts]
        zn_all.append(session_z(codes, ids, collapse=False)["fused"][0])
        zc_all.append(session_z(codes, ids, collapse=True)["fused"][0])
    zn_all = np.concatenate(zn_all); zc_all = np.concatenate(zc_all)
    bins = np.linspace(-4, 6, 40)
    c.hist(zn_all, bins=bins, density=True, alpha=0.5, color="#c33",
           label=f"naive (std {zn_all.std():.2f})")
    c.hist(zc_all, bins=bins, density=True, alpha=0.6, color="#0a7",
           label=f"collapsed (std {zc_all.std():.2f})")
    xs = np.linspace(-4, 6, 200)
    c.plot(xs, np.exp(-xs**2/2)/math.sqrt(2*math.pi), "k-", lw=1.3, label="N(0,1)")
    c.axvline(Z_TH, color="gray", ls="--", lw=1)
    c.set_xlabel("innocent fused z (unwatermarked sessions)")
    c.set_title("Null calibration: collapse restores N(0,1)")
    c.legend(fontsize=7)

    d = ax[1, 1]
    # final-attack fingerprint (hardest attack) collapsed fused, all users
    label, model, prompt, rounds = ATTACK_LADDER[-1]
    att_texts = [run_attack(mm["text"], model, prompt, rounds) for mm in msgs]
    ids = [decode_text(t, all_ids, all_emb, THRESH) for t in att_texts]
    zf = session_z(codes, ids, collapse=True)["fused"][0]
    order = np.argsort(zf)[::-1]
    d.bar(range(len(zf)), zf[order], color="#bbb", width=1.0)
    star = int(np.where(order == u_star)[0][0])
    d.bar([star], [zf[u_star]], color="#0a7", width=1.0, label="true user")
    d.axhline(Z_TH, color="#c33", ls="--", lw=1, label=f"accuse z={Z_TH}")
    d.set_xlabel("users sorted by fused z")
    d.set_ylabel("collapsed fused z")
    d.set_title(f"Fingerprint under hardest attack ({label})")
    d.legend(fontsize=8)

    fig.suptitle("Harder-attacker sweep + calibrated detector (real text)", y=0.995)
    fig.tight_layout()
    out = os.path.join(rb.HERE, "realtext_attack_sweep.png")
    fig.savefig(out, dpi=140)
    print(f"figure saved -> {out}")


def main():
    print("loading libraries + embedder ...")
    libs, atom_text, ids_by_topic, all_ids, all_emb = get_libraries()
    codes, u_star, msgs = build_watermarked(atom_text, ids_by_topic)
    print(f"  watermarked session ready ({M_MSGS} msgs)")
    rows = exp_attack_sweep(codes, u_star, msgs, all_ids, all_emb)
    null_out = exp_null_calibration(codes, all_ids, all_emb)
    make_figure(rows, null_out, codes, u_star, msgs, all_ids, all_emb)
    json.dump({"sweep": [(r[0], r[1], r[2], r[3]) for r in rows], "null": null_out,
               "api_calls": rb._api_calls[0]},
              open(os.path.join(rb.CACHE_DIR, "sweep_results.json"), "w"), indent=1)
    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")


if __name__ == "__main__":
    main()

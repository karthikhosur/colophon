"""
End-to-end demo of the chatwatermark library against a real LLM.

Enrolls 100 users, generates a watermarked multi-message session for one of
them via plan-then-write (OpenRouter), heavy-paraphrases every message
(attack), then traces the leak back to the user -- and shows innocents and
unwatermarked text are not accused.
"""

import numpy as np
from chatwatermark import ChatWatermark
import realtext_bridge as rb   # only for its OpenRouter LLM client

SLEEP_ATOMS = [
    "Keep a consistent sleep schedule, even on weekends.",
    "Make your bedroom cool, dark, and quiet.",
    "Avoid screens for an hour before bed.",
    "Cut off caffeine after early afternoon.",
    "Get some daylight exposure early in the morning.",
    "Avoid large meals close to bedtime.",
    "Use blackout curtains to block outside light.",
    "Reserve the bed for sleep, not work or scrolling.",
    "Try a relaxing wind-down routine before bed.",
    "Keep naps short and early in the day.",
    "Limit alcohol, which fragments deep sleep.",
    "Exercise regularly, but not right before bed.",
    "Keep the bedroom temperature around 18 degrees Celsius.",
    "Write down worries earlier so they don't keep you up.",
    "Get out of bed if you can't sleep after 20 minutes.",
    "Avoid checking the clock during the night.",
    "Dim the household lights in the evening.",
    "Use a white-noise machine to mask disruptive sounds.",
    "Keep a regular wake-up time to anchor your rhythm.",
    "Reduce fluids in the last hour before sleep.",
    "Try slow breathing or light stretching to relax before bed.",
    "Keep pets off the bed if they disturb your sleep.",
    "Avoid nicotine, a stimulant, in the evening.",
    "Invest in a supportive mattress and comfortable pillows.",
    "Get sunlight in the afternoon to reinforce your body clock.",
    "Avoid heavy or spicy foods late at night.",
    "Keep a notepad by the bed to offload racing thoughts.",
    "Limit long lie-ins that shift your sleep rhythm.",
]

TOPIC = "how to sleep better and improve sleep quality"


def render_fn(ordered_texts):
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(ordered_texts))
    prompt = (f"A user asks about {TOPIC}. Write a short, natural, friendly answer "
              f"covering EXACTLY these points in EXACTLY this order, rephrasing each "
              f"in your own words, as a brief bulleted list. Do not add or drop "
              f"points.\n\n{numbered}")
    return rb.llm(prompt, system="You are a helpful assistant.", max_tokens=700,
                  temperature=0.5, tag="cwm_render:" + rb.hashlib.sha256(
                      numbered.encode()).hexdigest()[:12])


def heavy_paraphrase(text):
    return rb.llm("Rewrite the text below completely in your own words. Preserve all "
                  "information and the order of points. Return only the rewritten "
                  "text.\n\n" + text, system="You are a rewriting engine.",
                  max_tokens=800, temperature=0.7,
                  tag="cwm_atk:" + rb.hashlib.sha256(text.encode()).hexdigest()[:12])


def natural_answer(seed):
    return rb.llm(f"Give a short friendly answer with a few tips about {TOPIC}.",
                  system="You are a helpful assistant.", max_tokens=500,
                  temperature=0.9, tag=f"cwm_null:{seed}")


def main():
    wm = ChatWatermark(secret_key=b"owner-demo-key-v1", codeword_len=128,
                       n_users=100, embedder="BAAI/bge-base-en-v1.5",
                       code="random", seed=0)
    atom_ids = wm.add_atoms(SLEEP_ATOMS, namespace="sleep")
    print(f"registered {len(atom_ids)} atoms; match_threshold={wm.match_threshold}")

    TRUE_USER = 7
    rng = np.random.default_rng(123)
    n_msgs, k, pool_n = 10, 7, 16   # ample per-message surplus; universe >> session use

    print(f"\ngenerating {n_msgs} watermarked messages for user {TRUE_USER} ...")
    leaked = []
    for m in range(n_msgs):
        pool = list(rng.choice(atom_ids, size=pool_n, replace=False))
        text = wm.generate(TRUE_USER, pool, k, render_fn)
        leaked.append(heavy_paraphrase(text))       # attacker rewrites it
        print(f"  msg {m+1}: recovered atoms after attack -> "
              f"{len(wm.recover_atoms(leaked[-1]))}")

    print("\n--- ACCUSE (who leaked?) ---")
    res = wm.accuse(leaked)
    zo = res.channels["ordering"][0][res.top_user]
    zs = res.channels["selection"][0][res.top_user]
    print(f"  top suspect: user {res.top_user}  z_fused={res.z_fused:.1f} "
          f"(ordering {zo:.1f}, selection {zs:.1f})  "
          f"p={res.p_value:.1e}  accused={res.accused}")
    print(f"  top-5 by score: {[(u, round(z,1)) for u,z in res.ranked(5)]}")
    print(f"  -> correct: {res.top_user == TRUE_USER and res.accused}")
    print("  (ordering is the workhorse under heavy paraphrase; selection adds power "
          "when the atom\n   universe is large relative to a session's usage)")

    print("\n--- VERIFY (owner check) ---")
    d_true = wm.verify(leaked, TRUE_USER)
    d_wrong = wm.verify(leaked, 42)
    print(f"  user {TRUE_USER}: z={d_true.z_fused:.1f} (ord {d_true.z_ordering:.1f}, "
          f"sel {d_true.z_selection:.1f}) match={d_true.is_match}")
    print(f"  user 42 (innocent): z={d_wrong.z_fused:.1f} match={d_wrong.is_match}")

    print("\n--- NULL (unwatermarked text) ---")
    null_leak = [natural_answer(s) for s in range(n_msgs)]
    nres = wm.accuse(null_leak)
    print(f"  top suspect z_fused={nres.z_fused:.1f}  accused={nres.accused}"
          f"   <- should be False")

    print(f"\nAPI calls this run (uncached): {rb._api_calls[0]}")
    ok = (res.top_user == TRUE_USER and res.accused and d_true.is_match
          and not d_wrong.is_match and not nres.accused)
    print("\nDEMO RESULT:", "PASS ✓" if ok else "CHECK OUTPUT ✗")


if __name__ == "__main__":
    main()

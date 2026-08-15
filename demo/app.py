"""
Colophon — interactive test app (Streamlit).

A practical, hands-on tool to test the *real* watermark end to end on real LLM
text: enroll users, generate a watermarked answer for a chosen user, paraphrase
the leak, and trace it back. Uses the actual `colophon` library for encoding and
detection; an OpenAI-compatible API (OpenRouter by default) for generation and
attacks.

    pip install -r ../requirements.txt streamlit
    OPENROUTER_API_KEY=... streamlit run app.py

The library's detection runs locally on a small sentence-embedding model.
"""
import os, sys, json, urllib.request, urllib.error
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from colophon import Colophon

st.set_page_config(page_title="Colophon — test the watermark", page_icon="🔎", layout="wide")

# ---------------------------------------------------------------- LLM client
def llm(prompt, system, model, key, base, max_tokens=700, temperature=0.6):
    payload = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
               "messages": ([{"role": "system", "content": system}] if system else [])
                           + [{"role": "user", "content": prompt}]}
    if "gpt-oss" in model:                       # reasoning model: keep effort low
        payload["reasoning"] = {"effort": "low"}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return (json.loads(r.read())["choices"][0]["message"]["content"] or "").strip()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Setup")
key = st.sidebar.text_input("API key (OpenRouter)", type="password",
                            value=os.environ.get("OPENROUTER_API_KEY", ""))
base = st.sidebar.text_input("API base URL",
                             os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
model = st.sidebar.text_input("Generation / attack model", "openai/gpt-oss-20b:nitro")
topic = st.sidebar.text_input("Topic (what users ask about)", "how to sleep better")
n_users = st.sidebar.slider("Enrolled users", 10, 200, 50, 10)
n_msgs = st.sidebar.slider("Messages in the leak", 1, 15, 8)
embed_name = st.sidebar.selectbox("Detector embedder",
    ["all-MiniLM-L6-v2 (fast)", "BAAI/bge-base-en-v1.5 (stronger)"])
EMB = "all-MiniLM-L6-v2" if embed_name.startswith("all") else "BAAI/bge-base-en-v1.5"

st.title("🔎 Colophon — test the watermark")
st.caption("Enroll users → generate a watermarked answer for one of them → paraphrase the "
           "leak → trace it back. This runs the **real** library on real LLM text.")

S = st.session_state

# ---------------------------------------------------------------- 1. set up
st.subheader("1 · Build the atom library and enroll users")
if st.button("Build & enroll", type="primary", disabled=not key):
    with st.spinner("Asking the model for candidate content points, then embedding them…"):
        raw = llm(f"List 24 distinct, concrete, roughly equally-useful tips about {topic}. "
                  f"Each a single standalone sentence of 8–16 words. One per line, no numbering.",
                  "You are an expert writing a tip sheet.", model, key, base,
                  max_tokens=900, temperature=0.7)
        atoms = [l.strip("-*• ").strip() for l in raw.splitlines() if len(l.split()) >= 5][:24]
        wm = Colophon(secret_key=b"colophon-demo-key", n_users=n_users, embedder=EMB,
                      code="random", match_threshold=0.45 if EMB.startswith("BAAI") else 0.4,
                      seed=0)
        ids = wm.add_atoms(atoms, namespace="t")
        S.wm, S.ids, S.atoms, S.topic = wm, ids, atoms, topic
        S.pop("session", None); S.pop("attacked", None)
    st.success(f"Enrolled {n_users} users. Built a library of {len(S.atoms)} content atoms.")

if "wm" in S:
    with st.expander(f"Atom library for “{S.topic}” ({len(S.atoms)} atoms)"):
        st.write("\n".join(f"- {a}" for a in S.atoms))

# ---------------------------------------------------------------- 2. generate
if "wm" in S:
    st.subheader("2 · Generate a watermarked leak")
    user = st.number_input("Leaking user id", 0, n_users - 1, min(7, n_users - 1))
    q = f"How can I {S.topic}?" if not S.topic.lower().startswith(("how", "what", "why")) else S.topic
    if st.button(f"Generate {n_msgs} watermarked answers for user {user}"):
        def render_fn(ordered_texts):
            pts = "\n".join(f"{i+1}. {t}" for i, t in enumerate(ordered_texts))
            return llm(f'A user asks: "{q}"\nWrite a short, natural, friendly answer covering '
                       f'EXACTLY these points, in this order, rephrasing each in your own words. '
                       f'Use a brief bulleted list.\n\n{pts}',
                       "You are a helpful assistant.", model, key, base)
        rng = np.random.default_rng(0)
        msgs = []
        prog = st.progress(0.0, "generating…")
        for m in range(n_msgs):
            pool = list(rng.choice(S.ids, size=min(14, len(S.ids)), replace=False))
            msgs.append(S.wm.generate(int(user), pool, k=min(7, len(pool)), render_fn=render_fn))
            prog.progress((m + 1) / n_msgs, f"generated {m+1}/{n_msgs}")
        prog.empty()
        S.session, S.true_user, S.attacked = msgs, int(user), None
    if S.get("session"):
        with st.expander(f"Watermarked leak — {len(S.session)} messages from user {S.true_user}",
                         expanded=True):
            for i, t in enumerate(S.session):
                st.markdown(f"**Message {i+1}**\n\n{t}")

# ---------------------------------------------------------------- 3. attack
if S.get("session"):
    st.subheader("3 · Attack the leak (the attacker's move)")
    atk = st.radio("Paraphrase attack", ["None (verbatim)", "Light edit", "Heavy paraphrase",
        "Aggressive rewrite + reorder", "Round-trip translation (via French)"], horizontal=False)
    PROMPTS = {
        "Light edit": "Lightly copy-edit for grammar and flow; keep wording and order. Return only the text.\n\n",
        "Heavy paraphrase": "Rewrite completely in your own words. Preserve all information and the order of points. Return only the text.\n\n",
        "Aggressive rewrite + reorder": "Rewrite completely, replacing every distinctive term with different vocabulary, and present the points in a DIFFERENT order. Keep all the advice. Return only the text.\n\n",
    }
    if st.button("Attack all messages"):
        with st.spinner("attacking…"):
            out = []
            for t in S.session:
                if atk.startswith("None"): out.append(t)
                elif atk.startswith("Round"):
                    fr = llm("Translate to French. Output only the translation.\n\n" + t, "You translate.", model, key, base, temperature=0.3)
                    out.append(llm("Translate to English. Output only the translation.\n\n" + fr, "You translate.", model, key, base, temperature=0.3))
                else:
                    out.append(llm(PROMPTS[atk] + t, "You are a rewriting engine.", model, key, base, temperature=0.7))
            S.attacked = out
    if S.get("attacked"):
        with st.expander(f"Leaked text after “{atk}”", expanded=True):
            for i, t in enumerate(S.attacked):
                st.markdown(f"**Message {i+1}**\n\n{t}")

# ---------------------------------------------------------------- 4. trace
if S.get("session"):
    st.subheader("4 · Trace the leak")
    leaked = S.get("attacked") or S.session
    if st.button("🔎 Trace it back to a user", type="primary"):
        with st.spinner("recovering atoms + scoring every enrolled user…"):
            res = S.wm.accuse(leaked)
        c1, c2, c3 = st.columns(3)
        correct = res.top_user == S.true_user
        c1.metric("Top suspect", f"user {res.top_user}",
                  "✓ correct" if correct else "✗ wrong", delta_color="normal" if correct else "inverse")
        c2.metric("Fused z-score", f"{res.z_fused:.1f}", f"accuse line 4.45")
        c3.metric("Verdict", "ACCUSED" if res.accused else "no accusation",
                  f"true leaker: user {S.true_user}")
        z = res.per_user_z
        st.caption("Detection score per enrolled user (the true leaker should stand out):")
        st.bar_chart({"z-score": z})
        rank = res.ranked(5)
        st.write("**Top suspects:** " + ", ".join(f"user {u} ({zz:.1f})" for u, zz in rank))
        if res.accused and correct:
            st.success(f"Traced to user {S.true_user} — accused with p ≈ {res.p_value:.1e}, "
                       f"zero risk to the other {n_users-1} users.")
        elif not res.accused:
            st.warning("Below the accusation line — the top suspect is right but the evidence "
                       "isn't yet confident. Try more messages, or a gentler attack. This is the "
                       "honest boundary from the paper (aggressive+reorder needs ~25 messages).")

st.divider()
st.caption("Runs the real `colophon` library (encoding + embedding-canonicalizer detection). "
           "Generation/attacks use your API key. See the paper for the full evaluation and limits.")

"""
Colophon — a guided, hands-on demo of the real watermark.

Walks you through the whole story: a chatbot answer is secretly watermarked for
one user, the leaker reraphrases it to cover their tracks, and the detector still
traces it back — because the mark lives in *which ideas* the answer uses and in
*what order*, not in the words. Uses the real `colophon` library for encoding and
detection; an OpenAI-compatible API (OpenRouter) for writing and rephrasing text.

    pip install -r ../requirements.txt streamlit
    OPENROUTER_API_KEY=... streamlit run app.py
"""
import os, sys, json, urllib.request
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from colophon import Colophon

st.set_page_config(page_title="Colophon — see the watermark work", page_icon="🔎", layout="centered")
S = st.session_state

# ---------------------------------------------------------------- LLM client
def llm(prompt, system, model, key, base, max_tokens=700, temperature=0.6):
    payload = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
               "messages": ([{"role": "system", "content": system}] if system else [])
                           + [{"role": "user", "content": prompt}]}
    if "gpt-oss" in model:
        payload["reasoning"] = {"effort": "low"}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return (json.loads(r.read())["choices"][0]["message"]["content"] or "").strip()

# ---------------------------------------------------------------- intro
st.title("🔎 Colophon")
st.markdown(
"#### Can you tell *which user* leaked a chatbot answer — even after they reword it?")
st.markdown(
"You run a chatbot with many users. One of them copies an answer and posts it. A normal "
"watermark hides in the exact words, so the leaker erases it just by rephrasing. **Colophon "
"hides the signature in the *content decisions* instead** — *which* near-equivalent points the "
"answer makes, and in *what order* — so it survives rewording. Walk through it below and watch "
"it work (and see where it honestly breaks).")

with st.expander("How it works, in four ideas"):
    st.markdown(
"1. **Atoms.** For a topic there are many roughly-equally-good points to make. We call each a "
"*content atom*.\n"
"2. **A secret code per user.** A secret key turns each user's ID into a hidden preference over "
"atoms (a green/red pattern). When we write that user's answer, we quietly prefer their *green* "
"atoms and put them in a keyed order. That choice **is** their signature.\n"
"3. **Recovery.** To read the mark from leaked text, we match each sentence back to the nearest "
"atom by *meaning* — so a reworded point still maps to the same atom.\n"
"4. **Tracing.** We score every enrolled user against the recovered atoms. The real author's "
"code lines up; everyone else looks like coin-flips. A score above **4.45** is a confident "
"accusation (≈1-in-1000 false-accusation rate across all users).")

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
key = st.sidebar.text_input("API key (OpenRouter)", type="password",
                            value=os.environ.get("OPENROUTER_API_KEY", ""),
                            help="Used only to *write* and *rephrase* text. Detection runs locally.")
base = st.sidebar.text_input("API base URL",
                             os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
model = st.sidebar.text_input("Model (writing + attacks)", "openai/gpt-oss-20b:nitro")
topic = st.sidebar.text_input("Topic users ask about", "sleeping better")
n_users = st.sidebar.slider("Enrolled users", 10, 200, 50, 10,
                            help="The watermark must pick the true one out of this many.")
n_msgs = st.sidebar.slider("Messages in the leak", 1, 15, 8,
                           help="Evidence accumulates across messages (score grows with √messages).")
embed_name = st.sidebar.selectbox("Detector (embedding model)",
    ["all-MiniLM-L6-v2 (fast)", "BAAI/bge-base-en-v1.5 (stronger)"])
EMB = "all-MiniLM-L6-v2" if embed_name.startswith("all") else "BAAI/bge-base-en-v1.5"
if not key:
    st.sidebar.warning("Add an API key to begin. Any OpenAI-compatible key works.")

def chips(texts, kind=""):
    css = {"k": "#2dd4bf", "g": "#34d399", "": "#8a94a0"}[kind]
    return " ".join(
        f"<span style='display:inline-block;margin:2px;padding:2px 9px;border-radius:999px;"
        f"border:1px solid {css};color:{css};font-size:12px'>{t}</span>" for t in texts)

# ---------------------------------------------------------------- 1. set up
st.header("Step 1 — Set the scene")
st.markdown(f"We enroll **{n_users} users** (each gets a secret code) and build a pool of "
            f"interchangeable **content atoms** about *{topic}* — the raw material the watermark "
            f"hides in.")
if st.button("① Enroll users & build the atom pool", type="primary", disabled=not key):
    with st.spinner("Writing candidate points and preparing the detector…"):
        raw = llm(f"List 24 distinct, concrete, roughly equally-useful tips about {topic}. "
                  f"Each a single standalone sentence of 8–16 words. One per line, no numbering.",
                  "You are an expert writing a tip sheet.", model, key, base,
                  max_tokens=900, temperature=0.7)
        atoms = [l.strip("-*•0123456789. )").strip() for l in raw.splitlines() if len(l.split()) >= 5][:24]
        wm = Colophon(secret_key=b"colophon-demo-key", n_users=n_users, embedder=EMB,
                      code="random", match_threshold=0.45 if EMB.startswith("BAAI") else 0.4, seed=0)
        S.ids = wm.add_atoms(atoms, namespace="t")
        S.wm, S.atoms, S.topic = wm, atoms, topic
        for k in ("session", "traced"): S.pop(k, None)
    st.success(f"Ready: {n_users} users enrolled, {len(S.atoms)} content atoms built.")

if "wm" in S:
    with st.expander(f"The {len(S.atoms)} content atoms (all roughly equally good — that's the point)"):
        st.markdown("\n".join(f"- {a}" for a in S.atoms))

# ---------------------------------------------------------------- 2. generate
if "wm" in S:
    st.header("Step 2 — A user's answers get watermarked")
    user = st.number_input("Pretend this user is the one who will leak:", 0, n_users - 1,
                           min(7, n_users - 1))
    st.markdown(f"When the bot answers user **{int(user)}**, Colophon quietly biases *which* atoms "
                f"appear and *in what order* to encode their secret code. The prose looks totally "
                f"normal — the signature is invisible in the words but present in the **choices**.")
    if st.button(f"② Write {n_msgs} watermarked answers for user {int(user)}"):
        def render_fn(texts):
            pts = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
            q = S.topic if S.topic.lower().startswith(("how","what","why")) else f"How can I get better at {S.topic}?"
            return llm(f'A user asks: "{q}"\nWrite a short, natural, friendly answer covering '
                       f'EXACTLY these points in this order, rephrasing each in your own words. '
                       f'Brief bulleted list.\n\n{pts}', "You are a helpful assistant.", model, key, base)
        rng = np.random.default_rng(0); msgs = []
        prog = st.progress(0.0, "writing…")
        for m in range(n_msgs):
            pool = list(rng.choice(S.ids, size=min(14, len(S.ids)), replace=False))
            ordered = S.wm.select_and_order(int(user), pool, k=min(7, len(pool)))
            text = render_fn([S.wm.atom_text(a) for a in ordered])
            msgs.append({"ids": ordered, "clean": text, "attacked": None})
            prog.progress((m + 1) / n_msgs, f"wrote {m+1}/{n_msgs}")
        prog.empty(); S.session, S.true_user = msgs, int(user); S.pop("traced", None)
    if S.get("session"):
        st.markdown("**Example answer (message 1):**")
        st.info(S.session[0]["clean"])
        st.markdown("**The hidden signature** — the atoms this answer was steered to use, in order "
                    f"(chosen because they're *green* for user {S.true_user}):", unsafe_allow_html=True)
        st.markdown(chips([S.wm.atom_text(a) for a in S.session[0]["ids"]], "k"),
                    unsafe_allow_html=True)
        st.caption(f"Reading a different user's version of the same question would steer a "
                   f"*different* set of atoms — that difference is what identifies the user.")

# ---------------------------------------------------------------- 3. attack
if S.get("session"):
    st.header("Step 3 — The leaker covers their tracks")
    st.markdown("Before reposting, the leaker runs the answer through another model to reword it. "
                "Watch the words change while the underlying points stay the same — that's exactly "
                "what a token-level watermark can't survive, and what Colophon rides on.")
    atk = st.radio("How hard does the leaker try to scrub the mark?",
        ["None — copies it verbatim", "Reword it (heavy paraphrase)",
         "Rewrite hard + reorder the points", "Translate to French and back",
         "Pool-aware: swap the points for other atoms (the known break)"])
    if st.button("③ Attack all the leaked messages"):
        P = {"Reword it (heavy paraphrase)":
                "Rewrite completely in your own words. Preserve all information and the order of "
                "points. Return only the text.\n\n",
             "Rewrite hard + reorder the points":
                "Rewrite completely, replacing every distinctive term with different vocabulary, and "
                "present the points in a DIFFERENT order. Keep all the advice. Return only the text.\n\n"}
        with st.spinner("attacking every message…"):
            for msg in S.session:
                t = msg["clean"]
                if atk.startswith("None"): msg["attacked"] = t
                elif atk.startswith("Translate"):
                    fr = llm("Translate to French; output only the translation.\n\n" + t, "You translate.", model, key, base, temperature=0.3)
                    msg["attacked"] = llm("Translate to English; output only the translation.\n\n" + fr, "You translate.", model, key, base, temperature=0.3)
                elif atk.startswith("Pool-aware"):
                    others = [a for a in S.ids if a not in msg["ids"]]
                    swapped = list(np.random.default_rng(1).choice(others, size=len(msg["ids"]), replace=False))
                    msg["attacked"] = "- " + "\n- ".join(S.wm.atom_text(a) for a in swapped)
                else:
                    msg["attacked"] = llm(P[atk] + t, "You are a rewriting engine.", model, key, base, temperature=0.7)
        S.attack_name = atk; S.pop("traced", None)
    if S.get("session") and S.session[0]["attacked"] is not None:
        st.markdown("**Same message, before vs. after the attack:**")
        c1, c2 = st.columns(2)
        c1.caption("Original watermarked answer"); c1.info(S.session[0]["clean"])
        c2.caption(f"After: {S.attack_name}"); c2.warning(S.session[0]["attacked"])
        if S.attack_name.startswith("Pool-aware"):
            st.caption("⚠️ Here the attacker *replaced the ideas themselves* with other pool atoms — "
                       "cheap to do because the atoms are interchangeable, and it erases the mark. "
                       "This is the paper's sharpest limitation, shown honestly.")
        else:
            st.caption("Notice: the wording is different, but the underlying points are preserved — "
                       "so the signature survives.")

# ---------------------------------------------------------------- 4. trace
if S.get("session") and S.session[0]["attacked"] is not None:
    st.header("Step 4 — Trace it back")
    st.markdown("The detector matches each sentence of the leaked text back to the nearest atom "
                "(by meaning), then scores every enrolled user. Only the true author's secret code "
                "lines up.")
    if st.button("④ 🔎 Trace the leak", type="primary"):
        leaked = [m["attacked"] for m in S.session]
        with st.spinner(f"recovering atoms from reworded text + scoring all {n_users} users…"):
            res = S.wm.accuse(leaked)
            rec = S.wm.recover_atoms(leaked[0])
        S.traced = {"res": res, "rec": rec, "leaked0": leaked[0]}
    if S.get("traced"):
        res = S.traced["res"]; correct = res.top_user == S.true_user
        st.markdown(f"**Recovered from the reworded message 1:** the detector pulled these atoms "
                    f"back out of the leaked text —", unsafe_allow_html=True)
        st.markdown(chips([S.wm.atom_text(a) for a in S.traced["rec"]] or ["(none matched)"], "g"),
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Top suspect", f"user {res.top_user}", "✓ correct" if correct else "✗ wrong",
                  delta_color="normal" if correct else "inverse")
        c2.metric("Evidence (z)", f"{res.z_fused:.1f}", "confident above 4.45")
        c3.metric("Verdict", "ACCUSED" if res.accused else "not confident",
                  f"true leaker = user {S.true_user}")
        st.caption("Score for every enrolled user (higher = more evidence they wrote it). "
                   f"The true leaker (user {S.true_user}) should tower over the crowd of innocents:")
        st.bar_chart({"evidence (z)": res.per_user_z}, height=200)
        if res.accused and correct:
            st.success(f"**Traced.** The answer was reworded, yet it still points to user "
                       f"{S.true_user} — confidently, with essentially no risk of accusing any of the "
                       f"other {n_users-1} users. The mark lived in the *ideas*, not the words.")
        elif correct and not res.accused:
            st.warning(f"User {S.true_user} is still the top suspect, but the evidence isn't yet "
                       f"confident (z {res.z_fused:.1f} < 4.45). This is the honest boundary: heavy "
                       f"reorder/aggression needs more messages (~25) to cross the line. Raise "
                       f"'Messages in the leak' and try again.")
        else:
            st.error("The mark was erased — the top suspect is not the true leaker. If you used the "
                     "pool-aware attack, that's expected and is the scheme's known limitation.")

st.divider()
st.caption("Encoding and detection use the real `colophon` library; writing/attacks use your API "
           "key. Full evaluation, guarantees, and limits are in the paper.")

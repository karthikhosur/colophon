# Demos

Two ways to see Colophon, for two different purposes.

## `app.py` — the practical test tool (recommended)

A simple **Streamlit** app that runs the **real** library on **real LLM text**:
enroll users → generate a watermarked answer for a chosen user → paraphrase the
leak (or round-trip translate it) → trace it back. This is the one to use if you
want to actually test the algorithm.

```bash
pip install -r ../requirements.txt streamlit
export OPENROUTER_API_KEY=sk-or-...          # any OpenAI-compatible key works
streamlit run app.py
```

It uses:
- the actual `colophon` library for **encoding and detection** (the detector runs
  locally on a small sentence-embedding model — downloaded on first use);
- your API key only for **generation and the paraphrase attacks**.

Four steps in the UI: **1** build the atom library + enroll users, **2** generate
a watermarked leak for a user, **3** attack it, **4** trace it — with the per-user
detection scores and the accusation verdict. Change the topic, the number of
users/messages, the attack, and the detector embedder in the sidebar.

## `index.html` — the zero-setup concept visualizer

A self-contained browser page (no server, no key, no install) that **illustrates
how the mechanism works** on toy atoms — the keyed green/red map, selection vs.
ordering channels, and the pool-aware break. Good for understanding; not for
testing on real text (it's a cryptographically-simplified simulation).

Open `index.html` directly, or host it on **GitHub Pages**
(`https://<you>.github.io/colophon/demo/`).

---

Which to use: **`app.py` to test the algorithm; `index.html` to understand it.**
For the full evaluation and honest limits, see the [paper](../paper/main.pdf).

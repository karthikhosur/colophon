# Interactive Demo

A **self-contained, client-side** demonstration of the content-channel watermark.
No server, no build step, no API key — all the logic runs in the browser.

## Run it

- **Locally:** just open `index.html` in any modern browser.
  (Some browsers block `file://` for security; if so, serve it:
  `python -m http.server` in this folder, then visit `http://localhost:8000`.)
- **On the web:** enable **GitHub Pages** for this repo (Settings → Pages →
  deploy from `main` / `/demo`), and share the resulting URL.

## What it shows

You choose a leaking user; the demo generates their watermarked messages (which
near-equivalent atoms get selected, and in what order), applies an attack to the
leak, and runs the detector — visualising the whole traitor-tracing loop:

- **Keyed atom map** — the secret-key-dependent green/red assignment for the
  selected user, with the atoms chosen this session highlighted.
- **Leaked messages** — the atoms per message, as the detector sees them after
  the attack.
- **Detection** — per-user fused z-scores, the accusation line (z = 4.45), the
  top suspect, and the verdict.

Try the attacks to see the paper's findings live:

| Attack | What happens |
|---|---|
| None / Drop atoms | Traced decisively; more messages restore evidence. |
| **Reorder (shuffle)** | The ordering channel dies, but **selection is immune** and stays the top signal. |
| Paraphrase | Recognition weakens, but innocents are (almost) never accused. |
| **Pool-aware swap** | The mark is **erased at near-zero cost** — the scheme's sharpest limitation, demonstrated honestly. |

## Honesty note

This is an *illustrative, cryptographically-simplified* simulation: it uses a fast
string hash in place of HMAC and exact atom identities in place of the paper's
sentence-embedding canonicalizer on real LLM text. The qualitative behaviour —
exact-null detection, channel complementarity, √n message growth, and the
pool-aware break — matches the full system evaluated in the paper. For the real
thing, see [`../chatwatermark.py`](../chatwatermark.py) and the experiments.

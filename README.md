# Colophon

**A content-channel watermark for per-user traitor tracing in LLM chatbot text —
a signature that survives paraphrase.**

> *A colophon is the inscription that traditionally identifies who produced a
> text. This one is invisible, keyed to each user, and lives in the content
> choices an answer makes rather than its words.*

This repository is the code and data supplement for the paper
*Colophon: Per-User Traitor Tracing for Chatbot Text that Survives Paraphrase*
(Karthik Hosur, 2026). It contains an installable library
(the `colophon` package under `src/`), the full experiment suite behind every
figure in the paper, and the paper source and PDF.

> **▶ Try it:** `python examples/quickstart.py` runs the library end-to-end — enroll
> users, generate a watermarked answer, paraphrase the leak, and trace it back
> (needs an OpenRouter/OpenAI-compatible key in `.env`). Pure-simulation scripts
> (marked ⚙️ below) run with no key at all.

---

## What this is

A chatbot serves many users. When one leaks or misuses an answer, the operator
wants to know *which account* it came from, using a signal only they can read.
Token-level watermarks put that signal in exact word choices, so **paraphrasing
erases them** — the natural move for anyone redistributing chatbot output.

We instead embed a per-user signature in a response's **content decisions**:

- **Selection channel** — *which* of several near-equivalent content "atoms"
  (points, tips, examples) the answer includes. Immune to reordering.
- **Ordering channel** — the *order* of the chosen atoms, via a keyed pairwise code.

A pseudorandom, key-dependent "green/red" assignment biases these choices at
generation time (plan-then-write), and a sentence-embedding **canonicalizer**
recovers the atoms from paraphrased leaked text at detection time. The mark
survives rewording because it lives in *meaning*, not surface form.

The scheme admits an **exact, distribution-free null** (any text produced without
the key looks to the detector like fair coins), so false accusation is controlled
by construction. Collusion is handled with **Tardos fingerprinting codes**.

## Headline results (honest)

On **real human content** (Reddit *LifeProTips*), 12-message leak, with 95% CIs
from multi-seed resampling; accusation line z = 4.45:

| Attack | true-user z | accuse rate | outcome |
|---|---|---|---|
| Verbatim copy | 6.4 | 1.00 | **traced** |
| Heavy paraphrase (Llama-70B) | 6.3 | 1.00 | **traced** |
| Round-trip translation (EN→FR/DE→EN) | ~7.1 | — | **traced** |
| Moderately-aggressive rewrite | 5.0 | 0.83 | **traced** |
| Aggressive + reorder | 3.8 | 0.001 | needs ~25 msgs |
| Everything + injected distractors | 3.7 | 0.00 | needs ~25 msgs |
| **Pool-aware attacker** (reverse-engineers the atom pool) | **−0.8** | — | **evaded (sharpest limit)** |

- **Zero false accusations** in every run; family-wise error validated by
  simulation **up to 10⁶ users**.
- The content channel **strictly outperforms** a SemStamp-style semantic
  watermark and a token green-list on paraphrase robustness (retains 0.62–0.99 of
  its power vs. 0.24–0.49).
- Applies to **~57%** of instruction-style traffic (advice-shaped answers).
- Carries a real **generation-quality tax**, which we show is **partly reducible**
  by softer generation at no detection cost.
- **Not unremovable** — consistent with impossibility results, a maximally
  determined attacker evades a short leak; a *pool-aware* adversary defeats it
  cheaply. This is a forensic tracing layer with a measured frontier, not a
  guarantee.

## Quickstart (the library)

```bash
pip install -e .                 # library API — needs only numpy
# to run detection on real (paraphrased) text, or reproduce the experiments:
pip install -e ".[experiments]"  # + sentence-transformers, torch, matplotlib, datasets
```

```python
from colophon import Colophon

wm = Colophon(secret_key=b"owner-secret", n_users=100,
                   embedder="BAAI/bge-base-en-v1.5", code="tardos")

# 1. register a pool of near-equivalent content atoms (per topic)
tips = ["Keep a consistent sleep schedule.", "Make the bedroom cool and dark.",
        "Avoid screens before bed.", "Cut off caffeine after early afternoon.", ...]
atom_ids = wm.add_atoms(tips, namespace="sleep")

# 2. generate a watermarked answer for a user (you supply the LLM as render_fn)
text = wm.generate(user_id=7, candidate_atom_ids=atom_ids, k=6, render_fn=my_llm)

# 3. later: trace a leaked conversation back to the user
result = wm.accuse(leaked_texts)         # -> top_user, z, p, accused?
print(result.top_user, result.z_fused, result.accused)

# owner check for a specific user:
wm.verify(leaked_texts, user_id=7)       # -> is_match, z, ...
```

Key methods: `add_atoms`, `select_diverse` (k-center pools), `generate`,
`recover_atoms`, `accuse`, `verify`, `calibrate_threshold`. The detector uses
position-collapse scoring and adaptive guarded fusion (both derived in the paper),
with a K=3 Bonferroni threshold. See `examples/quickstart.py` for an end-to-end run.

## Repository layout

```
src/colophon/            The installable library  (pip install -e .)
├── watermark.py           Colophon: add_atoms / generate / accuse / verify
├── ordering.py            Ordering channel + exact-null tests
├── selection.py           Selection channel + surplus curve
├── tardos.py              Collusion-resistant Tardos codes
└── bridge.py              Real-text pipeline: LLM client, embedder, atom library

experiments/             One script per paper result (see the table below)
├── attacks.py            ┐ shared building blocks the other experiments import
├── pipeline.py           │  (the improved detector, attack ladder, real-data
├── real_data.py          │  loader, k-center pools) — also runnable on their own
└── diverse_pools.py      ┘
examples/quickstart.py   End-to-end library demo (needs an LLM via .env)
scripts/build_report.py  Renders docs/report.html from the committed figures
tests/                   Offline smoke tests (pytest) — no network, no model

paper/                   LaTeX source + compiled main.pdf (27 pp)
figures/                 All figures used in the paper (*.png)
results/                 Cached numeric results for every experiment (*.json)
docs/                    Supplementary rendered report
```

The library installs as the `colophon` package; experiments import it plus their
sibling helpers, so run them from the repo root (`python experiments/<name>.py`).

## Reproducing the experiments

```bash
pip install -e ".[experiments]"
cp .env.example .env                 # add your OpenRouter (or OpenAI-compatible) key
python experiments/survival.py       # first real-text survival (§6.1)
```

Scripts cache LLM responses under `realtext_cache/` (git-ignored), so reruns are
cheap. **Pure-simulation scripts (⚙️) need no API key.** Each writes a `*.png` to
the repo root and a `*_results.json` to the cache (curated snapshots are committed
under `figures/` and `results/`).

| Experiment | Produces | Paper |
|---|---|---|
| `survival.py` | first real-text survival | §6.1, Fig. 1 |
| `attacks.py` | attack ladder (shared) + break point + position-collapse null | §6.2–6.3 |
| `fidelity.py` | attacker's-dilemma (evasion vs. quality) | §6.5, Fig. 3 |
| `real_data.py` | real human tips (LifeProTips) — shared loader | §6.5 |
| `stacked_system.py` | stacked system + sequential closure | §6.4–6.5, Fig. 6 |
| `confidence_intervals.py` ⚙️ | multi-seed confidence intervals (Table 2) | §6.5 |
| `family_wise_error.py` ⚙️ | family-wise error to 10⁶ users | §6.6, Fig. 4 |
| `oracle_ablation.py` | oracle-recognizer ablation | §6.7, Fig. 5 |
| `round_trip_translation.py` | round-trip translation attack | §6.8 |
| `applicability.py` | ~57% addressable traffic | §6.9 |
| `baseline_semstamp.py` | SemStamp baseline (head-to-head) | §6.10 |
| `baseline_token_greenlist.py` | token green-list baseline (gpt2) | §6.10 |
| `quality_tax.py` | generation quality tax | §6.11 |
| `quality_tax_mitigation.py` | quality-tax mitigation | §6.11 |
| `collusion_injection.py` ⚙️ | collusion under injection | §6.12 |
| `multi_domain.py` | multi-domain + held-out attacker | §6.13 |
| `pool_confidentiality.py` | pool-confidentiality attack | §6.14 |
| `adaptive_leaker.py` | adaptive feedback leaker | §6.15 |
| `diverse_pools.py` | k-center distinct atom pools — shared | §6.4 |
| `guarded_fusion.py` | adaptive guarded fusion + repetition code | §6.4 |
| `stronger_recognizer.py` | bge-large / e5-large frontier | §6.4 |
| `cross_encoder.py` | cross-encoder match verification | §6.4 |

⚙️ = pure simulation, no API key required.

Three further exploratory scripts sit alongside these but are not tied to a paper
figure: `detector_calibration.py` (per-embedder confidence calibration),
`embedder_sweep.py` (canonicalizer strength sweep), and `sequential_closure.py`
(anytime-valid message-count closure on real data).

## The paper

`paper/main.pdf` (27 pages). Build from source:

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Theory (`paper/theory.tex`): the exact-null whitening theorem, the selection
surplus curve, position-collapse, adaptive guarded fusion, a Tardos bound under
the erasure/injection model, and a capacity theory for messages-to-catch. Every
formal statement is tagged **[PROVEN] / [SEMI-FORMAL] / [EMPIRICAL] / [OPEN]**.

## Limitations (from the paper)

- **Removable.** No text watermark resists a resourced paraphraser (impossibility
  results). We raise the cost; we do not eliminate it.
- **Pool-aware adversary** is the sharpest limit: the atom pool leaks in ~6
  queries, after which the mark is erased cheaply.
- **Content-dependent** (~57% of traffic); a real **human** evaluation of the
  quality tax (beyond our LLM-judge proxy) is future work; the collusion bound is
  proven under the erasure model but a tight coupling-adjusted bound is open.

## Citation

```bibtex
@article{hosur2026colophon,
  title  = {Colophon: Per-User Traitor Tracing for Chatbot Text that Survives
            Paraphrase},
  author = {Hosur, Karthik},
  year   = {2026}
}
```

## License

MIT — see [`LICENSE`](LICENSE).

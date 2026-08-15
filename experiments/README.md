# Experiments

One script per result in the paper. Each is self-contained and runnable from the
repo root after installing the package with the experiments extra:

```bash
pip install -e ".[experiments]"
cp .env.example .env                 # OpenRouter (or any OpenAI-compatible) key
python experiments/survival.py       # for example
```

Scripts import the `colophon` package plus a few **shared helpers that live here**
and are imported by the others (they are also runnable on their own):

| Helper | Role |
|---|---|
| `attacks.py` | the attack ladder (paraphrase / reorder / inject / RTT / pool-aware) + the break-point sweep |
| `pipeline.py` | the improved detector (confidence-weighted decode, position-collapse fusion) |
| `real_data.py` | the real human-text corpus (Reddit *LifeProTips*) loader |
| `diverse_pools.py` | k-center (farthest-point) distinct-atom pools |

LLM responses are cached under `realtext_cache/` (git-ignored), so reruns are
cheap. Pure-simulation scripts need no API key. Each writes its figure (`*.png`)
to the repo root and its numbers (`*_results.json`) to the cache; curated
snapshots are committed under `../figures/` and `../results/`.

**See the full experiment → paper-section table in the [top-level README](../README.md#reproducing-the-experiments).**

Three scripts here are exploratory and not tied to a paper figure:
`detector_calibration.py`, `embedder_sweep.py`, and `sequential_closure.py`.

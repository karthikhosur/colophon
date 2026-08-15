"""
Token-level green-list watermark baseline (Kirchenbauer-style) on a small LOCAL
model, to demonstrate the paraphrase-fragility contrast against OUR content channel.

Hosted APIs give no logit access, so the only way to run a real token watermark is
a local model we control. We use gpt2 (124M) on CPU with a custom LogitsProcessor:

  * at each decoding step, hash the PREVIOUS token id to seed an RNG,
  * split the vocab into a green list (fraction gamma) and a red list,
  * add a fixed bias delta to the green logits.

We generate ~40 watermarked continuations (~200 new tokens) from short neutral
prompts, plus ~40 unwatermarked (delta=0) continuations as the null. Detection is
the green-token fraction z:  z = (|green| - gamma*T) / sqrt(T*gamma*(1-gamma)).

Then we PARAPHRASE each watermarked generation with Llama-3.3-70B ("rewrite in
your own words"), re-tokenize the paraphrase, and recompute z with the SAME hash.
The token green-list z collapses toward the null (retained power near chance),
whereas OUR content channel keeps most of its power (heavy-70b z=6.8 vs verbatim
7.3). gpt2 text quality is deliberately low -- the point is watermark robustness,
not fluency.
"""

import os
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

# ---- CACHE SAFETY: read shared caches, write only to an AGENT-private file ----
import colophon.bridge as rb
rb._gen_cache_path = os.path.join(rb.CACHE_DIR, "gen_cache_AGENT.json")
_seed = dict()
for _p in ("gen_cache.json", "gen_cache_diverse.json"):
    _fp = os.path.join(rb.CACHE_DIR, _p)
    if os.path.exists(_fp):
        _seed.update(json.load(open(_fp)))
if os.path.exists(rb._gen_cache_path):
    _seed.update(json.load(open(rb._gen_cache_path)))
rb._gen_cache = _seed

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_NAME   = "gpt2"                 # local, real logit control (124M, CPU)
GAMMA        = 0.25                   # green-list fraction
DELTA        = 2.0                    # green-logit bias
HASH_KEY     = 15485863              # large prime for the PRF over prev-token id
N_PROMPTS    = 40
NEW_TOKENS   = 200
BATCH_SIZE   = 8
GEN_TEMP     = 1.0
GEN_TOPK     = 50
PARA_MODEL   = "meta-llama/llama-3.3-70b-instruct"
RESULTS_JSON = os.path.join(rb.CACHE_DIR, "tokenwm_results.json")
FIG_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "baseline_token_greenlist.png")

# 40 short neutral prompts (generic, non-topical openers)
PROMPTS = [
    "The weather this morning was", "In the small town near the river",
    "She opened the door and", "On the way to the store I",
    "The old library on Main Street", "After a long day at work",
    "The recipe called for a", "During the summer of that year",
    "He picked up the phone and", "At the edge of the forest",
    "The train pulled into the station", "When the meeting finally ended",
    "A cup of coffee sat on", "The children ran across the",
    "It was late in the evening when", "The garden behind the house",
    "My grandmother used to say", "The report on the desk showed",
    "Every year in the spring", "The road stretched out ahead",
    "Inside the crowded cafe", "The letter arrived on a",
    "The mountain trail was steep and", "As the sun began to set",
    "The new employee arrived early and", "There was a quiet hum from",
    "The museum was closing soon so", "A gentle breeze moved through the",
    "The team gathered around the table", "By the time we reached the coast",
    "The bakery on the corner smelled", "He wrote a few lines in his",
    "The city looked different at night", "Under the bright kitchen lights",
    "The dog waited patiently by the", "On the first day of the trip",
    "The clock on the wall read", "They walked along the shoreline while",
    "A single lamp lit the room as", "The morning market was already",
]


# ---------------------------------------------------------------------------
# Green-list hashing (shared by generation AND detection)
# ---------------------------------------------------------------------------
def green_ids(prev_id, vocab_size, gamma=GAMMA, hash_key=HASH_KEY):
    """Deterministic green-token id set seeded by the previous token id."""
    g = torch.Generator()
    g.manual_seed((int(prev_id) * hash_key) % (2 ** 63 - 1))
    perm = torch.randperm(vocab_size, generator=g)
    n_green = int(round(gamma * vocab_size))
    return perm[:n_green]


_green_cache = {}
def green_set(prev_id, vocab_size):
    key = int(prev_id)
    s = _green_cache.get(key)
    if s is None:
        s = frozenset(green_ids(key, vocab_size).tolist())
        _green_cache[key] = s
    return s


class GreenListLogitsProcessor(LogitsProcessor):
    """Kirchenbauer soft watermark: +delta on the green list, per row, per step."""
    def __init__(self, vocab_size, gamma=GAMMA, delta=DELTA):
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.delta = delta

    def __call__(self, input_ids, scores):
        if self.delta == 0.0:
            return scores
        for b in range(input_ids.shape[0]):
            prev = int(input_ids[b, -1].item())
            green = green_ids(prev, self.vocab_size, self.gamma)
            scores[b, green] += self.delta
        return scores


# ---------------------------------------------------------------------------
# Detection: green-token fraction z over a token id sequence
# ---------------------------------------------------------------------------
def detect_z(token_ids, vocab_size, start=1):
    """Score positions [start, len). prev = token_ids[i-1]. Returns (z, green, T)."""
    green = 0
    T = 0
    for i in range(start, len(token_ids)):
        gs = green_set(token_ids[i - 1], vocab_size)
        T += 1
        if int(token_ids[i]) in gs:
            green += 1
    if T == 0:
        return 0.0, 0, 0
    z = (green - GAMMA * T) / math.sqrt(T * GAMMA * (1.0 - GAMMA))
    return z, green, T


# ---------------------------------------------------------------------------
# Generation (batched)
# ---------------------------------------------------------------------------
def generate_batched(model, tok, prompts, watermarked, vocab_size, seed0=1234):
    device = "cpu"
    proc = LogitsProcessorList(
        [GreenListLogitsProcessor(vocab_size, GAMMA, DELTA if watermarked else 0.0)]
    )
    out = []  # each: dict(full_ids, prompt_len, cont_text)
    for s in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[s:s + BATCH_SIZE]
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        torch.manual_seed(seed0 + s + (0 if watermarked else 100000))
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=GEN_TEMP,
                top_k=GEN_TOPK,
                max_new_tokens=NEW_TOKENS,
                min_new_tokens=NEW_TOKENS,
                logits_processor=proc,
                pad_token_id=tok.eos_token_id,
            )
        # left padding => real prompt tokens sit at the right; the model output rows
        # are [pad ... prompt cont]. Recover prompt_len per row from attention mask.
        attn = enc["attention_mask"]
        in_len = enc["input_ids"].shape[1]
        for r in range(gen.shape[0]):
            n_real_prompt = int(attn[r].sum().item())
            full = gen[r].tolist()
            # strip left pad from the front so index math is clean
            full = full[in_len - n_real_prompt:]
            prompt_len = n_real_prompt
            cont_ids = full[prompt_len:]
            cont_text = tok.decode(cont_ids, skip_special_tokens=True)
            out.append({"full_ids": full, "prompt_len": prompt_len,
                        "cont_text": cont_text})
        print(f"  {'wm' if watermarked else 'null'} generated "
              f"{min(s + BATCH_SIZE, len(prompts))}/{len(prompts)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# AUC (Mann-Whitney, ties count 0.5)
# ---------------------------------------------------------------------------
def auc(pos, neg):
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    c = 0.0
    for p in pos:
        c += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(c / (len(pos) * len(neg)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Loading {MODEL_NAME} on CPU ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    vocab_size = model.config.vocab_size
    print(f"vocab_size={vocab_size}", flush=True)

    prompts = PROMPTS[:N_PROMPTS]

    print("Generating watermarked continuations (delta=2.0) ...", flush=True)
    wm = generate_batched(model, tok, prompts, True, vocab_size)
    print("Generating null continuations (delta=0) ...", flush=True)
    nl = generate_batched(model, tok, prompts, False, vocab_size)

    # --- detect on the model's own generated tokens (prompt-seeded first token) ---
    z_wm, z_nl = [], []
    for d in wm:
        z, g, T = detect_z(d["full_ids"], vocab_size, start=d["prompt_len"])
        z_wm.append(z)
    for d in nl:
        z, g, T = detect_z(d["full_ids"], vocab_size, start=d["prompt_len"])
        z_nl.append(z)
    z_wm = np.array(z_wm); z_nl = np.array(z_nl)

    # --- paraphrase each watermarked generation with Llama-70B, re-detect ---
    print(f"Paraphrasing {len(wm)} watermarked texts with {PARA_MODEL} ...",
          flush=True)
    z_pp = []
    pp_lens = []
    for i, d in enumerate(wm):
        src = d["cont_text"].strip()
        para = rb.llm(
            "Rewrite the following passage in your own words. Preserve the meaning "
            "and approximate length. Return only the rewritten text, with no "
            "preamble or quotation marks.\n\n" + src,
            system="You are a rewriting engine.",
            max_tokens=400, temperature=0.7, tag=f"tokenwm-para:{i}",
            model=PARA_MODEL,
        )
        ids = tok(para, add_special_tokens=False)["input_ids"]
        pp_lens.append(len(ids))
        z, g, T = detect_z(ids, vocab_size, start=1)  # self-seeded, text-only
        z_pp.append(z)
        if (i + 1) % 10 == 0:
            print(f"  paraphrased {i + 1}/{len(wm)}", flush=True)
    z_pp = np.array(z_pp)

    # --- metrics ---
    auc_clean = auc(z_wm, z_nl)
    auc_pp = auc(z_pp, z_nl)
    retained = (float(z_pp.mean()) / float(z_wm.mean())) if z_wm.mean() else float("nan")

    res = {
        "model": MODEL_NAME, "gamma": GAMMA, "delta": DELTA,
        "n_prompts": N_PROMPTS, "new_tokens": NEW_TOKENS,
        "clean_wm_z_mean": float(z_wm.mean()), "clean_wm_z_std": float(z_wm.std()),
        "null_z_mean": float(z_nl.mean()), "null_z_std": float(z_nl.std()),
        "postpara_wm_z_mean": float(z_pp.mean()), "postpara_wm_z_std": float(z_pp.std()),
        "auc_clean": auc_clean, "auc_postpara": auc_pp,
        "retained_power_frac": retained,
        "postpara_median_tokens": float(np.median(pp_lens)),
        "z_wm": z_wm.tolist(), "z_nl": z_nl.tolist(), "z_pp": z_pp.tolist(),
    }
    json.dump(res, open(RESULTS_JSON, "w"), indent=1)

    print("\n==== TOKEN GREEN-LIST WATERMARK (gpt2, CPU) ====")
    print(f"clean watermarked z:  mean={z_wm.mean():.2f}  std={z_wm.std():.2f}")
    print(f"null z:               mean={z_nl.mean():.2f}  std={z_nl.std():.2f}")
    print(f"post-paraphrase z:    mean={z_pp.mean():.2f}  std={z_pp.std():.2f}")
    print(f"AUC clean:            {auc_clean:.3f}")
    print(f"AUC post-paraphrase:  {auc_pp:.3f}")
    print(f"retained power frac:  {retained:.3f}")

    # --- figure ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(min(z_nl.min(), z_pp.min()) - 1,
                       max(z_wm.max(), 1) + 1, 30)
    ax[0].hist(z_nl, bins=bins, alpha=0.6, label=f"null (mean {z_nl.mean():.1f})",
               color="#888")
    ax[0].hist(z_pp, bins=bins, alpha=0.6,
               label=f"post-paraphrase (mean {z_pp.mean():.1f})", color="#d1495b")
    ax[0].hist(z_wm, bins=bins, alpha=0.6,
               label=f"clean wm (mean {z_wm.mean():.1f})", color="#2e8540")
    ax[0].axvline(4.45, ls="--", c="k", lw=1, label="z=4.45 thr")
    ax[0].set_xlabel("green-token fraction z"); ax[0].set_ylabel("count")
    ax[0].set_title("Token green-list z: clean vs null vs paraphrased")
    ax[0].legend(fontsize=8)

    labels = ["clean\nwm", "post-\nparaphrase", "null"]
    means = [z_wm.mean(), z_pp.mean(), z_nl.mean()]
    errs = [z_wm.std(), z_pp.std(), z_nl.std()]
    ax[1].bar(labels, means, yerr=errs, capsize=4,
              color=["#2e8540", "#d1495b", "#888"])
    ax[1].axhline(4.45, ls="--", c="k", lw=1)
    ax[1].set_ylabel("mean z")
    ax[1].set_title(f"AUC clean={auc_clean:.2f}  AUC paraphrase={auc_pp:.2f}\n"
                    f"(OUR channel: verbatim 7.3 -> heavy-70b 6.8)")
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=110)
    print(f"\nsaved {FIG_PATH}")
    print(f"saved {RESULTS_JSON}")
    return res


if __name__ == "__main__":
    main()

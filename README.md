# SAKI-RL

**Paper:** [arXiv:2612.28051](https://arxiv.org/abs/2612.28051) · **Project page:** https://soyo0115.github.io/SAKI-RL/

**Kernel-independent sampling-time alignment for aggressive RL rollouts.** SAKI-RL separates rollout computation from the training data distribution: a fast proposer (smaller model, lower precision, or stale weights) suggests candidate tokens while a target verifier accepts or resamples them in a parallel causal pass during generation.

> In three-seed full-parameter Qwen2.5-7B GRPO on H800, shrinking the proposer from 1.5B (**26.4%** standalone pass) to 0.5B (**10.2%**) lowers proposal token retention by only **2.90 pp** (**82.25%** to **79.35%**), while SAKI-RL moves reward-group composition closer to direct 7B sampling than TIS-2 across all six seed-proposer pairs. Over 16 fixed update opportunities, the 0.5B proposer cuts training time by **31.2%** relative to direct 7B sampling.

SAKI-RL splits each candidate's integer ticket (`U = JD + S`) to form a sparse conditional proposal `Q_S` without altering the drawn token. Integer accept-or-resample coupling with `Q_S` recovers the verifier's exact finite distribution `P_v` (such as `CDF53` or two-level integer `CDF40`). SAKI-RL and direct sampling share the exact same GRPO objective with unit token weights (`omega = 1`): proposal probabilities enter verification but never weight the policy gradient.

## Selected results

### Distribution alignment (Qwen2.5-1.5B)

- Holding a fixed vLLM INT4 proposer constant (`17.5%` standalone pass) and switching only the BF16 verifier backend from `HF eager` to `HF SDPA` shifts SAKI-RL pass rate from `24.0%` to `44.8%` (**+20.8 pp**), matching direct BF16 (**+20.6 pp**, `22.9%` to `43.5%`).
- Standard `HF SDPA` and paged `FA3` verifiers stay within **0.4%–0.8%** next-token TV of unpadded `HF SDPA` training (versus **10.47%** for vLLM INT4 on 1.5B).
- Sharing batch-invariant attention kernels across verifier and trainer yields bitwise-identical logits on all **224/224** audited positions.

### Three-seed full-parameter 7B GRPO on H800

3 seeds × 16 fixed update opportunities × 4 prompts × 6 responses (`192` groups / `1,152` answers per condition) across 64 MATH Level 3–5 prompts on a single H800 PCIe (`vLLM 0.21.0` V1 `FA3` serving with zero-copy BF16 weight sharing into unpadded `HF SDPA` updates). Rows are ordered around **Direct (7B BF16)**:

| Condition (proposer → 7B) | Wrong | Mixed | Right | Correct | Updates | Rollout/step | Prod. (16) | Macro ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TIS-2 (0.5B BF16) | 137 | 54 | 1 | 117 (10.2%) | 31 | 0.682 s | 48.33 s | 73.80 ± 1.96% |
| SAKI-RL (0.5B BF16, `B=4`) | 60 | 63 | 69 | 621 (53.9%) | 39 | 1.900 s | 67.48 s | 73.40 ± 0.61% |
| **Direct (7B BF16)** | **51** | **69** | **72** | **649 (56.3%)** | **40** | **3.658 s** | **98.01 s** | **74.38 ± 1.20%** |
| SAKI-RL (1.5B BF16, `B=5`) | 63 | 72 | 57 | 572 (49.7%) | 45 | 2.484 s | 83.08 s | 73.69 ± 0.52% |
| TIS-2 (1.5B BF16) | 90 | 91 | 11 | 304 (26.4%) | 45 | 1.286 s | 68.38 s | 74.51 ± 0.94% |

- Across all six seed-proposer pairs, all three group counts sit strictly closer to Direct under SAKI-RL than under TIS-2.
- Under 0.5B proposals, TIS-2 produces 54 mixed groups and SAKI-RL produces 63, yet only **12** prompt-seed pairs are mixed under both.
- Under 0.5B, SAKI-RL reduces rollout time by **48.1%**, accounting for **92.1%** of the total **31.2%** production training time saved versus Direct 7B (1.5B saves **15.2%**).

![Frozen-policy prompt shift and three-seed 0.5B to 7B reward-group transitions.](docs/figures/groups.svg)

### Single-GPU serving cost (H800 and A800)

On H800 PCIe (`vLLM 0.21.0` V1, median of 3 runs on new seeds, returning verifier log-probabilities alongside committed tokens):

- **Concurrency scaling (`0.5B → 7B`, `N=128`, cap `256`, `C=16..128`):** reduces time per committed token by **50.4%–57.7%** versus BF16 plus standalone `HF SDPA` scoring (**22.1%–42.3%** versus unscored BF16 generation), reaching **0.1346 ms/tok** (`7,429` tok/s) at `C=128, B=3`.
- **Scaling to 14B (`0.5B → 14B`, `N=48`, cap `128`, `C=32, B=4`):** reduces time per committed token by **58.6%** versus BF16 plus scoring (**48.9%** versus unscored BF16).
- **A800 SXM4 (`vLLM 0.6.6.post1`, FP64 `CDF53`, `0.5B → 7B`):** reproduces the speedup, cutting time per committed token by **52.3%** at `C=32` and **57.2%** at `C=64` versus BF16 plus scoring.
- **Sparse communication (`K=4096`, `0.5B → 7B` on H800):** RLE-encoded `Q_S` uses **143.86 B/proposed token** (vs. `>1.22 MB` full vector) and **0.014 ms/proposed token** for packing, host-local Unix-socket round trip, and unpacking.

Comparing four discrete proposers at fixed target 7B, `C=32, B=4` (`N=48`, cap `128`; BF16 generation baseline `0.4681 ms/tok`, BF16 + scoring `0.5699 ms/tok`):

| Proposer | TV vs. target | Time per committed tok | vs. BF16 + score |
|---|---:|---:|---:|
| 7B FP8 | 2.79% | 0.4380 ms | −23.1% |
| 7B INT8 | 4.96% | 0.4374 ms | −23.2% |
| 1.5B BF16 | 18.26% | 0.3464 ms | −39.2% |
| **0.5B BF16** | **24.34%** | **0.2767 ms** | **−51.4%** |

Replacing 7B FP8 with 0.5B BF16 reduces verified rollout cost by **36.8%** despite a nearly ninefold increase in proposer TV.

![H800 concurrency scaling and proposal fidelity versus verified rollout cost.](docs/figures/systems.svg)

[Plotting script](docs/figures/render.py) reproduces both SVGs (`python docs/figures/render.py`). This repository provides the core coupling primitives, wire codec, static KV slab, deferred weighting, cost law, and standalone probes; it does not include the full integrated GRPO trainer or continuous vLLM V1 scheduler.

## Install

```bash
pip install -e ".[dev]"
pytest
```

GPU verification and rollout scripts additionally require `torch`, `transformers>=5.0`, and `vllm` (`pip install -e ".[vllm]"`). Tested on Python 3.12 with `torch 2.11.0`, `transformers 5.8.1`, and `vllm 0.21.0`. To rebuild the README SVG figures, install `pip install -e ".[figures]"`.

## Quickstart

### 1. Exact coupling with `Q_S` (CPU, no model weights)

```python
import random
import numpy as np
from saki_rl import cdf53_counts, conditional_proposal, correct_exact

rng = random.Random(0)
p = cdf53_counts(np.array([2.1, 1.4, -0.3, -1.2]))   # verifier logits
q = cdf53_counts(np.array([1.8, 1.7, -0.1, -1.0]))   # proposer logits

ticket = rng.randrange(1 << 53)
cand, ids, weights = conditional_proposal(q, ticket, k=4096)   # sparse Q_S
emitted, rejected = correct_exact(p, cand, ids, weights, rng)  # exact draw from p
```

### 2. Choose block width `B*` and check break-even

```python
from saki_rl.cost_law import optimal_width, equal_gpu_delta

verify_ms = {8: 0.37, 16: 0.29, 32: 0.26}
b_star, waste = optimal_width(delta=0.025, g_q=0.35, verify_ms=verify_ms)
rel_delta = equal_gpu_delta(delta=0.025, block_width=b_star, g_q=0.35, v_chunk=verify_ms[b_star], g_bf16=0.43, v_prefill=0.29)
```

### 3. Compare attention backends and inspect vLLM log probabilities (GPU)

The two HF passes compare full distributions on tokenizer support. The vLLM diagnostic renormalizes the returned top-20 entries plus the sampled token. Its TV includes truncation effects and cannot reproduce a full-vocabulary mismatch measurement.

```bash
python scripts/audit_mismatch.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --attn sdpa \
  --draft-quant fp8
```

### 4. Fixed-batch HF SDPA verifier with `Q_S` (single GPU)

Both models run in HF on synthetic arithmetic prompts. They must share token IDs. Finished requests leave the batch without refill. Timing starts after prefill. The static cache uses the Transformers 5.x Qwen2 full-attention mask interface.

```bash
python scripts/bench_batched_verifier.py \
  --target Qwen/Qwen2.5-7B-Instruct \
  --draft Qwen/Qwen2.5-1.5B-Instruct \
  --concurrency 32 --block-width 8 --grid-k 4096
```

## Layout

- `saki_rl/coupling.py`: `CDF53` integer laws, exact maximal coupling, and `Q_S` (`U = JD + S`)
- `saki_rl/wire.py`: one-round binary codec (`16 B` header + `int32`/`uint16` entries) and GPU sparse residual sampling
- `saki_rl/slab.py`: static RoPE-indexed KV slab with 4D causal mask, `O(1)` rollback, and integrity self-check
- `saki_rl/deferred.py`: zero-advantage GRPO group skipping for deferred `P` scoring (preserving the normalization denominator)
- `saki_rl/cost_law.py`: local waste law, optimal width `B*`, and variance floor
- `saki_rl/audit.py`: TV and top-1 flip summary utilities
- `docs/`: interactive project page (`index.html`) and README figure generator
- `scripts/`: mismatch diagnostics, fixed-batch verifier benchmark, and BF16 SDPA wide-chunk probe CLIs
- `tests/`: exhaustive small-law exactness, codec roundtrip, deferred weighting, and cost-law tests

## License

MIT

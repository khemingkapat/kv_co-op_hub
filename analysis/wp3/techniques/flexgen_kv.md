# FlexGen-KV

**Family:** Spatial / Temporal | **Primary Axis:** `SPATIAL (+ STRUCTURAL 4-bit)` | **Scalar Precision:** `4.5` bits (group-wise quantized) | **Max Verified Hardware Context:** `32,768` tokens

![FlexGen-KV Composite Summary](../../figures/wp3/flexgen_kv/composite_summary.png)

---

## 1. Verified Metrics Summary

Evaluated on `Qwen3-4B-Instruct-2507` under a `16.0 GiB` VRAM cap (`gpu_cache_tokens=1024`, `cpu_cache_tokens=32768`, `block_size=16`, `quantize_kv=True`, `group_size=64`, `cpu_delegation=True`, `swap_space_gb=4`). FlexGen-KV completed the full hardware sweep up to `32,768` tokens, the `150q` LongMemEval suite, and the `2K/4K` NIAH sweeps.

| Metric | FlexGen-KV | PyTorch SDPA Baseline |
|---|---:|---:|
| Max Hardware Context (tokens) | 32,768 | 32,768 |
| Peak Allocated VRAM (MiB) | 8,609.0 | 13,224.9 |
| Net KV + Auxiliary VRAM (MiB) | 870 | 5,486 |
| Host RSS Delta (MiB / GiB) | 3,671.7 / 3.59 | 1,082.4 / 1.06 |
| Warm TTFT (s) | 1,220.11 | 6.98 |
| Decode TPOT (ms/tok) | 7,111.32 | 29.17 |
| Decode Throughput (tok/s) | 0.14 | 34.28 |
| PCIe Transfer Volume (MB/tok) | 611.47 | 0.0 |
| Verify Top-1 Agreement | 1.0 | 1.0 |
| Verify KL Mean | 0.0 | 0.0 |
| LongMemEval Top-1 Agreement | 0.3088 | 1.0 |
| LongMemEval KL Mean / P99 | 10.0923 / 15.4249 | 0.0 / 0.0 |
| LongMemEval F1 | 0.2072 | 0.2293 |
| NIAH 2K / 4K Accuracy (%) | 100.0 / 100.0 | — / — |
| LongMemEval Semantic Accuracy | 61.3% (92/150) | 66.0% (99/150) |
| Quality Regressions / Unexpected Gains | 15 / 8 | 0 / 0 |

### LongMemEval 5-Capability Breakdown (30 Questions / Capability)

| Capability | FlexGen-KV Acc (%) | Baseline Acc (%) | Regressions |
|---|---:|---:|---:|
| `fact_recall` | 90.0 | 90.0 | 1 |
| `information_update` | 70.0 | 66.7 | 2 |
| `relative_timeframe` | 33.3 | 30.0 | 1 |
| `cross_session_reasoning` | 26.7 | 43.3 | 7 |
| `unanswerable_refusal` | 86.7 | 100.0 | 4 |

Individual diagnostic plots: [hardware_sweep.png](../../figures/wp3/flexgen_kv/hardware_sweep.png), [kl_fidelity.png](../../figures/wp3/flexgen_kv/kl_fidelity.png), [longmem_diagnostics.png](../../figures/wp3/flexgen_kv/longmem_diagnostics.png).

---

## 2. Mechanism & White-Box Interpretation

FlexGen-KV tiers the KV cache across GPU VRAM (`gpu_cache_tokens=1024`) and host CPU RAM (`cpu_cache_tokens=32768`), offloading older KV blocks to CPU memory with group-wise 4-bit quantization (`group_size=64`, `4.5` effective bits) and delegating attention computation (`cpu_delegation=True`).

1. **Aggressive VRAM & Host-RAM Compression:** Bounding the GPU-resident cache to `1,024` tokens reduces peak allocated VRAM at `32,768` tokens to `8,609.0 MiB` (`34.9%` below baseline, with only `870 MiB` net KV + auxiliary VRAM), while 4-bit CPU storage keeps host RSS delta at `3,671.7 MiB` (`3.59 GiB`).
2. **Severe Latency Bottleneck:** Because all offloaded blocks are traversed without sparse selection, FlexGen-KV incurs `611.47 MB/tok` of PCIe traffic and CPU-side dequantization/delegation overhead, driving Warm TTFT to `1,220.11 s` and decode TPOT to `7,111.32 ms/tok` (`0.14 tok/s`, `243.79x` slower than baseline).
3. **Quantization & Delegation Fidelity:** FlexGen-KV preserves `100.0%` on `2K` and `4K` NIAH, but exhibits high LongMemEval logit divergence (`lme_kl_mean=10.0923`, `lme_top1=0.3088`) and `61.3%` (`92/150`) LongMemEval accuracy (`15` regressions, led by `cross_session_reasoning` at `26.7%` and `unanswerable_refusal` at `86.7%`).

---

## 3. WP-4 Co-Design Takeaway

FlexGen-KV proves that 4-bit CPU tiering can fit `32K` contexts into `8,609.0 MiB` VRAM and `3.59 GiB` host RSS, but exhaustive CPU-delegated attention is latency-prohibitive (`0.14 tok/s`). For WP-4, FlexGen-KV's 4-bit group-wise CPU backing store should be combined with sparse top-k block selection (such as ShadowKV's chunk scoring) so that only a small fraction of quantized blocks are fetched or computed per decode step.

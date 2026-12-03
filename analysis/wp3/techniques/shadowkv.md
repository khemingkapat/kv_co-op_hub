# ShadowKV

**Family:** Spatial / Temporal | **Primary Axis:** `SPATIAL (+ STRUCTURAL, TEMPORAL)` | **Scalar Precision:** `16.0` bits (BF16 Values) | **Max Verified Hardware Context:** `32,768` tokens

![ShadowKV Composite Summary](../../figures/wp3/shadowkv/composite_summary.png)

---

## 1. Verified Metrics Summary

Evaluated on `Qwen3-4B-Instruct-2507` under a `16.0 GiB` VRAM cap (`svd_rank=160`, `chunk_size=8`, `topk_chunks=256`, `outlier_ratio=0.003`). ShadowKV completed the full hardware sweep up to `32,768` tokens, the `150q` LongMemEval suite, and the `2K/4K` NIAH sweeps.

| Metric | ShadowKV | PyTorch SDPA Baseline |
|---|---:|---:|
| Max Hardware Context (tokens) | 32,768 | 32,768 |
| Peak Allocated VRAM (MiB) | 13,224.9 | 13,224.9 |
| Net KV + Auxiliary VRAM (MiB) | 5,486 | 5,486 |
| Host RSS Delta (MiB / GiB) | 6,645.5 / 6.49 | 1,082.4 / 1.06 |
| Warm TTFT (s) | 7.32 | 6.98 |
| Decode TPOT (ms/tok) | 145.24 | 29.17 |
| Decode Throughput (tok/s) | 6.89 | 34.28 |
| PCIe Transfer Volume (MB/tok) | 197.0 | 0.0 |
| Verify Top-1 Agreement | 1.0 | 1.0 |
| Verify KL Mean | 0.0 | 0.0 |
| LongMemEval Top-1 Agreement | 0.5924 | 1.0 |
| LongMemEval KL Mean / P99 | 5.8674 / 15.4249 | 0.0 / 0.0 |
| LongMemEval F1 | 0.2192 | 0.2293 |
| NIAH 2K / 4K Accuracy (%) | 100.0 / 100.0 | — / — |
| LongMemEval Semantic Accuracy | 63.3% (95/150) | 66.0% (99/150) |
| Quality Regressions / Unexpected Gains | 7 / 3 | 0 / 0 |

### LongMemEval 5-Capability Breakdown (30 Questions / Capability)

| Capability | ShadowKV Acc (%) | Baseline Acc (%) | Regressions |
|---|---:|---:|---:|
| `fact_recall` | 93.3 | 90.0 | 0 |
| `information_update` | 63.3 | 66.7 | 1 |
| `relative_timeframe` | 30.0 | 30.0 | 1 |
| `cross_session_reasoning` | 33.3 | 43.3 | 4 |
| `unanswerable_refusal` | 96.7 | 100.0 | 1 |

Individual diagnostic plots: [hardware_sweep.png](../../figures/wp3/shadowkv/hardware_sweep.png), [kl_fidelity.png](../../figures/wp3/shadowkv/kl_fidelity.png), [longmem_diagnostics.png](../../figures/wp3/shadowkv/longmem_diagnostics.png).

---

## 2. Mechanism & White-Box Interpretation

ShadowKV retains low-rank SVD-compressed Key representations (`svd_rank=160`) and sparse outlier channels (`outlier_ratio=0.003`) on the GPU for chunk-level relevance scoring (`chunk_size=8`), while offloading full-precision BF16 Values to host CPU RAM and fetching only the `topk_chunks=256` relevant chunks per decode step.

1. **Full 32K Scalability:** By keeping only compressed Keys and sparse outliers on-device, ShadowKV completes `32,768` tokens with `6,645.5 MiB` (`6.49 GiB`) host RSS delta and `13,224.9 MiB` peak allocated VRAM.
2. **Moderate PCIe Overhead:** On-demand chunk fetching transfers `197.0 MB/tok` over PCIe at `32,768` tokens—substantially lower than full-block prefetching—yielding `145.24 ms/tok` decode TPOT (`6.89 tok/s`, or `4.98x` slower than baseline).
3. **Selective Retrieval Trade-off:** ShadowKV achieves `100.0%` on `2K` and `4K` NIAH and `93.3%` on `fact_recall`, but top-k chunk selection introduces `7` LongMemEval regressions (concentrated in `cross_session_reasoning` at `33.3%` vs. `43.3%` baseline), resulting in `63.3%` (`95/150`) overall LongMemEval accuracy.

---

## 3. WP-4 Co-Design Takeaway

ShadowKV provides the best throughput-accuracy balance among Spatial/Temporal offloading methods at `32K` (`6.89 tok/s`, `63.3%` LongMemEval). For WP-4 co-design, its `197.0 MB/tok` PCIe transfer bottleneck and `6.49 GiB` host RSS can be further reduced by quantizing the CPU-resident Value chunks (e.g., INT8/FP8), while increasing `topk_chunks` or combining with recency-aware sink retention to recover `cross_session_reasoning` accuracy.

# InfiniGen

**Family:** Spatial / Temporal | **Primary Axis:** `SPATIAL (+ TEMPORAL)` | **Scalar Precision:** `16.0` bits (BF16) | **Max Verified Hardware Context:** `16,384` tokens

![InfiniGen Composite Summary](../../figures/wp3/infinigen/composite_summary.png)

---

## 1. Verified Metrics Summary

Evaluated on `Qwen3-4B-Instruct-2507` under a `16.0 GiB` VRAM cap (`k_proxy_ratio=0.3`, `alpha_threshold=4.0`, `block_size=16`, `max_budget_ratio=0.35`, `swap_space_gb=4`). Hardware sweep metrics are reported at `16,384` tokens (the maximum completed hardware sweep context); `32,768` tokens hit an intrinsic host-RAM OOM limit (`SIGKILL`) under the `32 GB` node memory budget due to uncompressed BF16 CPU backing stores. Both the `150q` LongMemEval suite and `2K/4K` NIAH sweeps completed successfully.

| Metric | InfiniGen | PyTorch SDPA Baseline |
|---|---:|---:|
| Max Hardware Context (tokens) | 16,384 | 32,768 |
| Peak Allocated VRAM (MiB) | 11,724.9 | 13,224.9 |
| Net KV + Auxiliary VRAM (MiB) | 3,986 | 5,486 |
| Host RSS Delta (MiB / GiB) | 8,420.0 / 8.22 | 1,082.4 / 1.06 |
| Warm TTFT (s) | 5.98 | 6.98 |
| Decode TPOT (ms/tok) | 375.48 | 29.17 |
| Decode Throughput (tok/s) | 2.66 | 34.28 |
| PCIe Transfer Volume (MB/tok) | 585.99 | 0.0 |
| Verify Top-1 Agreement | 1.0 | 1.0 |
| Verify KL Mean | 1.14 | 0.0 |
| LongMemEval Top-1 Agreement | 0.5596 | 1.0 |
| LongMemEval KL Mean / P99 | 6.3559 / 15.4249 | 0.0 / 0.0 |
| LongMemEval F1 | 0.225 | 0.2293 |
| NIAH 2K / 4K Accuracy (%) | 100.0 / 100.0 | — / — |
| LongMemEval Semantic Accuracy | 67.3% (101/150) | 66.0% (99/150) |
| Quality Regressions / Unexpected Gains | 4 / 6 | 0 / 0 |

### LongMemEval 5-Capability Breakdown (30 Questions / Capability)

| Capability | InfiniGen Acc (%) | Baseline Acc (%) | Regressions |
|---|---:|---:|---:|
| `fact_recall` | 90.0 | 90.0 | 0 |
| `information_update` | 70.0 | 66.7 | 1 |
| `relative_timeframe` | 33.3 | 30.0 | 1 |
| `cross_session_reasoning` | 46.7 | 43.3 | 1 |
| `unanswerable_refusal` | 96.7 | 100.0 | 1 |

Individual diagnostic plots: [hardware_sweep.png](../../figures/wp3/infinigen/hardware_sweep.png), [kl_fidelity.png](../../figures/wp3/infinigen/kl_fidelity.png), [longmem_diagnostics.png](../../figures/wp3/infinigen/longmem_diagnostics.png).

---

## 2. Mechanism & White-Box Interpretation

InfiniGen speculatively prefetches important KV blocks from host CPU memory one layer ahead by using low-rank key proxies (`k_proxy_ratio=0.3`) and threshold-based importance prediction (`alpha_threshold=4.0`) to overlap host-to-device transfers with layer computation.

1. **Host-RAM Capacity Ceiling:** Because offloaded KV blocks are stored in uncompressed BF16 (`16.0` bits) on the host, host RSS grows to `8,420.0 MiB` (`8.22 GiB`) at `16,384` tokens and exceeds the `32 GB` node memory budget at `32,768` tokens, triggering `SIGKILL`.
2. **PCIe Bandwidth & Decode Latency:** Speculative prefetching transfers `585.99 MB/tok` over PCIe at `16,384` tokens, resulting in a decode TPOT of `375.48 ms/tok` (`2.66 tok/s`) compared to `29.17 ms/tok` (`34.28 tok/s`) for the GPU-resident baseline.
3. **Semantic Preservation:** Despite elevated LongMemEval logit divergence (`lme_kl_mean=6.3559`, `lme_top1=0.5596`), InfiniGen achieves `67.3%` (`101/150`) semantic accuracy on LongMemEval (with `4` regressions and `6` unexpected gains) and `100.0%` on both `2K` and `4K` NIAH sweeps.

---

## 3. WP-4 Co-Design Takeaway

InfiniGen demonstrates that speculative layer-ahead prefetching preserves downstream conversational reasoning (`67.3%` LongMemEval) when sufficient host RAM is available, but uncompressed BF16 CPU backing stores and `585.99 MB/tok` PCIe traffic make it unsuitable as a standalone solution for `32K` contexts on `32 GB` host nodes. In WP-4, InfiniGen's predictive prefetching should be paired with `STRUCTURAL` KV-cache compression (e.g., 4-bit or 8-bit quantization of offloaded CPU blocks) to cut host RSS and PCIe transfer volume by 2–4x.

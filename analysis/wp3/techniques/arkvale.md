# ArkVale

**Family:** Spatial / Temporal | **Primary Axis:** `SPATIAL` | **Scalar Precision:** `16.0` bits (BF16) | **Max Verified Hardware Context:** `16,384` tokens

![ArkVale Composite Summary](../../figures/wp3/arkvale/composite_summary.png)

---

## 1. Verified Metrics Summary

Evaluated on `Qwen3-4B-Instruct-2507` under a `16.0 GiB` VRAM cap (`page_size=16`, `active_pages_budget=128`, `exempt_early_layers=2`, `block_size=16`). Hardware sweep metrics are reported at `16,384` tokens (the maximum completed hardware sweep context); `32,768` tokens hit an intrinsic host-RAM OOM limit (`SIGKILL`) under the `32 GB` node memory budget due to uncompressed BF16 CPU backing stores. Both the `150q` LongMemEval suite and `2K/4K` NIAH sweeps completed successfully.

| Metric | ArkVale | PyTorch SDPA Baseline |
|---|---:|---:|
| Max Hardware Context (tokens) | 16,384 | 32,768 |
| Peak Allocated VRAM (MiB) | 10,761.0 | 13,224.9 |
| Net KV + Auxiliary VRAM (MiB) | 3,022 | 5,486 |
| Host RSS Delta (MiB / GiB) | 15,742.4 / 15.37 | 1,082.4 / 1.06 |
| Warm TTFT (s) | 3.27 | 6.98 |
| Decode TPOT (ms/tok) | 524.22 | 29.17 |
| Decode Throughput (tok/s) | 1.91 | 34.28 |
| PCIe Transfer Volume (MB/tok) | 124.59 | 0.0 |
| Verify Top-1 Agreement | 1.0 | 1.0 |
| Verify KL Mean | 0.0 | 0.0 |
| LongMemEval Top-1 Agreement | 0.3549 | 1.0 |
| LongMemEval KL Mean / P99 | 6.6275 / 15.4249 | 0.0 / 0.0 |
| LongMemEval F1 | 0.1876 | 0.2293 |
| NIAH 2K / 4K Accuracy (%) | 100.0 / 100.0 | — / — |
| LongMemEval Semantic Accuracy | 45.3% (68/150) | 66.0% (99/150) |
| Quality Regressions / Unexpected Gains | 34 / 3 | 0 / 0 |

### LongMemEval 5-Capability Breakdown (30 Questions / Capability)

| Capability | ArkVale Acc (%) | Baseline Acc (%) | Regressions |
|---|---:|---:|---:|
| `fact_recall` | 83.3 | 90.0 | 3 |
| `information_update` | 36.7 | 66.7 | 11 |
| `relative_timeframe` | 10.0 | 30.0 | 6 |
| `cross_session_reasoning` | 23.3 | 43.3 | 6 |
| `unanswerable_refusal` | 73.3 | 100.0 | 8 |

Individual diagnostic plots: [hardware_sweep.png](../../figures/wp3/arkvale/hardware_sweep.png), [kl_fidelity.png](../../figures/wp3/arkvale/kl_fidelity.png), [longmem_diagnostics.png](../../figures/wp3/arkvale/longmem_diagnostics.png).

---

## 2. Mechanism & White-Box Interpretation

ArkVale organizes the KV cache into fixed-size pages (`page_size=16`) offloaded to host CPU RAM and maintains Axis-Aligned Bounding Box (AABB) geometric digests on the GPU to recall and page-in up to `active_pages_budget=128` relevant pages per query, while exempting early layers (`exempt_early_layers=2`).

1. **Host-RAM Exhaustion:** Uncompressed BF16 (`16.0` bits) pinned CPU page buffers drive host RSS delta to `15,742.4 MiB` (`15.37 GiB`) at `16,384` tokens and exceed the `32 GB` node memory budget at `32,768` tokens, resulting in `SIGKILL`.
2. **Page-In Latency:** Although AABB digest filtering limits PCIe transfer volume to `124.59 MB/tok` at `16,384` tokens, synchronous page-in and digest overhead result in `524.22 ms/tok` decode TPOT (`1.91 tok/s`).
3. **LongMemEval Degradation:** While ArkVale achieves `100.0%` on `2K` and `4K` NIAH, its fixed `active_pages_budget=128` (`2,048` tokens) degrades LongMemEval semantic accuracy to `45.3%` (`68/150` vs. `66.0%` baseline, with `34` regressions), particularly on `information_update` (`36.7%`, `11` regressions) and `relative_timeframe` (`10.0%`, `6` regressions).

---

## 3. WP-4 Co-Design Takeaway

ArkVale's AABB page digests keep PCIe traffic relatively low (`124.59 MB/tok`), but uncompressed BF16 CPU page buffers cause host-RAM OOM at `32K` and a `128`-page budget (`2,048` tokens) is too restrictive for multi-turn conversational reasoning. For WP-4, ArkVale requires quantized CPU page storage to eliminate the `32K` host-RAM ceiling and a larger or dynamically scaled page budget for complex reasoning tasks.

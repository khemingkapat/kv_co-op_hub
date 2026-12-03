# EpiCache

**Optimization Axis:** `STRUCTURAL (+ SPATIAL)` | **Scalar Precision:** `16.0` bits (FP16/BF16) | **Max Hardware Context:** `32,768` tokens

---

## 1. Verified Metrics Summary

Evaluated against the PyTorch SDPA Baseline (`Qwen3-4B-Instruct-2507`, 16.0 GiB VRAM cap) at 32K context and across the 150-question LongMemEval benchmark:

| Metric | EpiCache | PyTorch SDPA Baseline | Delta vs. Baseline |
|---|---:|---:|---:|
| **Peak VRAM (MiB)** | 8,567.4 | 13,224.9 | -4,657.5 (-35.2%) |
| **Net KV Aux Memory (MiB)** | 829 | 5,486 | -4,657 (-84.9%) |
| **Host RSS Delta (MiB / GiB)** | 10,460.1 (10.21 GiB) | 1,082.4 (1.06 GiB) | +9,377.7 MiB |
| **TTFT (s)** | 4.02 | 6.98 | -2.96 s (-42.4%) |
| **TPOT (ms)** | 269.33 | 29.17 | +240.16 ms (+823.3%) |
| **Throughput (tok/s)** | 3.71 | 34.28 | -30.57 tok/s (-89.2%) |
| **PCIe Transfer (MB/tok)** | 77.91 | 0.00 | +77.91 |
| **Verify Top-1 / KL Mean** | 1.00 / 0.21 | 1.00 / 0.00 | 0.00 / +0.21 |
| **LongMemEval Top-1 Agreement** | 0.0488 | 1.0000 | -0.9512 |
| **LongMemEval KL Mean / P99** | 14.2542 / 15.4249 | 0.0000 / 0.0000 | +14.2542 / +15.4249 |
| **LongMemEval F1** | 0.0566 | 0.2293 | -0.1727 |
| **NIAH Accuracy (2K / 4K)** | 20.0% / 10.0% | — | — |
| **LongMemEval Semantic Acc** | **28.7%** (43/150) | **66.0%** (99/150) | -37.3% |
| **Regressions / Unexpected Gains** | 58 / 2 | 0 / 0 | +58 / +2 |

### LongMemEval 5-Capability Breakdown

| Capability | EpiCache Acc | Baseline Acc | Regressions |
|---|---:|---:|---:|
| `fact_recall` | 36.7% | 90.0% | 16 |
| `information_update` | 13.3% | 66.7% | 17 |
| `relative_timeframe` | 0.0% | 30.0% | 9 |
| `cross_session_reasoning` | 6.7% | 43.3% | 12 |
| `unanswerable_refusal` | 86.7% | 100.0% | 4 |

![EpiCache Composite Summary](../../figures/wp3/epicache/composite_summary.png)

---

## 2. Mechanism & White-Box Interpretation

EpiCache clusters conversational history into episodic segments (`num_episodes=4`, `episode_budget_tokens=1024`, `block_size=16`) and allocates per-layer KV budgets according to layer sensitivity (`layer_sensitivity_alpha=2.0`), pruning low-sensitivity tokens within each episode while staging episodic state in host memory.

### Hardware Scaling
EpiCache achieves the lowest peak GPU VRAM in the eviction family at **8,567.4 MiB** (**35.2%** below baseline, **829 MiB** net KV auxiliary memory) and reduces TTFT to **4.02 s** (vs. 6.98 s baseline). However, its spatial host-staging mechanism incurs severe PCIe and CPU memory overhead: at 32K context, host RSS delta surges to **10,460.1 MiB (10.21 GiB)** and PCIe transfer volume reaches **77.91 MB/tok**. This host-device traffic bottlenecks decode latency at **269.33 ms/tok** (**3.71 tok/s**, **89.2%** slower than baseline).

![EpiCache Hardware Sweep](../../figures/wp3/epicache/hardware_sweep.png)

### Logit Fidelity & LongMemEval 5-Capability Failure Signatures
Aggressive episodic pruning severely disrupts token-level distributions, driving LongMemEval Top-1 agreement down to **0.0488** with a mean KL divergence of **14.2542** (P99 **15.4249**) and LongMemEval F1 of **0.0566**. NIAH retrieval collapses to **20.0%** at 2K and **10.0%** at 4K, confirming that isolated needle tokens are pruned during episodic compression.

![EpiCache KL Fidelity](../../figures/wp3/epicache/kl_fidelity.png)

Across LongMemEval (**43/150**, **28.7%** overall; **58** regressions), EpiCache exhibits broad accuracy collapse across all memory-dependent capabilities:
- **`relative_timeframe` (0.0% vs. 30.0% baseline, 9 regressions):** Complete failure, as episodic clustering disrupts fine-grained temporal ordering.
- **`information_update` (13.3% vs. 66.7% baseline, 17 regressions) & `fact_recall` (36.7% vs. 90.0% baseline, 16 regressions):** Specific factual details and state updates are pruned when episode budgets are exhausted.
- **`cross_session_reasoning` (6.7% vs. 43.3% baseline, 12 regressions):** Multi-hop synthesis fails due to loss of cross-episode bridging tokens.
- **`unanswerable_refusal` (86.7% vs. 100.0% baseline, 4 regressions):** Refusal remains relatively high largely because degraded context induces conservative abstention rather than accurate discrimination.

![EpiCache LongMemEval Diagnostics](../../figures/wp3/epicache/longmem_diagnostics.png)

---

## 3. WP-4 Co-Design Takeaway

EpiCache demonstrates that combining aggressive episodic pruning with unpipelined host-device offloading creates a worst-of-both-worlds operating point: **3.71 tok/s** decode throughput (**77.91 MB/tok** PCIe traffic, **10.21 GiB** host RSS delta) paired with **28.7%** LongMemEval accuracy (**58** regressions). In WP-4 co-design, episodic/spatial offloading must avoid per-token synchronous PCIe transfers and preserve exact factual anchors rather than relying on coarse episodic pruning.

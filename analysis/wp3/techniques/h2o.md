# H2O (Heavy-Hitter Oracle)

**Optimization Axis:** `STRUCTURAL` | **Scalar Precision:** `16.0` bits (FP16/BF16) | **Max Hardware Context:** `32,768` tokens

---

## 1. Verified Metrics Summary

Evaluated against the PyTorch SDPA Baseline (`Qwen3-4B-Instruct-2507`, 16.0 GiB VRAM cap) at 32K context and across the 150-question LongMemEval benchmark:

| Metric | H2O | PyTorch SDPA Baseline | Delta vs. Baseline |
|---|---:|---:|---:|
| **Peak VRAM (MiB)** | 9,441.1 | 13,224.9 | -3,783.8 (-28.6%) |
| **Net KV Aux Memory (MiB)** | 1,702 | 5,486 | -3,784 (-69.0%) |
| **Host RSS Delta (MiB / GiB)** | 1,563.5 (1.53 GiB) | 1,082.4 (1.06 GiB) | +481.1 MiB |
| **TTFT (s)** | 7.26 | 6.98 | +0.28 s (+4.0%) |
| **TPOT (ms)** | 24.26 | 29.17 | -4.91 ms (-16.8%) |
| **Throughput (tok/s)** | 41.22 | 34.28 | +6.94 tok/s (+20.2%) |
| **PCIe Transfer (MB/tok)** | 0.01 | 0.00 | +0.01 |
| **Verify Top-1 / KL Mean** | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 0.00 |
| **LongMemEval Top-1 Agreement** | 0.4250 | 1.0000 | -0.5750 |
| **LongMemEval KL Mean / P99** | 8.3997 / 15.4249 | 0.0000 / 0.0000 | +8.3997 / +15.4249 |
| **LongMemEval F1** | 0.1944 | 0.2293 | -0.0349 |
| **NIAH Accuracy (2K / 4K)** | 100.0% / 20.0% | — | — |
| **LongMemEval Semantic Acc** | **54.7%** (82/150) | **66.0%** (99/150) | -11.3% |
| **Regressions / Unexpected Gains** | 19 / 2 | 0 / 0 | +19 / +2 |

### LongMemEval 5-Capability Breakdown

| Capability | H2O Acc | Baseline Acc | Regressions |
|---|---:|---:|---:|
| `fact_recall` | 90.0% | 90.0% | 0 |
| `information_update` | 53.3% | 66.7% | 4 |
| `relative_timeframe` | 23.3% | 30.0% | 2 |
| `cross_session_reasoning` | 16.7% | 43.3% | 10 |
| `unanswerable_refusal` | 90.0% | 100.0% | 3 |

![H2O Composite Summary](../../figures/wp3/h2o/composite_summary.png)

---

## 2. Mechanism & White-Box Interpretation

H2O partitions a fixed KV budget (`effective_cache_tokens=2048`, `block_size=16`) equally between a recent local window (`recent_window_tokens=1024`) and a heavy-hitter pool (`heavy_hitter_tokens=1024`) selected by cumulative attention scores pooled across GQA heads. At each step, tokens with the lowest accumulated attention are evicted, retaining high-impact context tokens in GPU memory.

### Hardware Scaling
H2O caps peak VRAM at **9,441.1 MiB** at 32K context (**28.6%** below baseline), with net KV auxiliary memory at **1,702 MiB** (**69.0%** reduction). Because cumulative attention scoring introduces per-step overhead during prefill, TTFT increases slightly to **7.26 s** (vs. 6.98 s baseline). During decode, however, the bounded 2,048-token cache yields a **24.26 ms/tok** TPOT (**41.22 tok/s**, 1.20x baseline throughput), with negligible PCIe traffic (**0.01 MB/tok**) and modest host RSS delta (**1,563.5 MiB**).

![H2O Hardware Sweep](../../figures/wp3/h2o/hardware_sweep.png)

### Logit Fidelity & LongMemEval 5-Capability Failure Signatures
Retaining heavy-hitter tokens preserves substantially more logit fidelity than positional eviction: LongMemEval Top-1 agreement reaches **0.4250** with a mean KL divergence of **8.3997** (P99 **15.4249**), and LongMemEval F1 reaches **0.1944** (vs. 0.2293 baseline). However, NIAH accuracy still drops from **100.0%** at 2K to **20.0%** at 4K, showing that isolated needle tokens with low prior cumulative attention can be evicted before the query arrives.

![H2O KL Fidelity](../../figures/wp3/h2o/kl_fidelity.png)

On LongMemEval, H2O achieves **82/150 (54.7%)** with **19** regressions:
- **`fact_recall` (90.0% vs. 90.0% baseline, 0 regressions):** Heavy-hitter scoring successfully retains salient factual anchors across the conversation.
- **`unanswerable_refusal` (90.0% vs. 100.0% baseline, 3 regressions) & `relative_timeframe` (23.3% vs. 30.0% baseline, 2 regressions):** High-attention context cues are largely preserved, limiting degradation.
- **`information_update` (53.3% vs. 66.7% baseline, 4 regressions):** Superseded or newly updated facts may receive lower cumulative attention than older repeated facts, causing occasional stale-state retention.
- **`cross_session_reasoning` (16.7% vs. 43.3% baseline, 10 regressions):** Multi-hop reasoning across distant sessions suffers when intermediate bridging tokens—which had low cumulative attention during earlier turns—are evicted.

![H2O LongMemEval Diagnostics](../../figures/wp3/h2o/longmem_diagnostics.png)

---

## 3. WP-4 Co-Design Takeaway

H2O is the strongest pure-eviction baseline in WP-3, matching baseline `fact_recall` (**90.0%**) while cutting peak VRAM by **28.6%** and improving decode throughput by **20.2%** (**41.22 tok/s**). Its primary weakness is `cross_session_reasoning` (**16.7%**, 10 regressions) and prefill TTFT overhead (**7.26 s**). In WP-4 co-design, H2O's attention-guided retention pairs naturally with KV-cache quantization (`STRUCTURAL` bitwidth reduction) to expand the effective token budget without exceeding the 8–16 GiB VRAM envelope.

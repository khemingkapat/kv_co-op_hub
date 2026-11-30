# QServe KV4: Group-Wise 4-Bit KV-Cache Quantization with SmoothAttention

**Classification:** `STRUCTURAL` | **Effective Bitwidth:** `4.5` bits/scalar | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)  
**Evaluated Configuration:** `kv_cache_bits=4`, `group_size=32`, `smooth_attention_alpha=0.5`, `block_size=16`

![QServe KV4 Composite Summary](../../figures/wp3/qserve_kv4/composite_summary.png)

---

## 1. Verified Metrics Summary

| Metric | QServe KV4 | PyTorch SDPA Baseline | Delta vs. Baseline |
|---|---:|---:|---:|
| **Max Hardware Context** | 32,768 | 32,768 | 0 |
| **Effective Bitwidth (bits/scalar)** | 4.5 | 16.0 | -11.5 |
| **Peak VRAM @ 32K (MiB)** | 10,185.0 | 13,224.9 | -3,039.9 (-23.0%) |
| **Net KV + Aux @ 32K (MiB)** | 2,446 | 5,486 | -3,040 (-55.4%) |
| **Host RSS Delta (MiB / GiB)** | 2,028.7 / 1.98 | 1,082.4 / 1.06 | +946.3 / +0.92 |
| **TTFT @ 32K (s)** | 7.54 | 6.98 | +0.56 (+8.0%) |
| **TPOT @ 32K (ms/tok)** | 67.32 | 29.17 | +38.15 (2.31x slower) |
| **Throughput @ 32K (tok/s)** | 14.85 | 34.28 | -19.43 (-56.7%) |
| **PCIe Transfer (MB/tok)** | 0.01 | 0.0 | +0.01 |
| **Verify Top-1 Agreement** | 0.0 | 1.0 | -1.0 |
| **Verify KL Div Mean** | 12.84 | 0.0 | +12.84 |
| **LongMemEval Top-1 Agreement** | 0.2705 | 1.0 | -0.7295 |
| **LongMemEval KL Div Mean** | 10.6804 | 0.0 | +10.6804 |
| **LongMemEval KL Div P99** | 15.4249 | 0.0 | +15.4249 |
| **LongMemEval F1** | 0.1968 | 0.2293 | -0.0325 |
| **NIAH 2K / 4K (%)** | 100.0% / 100.0% | — | — |
| **LongMemEval Accuracy** | 48.7% (73/150) | 66.0% (99/150) | -17.3% (-26) |
| **Regressions / Unexpected Gains** | 29 / 3 | 0 / 0 | +29 / +3 |

### LongMemEval 5-Capability Breakdown

| Capability | QServe KV4 Acc (%) | Baseline Acc (%) | Delta (%) | Regressions |
|---|---:|---:|---:|---:|
| `fact_recall` | 70.0% | 90.0% | -20.0% | 6 |
| `information_update` | 56.7% | 66.7% | -10.0% | 5 |
| `relative_timeframe` | 13.3% | 30.0% | -16.7% | 6 |
| `cross_session_reasoning` | 20.0% | 43.3% | -23.3% | 7 |
| `unanswerable_refusal` | 83.3% | 100.0% | -16.7% | 5 |

---

## 2. Mechanism & White-Box Interpretation

QServe KV4 applies group-wise 4-bit quantization (`kv_cache_bits=4`, `group_size=32`, effective bitwidth **4.5 bits/scalar**) paired with SmoothAttention (`smooth_attention_alpha=0.5`), which migrates channel-wise outlier magnitudes from Keys into Query projection scaling prior to quantization. All tokens remain resident in the cache without eviction.

### Hardware & Dequantization TPOT Overhead
At 32K context, QServe KV4 reduces peak VRAM to **10,185.0 MiB** (**23.0%** below the 13,224.9 MiB baseline) and net KV + auxiliary memory to **2,446 MiB** (vs. 5,486 MiB baseline), with **0.01 MB/tok** PCIe transfer. Because group-wise 4-bit dequantization is simpler than Walsh-Hadamard rotation or PCA residual reconstruction, QServe KV4 achieves the fastest decode latency among the 4-bit/sub-4-bit quantizers: **67.32 ms/tok** (**2.31x** slower than the 29.17 ms/tok baseline) and **14.85 tok/s** throughput.

![QServe KV4 Hardware Sweep](../../figures/wp3/qserve_kv4/hardware_sweep.png)

### Logit Fidelity & 4-bit SmoothAttention Behavior
Despite **100.0%** NIAH exact-match retrieval at 2K and 4K, QServe KV4 exhibits high micro-level logit divergence: LongMemEval Top-1 agreement is **0.2705** with mean KL divergence **10.6804** (**15.4249** P99), and verify Top-1 agreement is **0.0** (mean KL **12.84**). Uniform `group_size=32` 4-bit quantization with static `smooth_attention_alpha=0.5` leaves residual outlier distortion in `Qwen3-4B-Instruct-2507` attention logits.

![QServe KV4 KL Fidelity](../../figures/wp3/qserve_kv4/kl_fidelity.png)

### LongMemEval 5-Capability Behavior
QServe KV4 scores **48.7% (73/150)** on LongMemEval vs. **66.0% (99/150)** baseline, with **29** regressions and **3** unexpected gains (F1 **0.1968** vs. 0.2293 baseline). Regressions are distributed evenly across all five capabilities (5–7 regressions each):
- **`fact_recall` (70.0%, 6 regressions):** Drops **-20.0%** below baseline.
- **`cross_session_reasoning` (20.0%, 7 regressions) & `relative_timeframe` (13.3%, 6 regressions):** Drop **-23.3%** and **-16.7%**, respectively.
- **`information_update` (56.7%, 5 regressions) & `unanswerable_refusal` (83.3%, 5 regressions):** Degrade by **-10.0%** and **-16.7%**, showing that uniform 4-bit quantization without layer-tiered protection (cf. CacheGen) erodes both precision-sensitive recall and refusal calibration.

![QServe KV4 LongMemEval Diagnostics](../../figures/wp3/qserve_kv4/longmem_diagnostics.png)

---

## 3. WP-4 Co-Design Takeaway

QServe KV4 offers the best **latency-to-memory** ratio among sub-5-bit quantizers (**67.32 ms/tok** TPOT, **23.0%** peak VRAM reduction at 32K), but uniform 4-bit quantization with `alpha=0.5` incurs **29** LongMemEval regressions (**48.7%** accuracy). In WP-4, QServe KV4's fast group-wise dequantization should be combined with layer-tiered bit allocation (keeping shallow layers at 8-bit) or calibrated per-layer SmoothAttention scaling to recover long-context reasoning fidelity.

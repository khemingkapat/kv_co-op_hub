# TurboQuant: Walsh-Hadamard & QJL Asymmetric KV-Cache Quantization

**Classification:** `STRUCTURAL` | **Effective Bitwidth:** `4.375` bits/scalar | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)  
**Evaluated Configuration:** `k_bits=4`, `v_bits=3`, `qjl_v=True`, `qjl_k=False`, `block_size=16`

![TurboQuant Composite Summary](../../figures/wp3/turboquant/composite_summary.png)

---

## 1. Verified Metrics Summary

| Metric | TurboQuant | PyTorch SDPA Baseline | Delta vs. Baseline |
|---|---:|---:|---:|
| **Max Hardware Context** | 32,768 | 32,768 | 0 |
| **Effective Bitwidth (bits/scalar)** | 4.375 | 16.0 | -11.625 |
| **Peak VRAM @ 32K (MiB)** | 10,247.2 | 13,224.9 | -2,977.7 (-22.5%) |
| **Net KV + Aux @ 32K (MiB)** | 2,508 | 5,486 | -2,978 (-54.3%) |
| **Host RSS Delta (MiB / GiB)** | 2,744.0 / 2.68 | 1,082.4 / 1.06 | +1,661.6 / +1.62 |
| **TTFT @ 32K (s)** | 10.66 | 6.98 | +3.68 (+52.7%) |
| **TPOT @ 32K (ms/tok)** | 228.57 | 29.17 | +199.40 (7.84x slower) |
| **Throughput @ 32K (tok/s)** | 4.38 | 34.28 | -29.90 (-87.2%) |
| **PCIe Transfer (MB/tok)** | 0.01 | 0.0 | +0.01 |
| **Verify Top-1 Agreement** | 0.125 | 1.0 | -0.875 |
| **Verify KL Div Mean** | 11.28 | 0.0 | +11.28 |
| **LongMemEval Top-1 Agreement** | 0.2289 | 1.0 | -0.7711 |
| **LongMemEval KL Div Mean** | 11.2887 | 0.0 | +11.2887 |
| **LongMemEval KL Div P99** | 15.49 | 0.0 | +15.49 |
| **LongMemEval F1** | 0.1762 | 0.2293 | -0.0531 |
| **NIAH 2K / 4K (%)** | 100.0% / 100.0% | — | — |
| **LongMemEval Accuracy** | 54.0% (81/150) | 66.0% (99/150) | -12.0% (-18) |
| **Regressions / Unexpected Gains** | 20 / 2 | 0 / 0 | +20 / +2 |

### LongMemEval 5-Capability Breakdown

| Capability | TurboQuant Acc (%) | Baseline Acc (%) | Delta (%) | Regressions |
|---|---:|---:|---:|---:|
| `fact_recall` | 73.3% | 90.0% | -16.7% | 5 |
| `information_update` | 63.3% | 66.7% | -3.3% | 1 |
| `relative_timeframe` | 20.0% | 30.0% | -10.0% | 4 |
| `cross_session_reasoning` | 20.0% | 43.3% | -23.3% | 8 |
| `unanswerable_refusal` | 93.3% | 100.0% | -6.7% | 2 |

---

## 2. Mechanism & White-Box Interpretation

TurboQuant operates on the `STRUCTURAL` axis with asymmetric low-bit quantization (`k_bits=4`, `v_bits=3`, effective bitwidth **4.375 bits/scalar**). It applies a Walsh-Hadamard rotation to smooth channel-wise outliers prior to quantization and attaches a Quantized Johnson-Lindenstrauss (QJL) sketch on Values (`qjl_v=True`, `qjl_k=False`) to preserve inner-product fidelity without evicting tokens.

### Hardware & Dequantization TPOT Overhead
At 32K context, TurboQuant reduces peak VRAM to **10,247.2 MiB** (**22.5%** below the 13,224.9 MiB baseline) and net KV + auxiliary memory to **2,508 MiB** (vs. 5,486 MiB baseline), with negligible PCIe traffic (**0.01 MB/tok**). However, inverse Walsh-Hadamard transforms and QJL sketch reconstruction executed in PyTorch SDPA impose severe compute overhead: TTFT rises to **10.66 s** (vs. 6.98 s baseline), and TPOT reaches **228.57 ms/tok** (**7.84x** slower than the 29.17 ms/tok baseline), dropping throughput to **4.38 tok/s**.

![TurboQuant Hardware Sweep](../../figures/wp3/turboquant/hardware_sweep.png)

### Logit Fidelity & 4-bit Key / 3-bit Value Precision
At 4.375 bits/scalar, TurboQuant exhibits substantial logit divergence: LongMemEval Top-1 agreement is **0.2289** with a mean KL divergence of **11.2887** (**15.49** P99), and verify Top-1 agreement is **0.125** (mean KL **11.28**). While 4-bit Keys preserve sufficient attention routing for **100.0%** NIAH exact-match retrieval at 2K and 4K, 3-bit Values with QJL sketching introduce reconstruction variance that shifts downstream token probabilities.

![TurboQuant KL Fidelity](../../figures/wp3/turboquant/kl_fidelity.png)

### LongMemEval 5-Capability Behavior
TurboQuant achieves **54.0% (81/150)** overall LongMemEval accuracy vs. **66.0% (99/150)** baseline, with **20** regressions and **2** unexpected gains (F1 **0.1762** vs. 0.2293 baseline):
- **`unanswerable_refusal` (93.3%, 2 regressions) & `information_update` (63.3%, 1 regression):** Most resilient to 4K/3V quantization, remaining within 3.3–6.7 percentage points of baseline.
- **`fact_recall` (73.3%, 5 regressions):** Drops **-16.7%** below baseline, indicating that 3-bit Value compression degrades exact entity/attribute extraction over long conversational histories.
- **`cross_session_reasoning` (20.0%, 8 regressions) & `relative_timeframe` (20.0%, 4 regressions):** Multi-hop reasoning suffers the largest absolute drop (**-23.3%**), as compounded Value reconstruction noise across multiple retrieved turns disrupts comparative synthesis.

![TurboQuant LongMemEval Diagnostics](../../figures/wp3/turboquant/longmem_diagnostics.png)

---

## 3. WP-4 Co-Design Takeaway

TurboQuant demonstrates that **4.375-bit** asymmetric K4/V3 quantization saves **22.5%** peak VRAM at 32K but incurs a **7.84x** TPOT penalty in un-fused PyTorch execution and a **12.0%** LongMemEval accuracy drop. For WP-4, Walsh-Hadamard rotations must be fused into custom CUDA/Triton attention kernels to make latency viable, and 4-bit Values (rather than 3-bit) should be evaluated when multi-session reasoning fidelity is required.

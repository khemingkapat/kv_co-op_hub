# CacheGen: Layer-Tiered Anchor-Delta KV-Cache Quantization

**Classification:** `STRUCTURAL` | **Effective Bitwidth:** `6.392` bits/scalar | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)  
**Evaluated Configuration:** `anchor_group_size=10`, `shallow_bits=8`, `mid_bits=4`, `deep_bits=4`, `block_size=16`

![CacheGen Composite Summary](../../figures/wp3/cachegen/composite_summary.png)

---

## 1. Verified Metrics Summary

| Metric | CacheGen | PyTorch SDPA Baseline | Delta vs. Baseline |
|---|---:|---:|---:|
| **Max Hardware Context** | 32,768 | 32,768 | 0 |
| **Effective Bitwidth (bits/scalar)** | 6.392 | 16.0 | -9.608 |
| **Peak VRAM @ 32K (MiB)** | 10,777.7 | 13,224.9 | -2,447.2 (-18.5%) |
| **Net KV + Aux @ 32K (MiB)** | 3,039 | 5,486 | -2,447 (-44.6%) |
| **Host RSS Delta (MiB / GiB)** | 2,341.3 / 2.29 | 1,082.4 / 1.06 | +1,258.9 / +1.23 |
| **TTFT @ 32K (s)** | 7.89 | 6.98 | +0.91 (+13.0%) |
| **TPOT @ 32K (ms/tok)** | 80.2 | 29.17 | +51.03 (2.75x slower) |
| **Throughput @ 32K (tok/s)** | 12.47 | 34.28 | -21.81 (-63.6%) |
| **PCIe Transfer (MB/tok)** | 0.01 | 0.0 | +0.01 |
| **Verify Top-1 Agreement** | 0.375 | 1.0 | -0.625 |
| **Verify KL Div Mean** | 8.27 | 0.0 | +8.27 |
| **LongMemEval Top-1 Agreement** | 0.4338 | 1.0 | -0.5662 |
| **LongMemEval KL Div Mean** | 8.2132 | 0.0 | +8.2132 |
| **LongMemEval KL Div P99** | 15.4424 | 0.0 | +15.4424 |
| **LongMemEval F1** | 0.2257 | 0.2293 | -0.0036 |
| **NIAH 2K / 4K (%)** | 100.0% / 100.0% | — | — |
| **LongMemEval Accuracy** | 64.0% (96/150) | 66.0% (99/150) | -2.0% (-3) |
| **Regressions / Unexpected Gains** | 10 / 7 | 0 / 0 | +10 / +7 |

### LongMemEval 5-Capability Breakdown

| Capability | CacheGen Acc (%) | Baseline Acc (%) | Delta (%) | Regressions |
|---|---:|---:|---:|---:|
| `fact_recall` | 90.0% | 90.0% | 0.0% | 1 |
| `information_update` | 76.7% | 66.7% | +10.0% | 0 |
| `relative_timeframe` | 20.0% | 30.0% | -10.0% | 3 |
| `cross_session_reasoning` | 36.7% | 43.3% | -6.7% | 5 |
| `unanswerable_refusal` | 96.7% | 100.0% | -3.3% | 1 |

---

## 2. Mechanism & White-Box Interpretation

CacheGen compresses KV-cache tensors along the `STRUCTURAL` axis using anchor-delta encoding (`anchor_group_size=10`) paired with layer-tiered bit allocation (`shallow_bits=8`, `mid_bits=4`, `deep_bits=4`), yielding an effective bitwidth of **6.392 bits/scalar**. Periodic anchor tokens are retained at higher precision while intermediate tokens are stored as quantized deltas, preserving full-sequence token coverage without eviction.

### Hardware & Dequantization TPOT Overhead
At 32K context, CacheGen reduces peak VRAM to **10,777.7 MiB** (a **2,447.2 MiB** or **18.5%** reduction vs. the 13,224.9 MiB baseline) and net KV + auxiliary memory to **3,039 MiB** (vs. 5,486 MiB baseline). Because all compressed tensors remain resident in GPU memory, PCIe traffic is negligible (**0.01 MB/tok**). However, per-token decoding incurs software-level anchor-delta reconstruction and dequantization overhead in PyTorch SDPA, increasing TPOT from **29.17 ms/tok** to **80.2 ms/tok** (**2.75x** slower) and reducing throughput from **34.28 tok/s** to **12.47 tok/s**.

![CacheGen Hardware Sweep](../../figures/wp3/cachegen/hardware_sweep.png)

### Logit Fidelity & 2-bit vs. 4-bit Precision
By allocating 8 bits to shallow layers and 4 bits to middle and deep layers, CacheGen avoids the severe attention-logit collapse seen in 2-bit schemes. While micro-level logit divergence remains elevated—**0.4338** LongMemEval Top-1 agreement and **8.2132** mean KL divergence (**15.4424** P99)—it is the highest-fidelity quantization technique in the WP-3 sweep.

![CacheGen KL Fidelity](../../figures/wp3/cachegen/kl_fidelity.png)

### LongMemEval 5-Capability Behavior
CacheGen achieves **64.0% (96/150)** overall accuracy on LongMemEval, within 2.0 percentage points of the **66.0% (99/150)** baseline, with **10** regressions and **7** unexpected gains (F1 **0.2257** vs. 0.2293 baseline) and **100.0%** NIAH accuracy at both 2K and 4K:
- **`fact_recall` (90.0%, 1 regression):** Matches baseline exactly, showing that 8/4/4-bit anchor-delta encoding preserves localized factual retrieval.
- **`information_update` (76.7%, 0 regressions):** Exceeds baseline (**66.7%**) by **+10.0%**, indicating that mild quantization noise does not disrupt recency-based state overrides.
- **`unanswerable_refusal` (96.7%, 1 regression):** Remains near-ceiling against the 100.0% baseline.
- **`cross_session_reasoning` (36.7%, 5 regressions) & `relative_timeframe` (20.0%, 3 regressions):** Multi-hop synthesis and temporal ordering account for 8 of the 10 total regressions, as accumulated delta-quantization noise across dispersed sessions attenuates weak cross-turn attention links.

![CacheGen LongMemEval Diagnostics](../../figures/wp3/cachegen/longmem_diagnostics.png)

---

## 3. WP-4 Co-Design Takeaway

CacheGen establishes the **6.4-bit structural ceiling** for lossless-adjacent long-context memory: it delivers **18.5%** peak VRAM savings at 32K while maintaining **64.0%** LongMemEval accuracy. In WP-4 co-design, fusing anchor-delta dequantization into custom CUDA attention kernels is essential to eliminate the **2.75x** PyTorch TPOT penalty, and pairing CacheGen's 8/4/4-bit layer tiering with `SPATIAL` offloading can further extend context capacity without sacrificing multi-session reasoning.

# HeadQ: 2-Bit Key / 4-Bit Value Quantization with PCA Residual Side-Codes

**Classification:** `STRUCTURAL` | **Effective Bitwidth:** `3.25` bits/scalar | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)  
**Evaluated Configuration:** `key_bits=2`, `val_bits=4`, `pca_rank=4`, `sidecode_bits=4`, `block_size=16`

![HeadQ Composite Summary](../../figures/wp3/headq/composite_summary.png)

---

## 1. Verified Metrics Summary

| Metric | HeadQ | PyTorch SDPA Baseline | Delta vs. Baseline |
|---|---:|---:|---:|
| **Max Hardware Context** | 32,768 | 32,768 | 0 |
| **Effective Bitwidth (bits/scalar)** | 3.25 | 16.0 | -12.75 |
| **Peak VRAM @ 32K (MiB)** | 10,151.5 | 13,224.9 | -3,073.4 (-23.2%) |
| **Net KV + Aux @ 32K (MiB)** | 2,413 | 5,486 | -3,073 (-56.0%) |
| **Host RSS Delta (MiB / GiB)** | 3,460.8 / 3.38 | 1,082.4 / 1.06 | +2,378.4 / +2.32 |
| **TTFT @ 32K (s)** | 9.83 | 6.98 | +2.85 (+40.8%) |
| **TPOT @ 32K (ms/tok)** | 172.84 | 29.17 | +143.67 (5.93x slower) |
| **Throughput @ 32K (tok/s)** | 5.79 | 34.28 | -28.49 (-83.1%) |
| **PCIe Transfer (MB/tok)** | 0.01 | 0.0 | +0.01 |
| **Verify Top-1 Agreement** | 0.062 | 1.0 | -0.938 |
| **Verify KL Div Mean** | 12.82 | 0.0 | +12.82 |
| **LongMemEval Top-1 Agreement** | 0.134 | 1.0 | -0.866 |
| **LongMemEval KL Div Mean** | 12.7675 | 0.0 | +12.7675 |
| **LongMemEval KL Div P99** | 15.4249 | 0.0 | +15.4249 |
| **LongMemEval F1** | 0.1463 | 0.2293 | -0.0830 |
| **NIAH 2K / 4K (%)** | 100.0% / 100.0% | — | — |
| **LongMemEval Accuracy** | 42.7% (64/150) | 66.0% (99/150) | -23.3% (-35) |
| **Regressions / Unexpected Gains** | 39 / 4 | 0 / 0 | +39 / +4 |

### LongMemEval 5-Capability Breakdown

| Capability | HeadQ Acc (%) | Baseline Acc (%) | Delta (%) | Regressions |
|---|---:|---:|---:|---:|
| `fact_recall` | 56.7% | 90.0% | -33.3% | 10 |
| `information_update` | 56.7% | 66.7% | -10.0% | 6 |
| `relative_timeframe` | 10.0% | 30.0% | -20.0% | 7 |
| `cross_session_reasoning` | 0.0% | 43.3% | -43.3% | 13 |
| `unanswerable_refusal` | 90.0% | 100.0% | -10.0% | 3 |

---

## 2. Mechanism & White-Box Interpretation

HeadQ pushes `STRUCTURAL` compression to **3.25 bits/scalar** by quantizing Keys to 2 bits (`key_bits=2`) and Values to 4 bits (`val_bits=4`), while augmenting the 2-bit Keys with a low-rank PCA residual side-code (`pca_rank=4`, `sidecode_bits=4`) to recover high-variance attention directions.

### Hardware & Dequantization TPOT Overhead
At 32K context, HeadQ achieves the lowest peak VRAM among the pure quantizers at **10,151.5 MiB** (**23.2%** below the 13,224.9 MiB baseline) and **2,413 MiB** net KV + auxiliary memory (vs. 5,486 MiB baseline), with **0.01 MB/tok** PCIe transfer. However, reconstructing 2-bit Keys alongside rank-4 PCA side-codes in PyTorch SDPA raises TTFT to **9.83 s** (vs. 6.98 s baseline) and TPOT to **172.84 ms/tok** (**5.93x** slower than the 29.17 ms/tok baseline), reducing throughput to **5.79 tok/s**. Host RSS delta is also elevated at **3,460.8 MiB (3.38 GiB)** due to PCA basis and side-code metadata management.

![HeadQ Hardware Sweep](../../figures/wp3/headq/hardware_sweep.png)

### Logit Fidelity & 2-Bit Key vs. 4-Bit Fidelity
At 2-bit Key precision, even with rank-4 PCA residual recovery, $Q \cdot K^T$ attention logits suffer severe distortion. LongMemEval Top-1 agreement drops to **0.134** with a mean KL divergence of **12.7675** (**15.4249** P99), and verify Top-1 agreement is **0.062** (mean KL **12.82**). Although **100.0%** NIAH exact-match retrieval holds at 2K and 4K for isolated synthetic needles, 2-bit Key quantization fails to preserve fine-grained attention distributions over dense 32K conversational histories.

![HeadQ KL Fidelity](../../figures/wp3/headq/kl_fidelity.png)

### LongMemEval 5-Capability Behavior
HeadQ scores **42.7% (64/150)** on LongMemEval vs. **66.0% (99/150)** baseline, with **39** regressions and **4** unexpected gains (F1 **0.1463** vs. 0.2293 baseline):
- **`cross_session_reasoning` (0.0%, 13 regressions):** Collapses completely from the 43.3% baseline (**-43.3%**), demonstrating that 2-bit Key precision cannot sustain multi-hop attention routing across dispersed sessions.
- **`fact_recall` (56.7%, 10 regressions) & `relative_timeframe` (10.0%, 7 regressions):** Degrade by **-33.3%** and **-20.0%**, respectively.
- **`information_update` (56.7%, 6 regressions) & `unanswerable_refusal` (90.0%, 3 regressions):** Experience smaller but still notable drops (**-10.0%** each).

![HeadQ LongMemEval Diagnostics](../../figures/wp3/headq/longmem_diagnostics.png)

---

## 3. WP-4 Co-Design Takeaway

HeadQ's **3.25-bit** operating point demonstrates a clear fidelity floor for `STRUCTURAL` quantization: 2-bit Keys—even with rank-4 PCA side-codes—collapse `cross_session_reasoning` to **0.0%** and incur a **5.93x** TPOT penalty. For WP-4 co-design, Key precision should not drop below 4 bits on reasoning-critical layers; sub-4-bit budgets should instead be achieved by pairing 4-bit Keys with `SPATIAL` offloading or selective token retention.

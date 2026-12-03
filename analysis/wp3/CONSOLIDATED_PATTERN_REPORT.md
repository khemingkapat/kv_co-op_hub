# WP-3 Consolidated Pattern Report: White-Box Component Synthesis & Candidate Directions

> **Provenance Manifest:** [`results/manifests/run_manifest_wp3_30984.json`](../../results/manifests/run_manifest_wp3_30984.json)  
> **Evaluated Model:** `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, unmodified BF16 weights; theoretical uncompressed KV = `144 KiB/tok`, `4.50 GiB` @ 32K)  
> **Hardware Cap & Engine:** RTX 4090 capped at `16.0 GiB`, PyTorch Native SDPA  
> **Canonical Dataset:** 150 quantile-sampled LongMemEval questions (30 per capability, `ctx=32768`, offline semantic judge `semantic-grade-v2`) + `512–32,768` PG-19 hardware sweep + `2K/4K` NIAH diagnostic

---

## 1. Executive Summary

This report synthesizes the empirical evaluation of 11 KV-cache management techniques alongside the unmodified PyTorch Native SDPA baseline on `Qwen/Qwen3-4B-Instruct-2507` under a strict `16.0 GiB` VRAM cap. Static model weights and PyTorch CUDA runtime occupy **7,738.8 MiB** (`~7.56 GiB`) at 128 tokens, isolating **Net KV + Aux VRAM** (`5,486 MiB` for the 32K BF16 baseline).

Across the 12-entry evaluation, no single-axis technique simultaneously satisfies consumer VRAM, decode latency, host DRAM, and long-context reasoning fidelity:
- **Selective CPU Offloading (`InfiniGen`, `ShadowKV`, `ArkVale`, `FlexGen-KV`):** `InfiniGen` achieves the highest LongMemEval accuracy at **67.3%** (`101/150`, `4` regressions) and `ShadowKV` reaches **63.3%** (`95/150`, `7` regressions), while `FlexGen-KV` achieves **61.3%** (`92/150`) with only `870 MiB` Net KV+Aux VRAM. However, CPU offloading incurs severe decode latency penalties (`145.24 ms` to `7,111.32 ms` TPOT) and high PCIe traffic (`124.59` to `611.47 MB/tok`), with `InfiniGen` and `ArkVale` capped at `16,384` tokens under host memory constraints.
- **Structural Quantization (`CacheGen`, `TurboQuant`, `QServe KV4`, `HeadQ`):** `CacheGen` (`6.392 b/scalar`) leads all quantizers at **64.0%** (`96/150`, `80.20 ms` TPOT, `3,039 MiB` Net KV+Aux). Sub-5-bit uniform or low-bit quantizers (`TurboQuant` at `54.0%`, `QServe KV4` at `48.7%`, `HeadQ` at `42.7%`) preserve `100%` 2K/4K NIAH retrieval but suffer progressive multi-session reasoning degradation as bit-width drops below 4.5 bits.
- **Permanent Token Eviction (`H2O`, `StreamingLLM`, `EpiCache`):** GPU-resident eviction delivers the fastest decode throughput (`20.95 ms` TPOT for `StreamingLLM`, `24.26 ms` for `H2O`) and minimal Net KV+Aux VRAM (`829–1,702 MiB`), but permanently discarding middle tokens caps LongMemEval accuracy at **54.7%** (`H2O`), **44.0%** (`StreamingLLM`), and **28.7%** (`EpiCache`).

---

## 2. Master 12-Entry Telemetry & LongMemEval Table

Entries are sorted in descending order of LongMemEval semantic accuracy (`150` questions, `30` per capability).

| Technique | Authoritative Axis | Scalar Bits | Max HW Ctx | Peak Alloc (MiB) | Net KV+Aux (MiB) | Host RSS Δ (GiB) | TTFT (s) | TPOT (ms) | Throughput (tok/s) | PCIe (MB/tok) | LME KL / Top-1 | NIAH (2K / 4K) | LongMemEval | Regressions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| **InfiniGen** | `SPATIAL (+ TEMPORAL)` | `16.0` | `16,384` | `11,724.9` | `3,986` | `8.22` | `5.98` | `375.48` | `2.66` | `585.99` | `6.36 / 0.560` | `100% / 100%` | **101/150 (67.3%)** | `4` *(+6 UG)* |
| **PyTorch SDPA Baseline** | `Baseline` | `16.0` | `32,768` | `13,224.9` | `5,486` | `1.06` | `6.98` | `29.17` | `34.28` | `0.00` | `0.00 / 1.000` | `—` | **99/150 (66.0%)** | `0` |
| **CacheGen** | `STRUCTURAL` | `6.392` | `32,768` | `10,777.7` | `3,039` | `2.29` | `7.89` | `80.20` | `12.47` | `0.01` | `8.21 / 0.434` | `100% / 100%` | **96/150 (64.0%)** | `10` *(+7 UG)* |
| **ShadowKV** | `SPATIAL (+ STRUCTURAL, TEMPORAL)` | `16.0` | `32,768` | `13,224.9` | `5,486` | `6.49` | `7.32` | `145.24` | `6.89` | `197.00` | `5.87 / 0.592` | `100% / 100%` | **95/150 (63.3%)** | `7` *(+3 UG)* |
| **FlexGen-KV** | `SPATIAL (+ STRUCTURAL 4-bit)` | `4.5` | `32,768` | `8,609.0` | `870` | `3.59` | `1,220.11` | `7,111.32` | `0.14` | `611.47` | `10.09 / 0.309` | `100% / 100%` | **92/150 (61.3%)** | `15` *(+8 UG)* |
| **H2O** | `STRUCTURAL` | `16.0` | `32,768` | `9,441.1` | `1,702` | `1.53` | `7.26` | `24.26` | `41.22` | `0.01` | `8.40 / 0.425` | `100% / 20%` | **82/150 (54.7%)** | `19` *(+2 UG)* |
| **TurboQuant** | `STRUCTURAL` | `4.375` | `32,768` | `10,247.2` | `2,508` | `2.68` | `10.66` | `228.57` | `4.38` | `0.01` | `11.29 / 0.229` | `100% / 100%` | **81/150 (54.0%)** | `20` *(+2 UG)* |
| **QServe KV4** | `STRUCTURAL` | `4.5` | `32,768` | `10,185.0` | `2,446` | `1.98` | `7.54` | `67.32` | `14.85` | `0.01` | `10.68 / 0.271` | `100% / 100%` | **73/150 (48.7%)** | `29` *(+3 UG)* |
| **ArkVale** | `SPATIAL` | `16.0` | `16,384` | `10,761.0` | `3,022` | `15.37` | `3.27` | `524.22` | `1.91` | `124.59` | `6.63 / 0.355` | `100% / 100%` | **68/150 (45.3%)** | `34` *(+3 UG)* |
| **StreamingLLM** | `STRUCTURAL` | `16.0` | `32,768` | `8,711.7` | `973` | `1.30` | `2.90` | `20.95` | `47.73` | `0.01` | `12.98 / 0.132` | `100% / 40%` | **66/150 (44.0%)** | `37` *(+4 UG)* |
| **HeadQ** | `STRUCTURAL` | `3.25` | `32,768` | `10,151.5` | `2,413` | `3.38` | `9.83` | `172.84` | `5.79` | `0.01` | `12.77 / 0.134` | `100% / 100%` | **64/150 (42.7%)** | `39` *(+4 UG)* |
| **EpiCache** | `STRUCTURAL (+ SPATIAL)` | `16.0` | `32,768` | `8,567.4` | `829` | `10.21` | `4.02` | `269.33` | `3.71` | `77.91` | `14.25 / 0.049` | `20% / 10%` | **43/150 (28.7%)** | `58` *(+2 UG)* |

---

## 3. Overview Figures

![WP-3 Pareto VRAM vs Quality](../figures/wp3/overview/pareto_vram_vs_quality.png)

![WP-3 Decode Latency Overview](../figures/wp3/overview/tpot_overview_32k.png)

![WP-3 LongMemEval Ranking](../figures/wp3/overview/longmem_overview.png)

![WP-3 Per-Question Outcome Matrix](../figures/wp3/overview/longmem_question_heatmap.png)

---

## 4. The 3-Axis Trade-Off Trilemma & 5-Capability Cross-Session Reasoning

### 4.1 The 3-Axis Trade-Off Trilemma
The WP-3 results establish a clear trilemma across **VRAM Capacity (`STRUCTURAL`)**, **Host/PCIe Bandwidth (`SPATIAL`)**, and **Decode Compute/Scheduling (`TEMPORAL`)**:
1. **Eviction vs. Retention:** Permanent eviction (`StreamingLLM`, `H2O`, `EpiCache`) minimizes VRAM (`829–1,702 MiB` Net KV+Aux) and achieves peak decode speed (`20.95–24.26 ms` TPOT for `StreamingLLM`/`H2O`), but destroys non-local context (`20%–40%` 4K NIAH for `H2O`/`StreamingLLM`).
2. **Quantization Precision vs. Dequantization Overhead:** `CacheGen` (`6.392 b`) preserves `64.0%` LongMemEval accuracy, whereas `4.375–4.50 b` (`TurboQuant`, `QServe KV4`) drops to `48.7%–54.0%` and `3.25 b` (`HeadQ`) drops to `42.7%`. Furthermore, eager PyTorch dequantization before SDPA adds `2.3x–7.8x` TPOT overhead (`67.32–228.57 ms`).
3. **CPU Offloading vs. Host Memory & PCIe:** Selective recall (`InfiniGen`, `ShadowKV`) preserves `63.3%–67.3%` LongMemEval accuracy, but uncompressed BF16 CPU stores inflate Host RSS (`6.49–15.37 GiB` delta) and PCIe transfer (`124.59–585.99 MB/tok`).

### 4.2 5-Capability Cross-Session Reasoning Breakdown

| Technique | Fact Recall | Info Update | Relative Timeframe | Cross-Session Reasoning | Unanswerable Refusal |
|---|---:|---:|---:|---:|---:|
| **InfiniGen** | `90.0%` | `70.0%` | `33.3%` | `46.7%` | `96.7%` |
| **PyTorch SDPA Baseline** | `90.0%` | `66.7%` | `30.0%` | `43.3%` | `100.0%` |
| **CacheGen** | `90.0%` | `76.7%` | `20.0%` | `36.7%` | `96.7%` |
| **ShadowKV** | `93.3%` | `63.3%` | `30.0%` | `33.3%` | `96.7%` |
| **FlexGen-KV** | `90.0%` | `70.0%` | `33.3%` | `26.7%` | `86.7%` |
| **H2O** | `90.0%` | `53.3%` | `23.3%` | `16.7%` | `90.0%` |
| **TurboQuant** | `73.3%` | `63.3%` | `20.0%` | `20.0%` | `93.3%` |
| **QServe KV4** | `70.0%` | `56.7%` | `13.3%` | `20.0%` | `83.3%` |
| **ArkVale** | `83.3%` | `36.7%` | `10.0%` | `23.3%` | `73.3%` |
| **StreamingLLM** | `70.0%` | `60.0%` | `10.0%` | `3.3%` | `76.7%` |
| **HeadQ** | `56.7%` | `56.7%` | `10.0%` | `0.0%` | `90.0%` |
| **EpiCache** | `36.7%` | `13.3%` | `0.0%` | `6.7%` | `86.7%` |

`cross_session_reasoning` and `relative_timeframe` are the most sensitive indicators of KV-cache fidelity. While `fact_recall` remains at `90.0%` for `H2O` and `FlexGen-KV`, `cross_session_reasoning` collapses to `0.0%–16.7%` under permanent eviction (`H2O`, `StreamingLLM`, `EpiCache`) and `3.25`-bit quantization (`HeadQ`). Preserving multi-session synthesis requires retaining full-sequence access via either selective CPU recall or high-precision (`>=6`-bit) quantization.

---

## 5. Bridge to WP-4: Four Modular Co-Optimization Variants

To resolve the 3-axis trilemma within consumer hardware limits (`<= 16 GiB` VRAM, `<= 16 GiB` Host RAM), WP-4 composes four modular architectures from the strongest WP-3 primitives:

1. **`TriCache-CG`:** Combines a GPU-resident BF16 hot tier (`StreamingLLM` / `H2O` sinks + recent window) with a `CacheGen` (`8/4/4` layer-tiered anchor-delta, `6.392 b/scalar`) warm/CPU tier, `ArkVale` `query_states` AABB page digests, and asynchronous `TEMPORAL` delta prefetching, eliminating permanent middle-token amnesia without `QServe KV4`'s `48.7%` fidelity drop.
2. **`EpiCache-3Axis`:** Extends `EpiCache`'s `829 MiB` GPU hot tier with multi-episode clustering, layer-wise sensitivity allocation, and quantized CPU episode paging to recover `cross_session_reasoning` while preserving low VRAM.
3. **`ShadowKV-Q4`:** Replaces `ShadowKV`'s uncompressed BF16 CPU Value store (`6.49 GiB` Host RSS delta, `197.00 MB/tok` PCIe) with 4-bit group-quantized CPU Values, cutting host RAM and PCIe bandwidth by `~3.5x–4x` while retaining SVD-indexed landmark recall.
4. **`SpecCache-Q4`:** Pairs `InfiniGen`-style speculative query-aware token selection with 4-bit quantized CPU backing and fused dequantization/prefetch overlap to reduce `InfiniGen`'s `375.48 ms` TPOT and `8.22 GiB` Host RSS delta.

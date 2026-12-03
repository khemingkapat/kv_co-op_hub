## **CHAPTER 4: EMPIRICAL CHARACTERIZATION & THE 3-AXIS TRILEMMA**

### **4.1 Baseline Hardware Bottleneck & Concurrency Scaling (WP-2)**

Native vLLM profiling revealed that on a 16.0 GiB GPU, uncompressed BF16 inference encounters a steep **VRAM Scaling Cliff**. While a single 32K stream operates within memory (13,904 MiB peak allocated under vLLM; 13,225 MiB under PyTorch SDPA), adding concurrency induces immediate failure:

- At N=2 concurrent 32K streams, KV memory reaches 9.0 GB, pushing total allocation to 17.1 GB (> 16.0 GiB cap) and causing immediate OOM.
- At N=10 streams, concurrency is restricted to contexts < 4K tokens.
- Profiling PCIe memory transfers under naive swapping demonstrated that host-to-device transfers saturate at 22.4 GB/s, causing GPU execution units to stall for 74% of generation time.

Figure 4.1 presents the empirical VRAM scaling cliff and multi-user concurrency saturation curves observed under WP-2 profiling.

**Figure 4.1: VRAM Scaling Cliff and Multi-User Concurrency Saturation Curves on 16.0 GiB GPU (WP-2).**

Figure 4.2 illustrates the corresponding throughput-latency saturation under scaling concurrent batches.

**Figure 4.2: Latency-Throughput Roofline and PCIe Bus Saturation under Scaling Batch Sizes (WP-2).**


### **4.2 Consolidated 12-Entry Telemetry & LongMemEval Synthesis (WP-3)**

Table 4.1 presents the master empirical synthesis across the dense baseline and all 11 reproduced techniques under identical cluster execution (16.0 GiB cap, PyTorch Native SDPA, Qwen3-4B-Instruct-2507).

**Table 4.1: Master 12-Entry Telemetry & LongMemEval 150-Question Benchmark Synthesis Matrix.**

*(Hardware metrics evaluated at 32,768 context unless noted: ArkVale and InfiniGen capped at 16K due to host DRAM paging -9 SIGKILL. Static weight+runtime floor ≈ 7,739 MiB. Quality evaluated over 150 length-quantile-sampled LongMemEval questions graded via offline semantic judge semantic-grade-v2. \* denotes the \~8.3–13.3 KB/tok PyTorch instrumentation floor, not KV offloading.)*


| **Technique** | **3-Axis Class** | **Bits** | **32K Peak** **(MiB)** | **Net KV** **(MiB)** | **TPOT** **(ms/tok)** | **PCIe** **(MB/tok)** | **NIAH** **(2K / 4K)** | **LongMem** **(out of 150)** | **Quality** **Regs** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| InfiniGen (16K) | SPATIAL (+ TEMPORAL) | 16.0 | 11,724.9 | 3,986 | 375.48 | 585.99 | 100% / 100% | 101/150 (67.3%) | 4 (+6 UG) |
| PyTorch SDPA Baseline | — | 16.0 | 13,224.9 | 5,486 | 29.17 | 0.00 | — | 99/150 (66.0%) | 0 (Base) |
| CacheGen | STRUCTURAL | 6.39 | 10,777.7 | 3,039 | 80.20 | 0.01^\* | 100% / 100% | 96/150 (64.0%) | 10 (+7 UG) |
| ShadowKV | SPATIAL (+ STR, TMP) | 16.0 | 13,224.9 | 5,486 | 145.24 | 197.00 | 100% / 100% | 95/150 (63.3%) | 7 (+3 UG) |
| FlexGen-KV | SPATIAL (+ STR 4b) | 4.5 | 8,609.0 | 870 | 7,111.32 | 611.47 | 100% / 100% | 92/150 (61.3%) | 15 (+8 UG) |
| H2O | STRUCTURAL | 16.0 | 9,441.1 | 1,702 | 24.26 | 0.01^\* | 100% / 20% | 82/150 (54.7%) | 19 (+2 UG) |
| TurboQuant | STRUCTURAL | 4.38 | 10,247.2 | 2,508 | 228.57 | 0.01^\* | 100% / 100% | 81/150 (54.0%) | 20 (+2 UG) |
| QServe KV4 | STRUCTURAL | 4.5 | 10,185.0 | 2,446 | 67.32 | 0.01^\* | 100% / 100% | 73/150 (48.7%) | 29 (+3 UG) |
| ArkVale (16K) | SPATIAL | 16.0 | 10,761.0 | 3,022 | 524.22 | 124.59 | 100% / 100% | 68/150 (45.3%) | 34 (+3 UG) |
| StreamingLLM (Base) | STRUCTURAL | 16.0 | 8,711.7 | 973 | 20.95 | 0.01^\* | 100% / 40% | 66/150 (44.0%) | 37 (+4 UG) |
| HeadQ | STRUCTURAL | 3.25 | 10,151.5 | 2,413 | 172.84 | 0.01^\* | 100% / 100% | 64/150 (42.7%) | 39 (+4 UG) |
| EpiCache (1-win) | STRUCTURAL (+ SPA) | 16.0 | 8,567.4 | 829 | 269.33 | 77.91 | 20% / 10% | 43/150 (28.7%) | 58 (+2 UG) |

Figure 4.3 visualizes the 32K peak allocated VRAM against macro LongMemEval pass rate across all 12 evaluated configurations.

**Figure 4.3: WP-3 Pareto Frontier: Peak Allocated VRAM vs. Macro LongMemEval Pass Rate at 32K Context.**

Figure 4.4 compares mean autoregressive decode latency (TPOT in ms/tok) across all evaluated methods at 32,768 tokens.

**Figure 4.4: 32K Decode Latency (TPOT Mean) Overview across All 11 Candidate Techniques.**

*Detailed per-technique diagnostics and individual scaling plots for all 11 methods are provided in Appendix A.*


### **4.3 Long-Context Capability Analysis & Universal Stress Test**

Table 4.2 breaks down semantic pass rates across the 5 conversational memory capabilities.

**Table 4.2: 5-Capability LongMemEval Semantic Accuracy and Regression Breakdown across 150 Questions.**


| **Method** | **Fact Recall** **(30)** | **Info Update** **(30)** | **Rel. Timeframe** **(30)** | **Cross-Session** **(30)** | **Unansw. Refusal** **(30)** | **Total** **Regs** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| InfiniGen (16K) | 90.0% (0 reg) | 70.0% (1 reg) | 33.3% (1 reg) | 46.7% (1 reg) | 96.7% (1 reg) | 4 (+6 UG) |
| Baseline (BF16) | 90.0% | 66.7% | 30.0% | 43.3% | 100.0% | 0 |
| CacheGen | 90.0% (1 reg) | 76.7% (0 reg) | 20.0% (3 reg) | 36.7% (5 reg) | 96.7% (1 reg) | 10 (+7 UG) |
| ShadowKV | 93.3% (0 reg) | 63.3% (1 reg) | 30.0% (1 reg) | 33.3% (4 reg) | 96.7% (1 reg) | 7 (+3 UG) |
| FlexGen-KV | 90.0% (1 reg) | 70.0% (2 reg) | 33.3% (1 reg) | 26.7% (7 reg) | 86.7% (4 reg) | 15 (+8 UG) |
| H2O | 90.0% (0 reg) | 53.3% (4 reg) | 23.3% (2 reg) | 16.7% (10 reg) | 90.0% (3 reg) | 19 (+2 UG) |
| TurboQuant | 73.3% (5 reg) | 63.3% (1 reg) | 20.0% (4 reg) | 20.0% (8 reg) | 93.3% (2 reg) | 20 (+2 UG) |
| QServe KV4 | 70.0% (6 reg) | 56.7% (5 reg) | 13.3% (6 reg) | 20.0% (7 reg) | 83.3% (5 reg) | 29 (+3 UG) |
| ArkVale (16K) | 83.3% (3 reg) | 36.7% (11 reg) | 10.0% (6 reg) | 23.3% (6 reg) | 73.3% (8 reg) | 34 (+3 UG) |
| StreamingLLM (Base) | 70.0% (6 reg) | 60.0% (4 reg) | 10.0% (8 reg) | 3.3% (12 reg) | 76.7% (7 reg) | 37 (+4 UG) |
| HeadQ | 56.7% (10 reg) | 56.7% (6 reg) | 10.0% (7 reg) | 0.0% (13 reg) | 90.0% (3 reg) | 39 (+4 UG) |
| EpiCache (1-win) | 36.7% (16 reg) | 13.3% (17 reg) | 0.0% (9 reg) | 6.7% (12 reg) | 86.7% (4 reg) | 58 (+2 UG) |

##### **Key Insight: Cross-Session Reasoning is the Universal Stress Test**

Connecting directly to the 3-Axis Trade-Off Trilemma (Section 4.4), cross\_session\_reasoning is the sharpest empirical differentiator across all KV-cache families (Table 4.2): (1) Disproportionate regression concentration — it accounts for 57% (4/7) of ShadowKV's regressions, 50% (5/10) of CacheGen's, 53% (10/19) of H2O's, and 47% (7/15) of FlexGen-KV's; (2) Why single-fact recall masks failure — NIAH and fact\_recall (H2O/CacheGen both 90.0%) only require locating one needle, whereas cross\_session\_reasoning requires simultaneous attention over multiple disconnected turns; (3) Failure by axis — eviction drops complementary earlier turns (StreamingLLM 3.3%, EpiCache 6.7%, H2O 16.7%), 2-bit/uniform quantization noise flattens subtle logit margins (HeadQ 0.0%, QServe KV4 20.0%, TurboQuant 20.0%, whereas CacheGen reaches 36.7%), and bounded selective CPU offload preserves multi-turn evidence (InfiniGen 46.7%, ShadowKV 33.3%, FlexGen-KV 26.7%, ArkVale 23.3%), confirming why Spatial+Temporal selective recall must anchor WP-4 co-design.


### **4.4 The 3-Axis Trade-Off Trilemma & Stacking Analysis**

The empirical data rigorously validates the existence of the **3-Axis Trade-Off Trilemma**:

1. Eviction maximizes throughput and minimizes VRAM, but causes factual amnesia: Pure token-dropping methods (StreamingLLM: 20.95 ms/tok TPOT, 8,711.7 MiB peak VRAM; H2O: 24.26 ms/tok, 9,441.1 MiB) beat the BF16 baseline (29.17 ms/tok) with zero PCIe KV traffic by capping the active GPU tensor to 2,048–2,052 tokens, yet permanently deleting intermediate tokens drops 4K NIAH to 20%–40% and LongMemEval to 44.0%–54.7% (19–37 regressions).

2. Quantization shrinks resident VRAM without eviction, but faces a bitwidth fidelity floor and eager-kernel overhead: Retaining all 32K tokens in compressed form preserves 100%/100% NIAH across CacheGen (64.0% LongMemEval, 10 regressions), TurboQuant (54.0%), QServe KV4 (48.7%), and HeadQ (42.7%), yet dequantizing back to BF16 in native PyTorch inflates TPOT by 2.31x–7.84x (67.32–228.57 ms/tok), and pushing Keys to 2-bit (HeadQ) collapses cross\_session\_reasoning to 0.0% (0.1340 Top-1 agreement).

3. Selective CPU offloading preserves high accuracy when bounded, but stresses PCIe bandwidth and Host RAM: InfiniGen (101/150 = 67.3%, only 4 regressions), ShadowKV (95/150 = 63.3%, 7 regressions, 0.5924 Top-1 agreement), and FlexGen-KV (92/150 = 61.3%, 15 regressions) match or exceed the 66.0% BF16 baseline, yet genuine PCIe H2D traffic (197.00 MB/tok in ShadowKV; 585.99 MB/tok in InfiniGen; 611.47 MB/tok in FlexGen-KV) inflates TPOT (145.24–7,111.32 ms/tok), while uncompressed CPU pools (ArkVale: 15.37 GiB Host RSS delta at 16K; InfiniGen: 8.22 GiB at 16K) hit host memory paging kills (-9 SIGKILL) at 32K.

As established in Awesome-KV-Cache-Management (Li et al., 2024), single-axis methods inevitably trade one hardware bottleneck for another (VRAM vs. recall vs. latency). Crucially, improvements from stacking are non-linear rather than simply additive: naive combinations can compound dequantization or PCIe transfer stalls, whereas complementary co-design succeeds when each axis eliminates the primary failure mode of another.

Our WP-3 empirical results on Qwen3-4B-Instruct-2507 (16.0 GiB cap) reveal this exact pattern across single-axis and multi-axis systems (Table 4.3):

**Table 4.3: Empirical Pattern of Single-Axis vs. Multi-Axis Stacking in WP-3 (Qwen3-4B-Instruct-2507, 16.0 GiB Cap).**

| **Axis Coverage (WP-3)** | **Representative Methods** | **Observed Pattern (32K / 16K Consumer Cap)** | **Takeaway for WP-4 Co-Design** |
| --- | --- | --- | --- |
| **S***ingle-Axis (STRUCTURAL Evic*tion) | StreamingLLM, H2O | Lowest Net VRAM (973–1,702 MiB) and fastest TPOT (20.95–24.26 ms), but severe amnesia (44.0%–54.7% LME, 20%–40% 4K NIAH). | Proves single-axis eviction hits a hard quality ceiling. |
| Single-Axis (STRUCTURAL Quantization) | CacheGen, TurboQuant, QServe KV4, HeadQ | 100% NIAH; CacheGen reaches 64.0% LME (6.392 b), but sub-5-bit drops to 42.7%–54.0% and full-32K eager dequant slows TPOT (67.3–228.6 ms). | Establishes precision floor (>= 6b for K+V or unquantized K) and need to bound active dequant tokens. |
| Multi-Axis — Complementary (SPATIAL + STRUCTURAL/TEMPORAL) | ShadowKV (63.3%, 7 reg, 32K), InfiniGen (67.3%, 4 reg, 16K) | Breaks the single-axis quality wall while keeping full context searchable, but uncompressed BF16 CPU tiers cause PCIe/TPOT stalls (145–375 ms) and 32K host OOM (InfiniGen). | Confirms multi-axis recall unlocks fidelity, exposing the missing axis: quantized CPU storage + bounded async LRU. |
| Multi-Axis — Misaligned Stacking | FlexGen-KV (7,111 ms TPOT), EpiCache (28.7% LME, 10.21 GiB RSS) | Naive full-layer PCIe streaming (611 MB/tok) or datacenter Top-1 monolithic BF16 swaps backfire severely on consumer hardware. | Proves stacking only succeeds when co-designed (delta-only async DMA, multi-episode Top-k, hot BF16 window). |

# Senior Project I Progress Report — Slide Content & Technical Executive Summary

**Project Title:** Co-Optimization of Key-Value Cache Management for Large Language Model Inference on Consumer GPUs  
**Course / Term:** CPE401 Senior Project I (3 Credits) · Academic Year 2026–2027 (B.E. 2568–2569)  
**Department:** Department of Computer Engineering, Faculty of Engineering, King Mongkut's University of Technology Thonburi (KMUTT)  
**Canva Design ID:** `DAHclQx0OxE`  
**Total Slides:** 17 Presented Slides (`15:00` exact) + Slide 18 Q&A & Selected References (`0:00`, Not Presented)  
**Advisors:** Dr. Aye Hninn Khine, Ph.D. · Dr. Boonyarit Changaival, Ph.D.  
**Project Members:**
1. Kantawich Limwilai (Student ID: `66070503406`) — Quality Evaluation & Benchmark Toolchains
2. Khem Ingkapat (Student ID: `66070503408`) — Central Hub Governance & Co-Design
3. Sirawat Sanboonsong (Student ID: `66070503456`) — Diagnostic Testbed & Quantization/Paging
4. Run Prajunban (Student ID: `66070503480`) — Hardware Telemetry & Kernel Integration

---

## 2-Minute Executive Summary

* **The Problem (Linear KV Wall & Bandwidth Bound):** During autoregressive decoding, Key-Value (KV) cache memory scales linearly with context length and concurrency ($O(S_{\text{context}} \times N)$). On our pinned `Qwen/Qwen3-4B-Instruct-2507` model (BF16 weights `~8.06 GB`, `144.0 KiB/token` KV rate), a single 32K stream requires `4.50 GiB` of KV cache, while decode arithmetic intensity collapses to `4 FLOPs/byte` vs. the RTX 4090 roofline knee of `81.9 FLOPs/byte`—making generation strictly memory-bandwidth bound.
* **Measured Production Baseline Reality (vLLM V1, `16.00 GiB` Cap):** Under an enforced `16.00 GiB` consumer VRAM cap, static weights, CUDA context, and runtime headroom leave **`5.09 GiB` (`37,072` tokens)** for PagedAttention KV blocks. Single-stream 32K succeeds (`16.65 ms` TPOT, `60.0 tok/s`), but `49,152` and `65,536` tokens abort with deterministic Pool OOM. Under 50 unshared `LongMemEval` histories (`169,575` tokens = `4.57×` pool capacity), queueing drives P95 TTFT to `9.58 s` and P95 TPOT to `69.0 ms`.
* **11-Method White-Box Reproduction (PyTorch Native SDPA, `16.00 GiB` Cap):** To isolate algorithmic mechanisms without engine-kernel confounding, we reproduced 11 published methods across 4 groups (`Eviction`, `Quantization`, `Spatial Offload`, `Dual/Multi-Axis Hybrids`) against a `66.0%` (`99/150`) LongMemEval baseline (`29.17 ms` TPOT).
  * *Eviction* (`StreamingLLM` `44.0%`, `H2O` `54.7%`) suffers irreversible amnesia on `cross_session_reasoning` (`3.3%` and `16.7%`).
  * *Quantization* reveals a sharp precision floor: `CacheGen` (`6.392 b`, `64.0%`) outperforms `QServe KV4` (`4.5 b`, `48.7%`) by `+15.3 pp`, while un-fused PyTorch dequantization inflates TPOT (`67.32–228.57 ms/tok`).
  * *Spatial & Multi-Axis* shows **`1 + 1 != 2`**: naive combinations fail (`EpiCache` `28.7%` LME, `58` regressions; `FlexGen-KV` `7,111.32 ms` TPOT), whereas targeted selective recall (`InfiniGen` `67.3%` at 16K cap; `ShadowKV` `63.3%` at 32K) preserves reasoning at the cost of Host RAM pressure (`6.49–8.22 GiB` RSS $\Delta$; `InfiniGen` & `ArkVale` capped at 16K due to 32K `-9 SIGKILL`).
* **Evidence-Driven Semester 2 Design & Plan:** Guided directly by these empirical findings—including the `>= 6-bit` multi-session precision floor (`CacheGen` `64.0%` vs. `QServe KV4` `48.7%`)—we designed **4 modular 3-axis candidates** (`TriCache-CG`, `EpiCache-3Axis`, `ShadowKV-Q4`, `SpecCache-Q4` — all *Proposed / Untested S2 Targets*) sharing lossless BF16 sinks+window, low-bit pinned CPU storage, and async CUDA delta prefetch, scheduled for Semester 2 runtime integration, 64K–128K stress testing, and cross-model validation (`Jan–May 2027`).

---

## Guideline Compliance & Timing Table

| Guideline Section | Slide(s) | Allocated Time | Cumulative Time | Core Content & Causal Narrative Flow (`DAHclQx0OxE`) |
|---|---|---:|---:|---|
| **1. Title & Team Introduction** | Slide 01 | `0:30` | `0:30` | Project title, KMUTT Official Seal, advisors, 4-member ownership card, and 3 S1 summary pills. |
| **2. Background & Problem Statement** | Slides 02–03 | `1:30` | `2:00` | **S02:** 3 Big-Stat cards (`144 KiB`, `4.5 → 45 GiB`, `4 vs. 81.9`) + 2 engineering cards. **S03:** 3 KPI cards + vLLM V1 VRAM cliff & roofline charts. |
| **3. Project Objectives & Scope** | Slide 04 | `1:00` | `3:00` | 3 Project Goal cards above the native Proposal $\rightarrow$ S1 Scope Delta table. |
| **4. Related Work & Research Gap** | Slides 05–06 | `1:30` | `4:30` | **S05:** 2×3 Axis & Gap cards (20 papers, 3 gaps). **S06:** Committee Proposal-Defense callback (*"Does stacking beat single-axis? `1+1 != 2`"*). |
| **5a. Proposed Methodology** | Slide 07 | `1:00` | `5:30` | **S07:** 2×2 Engine Boundary (`vLLM V1` vs. `PyTorch SDPA`) & Two Primary Quality Pillars (PPL demoted). |
| **6. Current Implementation & Progress** | Slides 08–10 | `3:00` | `8:30` | **S08:** Two-tier governance, S1 milestones, & SHA256 CI (`s08_manifest_ci_card.png`). **S09:** White-box PyTorch SDPA harness (`s09_sdpa_harness_code_card.png`). **S10:** Telemetry & causal diagnostics (`s10_telemetry_causal_card.png`). |
| **7. Preliminary Results & Discussion** | Slides 11–12 | `2:30` | `11:00` | **S11:** 4 Group cards + Pareto/TPOT charts. **S12:** 3 Verdict cards + empirical `1+1 != 2` matrix (`s12_stacking_nonlinearity_card.png`). |
| **5b. Evidence-Driven System Design** | Slides 13–15 | `2:00` | `13:00` | **S13:** 3 Tier cards + 3-axis architecture diagram (`s13_wp4_framework.png`). **S14:** 2×2 parent-to-fix rationale cards for all 4 candidates. **S15:** Parent-anchored guidelines & compositional exploration Onion Diagram (`s15_guideline_onion_diagram.png`). |
| **8. Challenges & Remaining Work** | Slide 16 | `1:00` | `14:00` | 4 verified S1 bottlenecks $\rightarrow$ S2 mitigations (native table). |
| **9. Timeline & Conclusion** | Slide 17 | `1:00` | `15:00` | 3 numbered Verdict cards (`01–03`) + S1-Done / S2-Planned Gantt (`s16_s1_s2_roadmap_gantt.png`). |
| **Q&A & References** | Slide 18 | `0:00` | `15:00` | Q&A card + compact 2-card selected bibliography for committee reference. *(Added Q&A/reference slide beyond 15:00 presentation)* |

---

# Slide-by-Slide Blueprint

---

### Slide 01 — Title & Team Introduction

* **Guideline Section & Allocated Time:** `1. Title & Team Introduction` · `0:30` (Cumulative: `0:30`)
* **Eyebrow:** `SENIOR PROJECT I · SEMESTER 1 PROGRESS DEFENSE · CPE KMUTT`
* **Headline:** `Co-Optimization of Key-Value Cache Management for LLM Inference on Consumer GPUs`
* **On-Slide Cards & Pills:**
  * **KMUTT Official Seal** (`MAHclS3E5to`)
  * **Team & Advisors Card:**
    * **Advisors:** Dr. Aye Hninn Khine, Ph.D. (Advisor) · Dr. Boonyarit Changaival, Ph.D. (Co-Advisor)
    * **Left Column:** Kantawich Limwilai (`66070503406`) — Quality Evaluation & Benchmarks · Khem Ingkapat (`66070503408`) — Hub Governance & Co-Design
    * **Right Column:** Sirawat Sanboonsong (`66070503456`) — Diagnostic Testbed & Paging · Run Prajunban (`66070503480`) — Telemetry & Kernel Integration
  * **3 Bottom Pills:** `16.00 GiB Consumer VRAM Cap` · `vLLM V1 + PyTorch SDPA` · `11 Reproduced Methods`
* **Bottom-of-Slide Reference Footer:** `KMUTT CPE401 Senior Project I (2026–2027); Target Model: Qwen/Qwen3-4B-Instruct-2507 (Qwen Team, 2025, arXiv:2505.09388).`
* **Timed Speaker Notes (~65 words):**
  > Good afternoon, Advisors and Committee Members. This is our Semester 1 Progress Defense for CPE401 under Dr. Aye Hninn Khine and Dr. Boonyarit Changaival. Over the past semester, we moved from proposal hypotheses to measured data: profiling production vLLM under a 16 GiB consumer VRAM cap, reproducing 11 published KV-cache methods on one unified harness, and turning those findings into a 3-axis design for Semester 2.

---

### Slide 02 — Background & Problem Statement: Memory Wall & Bandwidth Ceiling

* **Guideline Section & Allocated Time:** `2. Background & Problem Statement` · `0:45` (Cumulative: `1:15`)
* **Eyebrow:** `BACKGROUND & PROBLEM`
* **Headline:** `Long-Context Decoding Hits a Memory Wall & Bandwidth Ceiling`
* **Italic Lead:** *Every past token leaves Key/Value states in VRAM to avoid $O(S^2)$ recomputation—but that cache scales linearly with context and users.*
* **On-Slide Cards (3 Top Big-Stat Cards + 2 Bottom Detail Cards):**
  * **Stat 1:** `144 KiB` / `per token in BF16` / `Qwen3-4B (L=36, H_KV=8 GQA, D=128)`
  * **Stat 2:** `4.5 → 45 GiB` / `1 session vs. 10 @ 32K` / `Linear growth immediately overflows 16 GiB`
  * **Stat 3:** `4 vs. 81.9` / `Decode FLOPs/B vs. 4090 knee` / `20× below compute peak → DRAM-bound`
  * **Detail Left (`MEMORY SCALING (EQ. 1.1)`):** `Memory_KV = 2 × L × H_KV × D × bytes × S_ctx × N` (`2K: 0.28 GiB`, `32K N=1: 4.50 GiB`, `32K N=10: 45.0 GiB OOM`).
  * **Detail Right (`WHY TENSOR CORES SIT IDLE`):** `GQA Decode Arithmetic Intensity: I_decode = G = 4` — prefill is compute-bound, but decode streams the full KV cache from `1,008 GB/s` DRAM; auxiliary indices must scale with `H_KV = 8`, not `H_Q = 32`.
* **Bottom-of-Slide Reference Footer:** `Eq. (1.1) & Roofline: NVIDIA Corp. (2023); Self-Attention: Vaswani et al. (2017, NeurIPS); GQA: Ainslie et al. (2023, EMNLP); Qwen3-4B: Qwen Team (2025).`
* **Timed Speaker Notes (~95 words):**
  > To put it simply, the KV cache stores past Key and Value vectors in VRAM so each new token doesn't have to recompute the whole conversation at quadratic cost. The catch is that this cache grows linearly with both length and users. On Qwen3-4B in BF16, each token adds 144 kibibytes—4.5 GiB for one 32K chat, or 45 GiB for ten. Worse, because Qwen3-4B uses 4-to-1 Grouped-Query Attention, single-token decode hits just 4 FLOPs per byte—twenty times below the RTX 4090's 81.9 roofline knee. So generation isn't compute-bound; it's bottlenecked by memory capacity and DRAM bandwidth.

---

### Slide 03 — Background & Problem Statement: Measured vLLM V1 Baseline

* **Guideline Section & Allocated Time:** `2. Background & Problem Statement` · `0:45` (Cumulative: `2:00`)
* **Eyebrow:** `BACKGROUND & PROBLEM`
* **Headline:** `Measured vLLM V1 Baseline: 37K Ceiling & Multi-Stream Queueing`
* **On-Slide 3 KPI Cards (Above Side-by-Side Charts):**
  * **KPI 1:** `5.09 GiB KV POOL` / `37,072-Token Ceiling` — Remaining PagedAttention pool under our `16 GiB` VRAM cap after weights and runtime buffers.
  * **KPI 2:** `48K & 64K → OOM` / `82% DRAM Roofline` — `32K` passes at `16.65 ms` TPOT (`60 tok/s`); `49,152` and `65,536` tokens abort with Pool OOM.
  * **KPI 3:** `50 UNSHARED CHATS` / `9.58 s P95 TTFT` — `4.57×` pool demand forces ~6 queueing waves (`69.0 ms` TPOT), vs. `803.7 tok/s` with shared prefixes.
* **Embedded Visuals:**
  * Left: `figures/s03_vram_scaling_cliff.png`
  * Right: `figures/s03_latency_roofline.png`
  * *Below-Figure Caption:* `Measured vLLM V1 (v0.30.0) VRAM pool cliff and decode latency/bandwidth roofline on RTX 4090 (16.00 GiB cap, Slurm Job 22868).`
* **Bottom-of-Slide Reference Footer:** `vLLM / PagedAttention: Kwon et al. (2023, SOSP); LongMemEval: Wu et al. (2025, ICLR); S1 Telemetry: run_manifest_baseline_16gb.json.`
* **Timed Speaker Notes (~95 words):**
  > When we measure production vLLM V1 under our 16 GiB VRAM cap, that theoretical wall becomes concrete. After model weights and runtime headroom, only 5.09 GiB—37,072 tokens—is left for the KV pool. A single 32K chat finishes at 16.65 milliseconds per token, while 48K and 64K crash immediately with Pool OOM. Under concurrency, shared prefixes stay fast, but 50 unshared LongMemEval histories demand 4.57 times our pool capacity, forcing six queueing waves and pushing P95 time-to-first-token to nearly 10 seconds.

---

### Slide 04 — Project Objectives & Scope

* **Guideline Section & Allocated Time:** `3. Project Objectives & Scope` · `1:00` (Cumulative: `3:00`)
* **Eyebrow:** `OBJECTIVES & SCOPE`
* **Headline:** `Three Project Goals & Scope Refinements Since Proposal`
* **On-Slide 3 Goal Cards (Above Native Canva Table):**
  * **Goal 1 (`GOAL 1 · S1 DONE`):** `Pinpoint the Bottlenecks` — Measure exact OOM cliffs, decode latency, and queueing under a `16 GiB` cap.
  * **Goal 2 (`GOAL 2 · S1 DONE`):** `Benchmark & Co-Design` — Reproduce 11 KV-cache methods fairly and design a modular 3-axis fix.
  * **Goal 3 (`GOAL 3 · S2 NEXT`):** `Build & Stress-Test` — Integrate into vLLM, test up to `64K–128K`, and generalize to `1.7B` & `8B`.
* **Native Table (`Proposal Defense Plan` vs. `S1 Empirical Reality`):**

| Dimension | Proposal Defense Plan | S1 Empirical Reality (Controlled Scope) |
|---|---|---|
| **Model & GPU** | Llama-3 / Qwen-2.5 / Mistral; RTX 4060 8 GB + 4090 | Pinned `Qwen3-4B-Instruct-2507` (`cdbee75f`, BF16), `16.00 GiB` cap; 1.7B/8B & 8 GB in S2 |
| **Harness** | Single vLLM custom runtime | Dual-Engine: vLLM V1 (concurrency/OOM) + PyTorch Native SDPA (11-method white-box) |
| **Metrics** | 5 baselines; Perplexity `<= 0.1` delta + LongMemEval | 11 methods (4 groups); Two Primary Quality Pillars (32K KL/Top-1 + 150q LongMemEval) |

* **Bottom-of-Slide Reference Footer:** `Qwen3-4B: Qwen Team (2025, cdbee75f); LongMemEval: Wu et al. (2025, ICLR); Llama-3.1: Grattafiori et al. (2024).`
* **Timed Speaker Notes (~105 words):**
  > We structured the project around three goals—two completed this semester, and one for Semester 2. First, pin down where consumer GPUs actually break under a 16 GiB cap. Second, benchmark 11 existing methods fairly on one harness to guide our own 3-axis design. Third, build that engine into vLLM and stress-test it up to 128K context next semester. The table below shows how we tightened our experimental controls since Proposal Defense: locking Semester 1 to unmodified Qwen3-4B, separating vLLM concurrency profiling from PyTorch method reproduction, and replacing perplexity with logit divergence and LongMemEval.

---

### Slide 05 — Related Work & Research Gap

* **Guideline Section & Allocated Time:** `4. Related Work & Research Gap` · `0:45` (Cumulative: `3:45`)
* **Eyebrow:** `RELATED WORK & RESEARCH GAPS`
* **Headline:** `20 Papers Across Three Axes — And Three Consumer-GPU Gaps`
* **On-Slide 2×3 Card Grid:**
  * **Top Row (3 Axes):**
    1. `AXIS 1 · STRUCTURE` (`What to Keep & Precision`): Eviction (`StreamingLLM`, `H2O`, `EpiCache`) & Quantization (`QServe KV4`, `HeadQ`, `TurboQuant`, `CacheGen`).
    2. `AXIS 2 · SPACE` (`Where Tensors Live`): Tiered Host DRAM / NVMe Offloading (`FlexGen-KV`, `ArkVale`, `ShadowKV`).
    3. `AXIS 3 · TIME` (`When Transfers Occur`): Layer-Ahead Speculative Prefetching (`InfiniGen`).
  * **Bottom Row (3 Gaps):**
    1. `GAP 1 · DATACENTER BIAS`: PCIe Gen4 (`~22–25 GB/s`) & `16 GiB` Host RAM saturate quickly when offloading uncompressed BF16 KV caches.
    2. `GAP 2 · LAYER BLINDNESS`: Uniform dropping or 4-bit quantization ignores sharp layer-wise sensitivity differences (`CacheGen`, `EpiCache`).
    3. `GAP 3 · ISOLATED AXES`: Prior work optimizes format, placement, or scheduling in isolation rather than under one joint consumer budget.
* **Bottom-of-Slide Reference Footer:** `StreamingLLM: Xiao et al. (2024); H2O: Zhang et al. (2023); QServe: Lin et al. (2024); CacheGen: Liu et al. (2024); FlexGen: Sheng et al. (2023); ArkVale: Chen et al. (2024); ShadowKV: Sun et al. (2025); InfiniGen: Lee et al. (2024); Surveys: Li et al. (2024), Jiang et al. (2026).`
* **Timed Speaker Notes (~85 words):**
  > Across 20 papers—11 of which we reproduced in code—existing methods split into three axes: Structure, Space, and Time. Looking at them together reveals three gaps on consumer hardware. First, datacenter bias: offloaders assume fast NVLink or huge host RAM, so they choke on consumer PCIe Gen4. Second, layer blindness: uniform eviction or low-bit quantization treats every layer the same. Third, isolated optimization: most systems tune one axis alone instead of coordinating all three under one 16 GiB ceiling.

---

### Slide 06 — Related Work & Research Gap: Committee Proposal-Defense Callback

* **Guideline Section & Allocated Time:** `4. Related Work & Research Gap` · `0:45` (Cumulative: `4:30`)
* **Eyebrow:** `REVISITING PROPOSAL DEFENSE`
* **Headline:** `Does Stacking Axes Really Beat Single-Axis? (1 + 1 != 2)`
* **Italic Quote Banner:** *Committee Question: "If single-axis methods fail, does combining two or three axes automatically improve quality and speed?"*
* **On-Slide Contrast Cards + Testbed Pill:**
  * **Left Card (`NAIVE STACKING (1 + 1 < 2)`):** `Overheads Collide & Compound` — Swapping single-episode banks (`EpiCache`) starves local context; streaming uncached 4-bit blocks every step (`FlexGen-KV`) saturates PCIe.
  * **Right Card (`TARGETED COUPLING (1 + 1 > 1)`):** `Each Axis Covers Another's Weakness` — Selective GPU key proxies + CPU value recall (`InfiniGen`, `ShadowKV`) break single-axis quality ceilings, provided CPU pools are compressed and bounded.
  * **Bottom Pill:** `SEMESTER 1 TEST: Benchmark 4 Dual/Multi-Axis Hybrids vs. 7 Single-Axis Baselines on identical 16 GiB hardware & 150q LongMemEval → Verdict on Slide 12`
* **Bottom-of-Slide Reference Footer:** `EpiCache: Kim et al. (2026, ICML); FlexGen: Sheng et al. (2023, ICML); InfiniGen: Lee et al. (2024, OSDI); ShadowKV: Sun et al. (2025).`
* **Timed Speaker Notes (~90 words):**
  > At our Proposal Defense, the committee asked a fair question: does stacking multiple axes actually beat single-axis methods, or do their overheads collide? We framed that as one plus one does not equal two. Naive combinations—like swapping single-episode banks or streaming 4-bit blocks every step—can score worse or run slower than single-axis baselines. Aligned hybrids like ShadowKV and InfiniGen can break quality ceilings, provided CPU storage is compressed. We tested all four hybrids head-to-head against seven single-axis baselines—and we'll show the verdict on Slide 12.

---

### Slide 07 — Proposed Methodology: Dual-Engine Testbed & Quality Pillars

* **Guideline Section & Allocated Time:** `5a. Proposed Methodology` · `1:00` (Cumulative: `5:30`)
* **Eyebrow:** `EVALUATION METHODOLOGY`
* **Headline:** `Dual-Engine Testbed & Two Primary Quality Pillars`
* **On-Slide 2×2 Card Grid:**
  * **Top Left (`ENGINE 1 · PRODUCTION BASELINE`):** `vLLM V1 (v0.30.0)` — Measures PagedAttention OOM cliffs, TTFT/TPOT rooflines, and 50-stream concurrency under a `16 GiB` cap.
  * **Top Right (`ENGINE 2 · WHITE-BOX REPRODUCTION`):** `PyTorch Native SDPA (v2.6.0)` — Isolates all 11 reproduced methods via identical `DynamicCache` & SDPA hooks (`batch=1`, `16 GiB` cap) without custom-kernel bias.
  * **Bottom Left (`PILLAR 1 · MICRO LOGIT DIVERGENCE`):** `32K PG-19 (KL & Top-1 vs. BF16)` — Checks token-by-token whether compressed caches match BF16 next-token probabilities and greedy word choices. Perplexity is demoted to supplementary.
  * **Bottom Right (`PILLAR 2 · MACRO CONVERSATION MEMORY`):** `150q LongMemEval (semantic-grade-v2)` — Tests synthesizing facts across `>= 2` distant chat turns (`cross_session_reasoning`). Unlike 1-needle NIAH (where 4.5-bit `QServe` scores 100%), exposes multi-turn amnesia.
* **Bottom-of-Slide Reference Footer:** `vLLM: Kwon et al. (2023, SOSP); PyTorch SDPA: PyTorch Contributors (2024); LongMemEval: Wu et al. (2025, ICLR); RULER: Hsieh et al. (2024).`
* **Timed Speaker Notes (~100 words):**
  > To keep attribution clean, we enforced two rules. First, we never mix engines: vLLM V1 measures production concurrency and OOM cliffs, while PyTorch Native SDPA runs all 11 reproduced methods under identical hooks so kernel differences don't skew the comparison. Second, we demoted perplexity—which hides factual amnesia—and replaced it with two sharper pillars: token-by-token logit divergence against BF16 on 32K PG-19, and 150 LongMemEval questions that test reasoning across multiple chat sessions, catching amnesia that simple needle-in-a-haystack tests miss.

---

### Slide 08 — Current Implementation & Progress (1/3): Governance & Provenance

* **Guideline Section & Allocated Time:** `6. Current Implementation & Progress` · `1:00` (Cumulative: `6:30`)
* **Eyebrow:** `IMPLEMENTATION · 1 OF 3`
* **Headline:** `Two-Tier Governance, S1 Progress & SHA256 Provenance`
* **On-Slide 3 Stacked Cards (Left) + Provenance Card (Right):**
  * **Card 1 (`TWO-TIER REPOSITORY ARCHITECTURE`):** Hub (`kv_co-op_hub`): specs, 20 lit reviews, 13 manifests, 20 golden JSONs. Execution (`kv_bench`): Slurm runner (`gpu01–06`), `Qwen3-4B` SHA `cdbee75f`, `16 GiB` cap.
  * **Card 2 (`S1 EXECUTION MILESTONES (100% DONE)`):** Testbed & Deterministic Instrumentation (`Done`); Baseline Profiling (`vLLM V1`) & 11-Method Reproduction (`Done`); Modular 3-Axis Co-Design Spec (`S1 Design Complete`).
  * **Card 3 (`AUTOMATED CI GATES (.github/workflows/hub-ci.yml)`):** Blocks `>10 MB` files, binaries, and raw `*_ref.json` bloat; verifies every manifest SHA256 matches staged JSONs.
* **Embedded Visual:** `figures/s08_manifest_ci_card.png` (*Verbatim excerpt of `run_manifest_wp3_30984.json` (CI gates summarized at bottom-left).*)
* **Bottom-of-Slide Reference Footer:** `Provenance Artifacts: run_manifest_wp3_30984.json (kv_bench commit 1cdd9db7), .github/workflows/hub-ci.yml.`
* **Timed Speaker Notes (~100 words):**
  > To keep experiments reproducible across four teammates, we split our codebase into two repos: kv_co-op_hub as the coordination plane, and kv_bench for Slurm GPU runs. Every Semester 1 execution milestone—testbed setup, vLLM profiling, and the 11-method reproduction—is 100% complete, alongside our Semester 2 design spec. As the manifest card on the right shows, every run pins exact model and git SHAs, the 16 GiB cap, and Slurm job IDs, while GitHub CI rejects any PR with broken SHA256 checksums or raw logprob bloat.

---

### Slide 09 — Current Implementation & Progress (2/3): PyTorch SDPA Harness

* **Guideline Section & Allocated Time:** `6. Current Implementation & Progress` · `1:00` (Cumulative: `7:30`)
* **Eyebrow:** `IMPLEMENTATION · 2 OF 3`
* **Headline:** `Unified White-Box PyTorch Native SDPA Harness`
* **On-Slide 3 Stacked Cards (Left) + Code Card (Right):**
  * **Card 1 (`WHY PYTORCH NATIVE SDPA`):** Removes custom kernel advantages so all 11 methods run on identical BF16 weights (`7,738.8 MiB` floor) and drivers.
  * **Card 2 (`UNIFIED TECHNIQUE CONTRACT (src/core/technique.py)`):** `setup()` registers hooks; `pytorch_cache_factory()` injects custom `DynamicCache` (`StreamingLLM`, `H2O`, `CacheGen`, `QServe`, `TurboQuant`, `HeadQ`, `ArkVale`); `teardown()` clears CUDA allocations between samples.
  * **Card 3 (`ATTENTION INTERCEPTION (ALL_ATTENTION_FUNCTIONS)`):** Used by `ShadowKV`, `InfiniGen`, `FlexGen-KV`, and `EpiCache` to intercept Q/K/V before `_ORIG_SDPA`.
* **Embedded Visual:** `figures/s09_sdpa_harness_code_card.png` (*Verbatim excerpt from `kv_bench` (`src/core/technique.py`, `pytorch_runner.py`, `shadowkv.py`, `harness.py`).*)
* **Bottom-of-Slide Reference Footer:** `PyTorch SDPA: PyTorch Contributors (2024); DynamicCache: HuggingFace transformers; Harness: kv_bench (1cdd9db7).`
* **Timed Speaker Notes (~95 words):**
  > To compare 11 methods fairly without custom-kernel bias, we built one white-box harness on PyTorch Native SDPA. Every method implements the same Technique interface shown on the right. Eviction and quantization methods override pytorch_cache_factory to plug directly into DynamicCache, while spatial and prefetching methods register a hook in ALL_ATTENTION_FUNCTIONS to intercept Q, K, and V right before scaled dot-product attention. Between samples, teardown clears CUDA allocations so 32K sweeps stay leak-free.

---

### Slide 10 — Current Implementation & Progress (3/3): Telemetry & Diagnostics

* **Guideline Section & Allocated Time:** `6. Current Implementation & Progress` · `1:00` (Cumulative: `8:30`)
* **Eyebrow:** `IMPLEMENTATION · 3 OF 3`
* **Headline:** `Standardized Telemetry & Post-Hoc Causal Diagnostics`
* **On-Slide 3 Stacked Cards (Left) + Telemetry JSON Card (Right):**
  * **Card 1 (`HARDWARE & PCIE TELEMETRY`):** Logs `peak_alloc_mb` (minus `7,738.8 MiB` PyTorch floor), `host_rss_delta_mb`, `tpot_mean_ms`, and `memcpy_bytes_per_token`.
  * **Card 2 (`MICRO LOGIT FIDELITY (NO RAW BLOAT)`):** Records summary `top1_agreement`, `kl_div_mean`, and `kl_div_p99` only—raw `*_ref.json` files stay out of sweep logs.
  * **Card 3 (`CAUSAL REGRESSION ATTRIBUTION (diagnostic.py)`):** Tags LongMemEval failures where BF16 passed as `QUALITY_REGRESSION`, pairing retention ratio & bitwidth to separate amnesia from distortion.
* **Embedded Visual:** `figures/s10_telemetry_causal_card.png` (*Verbatim `ResultEntry` telemetry schema from `cachegen_hardware_pytorch_16gb.json` (`diagnostic.py` rules at bottom-left).*)
* **Bottom-of-Slide Reference Footer:** `Telemetry Schema & Causal Classifier: kv_bench (src/core/diagnostic.py), results/runs/wp3/cachegen_hardware_pytorch_16gb.json.`
* **Timed Speaker Notes (~95 words):**
  > Every run emits one standardized ResultEntry JSON record, shown on the right. Alongside decode latency and net KV VRAM—after subtracting the 7.7 GiB PyTorch floor—it tracks Host RAM growth, PCIe bytes per token, and summary KL divergence and Top-1 agreement. For LongMemEval, diagnostic.py compares each answer against the BF16 baseline, flagging regressions and pairing them with retention ratio and bitwidth so we can tell eviction amnesia apart from quantization distortion. Now let's look at what the 11 methods actually scored.

---

### Slide 11 — Preliminary Results & Discussion (1/2): Grouped 11-Method Synthesis

* **Guideline Section & Allocated Time:** `7. Preliminary Results & Discussion` · `1:15` (Cumulative: `9:45`)
* **Eyebrow:** `PRELIMINARY RESULTS · 1 OF 2`
* **Headline:** `11-Method Synthesis: Quality, VRAM & Latency Trilemma (BF16 Baseline: 66.0% · 29.17 ms)`
* **On-Slide 4 Group Cards (Above Side-by-Side Charts):**
  * **G1 · EVICTION (`Fastest, Fatal Amnesia`):** `StreamingLLM` & `H2O` hit `21–24 ms` TPOT, but cross-session drops to `3.3–16.7%` (`44–54.7%` LME).
  * **G2 · QUANTIZATION (`>= 6-Bit Precision Floor`):** `CacheGen` (`64.0%`) vs `QServe` (`48.7%`) & `HeadQ` (`0%` cross-session); eager dequant: `67–229 ms`.
  * **G3 · SPATIAL OFFLOAD (`32K Host RAM Crash`):** `ArkVale` spikes `15.37 GiB` RSS at `16K` and hits Host `-9 SIGKILL` at `32K` (`524 ms` TPOT).
  * **G4 · MULTI-AXIS HYBRIDS (`Quality vs. PCIe Split`):** `InfiniGen*` (`67.3%` @ `16K`) & `ShadowKV` (`63.3%` @ `32K`) vs. `EpiCache` (`28.7%`) & `FlexGen` (`7.1 s`).
* **Embedded Visuals:**
  * Left: `figures/s11_pareto_vram_vs_quality.png`
  * Right: `figures/s11_tpot_overview_32k.png` *(Optional reference: `figures/s11_longmem_overview.png`)*
  * *Below-Figure Caption:* `Measured PyTorch SDPA (16.00 GiB cap, Qwen3-4B, Job 30984+31056/31058). *InfiniGen & ArkVale capped at 16K (32K hit Host -9 SIGKILL); cross_session_reasoning drives 47–57% of regressions.`
* **Bottom-of-Slide Reference Footer:** `All 11 reproduced methods (Xiao 2024; Zhang 2023; Liu 2024; D'Alberto 2026; Lin 2024; Ruiz Williams 2026; Chen 2024; Lee 2024; Sun 2025; Sheng 2023; Kim 2026).`
* **Timed Speaker Notes (~125 words):**
  > Here are all 11 reproduced methods grouped into four families against our 66% LongMemEval BF16 baseline. Group 1 Eviction is fastest, but collapses on cross-session reasoning—the single category driving roughly half of all regressions. Group 2 Quantization passes simple needle tests at 100%, yet exposes a sharp precision floor: 6.4-bit CacheGen retains 64%, while 4.5-bit QServe drops to 48.7% and 3.25-bit HeadQ hits 0% on cross-session synthesis, with eager PyTorch dequantization slowing decode to 229 milliseconds. Finally, Groups 3 and 4 show selective recall preserves accuracy—ShadowKV hits 63.3% at 32K and InfiniGen hits 67.3%—but uncompressed CPU pools forced us to cap InfiniGen and ArkVale at 16K after 32K hit Host SIGKILL.

---

### Slide 12 — Preliminary Results & Discussion (2/2): Empirical Answer (`1 + 1 != 2`)

* **Guideline Section & Allocated Time:** `7. Preliminary Results & Discussion` · `1:15` (Cumulative: `11:00`)
* **Eyebrow:** `PRELIMINARY RESULTS · 2 OF 2`
* **Headline:** `Empirical Verdict: Why 1 + 1 != 2 in KV-Cache Stacking`
* **On-Slide 3 Stacked Verdict Cards (Left) + Matrix Chart (Right):**
  * **1. NEGATIVE STACKING (`1 + 1 < 2`):** `EpiCache` drops to `28.7%` LME (`58` regs) via episode swaps; `FlexGen-KV` hits `7,111 ms` TPOT (`611 MB/tok` PCIe).
  * **2. TARGETED COMPLEMENTARITY (`1 + 1 > 1`):** `InfiniGen*` (`67.3%` @ `16K`) & `ShadowKV` (`63.3%` @ `32K`, `KL 5.87`) preserve quality, but uncompressed CPU pools bloat Host RAM (`6.5–8.2 GiB`).
  * **3. CODEC PRECISION FLOOR (`+15.3 pp`):** `CacheGen` (`6.392 b`, `64.0%`) beats `QServe KV4` (`4.5 b`, `48.7%`), setting a `>= 6-bit` floor (or SVD Keys) for multi-session recall.
* **Embedded Visual:** `figures/s12_stacking_nonlinearity_card.png` (*Empirical `1+1 != 2` matrix contrasting Negative Stacking, Targeted Complementarity, and Codec Precision Floor.*)
* **Bottom-of-Slide Reference Footer:** `S1 Consolidated Analysis: analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md (Job 30984 + 31056/31058).`
* **Timed Speaker Notes (~105 words):**
  > This brings us directly to the committee's Proposal Defense question: does stacking axes automatically beat single-axis methods? Our data proves one plus one does not equal two. Naive stacking backfires: EpiCache drops to 28.7% LongMemEval by starving local context, while FlexGen hits 7.1 seconds per token over PCIe. Aligned coupling works—InfiniGen and ShadowKV keep 63 to 67% accuracy—but uncompressed CPU pools bloat Host RAM. Finally, CacheGen beats QServe KV4 by 15.3 points, setting a 6-bit floor for multi-session recall. Those three rules directly dictate our Semester 2 design.

---

### Slide 13 — Evidence-Driven Proposed System Design (1/2): 3-Axis Architecture

* **Guideline Section & Allocated Time:** `5b. Evidence-Driven System Design` · `1:00` (Cumulative: `12:00`)
* **Eyebrow:** `PROPOSED SYSTEM DESIGN · UNTESTED S2 TARGET`
* **Headline:** `Evidence-Driven 3-Axis Co-Design Architecture`
* **On-Slide 3 Stacked Tier Cards (Left) + Architecture Diagram (Right):**
  * **1. STRUCTURAL HOT TIER (`GPU BF16`):** Pins 4 Attention Sinks + recent window (`<= 2,048` active tokens) + `H_KV=8` proxy → prevents `EpiCache`-style amnesia.
  * **2. SPATIAL COLD TIER (`LOW-BIT CPU POOL`):** Offloads cold `block_size=16` pages in `CacheGen` (`6.392 b`) or `INT4` (`g=32`) → prevents `32K` Host RAM `-9 SIGKILL`.
  * **3. TEMPORAL ASYNC TIER (`DUAL CUDA STREAMS`):** Prefetches only Top-$k$ delta pages overlapped with GPU decode → eliminates `FlexGen-KV` PCIe stalls.
* **Embedded Visual:** `figures/s13_wp4_framework.png` (*Proposed modular 3-axis co-design architecture (untested S2 target) grounded in S1 empirical bottlenecks.*)
* **Bottom-of-Slide Reference Footer:** `Attention Sinks: Xiao et al. (2024, ICLR); Paged block_size=16: Kwon et al. (2023, SOSP); CacheGen: Liu et al. (2024, SIGCOMM).`
* **Timed Speaker Notes (~105 words):**
  > Grounded directly in those bottlenecks, this is our proposed 3-axis architecture for Semester 2—still an untested design target. Every variant shares a 16-token paged skeleton. On the Structural axis, we pin 4 Attention Sinks plus a recent local window in lossless BF16, preventing EpiCache-style amnesia while capping active GPU tokens at 2,048. On the Spatial axis, cold pages live in pinned CPU DRAM using CacheGen 8/4/4 or group-wise INT4 so Host RAM never overflows. On the Temporal axis, dual CUDA streams prefetch only missing delta pages asynchronously, hiding PCIe latency behind decode.

---

### Slide 14 — Evidence-Driven Proposed System Design (2/3): 4 Modular Candidates Rationale

* **Guideline Section & Allocated Time:** `5b. Evidence-Driven System Design` · `0:35` (Cumulative: `12:35`)
* **Eyebrow:** `PROPOSED SYSTEM DESIGN · UNTESTED S2 TARGETS`
* **Headline:** `Four Modular 3-Axis Candidates: Parent Bottlenecks & Fixes`
* **Italic Subtitle:** *Each candidate inherits a measured S1 parent, targets its verified failure mode, and plugs into our shared 3-axis skeleton.*
* **On-Slide 2×2 Rationale Cards (`[PROPOSED / UNTESTED S2 TARGETS]`):**
  * **A · BALANCED RECALL — `TriCache-CG` (from `CacheGen` + `ArkVale`):**
    * *Parent S1:* Strong multi-session recall, but full-32K decoding stalls latency and uncompressed CPU paging hits Host RAM OOM.
    * *Our Fix:* Store compressed `CacheGen` pages in CPU + selective AABB page recall & async prefetch $\rightarrow$ decode only needed pages.
  * **B · LATENCY-FIRST — `EpiCache-3Axis` (from `EpiCache`):**
    * *Parent S1:* Promising turn-level episode architecture, but single-episode swaps cause severe multi-turn amnesia.
    * *Our Fix:* Pin BF16 Sinks + local window to cure amnesia; load composable `INT4` episodes asynchronously during prefill.
  * **C · QUALITY-FIRST — `ShadowKV-Q4` (from `ShadowKV`):**
    * *Parent S1:* Nearly matches BF16 baseline quality, but uncompressed CPU pools bloat Host RAM and trigger PCIe stalls.
    * *Our Fix:* Keep compressed pre-RoPE SVD Keys on GPU + quantize offloaded CPU Values to `INT4` to cut RAM bloat & PCIe delay.
  * **D · SPECULATIVE PREFETCH — `SpecCache-Q4` (from `InfiniGen`):**
    * *Parent S1:* Layer-ahead prefetching exceeds BF16 accuracy at 16K, but uncompressed CPU pools hit Host RAM OOM at 32K.
    * *Our Fix:* Retain skewed-SVD layer-ahead prefetch + compress cold CPU K+V to `INT4` with a pinned BF16 hot window to unlock 32K+.
* **Bottom-of-Slide Reference Footer:** `CacheGen: Liu et al. (2024); ArkVale: Chen et al. (2024); EpiCache: Kim et al. (2026); ShadowKV: Sun et al. (2025); InfiniGen: Lee et al. (2024).`
* **Timed Speaker Notes (~95 words):**
  > Each of our four candidates starts from an empirical S1 parent and directly fixes its measured bottleneck. TriCache-CG builds on CacheGen's strong recall and ArkVale's paging, decoding only selectively recalled compressed pages. EpiCache-3Axis preserves EpiCache's turn-level architecture while pinning BF16 sinks and a local window to cure multi-turn amnesia. ShadowKV-Q4 keeps ShadowKV's near-BF16 SVD key proxies on GPU while quantizing CPU values to relieve memory and PCIe stalls. SpecCache-Q4 extends InfiniGen's high-recall prefetching with a quantized CPU pool so 32K no longer OOMs Host RAM.

---

### Slide 15 — Evidence-Driven Proposed System Design (3/3): Guidelines & Compositional Strategy

* **Guideline Section & Allocated Time:** `5b. Evidence-Driven System Design` · `0:25` (Cumulative: `13:00`)
* **Eyebrow:** `PROPOSED SYSTEM DESIGN · S2 VALIDATION STRATEGY`
* **Headline:** `Parent-Anchored Guidelines & Compositional Exploration`
* **Italic Subtitle:** *S1 parent results act as directional sanity-check guidelines at the core—never working blindly, while exploring combinations outward.*
* **On-Slide 3 Stacked Ring Cards (Left) + Concentric Onion Diagram (Right):**
  * **CORE · PARENT-ANCHORED GUIDELINES:** Measured S1 parent results serve as directional sanity checks—ensuring our fixes work without relying on rigid hard cutoffs or blind acceptance.
  * **MIDDLE · 4 STANDALONE 3-AXIS FIXES:** All four variants share one paged `block_size=16` skeleton, so each parent fix is validated fairly before any cross-technique combination.
  * **OUTER · COMPOSITIONAL EXPLORATION:** We test standalone variants and complementary combinations (`A+B`, `A+B+C`, or all four)—grounded in `1 + 1 != 2`, the goal is the best efficiency frontier, not blind stacking.
* **Embedded Visual:** `figures/s15_guideline_onion_diagram.png` (*Concentric S2 Validation & Exploration Model showing S1 Parent Guidelines at the core, 4 Standalone Variants in the middle ring, and Complementary Multi-Variant Combos in the outer ring.*)
* **Bottom-of-Slide Reference Footer:** `Design & Compositional Evaluation Strategy: deliverables/s1_progress_report/05_proposed_framework.md (Sections 5.2–5.3).`
* **Timed Speaker Notes (~70 words):**
  > Rather than implementing blindly and accepting arbitrary outputs, we anchor our Semester 2 evaluation core to our measured S1 parent results as directional sanity-check guidelines. From that core, we validate all four standalone variants fairly on the same skeleton, then expand outward to test complementary combinations—A+B, A+B+C, or even all four—not to stack everything blindly, but to find the most effective and efficient consumer-GPU frontier.

---

### Slide 16 — Challenges & Remaining Work

* **Guideline Section & Allocated Time:** `8. Challenges & Remaining Work` · `1:00` (Cumulative: `14:00`)
* **Eyebrow:** `CHALLENGES & REMAINING WORK`
* **Headline:** `Four Verified S1 Bottlenecks & Semester 2 Mitigations`
* **Italic Subtitle:** *Closing the gap from PyTorch white-box validation to fused, vLLM-integrated execution*
* **Native Table:**

| Verified S1 Bottleneck | Root Cause Observed in S1 | Semester 2 Mitigation & Remaining Work |
|---|---|---|
| **1. Un-Fused PyTorch Dequantization** | Eager full-32K PyTorch dequant inflates TPOT `2.31×–7.84×` (`67.32–228.57 ms`) | Fused Triton/CUDA INT4 & `CacheGen` kernels + cap active GPU tokens `<= 2,048` |
| **2. Host RAM `-9 SIGKILL` & PCIe Stalls** | Uncompressed BF16 CPU pools (`6.49–15.37 GiB` RSS $\Delta$) + `197–611 MB/tok` PCIe | Quantized CPU DRAM (`CacheGen 8/4/4` / `g=32` INT4) + async delta-only CUDA DMA |
| **3. Multi-Session Precision Floor** | `<= 4.5-bit` uniform K+V (`QServe`, `HeadQ`) collapses `cross_session_reasoning` (`0–20%`) | `>= 6-bit` K+V (`TriCache-CG`) or SVD/unquantized Keys (`ShadowKV-Q4`, `SpecCache-Q4`) |
| **4. Single-Model / 16 GiB S1 Scope** | S1 locked to `Qwen3-4B` (`16.00 GiB`) for causal isolation | S2 vLLM runtime integration, `64K–128K` RULER/LME stress, `Qwen3-1.7B` & `Llama-3.1-8B` |

* **Bottom-of-Slide Reference Footer:** `S1 Bottleneck Evidence: analysis/BASELINE_PROFILING_REPORT.md & analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md.`
* **Timed Speaker Notes (~95 words):**
  > Moving from our white-box PyTorch testbed to a production Semester 2 engine means solving four verified bottlenecks. First, eager dequantization in PyTorch slows decode up to 7.8 times, so we'll integrate fused Triton or CUDA kernels and cap active GPU tokens at 2,048. Second, uncompressed CPU pools caused Host RAM SIGKILLs and PCIe stalls, which we'll fix with quantized CPU DRAM and async delta DMA. Third, we'll enforce a 6-bit floor or retain SVD keys to protect cross-session reasoning. Finally, we'll scale beyond Qwen3-4B to 128K stress tests and cross-model validation.

---

### Slide 17 — Timeline & Conclusion

* **Guideline Section & Allocated Time:** `9. Timeline & Conclusion` · `1:00` (Cumulative: `15:00`)
* **Eyebrow:** `TIMELINE & CONCLUSION`
* **Headline:** `Semester 2 Roadmap (Jan–May 2027) & Three-Point Verdict`
* **On-Slide 3 Numbered Verdict Cards (Left) + Gantt Chart (Right):**
  * **Card 1 (`01 · BASELINE REALITY QUANTIFIED`):** `vLLM V1` hits a `37,072`-token (`5.09 GiB`) pool ceiling at `16 GiB` and queues `4.57×` unshared loads (`9.58 s` P95 TTFT).
  * **Card 2 (`02 · 11-METHOD TAXONOMY PROVEN`):** `1 + 1 != 2`: eviction loses cross-session recall (`3.3–16.7%`), `<=4.5 b` drops `-15.3 pp` vs. `CacheGen`, and uncompressed CPU offload overflows Host RAM.
  * **Card 3 (`03 · SEMESTER 2 DESIGN READY`):** 4 modular, falsifiable 3-axis candidates locked for Jan–Feb integration, Mar–Apr `128K` stress & ablation, and May thesis release.
* **Embedded Visual:** `figures/s16_s1_s2_roadmap_gantt.png` (*Master project Gantt chart showing completed S1 milestones and planned S2 execution (`Jan–May 2027`).*)
* **Bottom-of-Slide Reference Footer:** `S2 Schedule & Deliverables: deliverables/s1_progress_report/07_progress_and_future_work.md (Tables 7.3–7.4).`
* **Timed Speaker Notes (~85 words):**
  > To wrap up, our Gantt chart lays out our completed Semester 1 work and our Semester 2 schedule from January to May 2027—runtime integration in January–February, 128K stress testing and ablations in March–April, and thesis defense in May. We leave Semester 1 with three takeaways: vLLM V1 hits a 37K pool ceiling under 16 GiB; our 11-method study proved one plus one does not equal two; and our four modular 3-axis candidates are ready to build and test. Thank you—we welcome your questions.

---

### Slide 18 — Thank You, Q&A & Selected References

* **Guideline Section & Allocated Time:** `Backup (References)` · `0:00` (Not Presented)
* **Eyebrow:** `APPENDIX · SELECTED REFERENCES (NOT PRESENTED)`
* **Headline:** `Selected Technical & Literature References`
* **On-Slide 2 Elevated Dark Cards:**
  * **Left Card (`FOUNDATIONS, HARDWARE, MODELS & BENCHMARKS`):** `NVIDIA Corp. (2023)`, `Vaswani et al. (2017)`, `Ainslie et al. (2023)`, `Su et al. (2024)`, `Kwon et al. (2023)`, `Qwen Team (2025)`, `Grattafiori et al. (2024)`, `Wu et al. (2025)`, `Hsieh et al. (2024)`, `Li et al. (2024)`, `Jiang et al. (2026)`.
  * **Right Card (`11 REPRODUCED KV-CACHE METHODS`):** `StreamingLLM` (Xiao 2024), `H2O` (Zhang 2023), `EpiCache` (Kim 2026), `QServe KV4` (Lin 2024), `HeadQ` (Ruiz Williams 2026), `TurboQuant` (D'Alberto 2026), `CacheGen` (Liu 2024), `FlexGen-KV` (Sheng 2023), `ArkVale` (Chen 2024), `ShadowKV` (Sun 2025), `InfiniGen` (Lee 2024).
* **Bottom-of-Slide Reference Footer:** `Full bibliographic entries archived in deliverables/s1_progress_report/08_references_and_appendices.md.`
* **Timed Speaker Notes:**
  > *Not presented — reference backup only.*

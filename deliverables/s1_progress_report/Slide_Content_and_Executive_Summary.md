# Senior Project I Progress Report — Slide Content & Technical Executive Summary

**Project Title:** Co-Optimization of Key-Value Cache Management for Large Language Model Inference on Consumer GPUs  
**Course / Term:** CPE401 Senior Project I (3 Credits) · Academic Year 2026–2027 (B.E. 2568–2569)  
**Department:** Department of Computer Engineering, Faculty of Engineering, King Mongkut's University of Technology Thonburi (KMUTT)  
**Canva Design ID:** `DAHclQx0OxE`  
**Total Slides:** 16 Presented Slides (`15:00` exact) + Slide 17 References Backup (`0:00`, Not Presented)  
**Advisors:** Dr. Aye Hninn Khine, Ph.D. · Dr. Boonyarit Changaival, Ph.D.  
**Project Members:**
1. Kantawich Limwilai (Student ID: `66070503406`) — Quality Evaluation & Benchmark Toolchains
2. Khem Ingkapat (Student ID: `66070503408`) — Central Hub Governance & Co-Design
3. Sirawat Sanboonsong (Student ID: `66070503456`) — Diagnostic Testbed & Quantization/Paging
4. Run Prajunban (Student ID: `66070503480`) — Hardware Telemetry & Kernel Integration

---

## 2-Minute Executive Summary

* **The Problem (Linear KV Wall & Bandwidth Bound):** During autoregressive decoding, Key-Value (KV) cache memory scales linearly with context length and concurrency ($O(S_{\text{context}} \times N)$). On our pinned `Qwen/Qwen3-4B-Instruct-2507` model (BF16 weights `~8.06 GB`, `144.0 KiB/token` KV rate), a single 32K stream requires `4.50 GiB` of KV cache, while decode arithmetic intensity collapses to `4 FLOPs/byte` vs. the RTX 4090 roofline knee of `81.9 FLOPs/byte`—making generation strictly memory-bandwidth bound.
* **Measured Production Baseline Reality (vLLM V1, `16.00 GiB` Cap):** Under an enforced `16.00 GiB` process cap (`gpu_memory_utilization=0.85` = `13.60 GiB` engine budget), static weights and runtime buffers consume `8.51 GiB`, leaving `5.09 GiB` (`37,072` tokens) for PagedAttention KV blocks. Single-stream 32K succeeds (`16.65 ms` TPOT, `60.0 tok/s`), but `49,152` and `65,536` tokens abort with deterministic Pool OOM. Under 50 unshared `LongMemEval` histories (`169,575` tokens = `4.57×` pool capacity), queueing drives P95 TTFT to `9.58 s` and P95 TPOT to `69.0 ms`.
* **11-Method White-Box Reproduction (PyTorch Native SDPA, `16.00 GiB` Cap):** To isolate algorithmic mechanisms without engine-kernel confounding, we reproduced 11 published methods across 4 groups (`Eviction`, `Quantization`, `Spatial Offload`, `Dual/Multi-Axis Hybrids`) against a `66.0%` (`99/150`) LongMemEval baseline (`29.17 ms` TPOT).
  * *Eviction* (`StreamingLLM` `44.0%`, `H2O` `54.7%`) suffers irreversible amnesia on `cross_session_reasoning` (`3.3%` and `16.7%`).
  * *Quantization* reveals a sharp precision floor: `CacheGen` (`6.392 b`, `64.0%`) outperforms `QServe KV4` (`4.5 b`, `48.7%`) by `+15.3 pp`, while un-fused PyTorch dequantization inflates TPOT (`67.32–228.57 ms/tok`).
  * *Spatial & Multi-Axis* shows **`1 + 1 != 2`**: naive combinations fail (`EpiCache` `28.7%` LME, `58` regressions; `FlexGen-KV` `7,111.32 ms` TPOT), whereas targeted selective recall (`InfiniGen` `67.3%` at 16K cap; `ShadowKV` `63.3%` at 32K) preserves reasoning at the cost of Host RAM pressure (`6.49–8.22 GiB` RSS $\Delta$; `InfiniGen` & `ArkVale` capped at 16K due to 32K `-9 SIGKILL`).
* **Semester 1 Design Synthesis & Semester 2 Plan:** Because `QServe KV4` (`48.7%`) falsified our initial `TriCache` design (`[SUPERSEDED]`), we pivoted to **4 modular 3-axis candidates** (`TriCache-CG`, `EpiCache-3Axis`, `ShadowKV-Q4`, `SpecCache-Q4` — all *Proposed / Untested S2 Targets*) sharing lossless BF16 sinks+window, low-bit pinned CPU storage, and async CUDA delta prefetch, scheduled for Semester 2 runtime integration, 64K–128K stress testing, and cross-model validation (`Jan–May 2027`).

---

## Guideline Compliance & Timing Table

| Guideline Section | Slide(s) | Allocated Time | Cumulative Time | Core Content & Canva Slide-Mapping Delta (`DAHclQx0OxE`) |
|---|---|---:|---:|---|
| **1. Title & Team Introduction** | Slide 01 | `0:30` | `0:30` | Project title, KMUTT CPE401 metadata, advisors, and 4-member ownership. *(Maps 1:1 to Proposal Slide 01, updated for S1 Progress)* |
| **2. Background & Problem Statement** | Slides 02–03 | `1:30` | `2:00` | **S02:** Linear KV wall + GQA decode bandwidth bound + 1-line KV-cache intuition. **S03:** Measured vLLM V1 baseline (`16.00 GiB` cap, 37K pool, OOM cliff, concurrency queue). *(Replaces Proposal conceptual motivation with measured vLLM V1 data)* |
| **3. Project Objectives & Scope** | Slide 04 | `1:00` | `3:00` | RQ1–RQ3, Obj 1–3, S1 controlled scope (`Qwen3-4B-Instruct-2507`, `16.00 GiB`), Proposal $\rightarrow$ Progress delta. *(Consolidates Proposal Objectives & Testbed into verified S1 delta)* |
| **4. Related Work & Research Gap** | Slides 05–06 | `1:30` | `4:30` | **S05:** 20 reviewed papers across 3 axes + 3 systemic gaps. **S06:** Committee Proposal-Defense callback (*"Does stacking beat single-axis? `1+1 != 2`"*). *(Expands Proposal 5-baseline survey to 20 papers + explicit committee callback)* |
| **5. Proposed Methodology & System Design** | Slides 07–09 | `3:00` | `7:30` | **S07:** Dual-engine boundary (vLLM vs. PyTorch SDPA) + Two Primary Quality Pillars (PPL demoted). **S08:** Proposed modular 3-axis architecture *(Proposed / S2)*. **S09:** 4 modular candidates, `TriCache` $\rightarrow$ `TriCache-CG` pivot lineage, & falsification gates *(Untested)*. |
| **6. Current Implementation & Progress** | Slides 10–12 | `3:00` | `10:30` | **S10:** Two-tier Hub/Execution governance, S1 completion status, & SHA256 CI provenance. **S11:** White-box PyTorch Native SDPA harness. **S12:** Standardized telemetry & post-hoc causal diagnostics. *(New S1 engineering implementation evidence)* |
| **7. Preliminary Results & Discussion** | Slides 13–14 | `2:30` | `13:00` | **S13:** Grouped 11-method synthesis (4 groups, `cross_session_reasoning` = 47–57% of regressions, 16K cap on `InfiniGen`/`ArkVale`). **S14:** Empirical answer to `1+1 != 2` (negative stacking vs. targeted complementarity vs. codec floor). |
| **8. Challenges & Remaining Work** | Slide 15 | `1:00` | `14:00` | 4 verified S1 bottlenecks $\rightarrow$ S2 mitigations + remaining S2 engineering & validation work. |
| **9. Timeline & Conclusion** | Slide 16 | `1:00` | `15:00` | S1-Done / S2-Planned (`Jan–May 2027`) Gantt roadmap + 3-Point S1 Verdict. |
| **Backup (Not Presented)** | Slide 17 | `0:00` | `15:00` | Compact 2-column selected bibliography for committee reference. *(Added backup slide beyond 15:00 presentation)* |

---

# Slide-by-Slide Blueprint

---

### Slide 01 — Title & Team Introduction

* **Guideline Section & Allocated Time:** `1. Title & Team Introduction` · `0:30` (Cumulative: `0:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Co-Optimization of Key-Value Cache Management for LLM Inference on Consumer GPUs
  * **Sub-headline:** CPE401 Senior Project I — Semester 1 Progress Defense · Department of Computer Engineering, KMUTT (Academic Year 2026–2027)
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Advisors:** Dr. Aye Hninn Khine, Ph.D. (Project Advisor) · Dr. Boonyarit Changaival, Ph.D. (Co-Advisor)
  * **Team & Ownership:**
    * **Khem Ingkapat** (`66070503408`) — Central Hub Governance & Co-Design *(Speaker 1)*
    * **Kantawich Limwilai** (`66070503406`) — Quality Evaluation & Benchmark Toolchains *(Speaker 2)*
    * **Sirawat Sanboonsong** (`66070503456`) — Diagnostic Testbed & Quantization/Paging *(Speaker 3)*
    * **Run Prajunban** (`66070503480`) — Hardware Telemetry & Kernel Integration *(Speaker 4)*
  * **Callout Badge:** `16.00 GiB Consumer VRAM Cap` · `vLLM V1 + PyTorch SDPA` · `11 Reproduced Methods`
* **Embedded Visual / Code Artifact:** Clean title layout with KMUTT CPE header, 4-member ownership card, and 3-metric S1 progress badge (no external figure file).
* **Bottom-of-Slide Reference Footer:** KMUTT CPE401 Senior Project I (2026–2027); Target Model: `Qwen/Qwen3-4B-Instruct-2507` (Qwen Team, 2025, `arXiv:2505.09388`).
* **Timed Speaker Notes (~65 words | Speaker: Khem Ingkapat):**
  > Good afternoon, Advisors and Committee Members. I am Khem Ingkapat, presenting our Semester 1 Progress Report on behalf of our four-member KMUTT Computer Engineering team—Kantawich, Sirawat, Run, and myself—under Dr. Aye Hninn Khine and Dr. Boonyarit Changaival. Over Semester 1, we moved from proposal hypotheses to empirical characterization: profiling production vLLM V1 under a 16 GiB cap, reproducing 11 published KV-cache methods, and synthesizing a modular 3-axis Semester 2 design.

---

### Slide 02 — Background & Problem Statement: Linear KV-Cache Wall & GQA Decode Bandwidth Bound

* **Guideline Section & Allocated Time:** `2. Background & Problem Statement` · `0:45` (Cumulative: `1:15`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Long-Context Decoding Hits a Linear Memory Wall & Bandwidth Ceiling
  * **Sub-headline:** Why autoregressive LLM generation stalls on 8–16 GiB consumer GPUs even when Tensor Cores sit idle
* **Exact On-Slide Bullets / Table / Callouts:**
  * **1-Line Intuition (KV-Cache):** *KV-cache stores past token Key/Value vectors in VRAM so each new token attends to history without recomputing prior projections at $O(S^2)$ cost.*
  * **Linear Memory Scaling (Eq. 1.1):** $\text{Memory}_{\text{KV}} = 2 \times L \times H_{\text{KV}} \times D \times \text{bytes} \times S_{\text{ctx}} \times N$
    * `Qwen3-4B-Instruct-2507` ($L=36, H_Q=32, H_{\text{KV}}=8\text{ GQA}, D=128$, BF16): **`144.0 KiB/token`** (`4.50 GiB` @ 32K for $N=1$; `45.0 GiB` @ 32K for $N=10$).
  * **GQA Decode Bandwidth Bound:**
    * **Prefill** is compute-bound, but **Decode** ($q_{\text{len}}=1$) drops arithmetic intensity to **$I_{\text{decode}} = G = 4\text{ FLOPs/byte}$** vs. RTX 4090 roofline knee **$81.9\text{ FLOPs/byte}$** (`82.6 TFLOPS` / `1,008 GB/s`).
    * **GQA Indexing Constraint:** Auxiliary indices must scale with $H_{\text{KV}}=8$, not $H_Q=32$.
* **Embedded Visual / Code Artifact:** Right-hand formula & roofline callout box showing `144.0 KiB/tok` scaling (`2K: 0.28 GB` $\rightarrow$ `32K: 4.50 GB` $\rightarrow$ `10×32K: 45.0 GB OOM`) and `I_decode = 4 << 81.9 FLOPs/byte`.
* **Bottom-of-Slide Reference Footer:** Eq. (1.1) & Roofline: NVIDIA Corp. (2023); Self-Attention: Vaswani et al. (2017, NeurIPS); GQA: Ainslie et al. (2023, EMNLP); `Qwen3-4B`: Qwen Team (2025).
* **Timed Speaker Notes (~95 words | Speaker: Khem Ingkapat):**
  > In plain terms, the KV-cache stores past Key and Value vectors in VRAM so each new token does not recompute the entire prompt at quadratic cost. However, cache size grows linearly with context length and concurrent users. On Qwen3-4B in BF16, each token consumes 144 kibibytes—4.5 GiB for one 32K session, or 45 GiB for ten. Worse, because Qwen3-4B uses Grouped-Query Attention with a 4-to-1 head ratio, single-token decode has an arithmetic intensity of just 4 FLOPs per byte—twenty times below the RTX 4090's 81.9 FLOPs-per-byte roofline knee. Decode is strictly memory-bandwidth bound.

---

### Slide 03 — Background & Problem Statement: Measured Production Baseline Reality (vLLM V1, 16 GiB Cap)

* **Guideline Section & Allocated Time:** `2. Background & Problem Statement` · `0:45` (Cumulative: `2:00`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Measured vLLM V1 Baseline: 37K-Token Ceiling & Multi-Stream Queueing
  * **Sub-headline:** Empirical profiling on RTX 4090 strictly capped at `16.00 GiB` (`[EMPIRICALLY VALIDATED S1]`)
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Two-Tier Memory Budget:** `16.00 GiB` process cap $\rightarrow$ `13.60 GiB` vLLM budget (`0.85` util) $\rightarrow$ `8.51 GiB` static (`7.64` weights + `0.27` CUDA + `0.60` workspace) = **`5.09 GiB` KV Pool (`37,072` tokens)**.
  * **Single-Stream OOM Cliff:** `32,768` ctx **PASSES** (`13.58 GiB` alloc, `16.65 ms` TPOT, `60.0 tok/s`), while `49,152` & `65,536` ctx abort with **deterministic Pool OOM**. Pure greedy decode reaches `81.8%–82.4%` DRAM BW efficiency (`9.90–11.16 ms/tok`).
  * **Concurrency Split:** Shared-prefix APC ($N=16, 8\text{K}$) sustains `803.7 tok/s`, whereas **50 unshared `LongMemEval` histories** (`169,575` tok = `4.57×` pool) queue across ~6 waves (**P95 TTFT = `9.58 s`**, **P95 TPOT = `69.0 ms`**).
* **Embedded Visual / Code Artifact:** Side-by-side dual charts:
  * Left: `figures/s03_vram_scaling_cliff.png`
  * Right: `figures/s03_latency_roofline.png`
  * *Below-Figure Caption:* Measured vLLM V1 (`v0.30.0`) VRAM pool cliff and decode latency/bandwidth roofline on RTX 4090 (`16.00 GiB` cap, Slurm Job `22868`).
* **Bottom-of-Slide Reference Footer:** vLLM / PagedAttention: Kwon et al. (2023, SOSP); `LongMemEval`: Wu et al. (2025, ICLR); S1 Telemetry: `run_manifest_baseline_16gb.json`.
* **Timed Speaker Notes (~98 words | Speaker: Khem Ingkapat):**
  > When we measure production vLLM V1 under our 16.00 GiB process cap, the theoretical ceiling becomes concrete. After 8.51 GiB of static weights and runtime buffers, only 5.09 GiB—exactly 37,072 tokens—remains for PagedAttention. A single 32K stream succeeds at 16.65 milliseconds per token, but 48K and 64K abort immediately with Pool OOM. Under concurrency, shared prefixes stay fast via prefix caching, but 50 unshared LongMemEval histories total 4.57 times our pool capacity, forcing six queueing waves that spike P95 time-to-first-token to 9.58 seconds and decode latency to 69 milliseconds.

---

### Slide 04 — Project Objectives & Scope

* **Guideline Section & Allocated Time:** `3. Project Objectives & Scope` · `1:00` (Cumulative: `3:00`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Research Questions, Objectives & Proposal-to-Progress Scope Delta
  * **Sub-headline:** Locking causal controls in Semester 1 to isolate KV-cache effects from weight quantization and engine noise
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Research Questions & Objectives:**
    * **RQ1 $\rightarrow$ Obj 1:** *Where do OOM cliffs, tail latency, and PCIe walls occur?* $\rightarrow$ Profiled vLLM V1 & PyTorch SDPA (`512–32K`, `16.00 GiB` cap) **[Done]**.
    * **RQ2 $\rightarrow$ Obj 2:** *How do single-axis methods trade VRAM/speed vs. fidelity?* $\rightarrow$ Reproduced 11 methods + designed 4 modular 3-axis candidates **[Done]**.
    * **RQ3 $\rightarrow$ Obj 3:** *Can 3-axis co-design achieve Pareto dominance?* $\rightarrow$ Runtime integration, 64K–128K stress, & cross-model validation **[S2 Planned]**.
  * **Proposal $\rightarrow$ S1 Progress Delta:**

| Dimension | Proposal Defense Plan | S1 Empirical Reality (Controlled Scope) |
|---|---|---|
| **Model & GPU** | Llama-3 / Qwen-2.5 / Mistral; RTX 4060 8 GB + 4090 | Pinned `Qwen3-4B-Instruct-2507` (`cdbee75f`, BF16) on RTX 4090 `16.00 GiB` cap; 1.7B/8B & 8 GB deferred to S2 |
| **Harness** | Single vLLM custom runtime | **Dual-Engine:** vLLM V1 (concurrency/OOM) + PyTorch Native SDPA (11-method white-box) |
| **Metrics** | 5 baselines; Perplexity $\le 0.1\ \Delta$ + LongMemEval | **11 methods** (4 groups); **Two Primary Quality Pillars** (32K KL/Top-1 + 150q LongMemEval) |

* **Embedded Visual / Code Artifact:** Compact 3-row Proposal $\rightarrow$ S1 Delta table paired with a 3-pillar RQ1–RQ3 status strip (`Obj 1 Done`, `Obj 2 Done`, `Obj 3 S2`).
* **Bottom-of-Slide Reference Footer:** `Qwen3-4B`: Qwen Team (2025, `cdbee75f`); `LongMemEval`: Wu et al. (2025, ICLR); `Llama-3.1`: Grattafiori et al. (2024).
* **Timed Speaker Notes (~125 words | Speaker: Khem Ingkapat $\rightarrow$ Hand-off to Kantawich Limwilai):**
  > Our project answers three research questions through three objectives. Objectives 1 and 2 are 100% complete in Semester 1: we profiled the hardware baseline and benchmarked 11 published methods, while Objective 3—integrating our co-designed engine—is scheduled for Semester 2. Compared to our Proposal Defense, we tightened three experimental controls. First, we standardized Semester 1 on unmodified BF16 Qwen3-4B under a strict 16.00 GiB cap to isolate KV-cache effects, deferring Qwen3-1.7B, Llama-3.1-8B, and 8 GB scaling to Semester 2. Second, we split our harness into vLLM V1 for production profiling and PyTorch Native SDPA for white-box method comparison. Third, we expanded from 5 to 11 baselines and replaced Perplexity with two sharper quality pillars. Kantawich will now present our literature survey and research gaps.

---

### Slide 05 — Related Work & Research Gap

* **Guideline Section & Allocated Time:** `4. Related Work & Research Gap` · `0:45` (Cumulative: `3:45`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Literature Taxonomy (20 Papers, 3 Axes) & Three Systemic Gaps
  * **Sub-headline:** Why existing KV-cache optimizations fail when deployed on single consumer GPUs
* **Exact On-Slide Bullets / Table / Callouts:**
  * **20 Reviewed Papers Across 3 Optimization Axes (11 Reproduced in S1):**
    1. **Structural Axis** *(What to keep & precision)*: Eviction (`StreamingLLM`, `H2O`, `EpiCache`) vs. Quantization (`QServe KV4`, `HeadQ`, `TurboQuant`, `CacheGen`).
    2. **Spatial Axis** *(Where tensors live)*: Tiered Host DRAM / NVMe offloading (`FlexGen-KV`, `ArkVale`, `ShadowKV`).
    3. **Temporal Axis** *(When transfers occur)*: Layer-ahead speculative prefetching (`InfiniGen`).
  * **Three Research Gaps Identified:**
    * **Gap 1 — Datacenter Bias:** Offloaders assume PCIe Gen5 / NVLink / abundant host RAM; consumer PCIe Gen4 (`~22–25 GB/s`) stalls on uncompressed BF16 CPU pools.
    * **Gap 2 — Layer-Retention Disconnect:** Uniform eviction ignores sharp layer-wise sensitivity differences (`CacheGen`, `EpiCache`).
    * **Gap 3 — Co-Optimization Gap:** Surveys (`Li et al., 2024`; `Jiang et al., 2026`) confirm prior work optimizes axes in isolation rather than under a joint memory/PCIe budget.
* **Embedded Visual / Code Artifact:** 3-column axis-to-gap matrix contrasting Structural, Spatial, and Temporal methods against the 3 systemic gaps.
* **Bottom-of-Slide Reference Footer:** `StreamingLLM`: Xiao et al. (2024); `H2O`: Zhang et al. (2023); `QServe`: Lin et al. (2024); `CacheGen`: Liu et al. (2024); `FlexGen`: Sheng et al. (2023); `ArkVale`: Chen et al. (2024); `ShadowKV`: Sun et al. (2025); `InfiniGen`: Lee et al. (2024); Surveys: Li et al. (2024), Jiang et al. (2026).
* **Timed Speaker Notes (~95 words | Speaker: Kantawich Limwilai):**
  > Across 20 reviewed papers—11 of which we reproduced in code—literature falls into three axes: Structural eviction or quantization, Spatial CPU offloading, and Temporal prefetching. Our synthesis exposes three systemic gaps. First, Datacenter Bias: offloading systems assume fast interconnects and massive host RAM, saturating consumer PCIe Gen4 buses. Second, a Layer-Retention Disconnect: uniform eviction ignores that shallow and deep layers tolerate compression differently. Third, the Co-Optimization Gap: recent surveys confirm that prior methods optimize single axes in isolation rather than coordinating format, placement, and scheduling under one 16 GiB ceiling.

---

### Slide 06 — Related Work & Research Gap: Committee Proposal-Defense Callback

* **Guideline Section & Allocated Time:** `4. Related Work & Research Gap` · `0:45` (Cumulative: `4:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Addressing the Committee's Question: *"Does Stacking Beat Single-Axis? (`1 + 1 != 2`)"*
  * **Sub-headline:** Why naive multi-axis combinations fail—and what we tested in Semester 1 to prove it
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Committee Callback from Proposal Defense:** *"If single-axis methods fail, does combining two or three axes automatically improve quality and speed?"*
  * **Hypothesis Tested (`1 + 1 != 2`):**
    * **Negative Stacking (`< 2`):** Combining eviction + offloading (`EpiCache`) or quantization + uncached layer-by-layer streaming (`FlexGen-KV`) compounds transfer stalls or starves cross-turn context.
    * **Targeted Complementarity (`> 1`):** Pairing selective GPU key proxies with CPU value recall (`InfiniGen`, `ShadowKV`) breaks single-axis quality ceilings—*if* CPU pools are compressed and bounded.
  * **S1 Verification Strategy:** Evaluate 4 Dual/Multi-Axis Hybrids alongside 7 single-axis baselines on identical `16.00 GiB` hardware and 150-question `LongMemEval` workloads.
* **Embedded Visual / Code Artifact:** High-contrast comparison callout: `Naive Stacking (1 + 1 < 2): Transfer Stalls / Amnesia` vs. `Aligned Co-Design (1 + 1 > 1): Selective Recall + Quantized CPU Pool`.
* **Bottom-of-Slide Reference Footer:** `EpiCache`: Kim et al. (2026, ICML); `FlexGen`: Sheng et al. (2023, ICML); `InfiniGen`: Lee et al. (2024, OSDI); `ShadowKV`: Sun et al. (2025).
* **Timed Speaker Notes (~95 words | Speaker: Kantawich Limwilai):**
  > During our Proposal Defense, the committee asked a sharp question: does stacking multiple axes actually beat single-axis methods, or do their overheads collide? We framed this as the "1 plus 1 does not equal 2" hypothesis. Naive stacking can score worse than single-axis baselines—for instance, streaming uncached 4-bit blocks every step saturates PCIe, while swapping single-episode banks drops local context. Conversely, aligned hybrids like ShadowKV and InfiniGen can break single-axis quality ceilings, provided CPU storage is quantized. Slide 14 will present our empirical verdict on this exact question.

---

### Slide 07 — Proposed Methodology & System Design: Dual-Engine Boundary & Two Primary Quality Pillars

* **Guideline Section & Allocated Time:** `5. Proposed Methodology & System Design` · `1:00` (Cumulative: `5:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Dual-Engine Evaluation Boundary & Two Primary Quality Pillars
  * **Sub-headline:** Separating production concurrency profiling from white-box causal attribution, and demoting Perplexity
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Strict Dual-Engine Boundary (Never Conflated):**
    * **Engine 1 — vLLM V1 (`v0.30.0`):** Production PagedAttention baseline for OOM cliff, TTFT/TPOT, and 50-stream concurrency.
    * **Engine 2 — PyTorch Native SDPA (`v2.6.0`):** White-box `DynamicCache` & SDPA hook testbed for all 11 reproduced methods (`batch=1`, `16.00 GiB` cap).
  * **Two Primary Quality Pillars (Perplexity Demoted to Opt-In):**
    * **Pillar 1 — Micro Logit Divergence (32K PG-19):** *1-Line Intuition: Checks token-by-token whether compressed cache produces the same next-token probabilities (KL) and greedy word choice (Top-1) as BF16.*
    * **Pillar 2 — Macro LongMemEval (`150q`, `semantic-grade-v2`):** *1-Line Intuition: Unlike 1-needle NIAH (where 4.5-bit `QServe` scores 100%), tests synthesizing facts across $\ge 2$ distant chat turns (`cross_session_reasoning`).*
* **Embedded Visual / Code Artifact:** 2×2 methodology grid: Top row = Dual-Engine Boundary (`vLLM V1` vs. `PyTorch SDPA`); Bottom row = Two Quality Pillars (`Pillar 1: 32K PG-19 KL/Top-1` vs. `Pillar 2: 150q LongMemEval` + `2D NIAH` auxiliary).
* **Bottom-of-Slide Reference Footer:** `vLLM`: Kwon et al. (2023, SOSP); `PyTorch SDPA`: PyTorch Contributors (2024); `LongMemEval`: Wu et al. (2025, ICLR); `RULER`: Hsieh et al. (2024).
* **Timed Speaker Notes (~128 words | Speaker: Kantawich Limwilai $\rightarrow$ Hand-off to Khem Ingkapat):**
  > To ensure clean scientific attribution, we enforce two methodological rules. First, a strict dual-engine boundary: vLLM V1 measures production concurrency and OOM cliffs, while PyTorch Native SDPA runs all 11 reproduced methods under identical hooks so custom kernel differences never confound algorithmic comparisons. Second, we demoted Perplexity—which masks factual amnesia—in favor of Two Primary Quality Pillars. Pillar 1 measures micro logit divergence on 32K PG-19, checking token-by-token whether compressed caches match BF16 probabilities and greedy choices. Pillar 2 measures macro conversational adherence across 150 LongMemEval questions. Whereas 4.5-bit QServe passes simple needle-in-a-haystack at 100%, LongMemEval cross-session reasoning exposes subtle multi-turn amnesia. Khem will now present our proposed 3-axis architecture.

---

### Slide 08 — Proposed Methodology & System Design: Proposed Modular 3-Axis Co-Design Architecture *(Proposed / S2)*

* **Guideline Section & Allocated Time:** `5. Proposed Methodology & System Design` · `1:00` (Cumulative: `6:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Proposed Modular 3-Axis Co-Design Architecture *(Proposed / Untested S2 Target)*
  * **Sub-headline:** Shared `block_size=16` tiered skeleton uniting Structural, Spatial, and Temporal policies
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Status Tag:** **`[PROPOSED / UNTESTED S2 TARGET]`**
  * **Shared 3-Tier Execution Skeleton (`block_size=16`):**
    1. **Structural Hot Tier (GPU VRAM, Lossless BF16):** Pins 4 Attention Sinks + recent local window (`<= 2,048` active tokens) + compact GPU routing proxy ($H_{\text{KV}}=8$).
    2. **Spatial Cold Tier (Pinned CPU DRAM, Low-Bit):** Offloads evicted cold pages in `CacheGen 8/4/4` (`6.392 b`) or group-wise `INT4` (`g=32`) to prevent 16 GiB Host RAM overflow.
    3. **Temporal Async Tier (Dual CUDA Streams):** Prefetches only Top-$k$ relevant pages as **delta-only** async DMA transfers, overlapped with GPU decode compute.
* **Embedded Visual / Code Artifact:**
  * `figures/s08_wp4_framework.png` (Full-width or left-two-thirds architectural diagram)
  * *Below-Figure Caption:* Proposed modular 3-axis co-design architecture (`[PROPOSED / UNTESTED S2 TARGET]`) coordinating GPU BF16 hot windows, quantized CPU page pools, and async CUDA delta prefetching.
* **Bottom-of-Slide Reference Footer:** Attention Sinks: Xiao et al. (2024, ICLR); Paged `block_size=16`: Kwon et al. (2023, SOSP); `CacheGen`: Liu et al. (2024, SIGCOMM).
* **Timed Speaker Notes (~125 words | Speaker: Khem Ingkapat):**
  > Building on our Semester 1 findings, this diagram shows our proposed modular 3-axis co-design architecture—explicitly marked as a Proposed, Untested Semester 2 Target. All variants share a common 16-token paged skeleton. On the Structural axis, we pin 4 Attention Sinks—the initial tokens that absorb heavy softmax mass—plus a recent local window in lossless BF16, capping active dequantized GPU tokens at 2,048. On the Spatial axis, cold pages live in pinned CPU DRAM in compact low-bit formats—either CacheGen 8/4/4 or group-wise INT4—preventing host RAM overflow. On the Temporal axis, dual CUDA streams asynchronously prefetch only the Top-k delta pages needed for the next step, hiding PCIe latency behind GPU decode.

---

### Slide 09 — Proposed Methodology & System Design: 4 Modular Candidates, Pivot Lineage & Falsification Gates *(Design Targets — Untested)*

* **Guideline Section & Allocated Time:** `5. Proposed Methodology & System Design` · `1:00` (Cumulative: `7:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Four Modular Candidates, Empirical Pivot Lineage & Falsification Gates
  * **Sub-headline:** All candidates and gates are **`[PROPOSED / UNTESTED S2 TARGETS]`**; `TriCache (QServe KV4)` marked **`[SUPERSEDED]`**
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Empirical Pivot Lineage:** `TriCache (QServe KV4 48.7%) [SUPERSEDED]` $\xrightarrow{\text{falsified by 4.5b precision floor}}$ **`TriCache-CG (CacheGen 64.0%, +15.3 pp)`** `[PROPOSED / UNTESTED S2 TARGET]`

| Candidate *(Untested S2 Target)* | Mechanism & CPU Format | 32K Net KV+Aux Gate | 32K RSS $\Delta$ Gate | 32K TPOT / PCIe Gate | LME / Regs Gate |
|---|---|---:|---:|---:|---:|
| **A: `TriCache-CG`** *(Active)* | `query_states` AABB + `CacheGen 8/4/4` (`6.392 b`) | `<= 1,600 MiB` *(reject `>2,000`)* | `<= 4.5 GiB` | `<= 40–55 ms` / `<= 100 MB/tok` | `>= 62.7%`, `<= 5–7` regs |
| **B: `EpiCache-3Axis`** | Centroid turn routing + composable Top-$2$ INT4 | `<= 1,300 MiB` | `<= 2.5 GiB` | `<= 1.15×` vLLM / `0` decode | `>= 60.0%`, `<= 10` regs |
| **C: `ShadowKV-Q4`** | Pre-RoPE SVD Keys ($r=160$) + INT4 CPU **V-only** | `<= 1,800 MiB` | `<= 3.5 GiB` | `<= 55 ms` / `<= 40 MB/tok` | `>= 63.3%`, `<= 4` regs |
| **D: `SpecCache-Q4`** | Layer $\ell-1\to\ell$ SVD Key proxy + INT4 K+V | `<= 1,400 MiB` | `<= 4.5 GiB` | `<= 45 ms` / `<= 180 MB/tok` | `>= 63.3%`, `<= 4` regs |

* **Embedded Visual / Code Artifact:** Pivot lineage banner (`TriCache [SUPERSEDED]` $\rightarrow$ `TriCache-CG`) above the 4-row falsification gate table.
* **Bottom-of-Slide Reference Footer:** `CacheGen`: Liu et al. (2024); `QServe`: Lin et al. (2024); `EpiCache`: Kim et al. (2026); `ShadowKV`: Sun et al. (2025); `InfiniGen`: Lee et al. (2024).
* **Timed Speaker Notes (~130 words | Speaker: Khem Ingkapat):**
  > Originally, we planned a single design called TriCache using 4.5-bit QServe KV4 compression. However, our Semester 1 reproduction showed QServe KV4 drops LongMemEval accuracy to 48.7%—falsifying that path. We preserved that lineage as Superseded and pivoted to TriCache-CG using CacheGen's 6.392-bit codec, which scored 64.0% (+15.3 percentage points). Alongside TriCache-CG, we specify three modular alternatives—EpiCache-3Axis, ShadowKV-Q4, and SpecCache-Q4—each governed by strict, pre-registered falsification gates for 32K VRAM, Host RAM delta, TPOT, PCIe traffic, and LongMemEval regressions. All four candidates and gates remain Proposed, Untested Semester 2 targets.

---

### Slide 10 — Current Implementation & Progress: Two-Tier Governance, S1 Completion Status & Provenance

* **Guideline Section & Allocated Time:** `6. Current Implementation & Progress` · `1:00` (Cumulative: `8:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Two-Tier Reproducible Governance, S1 Completion & CI Provenance
  * **Sub-headline:** Decoupling scientific authority (`kv_co-op_hub`) from Slurm compute (`kv_bench`) with automated SHA256 gates
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Two-Tier Repository Architecture:**
    * **Hub (`kv_co-op_hub`):** Scientific authority, 20 literature reviews, 13 run manifests, 20 golden JSONs, CI provenance.
    * **Execution (`kv_bench`):** Slurm runner (`gpu01`–`gpu06`), pinned `Qwen3-4B` SHA `cdbee75f`, `--max-vram-gb 16.0`.
  * **S1 Completion Status (100% of Planned S1 Execution):**
    * Testbed Setup & Deterministic Instrumentation (**100% Done**)
    * Baseline Hardware & Concurrency Profiling (`vLLM V1`) (**100% Done**)
    * 11-Method Reproduction & Empirical Taxonomy (`PyTorch SDPA`) (**100% Done**)
    * Modular 3-Axis Co-Design Specification (**S1 Design Complete**)
  * **Automated CI Gates (`.github/workflows/hub-ci.yml`):** Rejects `> 10 MB` files, forbidden binaries, and raw `*_ref.json` bloat outside `references/`; verifies every manifest `sha256` matches staged JSONs.
* **Embedded Visual / Code Artifact:**
  * `figures/s10_manifest_ci_card.png` (Right-side provenance manifest & CI gate card)
  * *Below-Figure Caption:* Verbatim excerpt of `run_manifest_wp3_30984.json` and `.github/workflows/hub-ci.yml` SHA256 integrity checks.
* **Bottom-of-Slide Reference Footer:** Provenance Artifacts: `run_manifest_wp3_30984.json` (`kv_bench` commit `1cdd9db7`), `.github/workflows/hub-ci.yml`.
* **Timed Speaker Notes (~128 words | Speaker: Khem Ingkapat $\rightarrow$ Hand-off to Sirawat Sanboonsong):**
  > To keep results auditable across four team members, we separated our codebase into two repositories: kv_co-op_hub as the scientific coordination plane, and kv_bench for Slurm GPU execution on nodes gpu01 through gpu06. Every Semester 1 execution milestone—testbed setup, vLLM V1 baseline profiling, and the 11-method PyTorch SDPA reproduction—is 100% complete, alongside our Semester 2 design specification. As shown in the manifest card on the right, every benchmark run is locked to exact HuggingFace and git commit SHAs, a 16.0 GiB allocator cap, and Slurm job IDs. Automated GitHub CI blocks any PR with missing SHA256 checksums, oversized files, or raw logprob bloat. Sirawat will now walk through our white-box harness and telemetry.

---

### Slide 11 — Current Implementation & Progress: White-Box PyTorch SDPA Harness

* **Guideline Section & Allocated Time:** `6. Current Implementation & Progress` · `1:00` (Cumulative: `9:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Unified White-Box PyTorch Native SDPA Harness (`kv_bench`)
  * **Sub-headline:** Standardized `Technique` contract and `ALL_ATTENTION_FUNCTIONS` hooks enabling fair 11-method comparison
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Why PyTorch Native SDPA:** Eliminates custom vLLM/CUDA kernel disparities so all 11 techniques are evaluated under identical BF16 model weights (`7,738.8 MiB` floor) and workload drivers.
  * **Unified `Technique` Interface (`src/core/technique.py`):**
    * `setup()` $\rightarrow$ registers pre-engine or attention hooks.
    * `pytorch_cache_factory()` $\rightarrow$ injects custom `DynamicCache` subclasses (`StreamingLLM`, `H2O`, `CacheGen`, `QServe`, `TurboQuant`, `HeadQ`, `ArkVale`).
    * `on_sample_complete()` & `teardown()` $\rightarrow$ enforces per-sample leak cleanup under the `16.00 GiB` cap.
  * **Attention Interception (`ALL_ATTENTION_FUNCTIONS`):** Used by `ShadowKV`, `InfiniGen`, `FlexGen-KV`, and `EpiCache` to intercept Q/K/V before `_ORIG_SDPA`.
* **Embedded Visual / Code Artifact:**
  * `figures/s11_sdpa_harness_code_card.png` (Code card showing `Technique`, `pytorch_runner.py`, and `ALL_ATTENTION_FUNCTIONS` hook)
  * *Below-Figure Caption:* Verbatim excerpt from `kv_bench` (`src/core/technique.py`, `src/core/pytorch_runner.py`, `src/techniques/shadowkv.py`, `src/core/harness.py`).
* **Bottom-of-Slide Reference Footer:** PyTorch SDPA: PyTorch Contributors (2024); `DynamicCache`: HuggingFace `transformers`; Harness: `kv_bench` (`1cdd9db7`).
* **Timed Speaker Notes (~125 words | Speaker: Sirawat Sanboonsong):**
  > To compare 11 published methods fairly without engine-specific kernel advantages, I built our unified white-box harness on PyTorch Native SDPA. Every method implements a single Technique contract shown on the right. Compression and eviction methods—like StreamingLLM, H2O, CacheGen, and QServe—override `pytorch_cache_factory` to plug directly into Transformers' `DynamicCache`. Meanwhile, spatial and prefetching methods—like ShadowKV, InfiniGen, FlexGen-KV, and EpiCache—use `ALL_ATTENTION_FUNCTIONS.register` to intercept Query, Key, and Value tensors right before scaled dot-product attention. Finally, the harness calls `teardown` and clears CUDA allocations between samples, ensuring zero memory leaks across 32K sweeps.

---

### Slide 12 — Current Implementation & Progress: Standardized Telemetry & Post-Hoc Causal Diagnostics

* **Guideline Section & Allocated Time:** `6. Current Implementation & Progress` · `1:00` (Cumulative: `10:30`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Standardized Hardware Telemetry & Post-Hoc Causal Diagnostics
  * **Sub-headline:** Capturing VRAM, Host RSS, PCIe bytes, logit divergence, and automated regression attribution per run
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Unified `ResultEntry` Schema (`results/runs/wp3/*.json`):**
    * **Hardware:** `peak_alloc_mb` (minus `7,738.8 MiB` floor = Net KV+Aux), `host_rss_delta_mb`, `tpot_mean_ms`, `memcpy_bytes_per_token`.
    * **Micro Quality:** `top1_agreement`, `kl_div_mean`, `kl_div_p99` (summary metrics only—no raw `*_ref.json` bloat).
  * **Post-Hoc Causal Attribution (`src/core/diagnostic.py`):**
    * Classifies every LongMemEval question against BF16 baseline: `PASS_FIDELITY_MAINTAINED`, `QUALITY_REGRESSION` (baseline passed, method failed), or `BASELINE_LIMITATION`.
    * Pairs `QUALITY_REGRESSION` with `overall_retention_ratio` and `overall_effective_bitwidth` to separate eviction amnesia from precision distortion.
* **Embedded Visual / Code Artifact:**
  * `figures/s12_telemetry_causal_card.png` (Dual card: `ResultEntry` JSON snippet + `diagnostic.py` causal verdict logic)
  * *Below-Figure Caption:* Standardized telemetry record (`cachegen_hardware_pytorch_16gb.json`) and causal regression classifier (`src/core/diagnostic.py`).
* **Bottom-of-Slide Reference Footer:** Telemetry Schema & Causal Classifier: `kv_bench` (`src/core/diagnostic.py`), `results/runs/wp3/cachegen_hardware_pytorch_16gb.json`.
* **Timed Speaker Notes (~125 words | Speaker: Sirawat Sanboonsong):**
  > Every run in our harness emits a standardized `ResultEntry` JSON record, shown on the top right. Alongside decode latency and peak VRAM—from which we subtract the 7,738.8 MiB PyTorch floor to isolate net KV overhead—it logs Host RAM delta, PCIe bytes transferred per token, and summary KL divergence and Top-1 agreement without bloating the repository with raw logprobs. For macro reasoning, `diagnostic.py` compares each of the 150 LongMemEval answers against the uncompressed BF16 reference, tagging failures where the baseline succeeded as `QUALITY_REGRESSION` and pairing them with retention ratio and bitwidth to separate eviction amnesia from quantization distortion.

---

### Slide 13 — Preliminary Results & Discussion: Grouped 11-Method Reproduction Synthesis

* **Guideline Section & Allocated Time:** `7. Preliminary Results & Discussion` · `1:15` (Cumulative: `11:45`)
* **Slide Headline & Sub-headline:**
  * **Headline:** 11-Method Synthesis: Quality, VRAM & Latency Trilemma (PyTorch SDPA, 16 GiB Cap)
  * **Sub-headline:** `[EMPIRICALLY VALIDATED S1]` — `cross_session_reasoning` drives **47–57%** of all quality regressions; `InfiniGen` & `ArkVale` capped at **16K**
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Baseline (PyTorch SDPA BF16, 32K):** `13,224.9 MiB` peak (`5,486 MiB` net KV), `29.17 ms` TPOT, `66.0%` (`99/150`) LongMemEval (`43.3%` cross-session).
  * **G1 Eviction (`StreamingLLM`, `H2O`):** Lowest VRAM (`8,712–9,441 MiB`) & fastest TPOT (`20.95–24.26 ms`), but severe amnesia (`44.0%` / `54.7%` LME; `3.3%` / `16.7%` cross-session).
  * **G2 Quantization (`CacheGen`, `TurboQuant`, `QServe KV4`, `HeadQ`):** `100%/100%` NIAH, yet LME spans `64.0%` (`CacheGen`, `6.392 b`) down to `42.7%` (`HeadQ`, `3.25 b`, `0.0%` cross-session); un-fused PyTorch dequant inflates TPOT (`67.32–228.57 ms`).
  * **G3 Spatial (`ArkVale`, 16K cap) & G4 Hybrids (`InfiniGen` 16K cap, `ShadowKV`, `FlexGen-KV`, `EpiCache`):** `InfiniGen` (`67.3%`, 16K cap) & `ShadowKV` (`63.3%`, 32K) preserve reasoning, but `InfiniGen` & `ArkVale` hit **32K Host `-9 SIGKILL`** (capped at 16K).
* **Embedded Visual / Code Artifact:** Side-by-side charts:
  * Left: `figures/s13_pareto_vram_vs_quality.png`
  * Right: `figures/s13_tpot_overview_32k.png` *(Optional reference: `figures/s13_longmem_overview.png` for per-category breakdown)*
  * *Below-Figure Caption:* Measured PyTorch SDPA (`16.00 GiB` cap, `Qwen3-4B`, Job `30984`+`31056`/`31058`): Peak VRAM vs. LongMemEval Pareto frontier (left) and TPOT latency overhead (right).
* **Bottom-of-Slide Reference Footer:** All 11 reproduced methods (Xiao 2024; Zhang 2023; Liu 2024; D'Alberto 2026; Lin 2024; Ruiz Williams 2026; Chen 2024; Lee 2024; Sun 2025; Sheng 2023; Kim 2026).
* **Timed Speaker Notes (~155 words | Speaker: Sirawat Sanboonsong):**
  > Here is the empirical synthesis across all 11 reproduced methods under PyTorch SDPA, grouped into four families against our 66.0% LongMemEval BF16 baseline. First, Group 1 Eviction—StreamingLLM and H2O—achieves the lowest VRAM and fastest decode, but collapses on cross-session reasoning, which drives 47 to 57% of all regressions across our suite. Second, Group 2 Quantization passes simple 2K and 4K NIAH at 100%, yet exposes a sharp precision floor: 6.39-bit CacheGen retains 64.0% LongMemEval, whereas 4.5-bit QServe drops to 48.7% and 3.25-bit HeadQ hits 0% on cross-session synthesis, while eager PyTorch dequantization inflates TPOT up to 228 milliseconds. Third, Group 3 Spatial and Group 4 Hybrids show that selective recall works—ShadowKV reaches 63.3% at 32K and InfiniGen reaches 67.3%—but uncompressed CPU pools trigger 6.5 to 15.4 GiB of Host RAM growth, forcing us to cap InfiniGen and ArkVale at 16K after 32K hit Host SIGKILL.

---

### Slide 14 — Preliminary Results & Discussion: Empirical Answer to Proposal Defense (`1 + 1 != 2`)

* **Guideline Section & Allocated Time:** `7. Preliminary Results & Discussion` · `1:15` (Cumulative: `13:00`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Empirical Verdict on Proposal Defense: Why `1 + 1 != 2` in KV-Cache Stacking
  * **Sub-headline:** `[EMPIRICALLY VALIDATED S1]` — Three concrete failure & complementarity patterns directly shaping Semester 2
* **Exact On-Slide Bullets / Table / Callouts:**
  * **Pattern 1 — Negative Stacking (`1 + 1 < 2`):**
    * `EpiCache`: `28.7%` LME, `58` regressions, `20%/10%` NIAH, `10.21 GiB` RSS $\Delta$, `269.33 ms` TPOT (monolithic single-episode swaps drop local context).
    * `FlexGen-KV`: `7,111.32 ms` TPOT, `611.47 MB/tok` PCIe, `61.3%` LME (uncached layer-by-layer 4-bit PCIe streaming).
  * **Pattern 2 — Targeted Complementarity (`1 + 1 > 1`):**
    * `InfiniGen` (`67.3%` LME, `4` regs, **16K cap**) & `ShadowKV` (`63.3%` LME, `7` regs, `KL 5.87 / Top-1 0.592`, `145.24 ms` TPOT) break single-axis ceilings, but uncompressed BF16 CPU pools stall PCIe (`197–586 MB/tok`) and bloat Host RAM (`6.49–8.22 GiB` RSS $\Delta$).
  * **Pattern 3 — Codec Precision Floor (`+15.3 pp`):**
    * `CacheGen` (`6.392 b`, `64.0%`) vs. `QServe KV4` (`4.5 b`, `48.7%`) establishes a `>= 6-bit` floor (or unquantized/SVD Keys) for multi-session reasoning, motivating bounded active GPU tokens (`<= 2,048`).
* **Embedded Visual / Code Artifact:**
  * `figures/s14_stacking_nonlinearity_card.png`
  * *Below-Figure Caption:* Empirical `1+1 != 2` matrix contrasting Negative Stacking (`EpiCache`, `FlexGen-KV`), Targeted Complementarity (`InfiniGen`, `ShadowKV`), and Codec Sensitivity (`CacheGen` vs. `QServe KV4`).
* **Bottom-of-Slide Reference Footer:** S1 Consolidated Analysis: `analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md` (Job `30984` + `31056`/`31058`).
* **Timed Speaker Notes (~155 words | Speaker: Sirawat Sanboonsong $\rightarrow$ Hand-off to Run Prajunban):**
  > This brings us back to the committee's Proposal Defense question: does stacking axes automatically beat single-axis methods? Our Semester 1 data proves that 1 plus 1 does not equal 2. First, naive stacking backfires: EpiCache drops to 28.7% LongMemEval with 58 regressions because swapping single-episode banks starves local context, while FlexGen-KV hits 7,111 milliseconds per token by streaming 4-bit blocks over PCIe every step. Second, aligned complementarity works: ShadowKV and InfiniGen preserve 63.3% to 67.3% accuracy, but uncompressed BF16 CPU pools bloat Host RAM and saturate PCIe. Third, CacheGen beats QServe KV4 by 15.3 percentage points, establishing a 6-bit precision floor for multi-session reasoning. Together, these three findings dictate our Semester 2 design: delta-only async DMA, a pinned BF16 hot window, and quantized CPU storage. Run will now cover our remaining challenges and Semester 2 roadmap.

---

### Slide 15 — Challenges & Remaining Work

* **Guideline Section & Allocated Time:** `8. Challenges & Remaining Work` · `1:00` (Cumulative: `14:00`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Four Verified S1 Bottlenecks & Semester 2 Engineering Mitigations
  * **Sub-headline:** Closing the gap from PyTorch white-box validation to fused, vLLM-integrated execution
* **Exact On-Slide Bullets / Table / Callouts:**

| Verified S1 Bottleneck | Root Cause Observed in S1 | Semester 2 Mitigation & Remaining Work |
|---|---|---|
| **1. Un-Fused PyTorch Dequantization** | Eager full-32K PyTorch dequant inflates TPOT `2.31×–7.84×` (`67.32–228.57 ms`) | Fused Triton/CUDA INT4 & `CacheGen` kernels + cap active GPU tokens `<= 2,048` |
| **2. Host RAM `-9 SIGKILL` & PCIe Stalls** | Uncompressed BF16 CPU pools (`6.49–15.37 GiB` RSS $\Delta$) + `197–611 MB/tok` PCIe | Quantized CPU DRAM (`CacheGen 8/4/4` / `g=32` INT4) + async delta-only CUDA DMA |
| **3. Multi-Session Precision Floor** | `<= 4.5-bit` uniform K+V (`QServe`, `HeadQ`) collapses `cross_session_reasoning` (`0–20%`) | `>= 6-bit` K+V (`TriCache-CG`) or SVD/unquantized Keys (`ShadowKV-Q4`, `SpecCache-Q4`) |
| **4. Single-Model / 16 GiB S1 Scope** | S1 locked to `Qwen3-4B` (`16.00 GiB`) for causal isolation | S2 vLLM runtime integration, `64K–128K` RULER/LME stress, `Qwen3-1.7B` & `Llama-3.1-8B` |

* **Embedded Visual / Code Artifact:** 4-row Bottleneck-to-Mitigation engineering matrix with severity/status tags.
* **Bottom-of-Slide Reference Footer:** S1 Bottleneck Evidence: `analysis/BASELINE_PROFILING_REPORT.md` & `analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`.
* **Timed Speaker Notes (~125 words | Speaker: Run Prajunban):**
  > Translating our Semester 1 findings into a production Semester 2 engine requires solving four verified bottlenecks. First, eager full-sequence dequantization in PyTorch inflates decode latency up to 7.8 times; in Semester 2, we will integrate fused Triton or CUDA kernels and cap active GPU tokens at 2,048. Second, uncompressed CPU pools caused Host RAM SIGKILLs at 32K and heavy PCIe stalls; we will store cold blocks in quantized CPU DRAM and fetch deltas asynchronously. Third, because 4-bit keys degraded cross-session reasoning, we will enforce a 6-bit floor or retain SVD keys. Finally, we will expand beyond Qwen3-4B to 64K–128K stress tests, RULER, and cross-model validation on Qwen3-1.7B and Llama-3.1-8B.

---

### Slide 16 — Timeline & Conclusion

* **Guideline Section & Allocated Time:** `9. Timeline & Conclusion` · `1:00` (Cumulative: `15:00`)
* **Slide Headline & Sub-headline:**
  * **Headline:** Semester 2 Roadmap (`Jan–May 2027`) & Three-Point S1 Verdict
  * **Sub-headline:** Ready to transition from empirical taxonomy to falsifiable 3-axis runtime integration
* **Exact On-Slide Bullets / Table / Callouts:**
  * **S1-Done (100%) $\rightarrow$ S2-Planned (`Jan–May 2027`):**
    * **Jan–Feb 2027:** Runtime Engine Integration & Kernel Verification (vLLM/Triton/CUDA + async DMA).
    * **Mar–Apr 2027:** Multi-Session & `64K–128K` Stress Evaluation (`LongMemEval`, `RULER`, Multi-Needle).
    * **Apr 2027:** 3-Axis Ablation & Cross-Model Validation (`Qwen3-1.7B`, `Llama-3.1-8B`).
    * **May 2027:** Final Thesis Defense & Open-Source Artifact Release.
  * **Three-Point Semester 1 Verdict:**
    1. **Baseline Reality Quantified:** vLLM V1 hits a `37,072`-token (`5.09 GiB`) pool ceiling at `16.00 GiB` and queues `4.57×` unshared loads (`9.58 s` P95 TTFT).
    2. **11-Method Taxonomy Proven:** `1 + 1 != 2`—eviction loses `cross_session_reasoning` (`3.3–16.7%`), `<= 4.5 b` quantization loses `-15.3 pp` vs. `CacheGen`, and uncompressed CPU offload hits Host RAM limits.
    3. **S2 Design Ready:** 4 modular, falsifiable 3-axis candidates (`TriCache-CG`, `EpiCache-3Axis`, `ShadowKV-Q4`, `SpecCache-Q4`) locked for January integration.
* **Embedded Visual / Code Artifact:**
  * `figures/s16_s1_s2_roadmap_gantt.png`
  * *Below-Figure Caption:* Master project Gantt chart showing completed S1 milestones (`Testbed`, `vLLM Profiling`, `11-Method Taxonomy`, `3-Axis Spec`) and planned S2 execution (`Jan–May 2027`).
* **Bottom-of-Slide Reference Footer:** S2 Schedule & Deliverables: `deliverables/s1_progress_report/07_progress_and_future_work.md` (Tables 7.3–7.4).
* **Timed Speaker Notes (~130 words | Speaker: Run Prajunban):**
  > To conclude, our Gantt chart summarizes our completed Semester 1 milestones and our Semester 2 schedule from January to May 2027: runtime engine integration in January–February, 64K to 128K stress testing in March–April, 3-axis ablations and cross-model validation in April, and final thesis defense in May. We leave Semester 1 with three verified takeaways. First, under a 16 GiB cap, vLLM V1 hits a hard 37,072-token pool ceiling and queues severely under unshared concurrency. Second, our 11-method reproduction proved that 1 plus 1 does not equal 2: eviction causes multi-session amnesia, sub-5-bit quantization drops 15.3 percentage points, and uncompressed offloading exhausts Host RAM. Third, our four modular, falsifiable 3-axis candidates are ready for Semester 2 implementation. Thank you—we welcome your questions.

---

### Slide 17 — Selected References *(Not Presented — Reference Backup Only)*

* **Guideline Section & Allocated Time:** `Backup (References)` · `0:00` (Not Presented)
* **Slide Headline & Sub-headline:**
  * **Headline:** Selected Technical & Literature References
  * **Sub-headline:** Primary sources for formulas, models, benchmarks, and all 11 reproduced methods
* **Exact On-Slide Bullets / Table / Callouts:**

| Column 1: Foundations, Hardware, Models & Benchmarks | Column 2: 11 Reproduced KV-Cache Methods |
|---|---|
| • **NVIDIA Corp. (2023):** *Mastering LLM Techniques: Inference Optimization* (Eq. 1.1 & Roofline)<br>• **Vaswani et al. (2017):** *Attention Is All You Need*, NeurIPS 30<br>• **Ainslie et al. (2023):** *GQA: Generalized Multi-Query Transformer Models*, EMNLP<br>• **Su et al. (2024):** *RoFormer (RoPE)*, Neurocomputing 568<br>• **Kwon et al. (2023):** *PagedAttention / vLLM*, SOSP<br>• **Qwen Team (2025):** *Qwen3 Technical Report*, `arXiv:2505.09388`<br>• **Grattafiori et al. (2024):** *The Llama 3 Herd of Models*, `arXiv:2407.21783`<br>• **Wu et al. (2025):** *LongMemEval*, ICLR (`arXiv:2410.10813v2`)<br>• **Hsieh et al. (2024):** *RULER*, `arXiv:2404.06654`<br>• **Li et al. (2024) & Jiang et al. (2026):** KV-Cache Surveys (`arXiv:2412.19442`, `arXiv:2607.08057`) | • **StreamingLLM:** Xiao et al. (2024), ICLR 2024<br>• **H2O:** Zhang et al. (2023), NeurIPS 2023<br>• **EpiCache:** Kim et al. (2026), ICML 2026<br>• **QServe KV4:** Lin et al. (2024), `arXiv:2405.04532`<br>• **HeadQ:** Ruiz Williams (2026), `arXiv:2605.03562v2`<br>• **TurboQuant:** D'Alberto (2026), `arXiv:2605.08114v1`<br>• **CacheGen:** Liu et al. (2024), ACM SIGCOMM 2024<br>• **FlexGen-KV:** Sheng et al. (2023), ICML 2023<br>• **ArkVale:** Chen et al. (2024), NeurIPS 2024<br>• **ShadowKV:** Sun et al. (2025), `arXiv:2410.21465v3`<br>• **InfiniGen:** Lee et al. (2024), USENIX OSDI 2024 |

* **Embedded Visual / Code Artifact:** Clean 2-column compact bibliography layout (no figures).
* **Bottom-of-Slide Reference Footer:** Full bibliographic entries archived in `deliverables/s1_progress_report/08_references_and_appendices.md`.
* **Timed Speaker Notes:**
  > *Not presented — reference backup only.*

# Computer Engineering Senior Project Progress Report (Semester 1)
## Bachelor of Engineering in Computer Engineering · Academic Year 2026–2027 (B.E. 2568–2569)
### Department of Computer Engineering, Faculty of Engineering
### King Mongkut's University of Technology Thonburi (KMUTT)

---

# Co-Optimization of Key-Value Cache Management for Large Language Model Inference on Consumer GPUs

**Project Code:** CPE401 Senior Project I  
**Credits:** 3 Credits  

**Project Members:**
1. Kantawich Limwilai (Student ID: `66070503406`)
2. Khem Ingkapat (Student ID: `66070503408`)
3. Sirawat Sanboonsong (Student ID: `66070503456`)
4. Run Prajunban (Student ID: `66070503480`)

**Project Advisors:**
- Dr. Aye Hninn Khine, Ph.D. — *Project Advisor*
- Dr. Boonyarit Changaival, Ph.D. — *Project Co-Advisor*

**Project Examination Committee:**
- ........................................................... *Committee Chairperson* (`[TBD]`)
- ........................................................... *Committee Member* (`[TBD]`)
- ........................................................... *Project Advisor* (Dr. Aye Hninn Khine, Ph.D.)
- ........................................................... *Project Co-Advisor* (Dr. Boonyarit Changaival, Ph.D.)

---

## ABSTRACT

The exponential adoption of long-context Large Language Models (LLMs) across consumer workstations, local private gateways, and edge enterprise nodes has exacerbated a severe hardware bottleneck: the **Key-Value (KV) Cache Memory Wall**. While initial prefill operations remain compute-bound, autoregressive token generation (the decode phase) is strictly memory-bandwidth bound ($< 1\text{ FLOP/byte}$). Under standard 16-bit floating-point (BF16) representation, the KV cache scales linearly ($O(S_{\text{context}} \times N)$) with prompt length $S$ and concurrent sessions $N$. On standard consumer hardware—such as an NVIDIA GeForce RTX 4090 ($24\text{ GB}$, capped at $16.0\text{ GiB}$ for container stability)—a state-of-the-art dense Grouped-Query Attention (GQA) model (`Qwen3-4B-Instruct-2507`, $\approx 4.03\text{B}$ BF16 parameters $\times 2\text{ bytes} \approx 8.06\text{ GB}$ weights, KV footprint $= 144\text{ KiB/token}$) allocates $4.50\text{ GB}$ of VRAM for a single $32\text{K}$ context. Serving ten concurrent SME users at $32\text{K}$ context requires $45.0\text{ GB}$ of KV cache alone, precipitating immediate Out-of-Memory (CUDA OOM) failures.

Existing optimizations tackle this memory wall along isolated dimensions with clear empirical trade-offs:
1. *Structural Eviction* (e.g., StreamingLLM [Xiao et al., 2024], H2O [Zhang et al., 2023], single-window EpiCache [Kim et al., 2026]) achieves high decode throughput ($20.95\text{--}24.26\text{ ms/tok}$ for `StreamingLLM`/`H2O`) and low peak VRAM ($8,567.4\text{--}9,441.1\text{ MiB}$), but causes unrecoverable factual amnesia (dropping 4K Needle-In-A-Haystack retrieval to $10\%\text{--}40\%$ and LongMemEval accuracy to $28.7\%\text{--}54.7\%$);
2. *Structural Quantization* (e.g., CacheGen [Liu et al., 2024], TurboQuant [D'Alberto, 2026], QServe KV4 [Lin et al., 2024], HeadQ [Ruiz Williams, 2026]) bounds resident VRAM ($10,151.5\text{--}10,777.7\text{ MiB}$) with `CacheGen` achieving the highest overall LongMemEval pass rate ($64.0\%$, $96/150$) and $100\% / 100\%$ NIAH, but incurs eager dequantization overhead in native PyTorch ($67.32\text{--}228.57\text{ ms/tok}$ TPOT), while 2-bit Key quantization (`HeadQ`: $42.7\%$) collapses on multi-session 32K reasoning ($0.0\%$);
3. *Spatial Offloading & Temporal Prefetching* (e.g., InfiniGen [Lee et al., 2024], ShadowKV [Sun et al., 2025], FlexGen-KV [Sheng et al., 2023], ArkVale [Chen et al., 2024]) retain context in CPU host DRAM—with `InfiniGen` (`67.3%`, only $4$ regressions) and `ShadowKV` (`63.3%`, $7$ regressions, best Top-1 agreement $0.5924$) matching or exceeding the $66.0\%$ BF16 baseline—but uncompressed/speculative CPU pools inflate host RAM ($3.59\text{--}15.37\text{ GiB}$ RSS delta, causing host paging kills at $32\text{K}$ for `ArkVale` and `InfiniGen`) and saturate PCIe ($197.0\text{--}611.5\text{ MB/tok}$, up to $7,111.32\text{ ms/tok}$ TPOT in `FlexGen-KV`).

This Senior Project presents a principled, empirical investigation into **3-Axis KV-Cache Co-Optimization**, systematically coordinating **Structural Compression** (sparsity and quantization), **Spatial Placement** (hierarchical GPU/CPU memory tiering), and **Temporal Scheduling** (predictive prefetching and compute-copy overlap) on the controlled `Qwen/Qwen3-4B-Instruct-2507` benchmark model. In Semester 1, our research achieved three major milestones: (1) characterized multi-user concurrency and context scaling ceilings via native vLLM profilers (`WP-2`); (2) built a white-box PyTorch Native SDPA diagnostic testbed (supplemented by vLLM sanity checks) and empirically reproduced all 11 published candidate techniques across 512–32,768 context sweeps and 150 quantile-sampled LongMemEval questions (`WP-1`, `WP-3`); and (3) synthesized component-level verdicts to formulate **a modular shortlist of 4 3-axis WP-4 co-optimization directions** (`TriCache`, `EpiCache-3Axis`, `ShadowKV-Q4`, and `SpecCache-Q4`) governed by strict quantitative falsification gates prior to Semester 2 runtime integration (`WP-6`).

**Keywords:** Key-Value Cache Management, Large Language Model Inference, Consumer GPUs, 3-Axis Co-Optimization, Grouped-Query Attention, Long-Context Memory Adherence, Paged Attention.

---

## TABLE OF CONTENTS

```
TABLE OF CONTENTS ............................................................................ iii
LIST OF TABLES ................................................................................ vi
LIST OF FIGURES ............................................................................... vii
LIST OF ABBREVIATIONS ......................................................................... viii

CHAPTER 1: INTRODUCTION ........................................................................ 1
  1.1 Project Introduction & Problem Statement ................................................. 1
      1.1.1 Problem Statement & Background ..................................................... 1
      1.1.2 Research Questions & Objectives .................................................... 3
      1.1.3 Scope of the Project ............................................................... 5
  1.2 Project Timeline & Management ............................................................ 6
      1.2.1 Work Breakdown Structure (WBS) ..................................................... 6
      1.2.2 Project Gantt Chart (Semester 1 & 2) ................................................ 7
      1.2.3 Milestone Deliverables ............................................................. 9
      1.2.4 Team Workload & Ownership Matrix ................................................... 10
      1.2.5 Risk Assessment & Mitigation Strategies ............................................ 11

CHAPTER 2: RELATED WORKS & THEORETICAL BACKGROUND ............................................. 13
  2.1 Evolution of Transformer Attention & The KV-Cache Bottleneck ............................. 13
  2.2 Core Theory & Mathematical Foundations ................................................... 15
      2.2.1 Autoregressive Decoding vs. Prefill Dynamics ....................................... 15
      2.2.2 Memory-Bandwidth Bound & Arithmetic Intensity ...................................... 16
      2.2.3 Multi-Head Attention vs. Grouped-Query Attention (GQA) ............................. 17
  2.3 Development Tools, Languages, and Infrastructures ........................................ 18
  2.4 Single-Axis Taxonomy of KV-Cache Optimization ............................................ 19
      2.4.1 Structural Axis: Token Eviction vs. Precision Quantization .......................... 19
      2.4.2 Spatial Axis: Hierarchical Memory Tiering & CPU Swapping ........................... 22
      2.4.3 Temporal Axis: Asynchronous Prefetching & Prefix Reuse ............................. 24
  2.5 Long-Context Benchmarks & The Two Primary Quality Pillars ................................ 25
      2.5.1 Micro-Level Logit Divergence (KL Divergence & Top-1 Agreement) ..................... 25
      2.5.2 Macro-Level LongMemEval: 5 Core Conversational Capabilities ........................ 26
      2.5.3 2D Needle-In-A-Haystack (NIAH) Diagnostic Matrix ................................... 27
  2.6 Challenges, Limitations, and The Co-Optimization Gap ...................................... 29
  2.7 Design Rationale: Addressing Limitations via 3-Axis Co-Design ............................ 30

CHAPTER 3: METHODOLOGY AND DESIGN ............................................................. 32
  3.1 Two-Repository Separation of Concerns .................................................... 32
  3.2 Evaluation Harness Design (PyTorch SDPA Primary + vLLM Profiling) ........................ 34
      3.2.1 Production vLLM Engine (WP-2 Baseline Profiling) ................................... 34
      3.2.2 Unified PyTorch Native SDPA Diagnostic Engine (WP-1, WP-3, WP-4) .................. 35
  3.3 Hardware Budget & Controlled Model Checkpoints ........................................... 36
      3.3.1 Consumer GPU Budget (Cluster 16 GiB Cap) ........................................... 36
      3.3.2 Pinned Model Suite (`Qwen3-4B-Instruct` Primary) ................................... 37
  3.4 Evaluation Plan & Metric Formulations .................................................... 38
      3.4.1 Computational & Memory Efficiency Metrics .......................................... 38
      3.4.2 Quality Assurance & Fidelity Metrics ............................................... 40
  3.5 Standardized Evaluation Datasets & Synthetic Sweeps ...................................... 42

CHAPTER 4: ALGORITHMS AND SYSTEM IMPLEMENTATION ............................................... 44
  4.1 System Architecture Overview ............................................................. 44
  4.2 Metric & Diagnostic Instrumentation ...................................................... 45
      4.2.1 Causal Attribution Tree & Error Decomposition ...................................... 45
      4.2.2 Post-Hoc Layer Retention Inspector ................................................. 47
  4.3 Candidate Algorithmic Formulations (11 Evaluated Methods) ................................ 48
  4.4 Proposed Co-Optimization Engine: Tri-Axis Paged KV Co-Optimization (`TriCache`) .......... 53
      4.4.1 Subsystem 1 (Structural): BF16 Hot Tier + 4-Bit INT4 SmoothQuant .................... 53
      4.4.2 Subsystem 2 (Spatial): Paged CPU Storage with Grouped Quantization ................. 55
      4.4.3 Subsystem 3 (Temporal): Vectorized AABB Digest with Async Delta Streaming .......... 56
      4.4.4 Complete Algorithm Pseudocode ...................................................... 58
  4.5 Quantitative Falsification Gates & Micro-benchmarking Plan ............................... 59
  4.6 Experimental Setup and Hyperparameter Configurations ..................................... 61

CHAPTER 5: PRELIMINARY RESULTS AND DISCUSSION ................................................. 63
  5.1 Semester 1 Completion Status & Milestones ................................................ 63
  5.2 Empirical Results & Master Benchmarking Synthesis ........................................ 64
      5.2.1 WP-2 Hardware Profiling & VRAM Scaling Cliff ....................................... 64
      5.2.2 Master 12-Entry Telemetry & 150-Question LongMemEval Synthesis .................... 66
      5.2.3 The 3-Axis Trade-Off Trilemma ...................................................... 69
      5.2.4 Individual Technique Results and Interpretation .................................... 70
          5.2.4.1 Structural Eviction .............................................................. 70
          5.2.4.2 Structural Quantization .......................................................... 71
          5.2.4.3 Spatial & Temporal Offloading .................................................... 72
  5.3 LongMemEval Capability Analysis & Universal Stress Test .................................. 71
      5.3.1 5-Capability LongMemEval Failure Signatures ........................................ 71
      5.3.2 Cross-Session Reasoning as the Universal Stress Test ............................... 73
  5.4 Follow-Up & Semester 2 Transition ........................................................ 75
      5.4.1 Immediate Pre-Defense Action Plan .................................................. 75
      5.4.2 Semester 2 Work Packages & Technical Roadmap (WP-6 to WP-9) ........................ 76

REFERENCES ................................................................................... 79
APPENDIX A: LongMemEval 150-Question Sample Breakdown & Evaluation Protocol ................... 84
APPENDIX B: Full Slurm Hardware Metric Sweeps (512–32,768 Tokens) ............................. 86
APPENDIX C: Provenance Manifest Directory & Checksums ......................................... 89
```

---

## LIST OF TABLES

- **Table 1.1:** Theoretical BF16 Model Weight and KV-Cache Memory Footprint Scaling Matrix.
- **Table 1.2:** Comprehensive Work Breakdown Structure (WBS) across Semester 1 and Semester 2 (WP-1 to WP-9).
- **Table 1.3:** Team Workload Allocation, Core Responsibilities, and Technical Ownership Matrix.
- **Table 1.4:** Risk Assessment, Technical Failure Modes, and Defensive Mitigation Strategies.
- **Table 2.1:** Architectural Specifications and KV Cache Rates of Representative Open-Weight LLMs.
- **Table 2.2:** Systematic Comparative Survey of 11 Published Single-Axis KV-Cache Optimization Techniques.
- **Table 2.3:** Categorization of the 5 Core Memory Capabilities within LongMemEval.
- **Table 3.1:** Hardware Budget, Memory Allocation Caps, and Cluster Node Configurations.
- **Table 3.2:** Controlled Model Suite with Exact HuggingFace Commit SHAs and GQA Specifications.
- **Table 4.1:** Mathematical Formulations, Codec Rules, and Placement Policies for the 11 WP-3 Techniques.
- **Table 4.2:** 3-Axis Subsystem Component Mapping for the Proposed `TriCache` Engine.
- **Table 4.3:** Quantitative Falsification Gates and Falsification Thresholds for `TriCache`.
- **Table 5.1:** Semester 1 Work Package Completion and Artifact Verification Summary.
- **Table 5.2:** Master 12-Entry Telemetry & LongMemEval 150-Question Benchmark Synthesis Matrix.
- **Table 5.3:** 5-Capability LongMemEval Semantic Accuracy and Regression Breakdown across 150 Questions.
- **Table 5.4:** Immediate Action Plan and Semester 2 Transition Roadmap.

---

## LIST OF FIGURES

- **Figure 1.1:** Master Project Gantt Chart covering Semester 1 (Phases 1–3) and Semester 2 (Phases 4–6).
- **Figure 2.1:** The Transformer Autoregressive Generation Loop and the Linear KV-Cache Memory Accumulation.
- **Figure 2.2:** The 3-Axis Trade-Off Space: Structural Compression, Spatial Placement, and Temporal Scheduling.
- **Figure 3.1:** Two-Tier Multi-Repository Workflow (`kv_co-op_hub` coordination vs. `kv_bench` execution engine).
- **Figure 3.2:** Dual-Backend Harness Architecture (vLLM Production vs. PyTorch Native SDPA Diagnostic Engine).
- **Figure 4.1:** Causal Attribution Decision Tree for Post-Hoc Error Diagnostics.
- **Figure 4.2:** Detailed Architectural Pipeline and Memory Flow of the Proposed `TriCache` Engine.
- **Figure 5.1:** VRAM Scaling Cliff and Multi-User Concurrency Saturation Curves on 16.0 GiB GPU (`WP-2`).
- **Figure 5.2:** Latency-Throughput Roofline and PCIe Bus Saturation under Scaling Batch Sizes (`WP-2`).
- **Figure 5.3:** WP-3 Pareto Frontier: Peak Allocated VRAM vs. Macro LongMemEval Pass Rate at 32K Context.
- **Figure 5.4:** 32K Decode Latency (TPOT Mean) Overview across All 11 Candidate Techniques.
- **Figure 5.5a / 5.5b:** StreamingLLM Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.6a / 5.6b:** H2O Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.7a / 5.7b:** EpiCache Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.8a / 5.8b:** CacheGen Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.9a / 5.9b:** TurboQuant Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.10a / 5.10b:** QServe KV4 Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.11a / 5.11b:** HeadQ Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.12a / 5.12b:** InfiniGen Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.13a / 5.13b:** ShadowKV Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.14a / 5.14b:** FlexGen-KV Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.
- **Figure 5.15a / 5.15b:** ArkVale Hardware Scaling & Logit Fidelity (`2×2`) / LongMemEval Capability Diagnostics.

---

## LIST OF ABBREVIATIONS

| Abbreviation | Definition |
| :--- | :--- |
| **AABB** | Axis-Aligned Bounding Box |
| **BF16** | Brain Floating Point (16-bit) |
| **CUDA** | Compute Unified Device Architecture |
| **DRAM** | Dynamic Random-Access Memory |
| **FIFO** | First-In, First-Out |
| **FLOP** | Floating-Point Operation |
| **FWHT** | Fast Walsh-Hadamard Transform |
| **GQA** | Grouped-Query Attention |
| **HBM** | High Bandwidth Memory |
| **HF** | Hugging Face |
| **INT4 / INT8** | 4-bit / 8-bit Integer Quantization |
| **KL** | Kullback-Leibler (Divergence) |
| **KMUTT** | King Mongkut's University of Technology Thonburi |
| **KV** | Key-Value (Cache) |
| **LLM** | Large Language Model |
| **LRU** | Least Recently Used |
| **MHA** | Multi-Head Attention |
| **MQA** | Multi-Query Attention |
| **NIAH** | Needle-In-A-Haystack |
| **NVLink** | Nvidia High-Speed Interconnect Protocol |
| **OOM** | Out-of-Memory |
| **PCIe** | Peripheral Component Interconnect Express |
| **PPL** | Perplexity |
| **QJL** | Quantized Johnson-Lindenstrauss (Transform) |
| **RAG** | Retrieval-Augmented Generation |
| **RoPE** | Rotary Position Embedding |
| **RSS** | Resident Set Size |
| **SDPA** | Scaled Dot-Product Attention |
| **SME** | Small and Medium-sized Enterprises |
| **SVD** | Singular Value Decomposition |
| **SWA** | Sliding Window Attention |
| **TPOT** | Time Per Output Token |
| **TTFT** | Time To First Token |
| **VRAM** | Video Random-Access Memory |
| **WBS** | Work Breakdown Structure |
| **WP** | Work Package |

---

# CHAPTER 1: INTRODUCTION

## 1.1 Project Introduction & Problem Statement

### 1.1.1 Problem Statement & Background

Autoregressive Large Language Models (LLMs)—spanning foundational architectures such as Llama, Qwen, Mistral, and Gemma—have established unprecedented capabilities across technical problem-solving, multi-turn dialogue, codebase reasoning, and long-document analysis. To deliver contextual utility in production, these systems rely upon prompt context windows scaling from $8\text{K}$ to $32\text{K}$, $64\text{K}$, and $128\text{K}$ tokens. However, democratizing these capabilities on local consumer GPUs (e.g., NVIDIA GeForce RTX 4090 with $24\text{ GB}$ VRAM, capped at $16.0\text{ GiB}$ under containerized shared cluster environments) remains severely impeded by an acute, fundamental physical bottleneck: the **Key-Value (KV) Cache Memory Wall**.

In standard autoregressive generation, self-attention requires projecting every input and generated token into Query ($Q$), Key ($K$), and Value ($V$) tensors. To avoid recomputing past key and value projections at every generation step, inference engines cache the past $K$ and $V$ activation states in high-speed GPU Video RAM (VRAM). While the initial prompt processing (the prefill phase) is highly parallelized and compute-bound (saturating GPU tensor cores), subsequent autoregressive generation (the decode phase) proceeds strictly token-by-token. In this phase, arithmetic intensity collapses to less than $1.0\text{ FLOP/byte}$, rendering execution strictly **memory-bandwidth bound**.

#### The Linear KV-Cache Memory Wall ($O(S_{\text{context}} \times N)$)
For a transformer model operating under 16-bit precision (BF16 or FP16), the memory consumed by the KV cache scales linearly with context length $S_{\text{context}}$ and the number of concurrent generation sessions $N$ (following the standard formulation in NVIDIA's Inference Optimization guide, [NVIDIA Corp., 2023](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)):

$$\text{Memory}_{\text{KV}} = 2 \times L \times H_{\text{KV}} \times D \times \text{sizeof(dtype)} \times S_{\text{context}} \times N$$

where $L$ denotes the number of transformer layers, $H_{\text{KV}}$ represents the number of Key-Value attention heads, $D$ is the per-head hidden dimension ($D = H_{\text{dim}} / H_Q$), and $\text{sizeof(dtype)} = 2\text{ bytes}$ for BF16. 

To anchor this constraint to representative consumer workloads, we evaluate `Qwen/Qwen3-4B-Instruct-2507`, a modern, highly optimized open-weight dense architecture featuring $L=36$ layers, $H_Q=32$ query heads, $H_{\text{KV}}=8$ key-value heads (Grouped-Query Attention), and $D=128$. Its static model weights in BF16 occupy $8.06\text{ GB}$ ($7,688\text{ MiB}$). The KV cache memory accumulation rate is exactly:

$$\text{KV Rate} = 2 \times 36 \times 8 \times 128 \times 2 = 147,456\text{ bytes/token} = 144.0\text{ KiB/token}$$

As detailed in Table 1.1, while a short context ($2\text{K}$ tokens) incurs an unassuming $288\text{ MB}$ of KV cache, scaling to $32\text{K}$ tokens requires $4.50\text{ GB}$ ($4,608\text{ MiB}$) of KV cache for a **single** user session. When deploying an on-premise inference gateway for an SME, laboratory, or development team serving $N=10$ concurrent streams at $32\text{K}$ context, the KV cache alone demands **$45.0\text{ GB}$ of VRAM**. Added to static weights, this requires over $53\text{ GB}$ of VRAM, triggering catastrophic, immediate CUDA Out-of-Memory (OOM) aborts on any consumer hardware.

---

**Table 1.1: Theoretical BF16 Model Weight and KV-Cache Memory Footprint Scaling Matrix.**
*(Computed analytically via Eq. (1.1) [[NVIDIA Corp., 2023](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)] using official HuggingFace `config.json` parameters [Qwen Team, 2025; Grattafiori et al., 2024]: static BF16 weights $\approx \text{params} \times 2\text{ bytes}$ — 4B = $8.06\text{ GB}$, 1.7B = $3.48\text{ GB}$, 8B = $16.04\text{ GB}$. `Qwen3-1.7B` and `Llama-3.1-8B` rows are analytical projections, not measured runs. Cells marked OOM exceed $8\text{ GB}$ or $16\text{ GB}$ consumer GPU ceilings).*

| Model Architecture | Params / Dtype | KV Rate (KiB/tok) | 1 Session @ 2K | 1 Session @ 8K | 1 Session @ 32K | 5 Sessions @ 32K | 10 Sessions @ 32K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-1.7B** ($L=28, H_{\text{KV}}=8, D=128$) | 1.7B / BF16 | $112.0$ | $0.22\text{ GB}$ | $0.88\text{ GB}$ | $3.50\text{ GB}$ | $17.50\text{ GB}$ *(OOM 8/16G)* | $35.00\text{ GB}$ *(OOM 8/16G)* |
| **Qwen3-4B-Instruct-2507** ($L=36, H_{\text{KV}}=8, D=128$) | 4.0B / BF16 | $144.0$ | $0.28\text{ GB}$ | $1.13\text{ GB}$ | $4.50\text{ GB}$ | $22.50\text{ GB}$ *(OOM 16G)* | $45.00\text{ GB}$ *(OOM 16G)* |
| **Llama-3.1-8B** ($L=32, H_{\text{KV}}=8, D=128$) | 8.0B / BF16 | $128.0$ | $0.25\text{ GB}$ | $1.00\text{ GB}$ | $4.00\text{ GB}$ | $20.00\text{ GB}$ *(OOM 16G)* | $40.00\text{ GB}$ *(OOM 16G)* |

---

#### The Bandwidth Wall & The Failure of Isolated Mitigations
To prevent OOM, researchers have proposed numerous single-axis optimizations. However, as demonstrated by our empirical investigations in Semester 1, isolated techniques fail under the strict latency and accuracy demands of consumer hardware:

1. **The Structural Eviction Trap (Amnesia):** Methods like StreamingLLM, H2O, and EpiCache bound VRAM by discarding tokens based on recency or accumulated attention. However, when evaluated across realistic conversational workloads requiring multi-session reasoning, factual retention collapses. Evicting intermediate tokens reduces memory but permanently destroys non-local needle retrieval ($4\text{K}$ NIAH accuracy drops to $40\%$ in StreamingLLM and $0\%$ in EpiCache).
2. **The Structural Quantization Trap (Kernel & Software Divergence):** Compressing $K$ and $V$ tensors to low-bit integers (e.g., INT4 in QServe, 2-bit in HeadQ, or Lloyd-Max in TurboQuant) preserves token presence. However, in consumer PyTorch environments lacking fused sub-byte GEMM kernels, dequantizing full sequences back to BF16 prior to attention calculation inflates decode latency ($59.9\text{ ms/tok}$ in QServe vs. $29.2\text{ ms/tok}$ in baseline; $864.1\text{ ms/tok}$ in TurboQuant), while uncentered 2-bit grids (HeadQ) destroy attention routing entirely ($0/150$ task pass rate).
3. **The Spatial Offloading Trap (PCIe Bandwidth Thrashing):** Offloading KV pages to CPU host DRAM (FlexGen-KV, ArkVale) expands physical capacity. However, the host-to-device PCIe bus (Gen4 x16 theoretical peak: $31.5\text{ GB/s}$, empirical: $\approx 22\text{ GB/s}$) is over an order of magnitude slower than on-chip GPU VRAM bandwidth (RTX 4090: $1,008\text{ GB/s}$; RTX 4060: $272\text{ GB/s}$). Streaming full sequence caches across PCIe on every generation step consumes $> 1,600\text{ MB/token}$, creating severe compute stall bubbles ($229.6\text{ ms/tok}$ TPOT).
4. **The Host RAM & PCIe Wall on Uncompressed CPU Pools:** Selective offloading engines (`InfiniGen`, `ShadowKV`, `ArkVale`) preserve near-lossless accuracy ($64.7\%\text{--}66.7\%$) and fit within $16\text{ GiB}$ VRAM ($9.28\text{--}9.66\text{ GiB}$ Peak Alloc), yet uncompressed BF16 CPU backing pools inflate 32K host DRAM RSS to $11.2\text{--}20.2\text{ GiB}$—overflowing $16\text{ GiB}$ consumer system RAM—and incur $54.8\text{--}150.0\text{ ms/tok}$ decode latency over PCIe.

#### The Co-Optimization Opportunity
These empirical realities reveal that **no single optimization axis can conquer the KV-cache bottleneck alone**. Structural compression is required to shrink the data payload, spatial tiering is necessary to expand capacity into inexpensive host RAM, and temporal scheduling is critical to overlap transfers and hide PCIe latency. Therefore, a unified, cross-layer framework that **co-optimizes** structural format, spatial placement, and temporal data movement represents the vital, unaddressed research gap.

---

### 1.1.2 Research Questions & Objectives

To resolve this co-optimization gap, this Senior Project investigates three fundamental research questions:

- **RQ1 (Bottleneck Characterization):** *Where do memory capacity ceilings, tail latency spikes (P95/P99), and PCIe transfer bottlenecks manifest when serving unmodified long-context LLMs across varying concurrency levels on 8–16 GB consumer GPUs?*
- **RQ2 (Single-Axis Failure Attribution):** *How do isolated structural, spatial, and temporal KV-cache techniques trade VRAM savings and decode speed against logit fidelity and macro conversational memory adherence, and what fraction of observed degradation stems from algorithmic limits versus implementation wrapper artifacts?*
- **RQ3 (3-Axis Co-Optimization):** *Can a unified co-optimization engine—jointly coordinating hot-window preservation, sub-byte group quantization, paged CPU host storage, and predictive lookahead prefetching—achieve Pareto dominance over isolated baselines without incurring prohibitive CPU or PCIe transfer overhead?*

In direct alignment with these research questions, the project defines three primary engineering and scientific objectives:

1. **Objective 1: Comprehensive Bottleneck Profiling (`WP-1`, `WP-2`):** Empirically profile the VRAM OOM cliff, Time-to-First-Token (TTFT), Time-Per-Output-Token (TPOT) tail latency, host DRAM RSS drift, and PCIe bus transfer saturation on 8 GB and 16 GB consumer GPUs using production-grade vLLM and PyTorch backends across contexts scaling from 512 to 32,768 tokens and concurrency up to 15 streams.
2. **Objective 2: Systematic Candidate Benchmarking & White-Box Synthesis (`WP-3`, `WP-4`):** Reproduce and benchmark 11 representative single-axis KV-cache optimization techniques under a standardized, white-box PyTorch Native SDPA harness; establish an empirical taxonomy and diagnostic inspector; and design a modular 3-axis co-optimization policy engine (`TriCache`) that coordinates structural, spatial, and temporal policies.
3. **Objective 3: Rigorous End-to-End Evaluation & Reproducible Artifact Release (`WP-6`, `WP-7`, `WP-8`, `WP-9`):** Implement the co-optimized runtime engine, micro-benchmark its performance against isolated state-of-the-art baselines across consumer hardware tiers, evaluate quality preservation via the Two Primary Quality Pillars (Micro Logit Divergence and Macro LongMemEval), and release fully audited, open-source code and data manifests.

---

### 1.1.3 Scope of the Project

To maintain rigorous scientific focus and ensure high-impact deliverables within the two-semester timeline, the project establishes explicit scope boundaries:

1. **Hardware Scope:**
   - **Cluster Tier (Active Semester 1 Consumer Ceiling):** NVIDIA GeForce RTX 4090 ($24\text{ GB}$ physical VRAM) deployed on the KMUTT CPE Slurm cluster, strictly enforcing a process allocator cap of **$16.00\text{ GiB}$** (`--max-vram-gb 16.0`, `cap_fraction = 0.680`) to emulate consumer workstation constraints. *(Smaller 8 GB edge GPUs are deferred to Semester 2 generalization.)*
2. **Model Scope:**
   - Evaluated models are strictly pinned to exact HuggingFace revision commit SHAs to guarantee mathematical reproducibility.
   - **Primary Evaluated Architecture (Semester 1):** `Qwen/Qwen3-4B-Instruct-2507` (Revision `cdbee75f`, 36 layers, 8 KV heads, 32 Q heads, $D=128$, Pure Dense GQA, BF16 unmodified weights).
   - **Secondary Generalization Target (Semester 2):** `Qwen/Qwen3-1.7B` (Revision `e0114e38`, 28 layers, 8 KV heads, $D=128$) and `Llama-3.1-8B-Instruct` are pinned for cross-model validation in Semester 2 (`WP-8`), not evaluated in Semester 1.
   - **Architectural Control Rule:** Base model weights remain unmodified in BF16 precision. The project explicitly excludes arbitrary pre-quantized weight formats (e.g., AWQ, GGUF) to isolate the causal impacts of KV-cache management.
3. **Software & Infrastructure Scope:**
   - **Primary Evaluation Engine:** **PyTorch Native SDPA (v2.6.0, CUDA 12.2)** for white-box KV-cache subclassing, layer-wise retention inspection, and logit divergence tracking across all 11 WP-3 techniques.
   - **Supplementary Serving Profiler:** **vLLM (v0.6.3+)** used in `WP-2` for native PagedAttention concurrency profiling and `StreamingLLM` sanity verification.
4. **Evaluation Scope:**
   - Quality preservation is governed strictly by the **Two Primary Quality Pillars**:
     - *Pillar 1 (Micro-Level Logit Divergence):* Mean KL Divergence, P99 KL Divergence, and Top-1 Token Agreement relative to uncompressed BF16 baseline references over 32K PG-19 sequences.
     - *Pillar 2 (Macro-Level Conversational Adherence):* Task accuracy and macro F1 across 150 length-quantile-sampled queries from LongMemEval, evaluated via an offline semantic LLM judge (`semantic-grade-v2`).
     - *Auxiliary Diagnostic:* 2D Needle-In-A-Haystack (NIAH) exact-match retrieval across 10 depth bins ($0.0\text{--}0.9$) at $2\text{K}$ and $4\text{K}$ contexts. Perplexity ($\Delta\text{PPL}$) is demoted to an opt-in supplementary metric.

---

## 1.2 Project Timeline & Management

### 1.2.1 Work Breakdown Structure (WBS)

The project is structured into nine sequential and interconnected Work Packages (WPs) spanning Semester 1 (Foundation, Profiling, and Candidate Benchmarking) and Semester 2 (Engine Integration, Stress Testing, and Final Thesis Defense), as detailed in Table 1.2.

---

**Table 1.2: Comprehensive Work Breakdown Structure (WBS) across Semester 1 and Semester 2.**

| WP ID | Work Package Title | Phase / Term | Core Deliverables & Key Activities | Status |
| :---: | :--- | :---: | :--- | :---: |
| **WP-1** | Testbed Setup & Baseline Instrumentation | Phase 1 (S1) | Slurm GPU environments, pinned model suite, baseline profiling runners, dual-backend harness. | 🟢 Completed |
| **WP-2** | Hardware & Bottleneck Profiling | Phase 2 (S1) | Empirical profiling of OOM scaling cliffs, TTFT/TPOT, PCIe memcpy, and multi-user concurrency up to 15 streams. | 🟢 Completed |
| **WP-3** | Multi-Axis Strategy Exploration & Benchmarking | Phase 3 (S1) | Empirical reproduction and benchmarking of 11 published techniques on RTX 4090 under PyTorch SDPA; 150q LongMemEval. | 🟢 Completed |
| **WP-4** | Co-Optimization Policy Design | Phase 3 (S1) | White-box component synthesis, 4 falsifiable candidate hypotheses, architectural specification of `TriCache`. | 🟡 In Progress |
| **WP-5** | Semester 1 Progress Report & Defense | Phase 3 (S1) | Comprehensive Semester 1 progress report, proposal defense slides, advisor review draft. | 🟡 Active |
| **WP-6** | Runtime Engine Integration & Verification | Phase 4 (S2) | Implementation of `TriCache` runtime engine in PyTorch/C++, Paged CPU storage, async CUDA transfer streams. | ⚪ Planned (S2) |
| **WP-7** | End-to-End Stress & Long-Context Quality | Phase 5 (S2) | $32\text{K}\text{--}64\text{K}$ asymptotic stress testing, full-suite LongMemEval, RULER, and Multi-Needle evaluations. | ⚪ Planned (S2) |
| **WP-8** | Ablation Studies & Cross-Model Validation | Phase 5 (S2) | Systematic 3-axis ablation (dropping structural, spatial, or temporal layers); validation on `Qwen3-1.7B` and `Llama-3.1-8B`. | ⚪ Planned (S2) |
| **WP-9** | Thesis Defense & Artifact Release | Phase 6 (S2) | Final undergraduate thesis report, peer-reviewed manuscript submission, public open-source repository release. | ⚪ Planned (S2) |

---

#### Semester 1 Engineering Issue Breakdown (`kv_co-op_hub` & `kv_bench`)
Without assigning individual authorship, the Semester 1 engineering workload was decomposed across GitHub issues into three sequential layers:
- **`WP-1` (5 sub-issues):** Model SHA pinning (`WP1-1`), Slurm HPC batch runner (`WP1-2`), dataset SHA256 staging (`WP1-3`), unified metric harness (`WP1-4`), and 32K/NIAH diagnostic testbed (`WP1-4-1`).
- **`WP-2` (5 sub-issues):** Theoretical capacity modeling (`WP2-1`), OOM scaling sweeps (`WP2-2`), LongMemEval ground-truth capture (`WP2-3`), baseline profiling report (`WP2-4`), and PyTorch SDPA control baseline (`WP2-5`).
- **`WP-3` (13 sub-issues):** Individual reproduction and profiling of all 11 candidate techniques (`WP3-1`–`WP3-11`), PyTorch SDPA migration (`WP3-1-3`), and comparative synthesis (`WP3-12`), feeding directly into `WP-4` policy design and `WP-5` progress reporting.

### 1.2.2 Project Gantt Chart

Figure 1.1 illustrates the master project schedule across both academic terms, depicting completed Semester 1 milestones and scheduled Semester 2 deliverables.

```mermaid
gantt
    title Senior Project Schedule: Semester 1 & Semester 2 (2026–2027)
    dateFormat  YYYY-MM-DD
    axisFormat  %b %Y

    section Phase 1: Foundation (S1)
    WP-1: Testbed Setup & Baseline Harness           :done, wp1, 2026-08-01, 2026-09-15
    Proposal Defense Preparation & Defense            :done, prop, 2026-09-01, 2026-09-29

    section Phase 2: Profiling (S1)
    WP-2: Hardware Bottleneck Profiling (vLLM)       :done, wp2, 2026-09-16, 2026-10-25
    Dataset Curation & Manifest Standardization       :done, data, 2026-10-01, 2026-10-25

    section Phase 3: Benchmarking (S1)
    WP-3: 11-Candidate PyTorch SDPA Benchmarking      :done, wp3, 2026-10-26, 2026-11-20
    LongMemEval 150q Semantic Grading Suite          :done, lme, 2026-11-10, 2026-11-22
    WP-4: Policy Synthesis & TriCache Proposal       :active, wp4, 2026-11-20, 2026-11-30
    WP-5: Semester 1 Progress Report & Defense       :active, wp5, 2026-11-15, 2026-12-15

    section Phase 4: Integration (S2)
    WP-6: TriCache Runtime Engine Implementation     :crit, wp6, 2027-01-05, 2027-02-28
    Paged CPU Manager & Async CUDA Transfers         :wp6b, 2027-01-15, 2027-02-20

    section Phase 5: Stress & Ablation (S2)
    WP-7: End-to-End Stress & Quality Evaluation     :wp7, 2027-03-01, 2027-04-10
    WP-8: 3-Axis Ablation & Cross-Model Generalization:wp8, 2027-03-15, 2027-04-25

    section Phase 6: Closure (S2)
    WP-9: Thesis Report & Final Defense              :crit, wp9, 2027-04-15, 2027-05-20
    Public Open-Source Manifest & Repository Release :rel, 2027-05-10, 2027-05-25
```
*Figure 1.1: Master Project Gantt Chart covering Semester 1 (Phases 1–3) and Semester 2 (Phases 4–6).*

---

### 1.2.3 Milestone Deliverables

The project delivers tangible engineering, experimental, and academic deliverables at each milestone:

- **Deliverable D1 (Semester 1 Defense — Completed):** Formal Proposal Defense presentation slides (`KV-Cache Co-optimization.pdf`) and executive architectural summary.
- **Deliverable D2 (Scientific Authority Repository — Completed):** Central coordination plane ([`khemingkapat/kv_co-op_hub`](https://github.com/khemingkapat/kv_co-op_hub)) housing dataset manifests, SHA256 provenance checksums, 20 literature reviews, and empirical baseline reports.
- **Deliverable D3 (Benchmarking Harness — Completed):** Dual-backend benchmark suite ([`khemingkapat/kv_bench`](https://github.com/khemingkapat/kv_bench)) implementing standardized PyTorch Native SDPA harnesses, diagnostic profilers, and 11 candidate techniques.
- **Deliverable D4 (Consolidated Empirical Dataset — Completed):** 20 golden benchmark JSON files and 11 run manifests recording unified Slurm cluster sweeps on RTX 4090 and 150-question LongMemEval evaluations.
- **Deliverable D5 (Semester 1 Progress Report — Active):** This comprehensive academic progress report documenting Semester 1 empirical findings, white-box failure attribution, and the architectural design of `TriCache`.
- **Deliverable D6 (Co-Optimized Engine Prototype — Semester 2):** Fully functional, modular `TriCache` engine integrating paged CPU storage, 4-bit INT4 quantization, and async predictive recall.
- **Deliverable D7 (Final Undergraduate Thesis & Manuscript — Semester 2):** Comprehensive senior project thesis report, accompanied by a conference-ready manuscript.

---

### 1.2.4 Team Workload & Ownership Matrix

To ensure rigorous technical accountability, the project enforces a clear division of engineering responsibilities between team members, summarized in Table 1.3.

---

**Table 1.3: Team Workload Allocation, Core Responsibilities, and Technical Ownership Matrix.**

| Team Member | Primary Engineering Ownership | Work Packages | Core Technical Focus & Semester 1 Contributions |
| :--- | :--- | :---: | :--- |
| **Khem Ingkapat** (`66070503408`) | Central Hub Governance & Co-Design | `WP-1`, `WP-2`, `WP-3`, `WP-4`, `WP-5` | Hub repository orchestration (`kv_co-op_hub`), vLLM concurrency profiler, Slurm automated harness, white-box component analysis (`CONSOLIDATED_PATTERN_REPORT.md`), `EpiCache-3Axis` & `ShadowKV-Q4` candidates. |
| **Sirawat Sanboonsong** (`66070503456`) | Diagnostic Testbed & Quantization/Paging | `WP-1`, `WP-3`, `WP-4`, `WP-5` | PyTorch SDPA diagnostic testbed, reproduction and benchmarking of QServe KV4, HeadQ, CacheGen, ArkVale, EpiCache; semantic grading pipeline; `TriCache` candidate design & S1 draft synthesis. |
| **Kantawich Limwilai** (`66070503406`) | Quality Evaluation & Benchmark Toolchains | `WP-3`, `WP-7`, `WP-8` | LongMemEval and NIAH evaluation pipelines, offline semantic judge (`semantic-grade-v2`) integration, dataset curation, baseline logprob reference verification. |
| **Run Prajunban** (`66070503480`) | Hardware Telemetry & Kernel Integration | `WP-2`, `WP-6`, `WP-8` | PCIe bandwidth instrumentation, host DRAM RSS tracking, CUDA stream orchestration, kernel prototyping, cross-model portability testing. |

---

### 1.2.5 Risk Assessment & Mitigation Strategies

Developing low-level systems optimizations for rapidly evolving LLM architectures carries inherent engineering risks. Table 1.4 details our risk mitigation matrix.

---

**Table 1.4: Project Risk Assessment and Mitigation Plan.**

| Risk Area | Potential Problem | Impact | Likelihood | How We Mitigate It |
| :--- | :--- | :---: | :---: | :--- |
| **Accuracy Loss** | Aggressive KV-cache compression or token dropping can corrupt attention weights and cause the model to forget earlier conversation facts. | High | Medium | Keep initial attention-sink tokens and the most recent local window in full BF16 precision, while compressing or offloading only older context tokens. |
| **PCIe Bottleneck** | Moving large KV caches back and forth between CPU RAM and GPU VRAM stalls token generation over the PCIe bus. | High | High | Store offloaded CPU caches in compact 4-bit format, fetch only needed pages/episodes, and overlap CPU$\rightarrow$GPU transfers with GPU computation using async CUDA streams. |
| **GPU Out-of-Memory** | Long-context sweeps (up to 32K tokens) on shared Slurm GPUs can trigger sudden CUDA OOM crashes. | High | Low | Enforce a strict $16.0\text{ GiB}$ PyTorch memory cap (`0.680` fraction) and reset/free GPU caches cleanly between every benchmark sample. |
| **Measurement Drift** | Theoretical KV formulas can disagree with actual GPU memory usage if framework workspace and auxiliary index buffers are ignored. | Medium | High | Measure actual PyTorch peak allocated VRAM and decompose it into static model weights ($7.69\text{ GiB}$) versus net KV + auxiliary index overhead. |

---

# CHAPTER 2: RELATED WORKS & THEORETICAL BACKGROUND

## 2.1 Evolution of Transformer Attention & The KV-Cache Bottleneck

The self-attention mechanism, introduced in the seminal Transformer architecture by Vaswani et al. (2017), serves as the foundational backbone of modern generative language modeling. Given an input sequence of hidden representations $\mathbf{X} \in \mathbb{R}^{S \times D_{\text{model}}}$, multi-head attention computes context-aware representations by projecting tokens into Queries ($\mathbf{Q}$), Keys ($\mathbf{K}$), and Values ($\mathbf{V}$):

$$\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \quad \mathbf{K} = \mathbf{X}\mathbf{W}_K, \quad \mathbf{V} = \mathbf{X}\mathbf{W}_V$$

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{D}}\right)\mathbf{V}$$

During autoregressive generation, tokens are emitted sequentially. To generate token $t+1$, the model requires attention over all previous tokens $1, \dots, t$. Recomputing $\mathbf{K}_{1:t}$ and $\mathbf{V}_{1:t}$ from raw activations at every step would require $O(S^2)$ projections, rendering long-sequence inference computationally intractable. The standard engineering solution—the **Key-Value (KV) Cache**—retains previously computed key and value states in GPU memory, appending only the newly projected key $\mathbf{k}_t$ and value $\mathbf{v}_t$ at step $t$ (Figure 2.1).

```mermaid
flowchart LR
    subgraph PREFILL["Prefill Phase (Prompt Encoding)"]
        direction TB
        Prompt["Prompt Tokens [1 ... S]"] --> QKV_P["Compute Full Q, K, V Projections"]
        QKV_P --> Attn_P["Compute Dense Self-Attention (Compute-Bound)"]
        Attn_P --> Store["Store K, V into GPU KV Cache"]
    end

    subgraph DECODE["Decode Phase (Token-by-Token Generation)"]
        direction TB
        NewTok["New Token t"] --> QKV_D["Compute q_t, k_t, v_t"]
        Store -.-> Read["Read Past K_{1:t-1}, V_{1:t-1} from VRAM"]
        QKV_D --> Append["Append k_t, v_t to KV Cache"]
        Read --> Attn_D["Compute Scaled Dot-Product Attention (Memory-Bound)"]
        Append --> Attn_D
        Attn_D --> NextTok["Emit Token t+1"]
    end
```
*Figure 2.1: The Transformer Autoregressive Generation Loop and the Linear KV-Cache Memory Accumulation.*

While effective for short sequences, this mechanism transforms memory scaling from static to dynamic. In multi-turn chat assistants, codebase generation, and multi-document synthesis, context lengths routinely reach 32,768 tokens and beyond, causing the KV cache to outgrow static model weights.

---

## 2.2 Core Theory & Mathematical Foundations

### 2.2.1 Autoregressive Decoding vs. Prefill Dynamics
Inference operates across two fundamentally distinct operational regimes:
1. **Prefill Phase (Prompt Processing):** The entire input prompt of length $S_{\text{prompt}}$ is processed simultaneously in a single forward pass. Matrix multiplications ($\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{A}\mathbf{V}$) exhibit high batch dimensions, achieving high arithmetic intensity and saturating GPU Tensor Cores ($> 100\text{ TFLOPS}$).
2. **Decode Phase (Token Generation):** At each decoding step, the Query tensor possesses a sequence dimension of exactly **one** ($q_{\text{len}} = 1$). To generate a single token, the GPU must load the entire accumulated history of Keys and Values ($\mathbf{K}_{1:t}, \mathbf{V}_{1:t}$) from high-bandwidth memory (HBM/VRAM) into on-chip registers.

### 2.2.2 Memory-Bandwidth Bound & Arithmetic Intensity
Arithmetic intensity is defined as the ratio of floating-point operations performed to bytes of data transferred from memory:

$$I = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$$

For a single decode step with $q_{\text{len}} = 1$, the attention operation computes an inner product between the single query vector $\mathbf{q}_t \in \mathbb{R}^{1 \times D}$ and all cached key vectors $\mathbf{K} \in \mathbb{R}^{S \times D}$, followed by a weighted sum over value vectors $\mathbf{V} \in \mathbb{R}^{S \times D}$. The total computational work across $L$ layers and $H_Q$ heads is:

$$\text{Work}_{\text{FLOPs}} \approx 4 \times L \times H_Q \times D \times S$$

Meanwhile, the data that must be transferred from GPU memory across all layers and $H_{\text{KV}}$ heads is:

$$\text{Data}_{\text{Bytes}} \approx 2 \times L \times H_{\text{KV}} \times D \times \text{sizeof(dtype)} \times S$$

For a Grouped-Query Attention architecture with group ratio $G = H_Q / H_{\text{KV}} = 4$ and $\text{sizeof(dtype)} = 2\text{ bytes}$ (BF16), the operational arithmetic intensity is:

$$I_{\text{decode}} = \frac{4 \times L \times (G \cdot H_{\text{KV}}) \times D \times S}{2 \times L \times H_{\text{KV}} \times D \times 2 \times S} = \frac{4 \cdot G}{4} = G = 4\text{ FLOPs/byte}$$

On an NVIDIA RTX 4090 (Theoretical peak: $82.6\text{ TFLOPS}$ FP16/BF16 dense compute, $1,008\text{ GB/s}$ memory bandwidth), the hardware roofline knee occurs at:

$$I_{\text{knee}} = \frac{82.6 \times 10^{12}\text{ FLOP/s}}{1.008 \times 10^{12}\text{ Byte/s}} \approx 81.9\text{ FLOPs/byte}$$

Because $I_{\text{decode}} = 4 \ll 81.9\text{ FLOPs/byte}$, decode execution resides deeply within the **memory-bandwidth bound regime**. The GPU compute cores spend the vast majority of execution time idling while waiting for KV tensors to traverse the memory bus. Consequently, Time-Per-Output-Token (TPOT) is directly proportional to the total bytes read from the KV cache:

$$\text{TPOT} \propto \frac{\text{Total Bytes of KV Cache}}{\text{Memory Bandwidth}}$$

### 2.2.3 Multi-Head Attention (MHA) vs. Grouped-Query Attention (GQA)
Early transformer architectures utilized Multi-Head Attention (MHA), where the number of KV heads equaled query heads ($H_{\text{KV}} = H_Q$). To alleviate memory pressure, Shazeer (2019) proposed Multi-Query Attention (MQA, $H_{\text{KV}} = 1$), which drastically shrunk cache size but degraded expressivity. Ainslie et al. (2023) standardized **Grouped-Query Attention (GQA)**, partitioning query heads into $H_{\text{KV}}$ groups, each sharing a single key-value head ($H_Q / H_{\text{KV}} = G$).

As shown in Table 2.1, contemporary open-weight LLMs uniformly adopt GQA. For `Qwen3-4B`, GQA compresses the KV cache by $4\times$ relative to MHA. However, this architectural feature introduces a critical systems implication: **auxiliary indexing structures must scale with $H_{\text{KV}}$, not $H_Q$**. In datacenter models ($H_{\text{KV}}=8, D=128$, total KV dim $= 1,024$), adding low-rank projection proxies or landmark digests can easily inflate memory if the structures do not compress below the native 8-head footprint.

---

**Table 2.1: Architectural Specifications and KV Cache Rates of Representative Open-Weight LLMs.**
*(Derived analytically via Eq. (1.1) [[NVIDIA Corp., 2023](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)] from official HuggingFace `config.json` specifications [Qwen Team, 2025; Grattafiori et al., 2024; Jiang et al., 2023]; `Qwen3-4B-Instruct` is the primary Semester 1 benchmarked model, while the others serve as architectural comparisons).*

| Model | Layers ($L$) | $H_Q$ | $H_{\text{KV}}$ | Head Dim ($D$) | GQA Ratio ($G$) | KV Rate (KiB/tok) | Net KV @ 32K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-1.7B** | 28 | 16 | 8 | 128 | 2 | $112.0$ | $3.50\text{ GB}$ |
| **Qwen3-4B-Instruct** *(S1 Primary)* | 36 | 32 | 8 | 128 | 4 | $144.0$ | $4.50\text{ GB}$ |
| **Llama-3.1-8B** | 32 | 32 | 8 | 128 | 4 | $128.0$ | $4.00\text{ GB}$ |
| **Mistral-7B-v0.3** | 32 | 32 | 8 | 128 | 4 | $128.0$ | $4.00\text{ GB}$ |

---

## 2.3 Development Tools, Languages, and Infrastructures

To guarantee industrial reproducibility, the project utilizes standard deep learning and systems infrastructures:
- **Core Languages:** Python 3.11/3.12, C++17/CUDA 12.2+, and PyTorch 2.6.0.
- **Serving Engines:** vLLM v0.6.3+ (leveraging PagedAttention kernels for production baseline profiling).
- **Evaluation Toolchains:** HuggingFace Transformers (v4.49.0+), Accelerated PyTorch Native SDPA (`torch.nn.functional.scaled_dot_product_attention`), and OpenAI Eval formatting.
- **Cluster & Environment Management:** CPE Slurm Workload Manager on KMUTT GPU compute nodes (`gpu01`–`gpu06`), containerized with deterministic CUDA memory allocators.
- **Data Provenance:** Git-backed manifest governance (`run_manifest_*.json`) with automated SHA256 integrity verification.

---

## 2.4 Single-Axis Taxonomy of KV-Cache Optimization

Prior literature addresses the KV-cache bottleneck along three orthogonal optimization axes, as conceptualized in Figure 2.2.

```mermaid
flowchart TD
    subgraph TAXONOMY["The 3-Axis Optimization Space"]
        direction LR
        S["1. STRUCTURAL AXIS<br/>(Representation & Data Format)"]
        P["2. SPATIAL AXIS<br/>(Memory Hierarchy & Placement)"]
        T["3. TEMPORAL AXIS<br/>(Execution & Transfer Scheduling)"]
    end

    S --> S1["Token Eviction / Windowing<br/>(StreamingLLM, H2O, EpiCache)"]
    S --> S2["Precision Quantization<br/>(QServe, HeadQ, TurboQuant)"]

    P --> P1["Hierarchical CPU Offloading<br/>(FlexGen-KV, ArkVale)"]
    P --> P2["Paged Memory Allocation<br/>(PagedAttention, vLLM)"]

    T --> T1["Speculative Prefetching<br/>(InfiniGen)"]
    T --> T2["Selective Value Retrieval<br/>(ShadowKV)"]
    T --> T3["Cross-Turn Prefix Caching<br/>(SGLang, Chunked Prefill)"]
```
*Figure 2.2: The 3-Axis Trade-Off Space: Structural Compression, Spatial Placement, and Temporal Scheduling.*

Table 2.2 provides a systematic comparative summary of the 11 candidate techniques empirically reproduced and benchmarked in Semester 1.

---

**Table 2.2: Systematic Literature Survey of 11 Published Single-Axis KV-Cache Optimization Techniques.**
*(Literature-reported mechanisms and architectural trade-offs; all 11 techniques are empirically benchmarked under our unified consumer-GPU harness in Chapter 5).*

| Technique | Primary Axis | Core Algorithmic Mechanism | Target Compression | Reported Systems Bottleneck / Trade-off |
| :--- | :---: | :--- | :---: | :--- |
| **StreamingLLM** (Xiao et al., 2024) | `STRUCTURAL` | 4 Attention Sinks + FIFO sliding window (e.g., 2,048 tokens). | $O(1)$ memory | Permanent deletion of intermediate tokens; risk of unrecoverable factual amnesia on distant context. |
| **H2O** (Zhang et al., 2023) | `STRUCTURAL` | Cumulative attention score tracking; greedy eviction of non-heavy hitters. | $2\times\text{--}4\times$ VRAM | Per-step attention sorting overhead; factual amnesia in multi-session tasks. |
| **EpiCache** (Kim et al., 2026) | `STRUCTURAL` | Semantic episode clustering; layer-sensitivity token budget allocation. | $3\times\text{--}4\times$ VRAM | Requires multi-turn episode routing and external embedder/prefill passes to avoid amnesia. |
| **QServe KV4** (Lin et al., 2024) | `STRUCTURAL` | SmoothAttention outlier migration to Queries + group-wise INT4 K/V. | $4\times$ KV memory | Requires fused sub-byte dequantization kernels to avoid runtime overhead; 4-bit floor. |
| **HeadQ** (Ruiz Williams, 2026) | `STRUCTURAL` | Asymmetric 2-bit Keys with PCA residual side-code + 4-bit Values. | $4.9\times$ KV memory | Aggressive 2-bit key compression relies heavily on offline calibration accuracy. |
| **TurboQuant** (D'Alberto, 2026) | `STRUCTURAL` | Fast Walsh-Hadamard outlier rotation + Lloyd-Max 3/4-bit + QJL sketch. | $3.66\times$ KV memory | Randomized Hadamard transform adds compute overhead without fused GPU kernels. |
| **CacheGen** (Liu et al., 2024) | `STRUCTURAL` | Anchor-delta post-RoPE encoding + layer-tiered bit allocation (8/4/2-bit). | $3\times\text{--}4\times$ VRAM | Bitstream entropy coding and CPU decompression can bottleneck decode latency. |
| **FlexGen-KV** (Sheng et al., 2023) | `SPATIAL` | Block-based CPU DRAM offloading with group-wise 4-bit quantization. | CPU DRAM capacity | Bulk CPU-to-GPU streaming transfers saturate consumer PCIe bandwidth. |
| **ArkVale** (Chen et al., 2024) | `SPATIAL` | Paged CPU DRAM storage with GPU Axis-Aligned Bounding Box (AABB) recall. | Bound GPU pages | Page-level recall accuracy depends on bounding-box tightness and PCIe bandwidth. |
| **ShadowKV** (Sun et al., 2025) | `SPATIAL` | Low-rank SVD Keys on GPU; full Values on CPU; top-$k$ chunk recall. | Bound GPU Values | Uncompressed CPU Value storage strains host RAM; SVD prefill cost. |
| **InfiniGen** (Lee et al., 2024) | `TEMPORAL` | Layer-ahead speculative prefetching from CPU via low-rank key proxies. | Hide PCIe latency | Speculative prefetch accuracy and PCIe transfer volume bound decode speedup. |

---

### 2.4.1 Structural Axis: Token Eviction vs. Precision Quantization
- **Token Eviction (Sparsity):** Exploits attention sparsity by retaining only high-impact tokens. Xiao et al. (2024) demonstrated that initial tokens act as "attention sinks" absorbing massive attention scores regardless of semantic relevance. Retaining 4 sink tokens alongside a local sliding window (`StreamingLLM`) bounds memory to $O(1)$. Zhang et al. (2023) augmented this in `H2O` by dynamically tracking cumulative attention scores to retain "heavy hitters." However, both approaches suffer from intrinsic amnesia: discarded tokens cannot be recovered when conversational turns query past details.
- **Precision Quantization:** Shrinks representation bitwidth rather than discarding tokens. Because key activations exhibit severe channel-wise outlier magnitudes that distort standard uniform quantization, Lin et al. (2024) introduced SmoothAttention in `QServe`, mathematically scaling outlier channels into Queries prior to symmetric 4-bit quantization. `TurboQuant` (D'Alberto, 2026) employs randomized Walsh-Hadamard rotations to disperse outliers without offline calibration, while `HeadQ` (Ruiz Williams, 2026) compresses keys to 2 bits using PCA residual side-codes.

### 2.4.2 Spatial Axis: Hierarchical Memory Tiering & CPU Swapping
Sheng et al. (2023) established `FlexGen`, formalizing linear programming models to tier activations, weights, and KV caches across GPU VRAM, CPU host DRAM, and NVMe SSDs. While effective for bulk offline throughput, applying spatial swapping to interactive single-user decoding incurs crippling PCIe latency penalties unless data transfer volumes are strictly minimized via selective retrieval (e.g., `ArkVale` [Chen et al., 2024], `ShadowKV` [Sun et al., 2025], and `InfiniGen` [Lee et al., 2024]).

### 2.4.3 Temporal Axis: Asynchronous Prefetching & Prefix Reuse
`InfiniGen` (Lee et al., 2024) predicts KV block utility one layer ahead, issuing asynchronous PCIe transfers to overlap copy operations with layer computation. `ShadowKV` (Sun et al., 2025) maintains compact SVD-compressed key representations on the GPU to evaluate chunk relevance online, fetching only the top-$k$ most relevant value chunks from CPU RAM.

---

## 2.5 Long-Context Benchmarks & The Two Primary Quality Pillars

A core methodological contribution of Semester 1 is the rejection of unweighted Perplexity ($\Delta\text{PPL}$) as a primary quality gate, replacing it with the **Two Primary Quality Pillars** formalized in `docs/METRICS_AND_AXES.md`:

### 2.5.1 Micro-Level Logit Divergence (Pillar 1)
Evaluates token-level mathematical divergence between candidate logits $\hat{\mathbf{z}}_t$ and dense uncompressed BF16 baseline logits $\mathbf{z}_t$ across 32K context sequences on the standard PG-19 benchmark:
- **Kullback-Leibler (KL) Divergence:**

$$D_{\text{KL}}(P_t \parallel \hat{P}_t) = \sum_{v \in \mathcal{V}} P_t(v) \log \left(\frac{P_t(v)}{\hat{P}_t(v)}\right)$$

We record both Mean KL Divergence ($\mu_{\text{KL}}$) and 99th Percentile Tail Divergence ($\text{P99}_{\text{KL}}$) to detect localized generation instability.
- **Top-1 Token Agreement:** The percentage of decoding steps where the candidate model selects the identical top-1 greedy token as the uncompressed baseline:

$$\text{Top-1 Agreement} = \frac{1}{T} \sum_{t=1}^T \mathbb{I}\left(\arg\max_{v} \hat{\mathbf{z}}_t(v) = \arg\max_{v} \mathbf{z}_t(v)\right) \times 100\%$$

### 2.5.2 Macro-Level LongMemEval: 5 Core Capabilities (Pillar 2)
While micro-level metrics capture numerical drift, they do not guarantee conversational task success. To measure macro-level memory adherence, we employ **LongMemEval** (Wu et al., 2024), length-quantile-sampled into a standardized suite of **150 questions** ($30$ samples across 5 core memory capabilities, evaluated at $32\text{K}$ context):

---

**Table 2.3: Categorization of the 5 Core Memory Capabilities within LongMemEval.**

| Capability | Sample Count | Evaluated Cognitive Mechanism | Typical Failure Mode under Cache Optimization |
| :--- | :---: | :--- | :--- |
| **`fact_recall`** | 30 | Direct factual extraction of localized attributes across multi-turn chats. | High-frequency token eviction deletes isolated proper nouns. |
| **`information_update`** | 30 | Tracking evolving state changes across time; superseding outdated facts. | Stale anchor tokens dominate attention over updated tokens. |
| **`relative_timeframe`** | 30 | Temporal ordering and temporal distance reasoning between dispersed events. | Loss of positional embeddings or distorted attention distance. |
| **`cross_session_reasoning`** | 30 | Multi-hop synthesis requiring joint attention over $\ge 2$ distant sessions. | **Universal Stress Test:** Selective top-$k$ sparsity misses bridging facts. |
| **`unanswerable_refusal`** | 30 | Explicit refusal when queried information was never provided in context. | Hallucination induced by distorted or incomplete attention softmax. |

Outputs are graded using an offline semantic LLM judge (`semantic-grade-v2`) executing standardized prompt criteria to produce deterministic binary accuracy ($0$ or $1$) and macro F1 scores.

### 2.5.3 2D Needle-In-A-Haystack (NIAH) Diagnostic Matrix
To visualize localized retention failures, we inject synthetic UUID passcodes into background text at 10 uniform depth intervals ($0.0\text{--}0.9$) across $2,048$ and $4,096$ context lengths, evaluating exact-match retrieval accuracy.

---

## 2.6 Challenges, Limitations, and The Co-Optimization Gap

Our review of published literature exposes three fundamental systemic limitations:
1. **The Datacenter Bias:** Coupled offloading systems such as `InfiniGen` (Lee et al., 2024), `ShadowKV` (Sun et al., 2025), and `ArkVale` (Chen et al., 2024) are designed around datacenter servers equipped with PCIe Gen5, NVLink, or high-throughput host memory channels. On single consumer GPUs (e.g., PCIe Gen4 x16 and $16\text{ GiB}$ VRAM/RAM ceilings), uncompressed CPU Value pools and per-step host transfers saturate the bus.
2. **The Layer-Retention Disconnect:** Token-eviction methods such as `H2O` (Zhang et al., 2023) and `StreamingLLM` (Xiao et al., 2024) apply uniform or heuristic per-step dropping over opaque cache tensors, whereas layer-sensitive methods like `EpiCache` (Kim et al., 2026) and `CacheGen` (Liu et al., 2024) show that shallow, middle, and deep layers exhibit sharply different compression tolerances.
3. **The Co-Optimization Gap:** As highlighted in recent KV-cache surveys—including `Awesome-KV-Cache-Management` (Li et al., 2024) and system-aware serving taxonomies (Jiang et al., 2026)—existing systems optimize either token-level representation (quantization/eviction) or spatial/temporal placement in isolation. Survey analyses explicitly recommend joint multi-axis co-optimization (coordinating compressed GPU/CPU states and scheduling under a shared memory budget) rather than isolated single-axis fixes.

---

## 2.7 Design Rationale: Addressing Limitations via 3-Axis Co-Design

To bridge this gap without prematurely committing to a single heuristic, our co-design rationale coordinates the complementary roles of all three axes:
- **Structural:** Keep high-impact recent/sink context at higher fidelity while applying sub-byte compression (e.g., 4-bit quantization or sparsity) to older tokens so memory footprint shrinks without permanent amnesia.
- **Spatial:** Expand effective context capacity by placing dormant or cold KV tiers in host CPU DRAM rather than exhausting limited GPU VRAM.
- **Temporal:** Use lightweight metadata/routing (e.g., page summaries or episode/block selectors) to fetch only relevant context asynchronously ahead of attention computation, hiding PCIe transfer latency.

---

# CHAPTER 3: METHODOLOGY AND DESIGN

## 3.1 Two-Repository Separation of Concerns

To keep experimental execution decoupled from curated academic artifacts, the project separates responsibilities across two repositories: `khemingkapat/kv_co-op_hub` (storing pinned specs, dataset/run SHA256 manifests, literature reviews, and deliverables) and `khemingkapat/kv_bench` (housing the PyTorch/vLLM benchmark runners, cache wrappers, and Slurm scripts).

---

## 3.2 Evaluation Harness Design (PyTorch SDPA Primary + vLLM Profiling)

In Semester 1, all 11 WP-3 candidate techniques are evaluated on our **Unified PyTorch Native SDPA Diagnostic Engine** (`src/core/pytorch_runner.py`), while **vLLM V1** is used specifically for native PagedAttention concurrency/OOM profiling in `WP-2` and a sanity check on `StreamingLLM` (Figure 3.2).

```mermaid
flowchart LR
    Workload["Workloads (PG-19, LongMemEval 150q, NIAH)"] --> Dispatcher["Harness Dispatcher (main.py)"]

    subgraph PT_BACKEND["PRIMARY BACKEND: PyTorch Native SDPA (WP-1, WP-3, WP-4)"]
        direction TB
        P1["PyTorchRunner (ALL_ATTENTION_FUNCTIONS['sdpa'] + DynamicCache)"] --> P2["White-Box Telemetry (Token Retention & PCIe Accounting)"]
        P2 --> P3["Micro & Macro Pillars (KL Divergence, Top-1, LongMemEval)"]
    end

    subgraph VLLM_BACKEND["SUPPLEMENTARY PROFILER: vLLM V1 (WP-2 & Sanity Only)"]
        direction TB
        V1["vLLM V1 PagedAttention Engine"] --> V2["WP-2 Concurrency Sweeps (N=1–15) & StreamingLLM Sanity"]
    end

    Dispatcher -->|"All 11 Techniques"| PT_BACKEND
    Dispatcher -.->|"WP-2 Only"| VLLM_BACKEND
```
*Figure 3.2: Evaluation Harness Architecture (Primary PyTorch Native SDPA Diagnostic Engine vs. Supplementary vLLM Profiler).*

### 3.2.1 Production vLLM Engine (WP-2 Baseline Profiling)
Utilized in `WP-2` to establish industry-standard baselines under optimized PagedAttention memory management. It benchmarks memory fragmentation, TTFT, TPOT, and serving throughput under scaling concurrent user streams ($N=1\text{--}15$).

### 3.2.2 Unified PyTorch Native SDPA Diagnostic Engine (WP-1, WP-3, WP-4)
Because vLLM compiles execution graphs and restricts custom memory layouts, candidate evaluation in `WP-3` and `WP-4` utilizes our unified PyTorch harness (`src/core/pytorch_runner.py`). Specifically, the harness registers custom attention wrappers into HuggingFace Transformers' `ALL_ATTENTION_FUNCTIONS["sdpa"]` (wrapping `torch.nn.functional.scaled_dot_product_attention` [PyTorch Contributors, 2024]) alongside modular `DynamicCache` subclasses (implementing custom `update()` and `prune_after_chunk()` hooks). This enables transparent pre-/post-SDPA inspection, exact per-step token retention tracking, PCIe transfer accounting, and direct logit divergence logging without kernel compilation opacity.

---

## 3.3 Hardware Budget & Controlled Model Checkpoints

### 3.3.1 Consumer GPU Budget
Semester 1 experiments strictly adhere to our capped consumer workstation ceiling on the cluster, as formalized in Table 3.1. *(Edge 8 GB GPU validation is deferred to Semester 2.)*

---

**Table 3.1: Hardware Budget, Memory Allocation Cap, and Cluster Node Configuration.**

| Hardware Tier | GPU Model | Physical VRAM | Allocator Cap | PCIe Bandwidth | CUDA / Driver | Target Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Cluster Tier (S1 Active)** | NVIDIA RTX 4090 | $24.0\text{ GB}$ | **$16.00\text{ GiB}$** ($0.680$) | Gen4 x16 ($31.5\text{ GB/s}$) | CUDA 12.2 / 535.x | Consumer workstation ceiling (`WP-1`–`WP-4`) |

---

### 3.3.2 Pinned Model Suite
`Qwen/Qwen3-4B-Instruct-2507` is the sole primary evaluated model in Semester 1, pinned to an exact HuggingFace revision commit hash (Table 3.2); `Qwen3-1.7B` and `Llama-3.1-8B-Instruct` are pinned strictly for Semester 2 cross-model generalization (`WP-8`).

---

**Table 3.2: Controlled Model Suite with Exact HuggingFace Commit SHAs and GQA Specifications.**

| Role / Status | Model Identifier | HuggingFace Commit SHA | Layers ($L$) | $H_Q$ | $H_{\text{KV}}$ | Head Dim ($D$) | KV Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1 Primary (Evaluated)** | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | 36 | 32 | 8 | 128 | $144.0\text{ KiB/tok}$ |
| **S2 Target (Not Yet Run)** | `Qwen/Qwen3-1.7B` | `e0114e389cb16670868f12cc11cb8b9c41f9d854` | 28 | 16 | 8 | 128 | $112.0\text{ KiB/tok}$ |
| **S2 Target (Not Yet Run)** | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a800d59418eeb3d31b0138c22d184b` | 32 | 32 | 8 | 128 | $128.0\text{ KiB/tok}$ |

---

## 3.4 Evaluation Plan & Metric Formulations

### 3.4.1 Computational & Memory Efficiency Metrics
1. **Peak Allocated VRAM ($M_{\text{alloc}}$):** Maximum GPU memory allocated by PyTorch tensors during generation:

$$M_{\text{alloc}} = \max_{t} \left(\text{torch.cuda.max_memory_allocated}()\right) / (1024^2)\quad [\text{MiB}]$$

2. **Time-To-First-Token (TTFT):** Duration between request arrival and emission of the first token, isolating prefill speed:

$$\text{TTFT} = t_{\text{token}_1} - t_{\text{request}}\quad [\text{seconds}]$$

3. **Time-Per-Output-Token (TPOT):** Average generation latency across all decode tokens $2, \dots, T$:

$$\text{TPOT} = \frac{t_{\text{token}_T} - t_{\text{token}_1}}{T - 1} \times 1000\quad [\text{ms/token}]$$

4. **PCIe Memcpy Volume:** Total bytes transferred across the host-to-device bus per decode step:

$$\text{Memcpy Rate} = \frac{\sum \text{Bytes}_{\text{HtoD}} + \sum \text{Bytes}_{\text{DtoH}}}{T}\quad [\text{MB/token}]$$

5. **Host DRAM RSS Drift ($\Delta\text{RSS}$):** Increase in host CPU RAM consumed by offloaded pages:

$$\Delta\text{RSS} = \text{RSS}_{\text{peak}} - \text{RSS}_{\text{initial}}\quad [\text{MiB}]$$

### 3.4.2 Quality Assurance & Fidelity Metrics
Quality is governed by **Micro Logit Divergence**—specifically **Mean and P99 KL Divergence ($D_{\text{KL}}$)** and **Top-1 Token Agreement** ($\text{Top-1 Agreement}$) against uncompressed BF16 references—alongside **Macro LongMemEval Semantic Pass Rate** ($\text{Acc}_{\text{macro}}$), as mathematically formalized in Section 2.5.

---

## 3.5 Standardized Evaluation Datasets & Synthetic Sweeps

1. **Hardware Context Scaling Sweep (PG-19):** Sequences extracted from Project Gutenberg 19th Century English texts (`deepmind/pg19`), scaled across $512, 1024, 2048, 4096, 8192, 16384,$ and $32768$ context lengths.
2. **Conversational Memory Sweep (LongMemEval):** 150 curated multi-session chat histories (`xiaowu0162/longmemeval-cleaned`, SHA `98d7416c`), stratified across contexts up to 32,768 tokens.
3. **Needle-In-A-Haystack (NIAH):** Synthetic evaluation placing unique passcodes across 10 depth bins ($0.0\text{--}0.9$) at $2\text{K}$ and $4\text{K}$ contexts.

---

# CHAPTER 4: ALGORITHMS AND SYSTEM IMPLEMENTATION

## 4.1 System Architecture Overview

The experimental testbed implements a modular software architecture decoupling harness orchestration from candidate cache algorithms. Every candidate inherits from a unified base class (`src/core/technique.py`), exposing three mandatory interfaces:
1. `setup(model, context_length)`: Calibrates offline outlier scales, initializes CPU pinned memory pools, and pre-allocates GPU page tables.
2. `get_cache(batch_size, dtype)`: Instantiates a custom `DynamicCache` subclass managing step-by-step tensor mutation.
3. `teardown()`: Synchronizes CUDA streams, clears allocated cache buffers, and resets peak memory tracking.

---

## 4.2 Metric & Diagnostic Instrumentation

### 4.2.1 Causal Attribution Tree & Error Decomposition
When a candidate technique produces an incorrect output on LongMemEval, standard benchmarks record a generic failure. To achieve scientific interpretability, we developed a **Post-Hoc Causal Attribution Inspector** (`src/core/diagnostic.py`), structured as a deterministic decision tree (Figure 4.1).

```mermaid
flowchart TD
    Start["Sample Evaluated on LongMemEval"] --> C1{"Candidate Passed?"}
    C1 -->|"Yes"| Pass["1. PASS (Quality Preserved)"]
    C1 -->|"No"| C2{"Baseline Passed?"}
    C2 -->|"No"| BaseFail["2. Baseline Limitation (Model Capacity Failure)"]
    C2 -->|"Yes"| C3{"Was Needle Token Evicted or Discarded?"}
    C3 -->|"Yes (Retention < 1.0)"| EvictFail["3. Eviction Amnesia (Token Discarded)"]
    C3 -->|"No (Retention = 1.0)"| C4{"KL Divergence > Threshold?"}
    C4 -->|"Yes"| QuantFail["4. Precision Distortion (Quantization Logit Noise)"]
    C4 -->|"No"| LogicFail["5. Reasoning Failure (Attention Dispersion)"]
```
*Figure 4.1: Causal Attribution Decision Tree for Post-Hoc Error Diagnostics.*

Every evaluated sample is classified into:
- **Pass:** Correct semantic answer matching oracle truth.
- **Baseline Limitation:** Both candidate and dense baseline failed; failure stems from base model reasoning capacity, not cache compression.
- **Quality Regression:** Baseline passed, but candidate failed. Further sub-classified into *Eviction Amnesia* (needle missing from cache) versus *Precision Distortion* (needle present, but corrupted by quantization noise).

---

## 4.3 Candidate Algorithmic Formulations (11 Evaluated Methods)

Table 4.1 summarizes the mathematical formulations and operational mechanics implemented across the 11 candidate techniques in `kv_bench`.

---

**Table 4.1: Mathematical Formulations, Codec Rules, and Placement Policies for the 11 WP-3 Techniques.**

| Technique | Key Formulation / Tensor Mutation | Storage Dtype | Placement |
| :--- | :--- | :---: | :---: |
| **StreamingLLM** | $\mathbf{K}_{\text{active}} = [\mathbf{K}_{1:4}, \mathbf{K}_{t-2044:t}], \quad \mathbf{V}_{\text{active}} = [\mathbf{V}_{1:4}, \mathbf{V}_{t-2044:t}]$ | BF16 | GPU Only |
| **H2O** | $s_i = \sum_{\tau} \alpha_{\tau, i}, \quad \text{Keep } \text{Top-}k(s) \cup \text{Recent}(1024)$ | BF16 | GPU Only |
| **TurboQuant** | $\tilde{\mathbf{K}} = \text{FWHT}(\mathbf{K}), \quad \hat{\mathbf{K}} = \text{Quant}_{\text{Lloyd}}(\tilde{\mathbf{K}}, 4\text{b}), \quad \hat{\mathbf{V}} = \text{QJL}(\mathbf{V}, 3\text{b})$ | INT4/INT3 | GPU Only |
| **HeadQ** | $\hat{\mathbf{K}} = \text{Quant}(\mathbf{K}, 2\text{b}) + \mathbf{U}_{\text{pca}}\mathbf{S}_{\text{side}}, \quad \hat{\mathbf{V}} = \text{Quant}(\mathbf{V}, 4\text{b})$ | 2b+Side/4b | GPU Only |
| **QServe KV4** | $\mathbf{K}' = \mathbf{K} \cdot \text{diag}(\mathbf{s})^{-1}, \quad \mathbf{Q}' = \mathbf{Q} \cdot \text{diag}(\mathbf{s}), \quad \hat{\mathbf{K}}, \hat{\mathbf{V}} = \text{INT4}_{g=32}$ | INT4 ($4.5\text{b}$) | GPU Only |
| **FlexGen-KV** | $\text{GPU: } \text{Recent}(1024), \quad \text{CPU: } \text{Offload}(\hat{\mathbf{K}}, \hat{\mathbf{V}}, \text{INT4}_{g=64})$ | INT4 ($4.5\text{b}$) | GPU + CPU |
| **ShadowKV** | $\mathbf{K}_{\text{proxy}} = \mathbf{K}\mathbf{V}_{\text{svd}}^\top (\text{rank } 160), \quad \mathbf{V} \text{ on CPU; Fetch Top-}k \text{ chunks}$ | BF16 | GPU + CPU |
| **CacheGen** | $\Delta \mathbf{K}_t = \mathbf{K}_t - \mathbf{K}_{\text{anchor}}, \quad \text{Quant}(\Delta, [8\text{b}, 4\text{b}, 2\text{b}])$ | Tiered INT | GPU + CPU |
| **InfiniGen** | $\mathbf{K}_{\text{proxy}} = \mathbf{K}\mathbf{R}_{\text{qr}}, \quad \text{Prefetch Layer } l+1 \text{ ahead of compute}$ | BF16 | GPU + CPU |
| **ArkVale** | $\text{AABB}_p = [\min(\mathbf{K}_p), \max(\mathbf{K}_p)], \quad \text{Recall Pages on GPU}$ | BF16 | GPU + CPU |
| **EpiCache** | $\text{Cluster}(\mathbf{K}) \rightarrow \text{Episodes}; \quad \text{Prune by Layer Cosine Sim}$ | BF16 | GPU Only |

---

## 4.4 Preliminary WP-4 Proposed Co-Optimization Directions (Modular Candidate Shortlist)

> *Design Note:* Rather than locking the entire system onto a single untested runtime before WP-4 micro-benchmarks run, this section presents a **modular, engine-agnostic 3-axis candidate shortlist** targeting our controlled `Qwen/Qwen3-4B-Instruct-2507` model (`16.0 GiB` cluster cap). Each candidate shares a common 3-axis design scheme—allowing unchosen variants to be cleanly pruned after WP-4 validation without altering the surrounding architecture.

```mermaid
flowchart TD
    Q["Decode Query q_t (Layer l)"] --> Hot["Shared Sink & Window Pinning<br/>(BF16 Sinks + Local Window)"]
    Q --> Router{"Modular Relevance Determiner"}

    Router -->|"Variant A: TriCache (Page AABB)"| AABB["16-Tok AABB Page Index<br/>+ 4-Bit CPU Pages (Async Delta)"]
    Router -->|"Variant B: EpiCache-3Axis (Turn Episode)"| Epi["In-Model Centroid Router<br/>+ Composable Top-k 4-Bit Episodes"]
    Router -->|"Variant C: ShadowKV-Q4 (SVD + CPU V)"| SVD["Cross-Head Pre-RoPE SVD Keys (r=160)<br/>+ 4-Bit CPU Values + Bounded LRU"]
    Router -->|"Variant D: SpecCache-Q4 (Skewed SVD)"| Spec["Skewed-SVD Speculative Prefetch<br/>+ 4-Bit CPU Pool + Async Stream"]

    Hot --> Attn["Target Runtime Attention<br/>(vLLM / PyTorch / Custom Kernel)"]
    AABB --> Attn
    Epi --> Attn
    SVD --> Attn
    Spec --> Attn
```
*Figure 4.2: Modular 3-Axis WP-4 Candidate Framework Sharing a Common Sink-Pinning + Quantized-Offloading Scheme.*

### 4.4.1 Shared Design Scheme: Sink Pinning + Quantized Offloading + Relevance Determiner
All four proposed WP-4 designs share a common 3-axis architectural scheme combining Sink Pinning, Quantized Offloading, and an Online Relevance Determiner:
1. **Sink & Local Window Pinning (`STRUCTURAL`):** Retains initial attention sinks and a rolling local window in uncompressed BF16 to stabilize softmax normalization and preserve recent syntax.
2. **Quantized CPU Offloading (`STRUCTURAL` + `SPATIAL`):** Compresses cold/dormant KV entries to 4-bit precision and offloads them into pinned host CPU DRAM, shrinking host memory footprint by $\sim 3.5\times\text{--}4\times$ compared to BF16.
3. **Online Relevance Determiner & Async Prefetch (`TEMPORAL`):** Uses a lightweight GPU-resident determiner (e.g., page bounding-box digests, episode centroids, or low-rank SVD key proxies) to select only relevant cold context and stream it asynchronously via CUDA copy streams. Each variant below instantiates this shared scheme with a different Determiner and offload granularity:

### 4.4.2 Modular Candidate Variants (Preliminary Team Proposals)
- **Variant A — `TriCache` (Page-Level AABB Recall, Extended from `ArkVale`):** Builds directly upon **ArkVale**'s 16-token Axis-Aligned Bounding Box (AABB) page-digest mechanism (`c ± r_mean` with GQA max-pooled query scoring) and extends it into a full 3-axis policy by compressing the offloaded CPU page pool to 4-bit INT4 and adding a pinned BF16 hot window (addressing `ArkVale`'s `15.37 GiB` Host RSS delta and 32K paging limit; pinned `ArkVale` anchor: `45.3%` LongMemEval, `100%/100%` NIAH).
- **Variant B — `EpiCache-3Axis` (Latency-First, Turn-Level Episode Routing):** Segments multi-turn history into semantic episodes routed once per user turn via single-pass in-model centroids, loading composable Top-$k$ ($k=2$) 4-bit CPU episodes asynchronously during query prefill *(addressing `EpiCache`'s `28.7%` LongMemEval / `269.33 ms` TPOT, targeting $0\text{ MB/tok}$ decode PCIe)*.
- **Variant C — `ShadowKV-Q4` (Quality-First, Cross-Head SVD + 4-Bit CPU Values):** Retains $6.4\times$-compressed cross-head pre-RoPE SVD Keys ($r=160$) on GPU with a bounded LRU sparse cache and quantizes only the offloaded CPU Value bank to 4-bit INT4 *(building on `ShadowKV`, our top-fidelity offload anchor at `63.3%` LongMemEval, `7` regressions, `0.5924` Top-1 agreement, and `13,224.9 MiB` prefill peak VRAM)*.
- **Variant D — `SpecCache-Q4` (`InfiniGen-3Axis`, Speculative Skewed-SVD + 4-Bit CPU Pool):** Combines `InfiniGen`'s skewed-SVD speculative prefetching (which achieved the highest overall LongMemEval accuracy at `67.3%` with only `4` regressions) with 4-bit INT4 CPU KV compression and a pinned BF16 hot window *(eliminating `InfiniGen`'s `8.22 GiB` 16K host RAM paging ceiling and `585.99 MB/tok` PCIe bottleneck to unlock full 32K execution)*.

---

## 4.5 Quantitative Falsification Gates & Micro-benchmarking Plan

Each preliminary WP-4 candidate is evaluated against strict, quantitative **Falsification Gates** (Table 4.2) on `Qwen/Qwen3-4B-Instruct-2507` (`32K` context, `16.0 GiB` cap) before locking the final Semester 2 integration architecture.

---

**Table 4.2: Quantitative Target Gates and Falsification Thresholds Across Preliminary WP-4 Candidates.**

| Evaluation Dimension | Target Metric | Dense Baseline | Best WP-3 (`InfiniGen` / `CacheGen` / `ShadowKV`) | `TriCache` / `ShadowKV-Q4` / `SpecCache-Q4` Target | `EpiCache-3Axis` Target | Falsification Threshold (Reject If Violated) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Macro Memory Adherence** | LongMemEval (150q) | $99/150$ ($66.0\%$) | $101/150$ ($67.3\%$) / $96/150$ ($64.0\%$) | **$\ge 94/150$ ($62.7\%$)** | **$\ge 90/150$ ($60.0\%$)** | `< 90/150` (`TriCache`/`ShadowKV-Q4`/`SpecCache-Q4`); `< 87/150` (`EpiCache-3Axis`). |
| **Quality Degradation** | Quality Regressions | $0$ | $4$ (`InfiniGen`) / $7$ (`ShadowKV`) | **$\le 5\text{--}7$ Regressions** | **$\le 10$ Regressions** | `> 8` (`TriCache`/`ShadowKV-Q4`/`SpecCache-Q4`); `> 13` (`EpiCache-3Axis`). |
| **Information Retrieval** | NIAH (2K & 4K) | — | $100\% / 100\%$ | **$100\% / 100\%$** | **$100\% / 100\%$** | `< 100%` at any depth. |
| **Memory Footprint** | 32K Net KV+Aux VRAM | $5,486\text{ MiB}$ | $3,039\text{ MiB}$ (`CacheGen`) / $3,986\text{ MiB}$ (`InfiniGen` 16K) | **$\le 1,600\text{--}1,800\text{ MiB}$** | **$\le 1,300\text{ MiB}$** | `> 2,000 MiB` (`> 1,600 MiB` for `EpiCache-3Axis`). |
| **Host Memory Footprint** | 32K Host RSS $\Delta$ | $1,082\text{ MiB}$ | $2.29\text{ GiB}$ (`CacheGen`) / $6.49\text{ GiB}$ (`ShadowKV`) | **$\le 3.5\text{--}4.5\text{ GiB}$** | **$\le 2.5\text{ GiB}$** | `> 6.0 GiB` (must fit `16 GB` consumer RAM). |
| **Decode Latency & PCIe** | 32K TPOT / PCIe | $29.17\text{ ms}$ / $0$ | $80.20\text{ ms}$ / $145.24\text{ ms}$ | **$\le 40\text{--}55\text{ ms}$ / $\le 100\text{ MB/tok}$** | **$\le 30\text{ ms}$ / $0\text{ MB/tok}$ decode** | TPOT `> 60 ms` or decode PCIe `> 150 MB/tok`. |

---

# CHAPTER 5: PRELIMINARY RESULTS AND DISCUSSION

## 5.1 Semester 1 Completion Status & Milestones

During Semester 1, the research team achieved 100% completion across Work Packages 1, 2, and 3:
- **`WP-1` (Testbed Setup & Baseline Infrastructure):** Standardized dual-backend testbed on Slurm nodes `gpu01`–`gpu06`, pinned HuggingFace model revisions, established dataset downloaders with SHA256 validation, and implemented the PyTorch Native SDPA diagnostic runner.
- **`WP-2` (Hardware & Bottleneck Profiling):** Profiled native vLLM V1 across contexts $512\text{--}32,768$ and concurrency $1\text{--}15$ streams, discovering the empirical VRAM scaling cliff and PCIe throughput wall.
- **`WP-3` (Multi-Axis Strategy Exploration):** Implemented, paper-fidelity-audited, and benchmarked all 11 published candidate techniques under identical hardware budgets ($16.0\text{ GiB}$ cap), executing up to 32K hardware sweeps, 2D NIAH grids, and 150-question semantic LongMemEval evaluations.
- **`WP-4` (Preliminary Co-Optimization Directions):** Completed white-box component synthesis across the 11 pinned WP-3 techniques, formulated a modular shortlist of preliminary 3-axis candidate directions (`TriCache`, `EpiCache-3Axis`, `ShadowKV-Q4`), and established quantitative falsification gates.

Table 5.1 confirms the verification and audit status of all Semester 1 repository artifacts.

---

**Table 5.1: Semester 1 Work Package Completion and Artifact Verification Summary.**

| WP ID | Milestone Objective | Primary Code Repository | Scientific Authority Manifest | Audit Verdict |
| :---: | :--- | :--- | :--- | :---: |
| **WP-1** | Testbed Setup & PyTorch Harness | `kv_bench` (`src/core/pytorch_runner.py`) | `results/manifests/run_manifest_baseline_pytorch_16gb.json` | ✅ Verified |
| **WP-2** | Native vLLM Hardware Profiling | `kv_bench` (`src/core/vllm_runner.py`) | `results/manifests/run_manifest_baseline_16gb.json` | ✅ Verified |
| **WP-3** | 11-Candidate Strategy Benchmarks | `kv_bench` (`src/techniques/*_cache.py`) | `results/manifests/run_manifest_wp3_*.json` (11 manifests) | ✅ Verified |
| **WP-4** | 3-Axis Synthesis & Preliminary Candidates | `kv_co-op_hub` (`analysis/wp3/`) | `analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md` | ✅ Verified |
| **WP-5** | Progress Report & Defense | `kv_co-op_hub` (`deliverables/`) | `deliverables/s1_progress_report/` | 🟡 Active |

---

## 5.2 Empirical Results & Master Benchmarking Synthesis

### 5.2.1 WP-2 Hardware Profiling & VRAM Scaling Cliff
Native vLLM profiling revealed that on a $16.0\text{ GiB}$ GPU, uncompressed BF16 inference encounters a steep **VRAM Scaling Cliff**. While a single $32\text{K}$ stream operates within memory ($13,225\text{ MiB}$ peak allocated), adding concurrency induces immediate failure:
- At $N=2$ concurrent $32\text{K}$ streams, KV memory reaches $9.0\text{ GB}$, pushing total allocation to $17.1\text{ GB}$ ($> 16.0\text{ GiB}$ cap) and causing immediate OOM.
- At $N=10$ streams, concurrency is restricted to contexts $< 4\text{K}$ tokens.
- Profiling PCIe memory transfers under naive swapping demonstrated that host-to-device transfers saturate at $22.4\text{ GB/s}$, causing GPU execution units to stall for $74\%$ of generation time.

---

### 5.2.2 Master 12-Entry Telemetry & 150-Question LongMemEval Synthesis
Table 5.2 presents the master empirical synthesis across the dense baseline and all 11 reproduced techniques under identical cluster execution ($16.0\text{ GiB}$ cap, PyTorch Native SDPA, `Qwen3-4B-Instruct-2507`).

---

**Table 5.2: Master 12-Entry Telemetry & LongMemEval 150-Question Benchmark Synthesis Matrix.**
*(Hardware metrics evaluated at 32,768 context unless noted: `ArkVale` and `InfiniGen` capped at 16K due to host DRAM paging `-9 SIGKILL` at 32K. Static weight+runtime floor $\approx 7,739\text{ MiB}$. Quality evaluated over 150 length-quantile-sampled LongMemEval questions graded via offline semantic judge `semantic-grade-v2`. `*` denotes the `~8.3–13.3 KB/tok` PyTorch instrumentation floor, not KV offloading.)*

| Technique | Authoritative 3-Axis Classification | Scalar Bits | Peak VRAM (MiB) | Net KV+Aux VRAM (MiB) | TPOT (ms/tok) | PCIe Memcpy (MB/tok) | NIAH Retrieval (2K / 4K) | LongMem Pass (out of 150) | Quality Regressions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InfiniGen** *(16K)* | `SPATIAL` (+ `TEMPORAL`) | $16.0$ | $11,724.9$ | $3,986$ | $375.48$ | $585.99$ | $100\% / 100\%$ | **$101/150$ ($67.3\%$)** | **$4$** *(+6 UG)* |
| **PyTorch SDPA Baseline** | — | $16.0$ | $13,224.9$ | $5,486$ | **$29.17$** | $0.00$ | — | **$99/150$ ($66.0\%$)** | $0$ (Base) |
| **CacheGen** | `STRUCTURAL` | $6.39$ | $10,777.7$ | $3,039$ | $80.20$ | $0.01^*$ | $100\% / 100\%$ | **$96/150$ ($64.0\%$)** | $10$ *(+7 UG)* |
| **ShadowKV** | `SPATIAL` (+ `STR`, `TMP`) | $16.0$ | $13,224.9$ | $5,486$ | $145.24$ | $197.00$ | $100\% / 100\%$ | **$95/150$ ($63.3\%$)** | **$7$** *(+3 UG)* |
| **FlexGen-KV** | `SPATIAL` (+ `STR` 4b) | $4.5$ | $8,609.0$ | **$870$** | $7,111.32$ | $611.47$ | $100\% / 100\%$ | **$92/150$ ($61.3\%$)** | $15$ *(+8 UG)* |
| **H2O** | `STRUCTURAL` | $16.0$ | $9,441.1$ | $1,702$ | **$24.26$** | $0.01^*$ | $100\% / 20\%$ | **$82/150$ ($54.7\%$)** | $19$ *(+2 UG)* |
| **TurboQuant** | `STRUCTURAL` | $4.38$ | $10,247.2$ | $2,508$ | $228.57$ | $0.01^*$ | $100\% / 100\%$ | **$81/150$ ($54.0\%$)** | $20$ *(+2 UG)* |
| **QServe KV4** | `STRUCTURAL` | $4.5$ | $10,185.0$ | $2,446$ | **$67.32$** | $0.01^*$ | $100\% / 100\%$ | **$73/150$ ($48.7\%$)** | $29$ *(+3 UG)* |
| **ArkVale** *(16K)* | `SPATIAL` | $16.0$ | $10,761.0$ | $3,022$ | $524.22$ | $124.59$ | $100\% / 100\%$ | **$68/150$ ($45.3\%$)** | $34$ *(+3 UG)* |
| **StreamingLLM** *(Base)* | `STRUCTURAL` | $16.0$ | $8,711.7$ | $973$ | **$20.95$** | $0.01^*$ | $100\% / 40\%$ | **$66/150$ ($44.0\%$)** | $37$ *(+4 UG)* |
| **HeadQ** | `STRUCTURAL` | $3.25$ | $10,151.5$ | $2,413$ | $172.84$ | $0.01^*$ | $100\% / 100\%$ | **$64/150$ ($42.7\%$)** | $39$ *(+4 UG)* |
| **EpiCache** *(1-win)* | `STRUCTURAL` *(+ `SPA`)* | $16.0$ | **$8,567.4$** | **$828$** | $269.33$ | $77.91$ | $20\% / 10\%$ | **$43/150$ ($28.7\%$)** | $58$ *(+2 UG)* |

---

### 5.2.3 The 3-Axis Trade-Off Trilemma
The empirical synthesis in Table 5.2 demonstrates a fundamental **3-Axis Trade-Off Trilemma** on consumer GPUs: no single-axis technique simultaneously achieves low VRAM, fast decode latency (TPOT), and lossless long-context reasoning:

1. **Eviction maximizes throughput and minimizes VRAM, but causes factual amnesia:**
   - Pure token-dropping methods (`StreamingLLM`: $20.95\text{ ms/tok}$ TPOT, $8,711.7\text{ MiB}$ peak VRAM; `H2O`: $24.26\text{ ms/tok}$, $9,441.1\text{ MiB}$) beat the BF16 baseline decode speed ($29.17\text{ ms/tok}$) with zero PCIe KV traffic because they bound the active GPU tensor length to $2,048\text{--}2,052$ tokens.
   - However, permanently deleting intermediate tokens destroys non-local retrieval: 4K NIAH drops to $40\%$ (`StreamingLLM`) and $20\%$ (`H2O`), and LongMemEval overall pass rate falls to $44.0\%$ ($37$ regressions) and $54.7\%$ ($19$ regressions), respectively.
2. **Quantization shrinks resident VRAM without eviction, but faces a bitwidth fidelity floor and eager-kernel overhead:**
   - Keeping all $32\text{K}$ tokens resident in compressed form preserves $100\% / 100\%$ 2K/4K NIAH retrieval across `CacheGen` ($64.0\%$ LongMemEval, $10$ regressions), `TurboQuant` ($54.0\%$), `QServe KV4` ($48.7\%$), and `HeadQ` ($42.7\%$).
   - Yet in native PyTorch without fused sub-byte GEMM kernels, dequantizing the $32\text{K}$ cache every decode step inflates TPOT by $2.31\times\text{--}7.84\times$ ($67.32\text{ ms/tok}$ for `QServe KV4`; $80.20\text{ ms/tok}$ for `CacheGen`; $172.84\text{ ms/tok}$ for `HeadQ`; $228.57\text{ ms/tok}$ for `TurboQuant`). Furthermore, pushing Key precision down to 2-bit (`HeadQ`) collapses `cross_session_reasoning` to $0.0\%$ ($0.1340$ Top-1 agreement).
3. **Selective CPU offloading preserves high accuracy when bounded, but stresses PCIe bandwidth and Host RAM:**
   - Selective recall (`InfiniGen`: $101/150 = 67.3\%$, only $4$ regressions; `ShadowKV`: $95/150 = 63.3\%$, $7$ regressions, highest Top-1 agreement $0.5924$ and lowest KL divergence $5.8674$) and full-offload (`FlexGen-KV`: $92/150 = 61.3\%$, $15$ regressions) match or exceed the $66.0\%$ BF16 baseline while capping GPU VRAM at $8,609.0\text{--}13,224.9\text{ MiB}$.
   - However, genuine PCIe H2D traffic ($197.00\text{ MB/tok}$ in `ShadowKV`, $585.99\text{ MB/tok}$ in `InfiniGen`, $611.47\text{ MB/tok}$ in `FlexGen-KV`) inflates TPOT ($145.24\text{ ms/tok}$, $375.48\text{ ms/tok}$, and $7,111.32\text{ ms/tok}$), while uncompressed CPU pools (`ArkVale`: $15.37\text{ GiB}$ Host RSS $\Delta$ at 16K; `InfiniGen`: $8.22\text{ GiB}$ at 16K) hit host memory paging limits (`-9 SIGKILL`) at $32\text{K}$.

**Implication for WP-4:** Overcoming this trilemma requires **co-designing all three axes**—preserving a tiny BF16 hot window (`STRUCTURAL`), quantizing cold/offloaded CPU storage to 4-bit (`STRUCTURAL` + `SPATIAL`), and prefetching only sparse delta pages/episodes asynchronously (`TEMPORAL`).

### 5.2.4 Individual Technique Results and Interpretation

#### 5.2.4.1 Structural Eviction

1. **StreamingLLM (`STRUCTURAL`):**
   StreamingLLM bounds active GPU memory to $8,711.7\text{ MiB}$ peak VRAM ($973\text{ MiB}$ net KV+Aux, $1.30\text{ GiB}$ Host RSS $\Delta$) with negligible PCIe traffic ($0.01\text{ MB/tok}$) by retaining only $4$ initial attention sinks and a rolling $2,048$-token local window, delivering the fastest decode latency across all evaluated candidates at $20.95\text{ ms/tok}$ ($47.73\text{ tok/s}$). However, because mid-context tokens are permanently evicted FIFO once the window fills, logit fidelity degrades sharply ($\text{KL}=12.9800$, Top-1 agreement $=0.1318$) and factual recall collapses whenever relevant evidence falls outside the recent window—dropping 4K NIAH from $100\%$ (2K) to $40\%$ and LongMemEval accuracy to $44.0\%$ ($66/150$, $37$ regressions, with `cross_session_reasoning` at $3.3\%$).

   ![Figure 5.5a: StreamingLLM Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/streamingllm/hw_kl_2x2.png)

   ![Figure 5.5b: StreamingLLM LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/streamingllm/longmem_diagnostics.png)

2. **H2O (`STRUCTURAL`):**
   H2O retains $1,024$ cumulative-attention heavy hitters alongside $1,024$ recent tokens, keeping $32\text{K}$ peak VRAM at $9,441.1\text{ MiB}$ ($1,702\text{ MiB}$ net KV+Aux, $1.53\text{ GiB}$ Host RSS $\Delta$, $0.01\text{ MB/tok}$ PCIe) while maintaining faster-than-baseline decode speed at $24.26\text{ ms/tok}$ ($41.22\text{ tok/s}$). Preserving high-attention tokens raises LongMemEval accuracy to $54.7\%$ ($82/150$, $19$ regressions, $\text{KL}=8.3997$, Top-1 $=0.4250$) and sustains $90.0\%$ `fact_recall`; nevertheless, irreversible eviction of low-cumulative-score tokens causes severe middle-context amnesia on synthetic retrieval ($100\%$ 2K vs. $20\%$ 4K NIAH) and multi-hop `cross_session_reasoning` ($16.7\%$, $10$ regressions).

   ![Figure 5.6a: H2O Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/h2o/hw_kl_2x2.png)

   ![Figure 5.6b: H2O LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/h2o/longmem_diagnostics.png)

3. **EpiCache (`STRUCTURAL` + `SPATIAL`):**
   EpiCache achieves the lowest peak VRAM across all 12 evaluated configurations at $8,567.4\text{ MiB}$ ($829\text{ MiB}$ net KV+Aux) by banking conversation episodes in CPU DRAM ($10.21\text{ GiB}$ Host RSS $\Delta$) and loading a single routed episode per turn ($77.91\text{ MB/tok}$ PCIe, $269.33\text{ ms/tok}$ TPOT, $3.71\text{ tok/s}$). However, aggressive single-episode routing starves cross-turn attention ($\text{KL}=14.2542$, Top-1 $=0.0488$), yielding $28.7\%$ LongMemEval accuracy ($43/150$, $58$ regressions, $0.0\%$ `relative_timeframe`, $6.7\%$ `cross_session_reasoning`) and $20\% / 10\%$ NIAH—motivating composable Top-$k$ ($k=2$) 4-bit episode loading in WP-4 `EpiCache-3Axis`.

   ![Figure 5.7a: EpiCache Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/epicache/hw_kl_2x2.png)

   ![Figure 5.7b: EpiCache LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/epicache/longmem_diagnostics.png)

#### 5.2.4.2 Structural Quantization

4. **CacheGen (`STRUCTURAL`):**
   CacheGen applies context-aware adaptive mixed-precision quantization ($6.39\text{ b/scalar}$) to keep the full $32\text{K}$ context resident in VRAM ($10,777.7\text{ MiB}$ peak, $3,039\text{ MiB}$ net KV+Aux) with minimal host memory overhead ($2.29\text{ GiB}$ Host RSS $\Delta$, $0.01\text{ MB/tok}$ PCIe). By preserving all token positions in compressed form, it achieves the highest LongMemEval accuracy among all 32K-resident methods at $64.0\%$ ($96/150$, $10$ regressions, $76.7\%$ `information_update`, $\text{KL}=8.2132$, Top-1 $=0.4338$) alongside $100\% / 100\%$ NIAH, though PyTorch-eager dequantization increases decode latency to $80.20\text{ ms/tok}$ ($12.47\text{ tok/s}$).

   ![Figure 5.8a: CacheGen Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/cachegen/hw_kl_2x2.png)

   ![Figure 5.8b: CacheGen LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/cachegen/longmem_diagnostics.png)

5. **TurboQuant (`STRUCTURAL`):**
   TurboQuant combines PolarQuant and QJL inner-product residual correction ($4.38\text{ b/scalar}$) to fit $32\text{K}$ context within $10,247.2\text{ MiB}$ peak VRAM ($2,508\text{ MiB}$ net KV+Aux, $2.68\text{ GiB}$ Host RSS $\Delta$, $0.01\text{ MB/tok}$ PCIe) while preserving $100\% / 100\%$ NIAH retrieval. Although avoiding eviction prevents total needle loss, un-fused PyTorch reconstruction inflates decode latency to $228.57\text{ ms/tok}$ ($4.38\text{ tok/s}$) and quantization noise ($\text{KL}=11.2887$, Top-1 $=0.2289$) limits LongMemEval accuracy to $54.0\%$ ($81/150$, $20$ regressions, $20.0\%$ `cross_session_reasoning`).

   ![Figure 5.9a: TurboQuant Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/turboquant/hw_kl_2x2.png)

   ![Figure 5.9b: TurboQuant LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/turboquant/longmem_diagnostics.png)

6. **QServe KV4 (`STRUCTURAL`):**
   QServe KV4 applies per-channel INT4 Key and per-token INT4 Value quantization ($4.50\text{ b/scalar}$), bounding $32\text{K}$ peak VRAM to $10,185.0\text{ MiB}$ ($2,446\text{ MiB}$ net KV+Aux, $1.98\text{ GiB}$ Host RSS $\Delta$, $0.01\text{ MB/tok}$ PCIe) with moderate eager decode latency ($67.32\text{ ms/tok}$, $14.85\text{ tok/s}$) and $100\% / 100\%$ NIAH. However, symmetric INT4 without outlier-aware rotation introduces noticeable logit drift ($\text{KL}=10.6804$, Top-1 $=0.2705$), reducing LongMemEval accuracy to $48.7\%$ ($73/150$, $29$ regressions).

   ![Figure 5.10a: QServe KV4 Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/qserve_kv4/hw_kl_2x2.png)

   ![Figure 5.10b: QServe KV4 LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/qserve_kv4/longmem_diagnostics.png)

7. **HeadQ (`STRUCTURAL`):**
   HeadQ assigns asymmetric 2-bit/4-bit precision across attention heads ($3.25\text{ b/scalar}$), keeping $32\text{K}$ peak VRAM at $10,151.5\text{ MiB}$ ($2,413\text{ MiB}$ net KV+Aux, $3.38\text{ GiB}$ Host RSS $\Delta$, $0.01\text{ MB/tok}$ PCIe, $172.84\text{ ms/tok}$ TPOT, $5.79\text{ tok/s}$) and preserving $100\% / 100\%$ NIAH. However, aggressive 2-bit Key quantization severely distorts attention score rankings ($\text{KL}=12.7675$, Top-1 $=0.1340$), dropping LongMemEval accuracy to $42.7\%$ ($64/150$, $39$ regressions) and collapsing `cross_session_reasoning` to $0.0\%$.

   ![Figure 5.11a: HeadQ Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/headq/hw_kl_2x2.png)

   ![Figure 5.11b: HeadQ LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/headq/longmem_diagnostics.png)

#### 5.2.4.3 Spatial & Temporal Offloading

8. **InfiniGen (`SPATIAL` + `TEMPORAL`, capped at 16K):**
   InfiniGen uses skewed-SVD speculative prefetching to recall only high-importance KV columns from CPU DRAM, achieving the highest overall LongMemEval accuracy across all 12 evaluated entries at $67.3\%$ ($101/150$, only $4$ regressions, $46.7\%$ `cross_session_reasoning`, $\text{KL}=6.3559$, Top-1 $=0.5596$) alongside $100\% / 100\%$ NIAH. Its primary bottlenecks are uncompressed BF16 CPU storage ($11,724.9\text{ MiB}$ peak VRAM, $3,986\text{ MiB}$ net KV+Aux, and $8.22\text{ GiB}$ Host RSS $\Delta$ at 16K, hitting host `-9 SIGKILL` at 32K) and heavy PCIe traffic ($585.99\text{ MB/tok}$, $375.48\text{ ms/tok}$ TPOT, $2.66\text{ tok/s}$), directly motivating 4-bit CPU compression in WP-4 `SpecCache-Q4`.

   ![Figure 5.12a: InfiniGen Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/infinigen/hw_kl_2x2.png)

   ![Figure 5.12b: InfiniGen LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/infinigen/longmem_diagnostics.png)

9. **ShadowKV (`SPATIAL` + `STRUCTURAL` + `TEMPORAL`):**
   ShadowKV stores low-rank pre-RoPE SVD Keys on GPU and offloads sparse Value landmarks to CPU DRAM ($6.49\text{ GiB}$ Host RSS $\Delta$, $197.00\text{ MB/tok}$ PCIe, $145.24\text{ ms/tok}$ TPOT, $6.89\text{ tok/s}$), achieving the lowest KL divergence ($5.8674$), highest Top-1 agreement ($0.5924$), $100\% / 100\%$ NIAH, and fewest regressions among 32K-capable methods ($7$ regressions, $63.3\%$ LongMemEval, $95/150$). Full prefill cache materialization keeps peak VRAM at $13,224.9\text{ MiB}$ ($5,486\text{ MiB}$ net KV+Aux), which WP-4 `ShadowKV-Q4` addresses via 4-bit CPU Value quantization and bounded LRU caching.

   ![Figure 5.13a: ShadowKV Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/shadowkv/hw_kl_2x2.png)

   ![Figure 5.13b: ShadowKV LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/shadowkv/longmem_diagnostics.png)

10. **FlexGen-KV (`SPATIAL` + `STRUCTURAL`):**
    FlexGen-KV streams 4-bit compressed CPU KV blocks layer-by-layer ($3.59\text{ GiB}$ Host RSS $\Delta$), achieving the second-lowest peak VRAM ($8,609.0\text{ MiB}$, $870\text{ MiB}$ net KV+Aux) alongside $100\% / 100\%$ NIAH and strong LongMemEval accuracy ($61.3\%$, $92/150$, $15$ regressions, $\text{KL}=10.0923$, Top-1 $=0.3088$). However, uncached per-step CPU$\rightarrow$GPU streaming saturates PCIe ($611.47\text{ MB/tok}$) and explodes decode latency to $7,111.32\text{ ms/tok}$ ($0.14\text{ tok/s}$), rendering naive layer-by-layer streaming unusable for interactive serving.

    ![Figure 5.14a: FlexGen-KV Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/flexgen_kv/hw_kl_2x2.png)

    ![Figure 5.14b: FlexGen-KV LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/flexgen_kv/longmem_diagnostics.png)

11. **ArkVale (`SPATIAL`, capped at 16K):**
    ArkVale recalls 16-token KV pages from CPU DRAM using GPU-resident Axis-Aligned Bounding Box (AABB) digests ($10,761.0\text{ MiB}$ peak VRAM, $3,022\text{ MiB}$ net KV+Aux, $124.59\text{ MB/tok}$ PCIe, $524.22\text{ ms/tok}$ TPOT, $1.91\text{ tok/s}$), preserving $100\% / 100\%$ NIAH and $45.3\%$ LongMemEval ($68/150$, $34$ regressions, $\text{KL}=6.6275$, Top-1 $=0.3549$). Because offloaded CPU pages remain in uncompressed BF16, Host RSS $\Delta$ reaches $15.37\text{ GiB}$ at 16K and triggers host `-9 SIGKILL` at 32K—directly motivating 4-bit CPU page compression and pinned hot windows in WP-4 `TriCache`.

    ![Figure 5.15a: ArkVale Hardware Scaling and Logit Fidelity (2×2)](../../analysis/figures/wp3/arkvale/hw_kl_2x2.png)

    ![Figure 5.15b: ArkVale LongMemEval 150-Question Capability Diagnostics](../../analysis/figures/wp3/arkvale/longmem_diagnostics.png)

---

## 5.3 LongMemEval Capability Analysis & Universal Stress Test

### 5.3.1 5-Capability LongMemEval Failure Signatures
Table 5.3 breaks down semantic pass rates across the 5 conversational memory capabilities under the `semantic-grade-v2` evaluation.

---

**Table 5.3: 5-Capability LongMemEval Semantic Accuracy and Regression Breakdown across 150 Questions.**

| Method | `fact_recall` (30) | `information_update` (30) | `relative_timeframe` (30) | `cross_session_reasoning` (30) | `unanswerable_refusal` (30) | Total Regressions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **InfiniGen** *(16K)* | $90.0\%$ ($0$ reg) | $70.0\%$ ($1$ reg) | **$33.3\%$** ($1$ reg) | **$46.7\%$** ($1$ reg) | $96.7\%$ ($1$ reg) | **$4$** *(+6 UG)* |
| **Baseline (BF16)** | **$90.0\%$** | **$66.7\%$** | **$30.0\%$** | **$43.3\%$** | **$100.0\%$** | **$0$** |
| **CacheGen** | $90.0\%$ ($1$ reg) | **$76.7\%$** ($0$ reg) | $20.0\%$ ($3$ reg) | $36.7\%$ ($5$ reg) | $96.7\%$ ($1$ reg) | $10$ *(+7 UG)* |
| **ShadowKV** | **$93.3\%$** ($0$ reg) | $63.3\%$ ($1$ reg) | $30.0\%$ ($1$ reg) | $33.3\%$ ($4$ reg) | $96.7\%$ ($1$ reg) | **$7$** *(+3 UG)* |
| **FlexGen-KV** | $90.0\%$ ($1$ reg) | $70.0\%$ ($2$ reg) | **$33.3\%$** ($1$ reg) | $26.7\%$ ($7$ reg) | $86.7\%$ ($4$ reg) | $15$ *(+8 UG)* |
| **H2O** | $90.0\%$ ($0$ reg) | $53.3\%$ ($4$ reg) | $23.3\%$ ($2$ reg) | $16.7\%$ ($10$ reg) | $90.0\%$ ($3$ reg) | $19$ *(+2 UG)* |
| **TurboQuant** | $73.3\%$ ($5$ reg) | $63.3\%$ ($1$ reg) | $20.0\%$ ($4$ reg) | $20.0\%$ ($8$ reg) | $93.3\%$ ($2$ reg) | $20$ *(+2 UG)* |
| **QServe KV4** | $70.0\%$ ($6$ reg) | $56.7\%$ ($5$ reg) | $13.3\%$ ($6$ reg) | $20.0\%$ ($7$ reg) | $83.3\%$ ($5$ reg) | $29$ *(+3 UG)* |
| **ArkVale** *(16K)* | $83.3\%$ ($3$ reg) | $36.7\%$ ($11$ reg) | $10.0\%$ ($6$ reg) | $23.3\%$ ($6$ reg) | $73.3\%$ ($8$ reg) | $34$ *(+3 UG)* |
| **StreamingLLM** *(Base)* | $70.0\%$ ($6$ reg) | $60.0\%$ ($4$ reg) | $10.0\%$ ($8$ reg) | $3.3\%$ ($12$ reg) | $76.7\%$ ($7$ reg) | $37$ *(+4 UG)* |
| **HeadQ** | $56.7\%$ ($10$ reg) | $56.7\%$ ($6$ reg) | $10.0\%$ ($7$ reg) | $0.0\%$ ($13$ reg) | $90.0\%$ ($3$ reg) | $39$ *(+4 UG)* |
| **EpiCache** *(1-win)* | $36.7\%$ ($16$ reg) | $13.3\%$ ($17$ reg) | $0.0\%$ ($9$ reg) | $6.7\%$ ($12$ reg) | $86.7\%$ ($4$ reg) | $58$ *(+2 UG)* |

### 5.3.2 Cross-Session Reasoning as the Universal Stress Test
Connecting directly to the 3-Axis Trade-Off Trilemma (Section 5.2.3), **`cross_session_reasoning` is the single sharpest empirical differentiator across all KV-cache optimization families** (Table 5.3):

1. **Disproportionate Regression Concentration:** Across the 30 `cross_session_reasoning` questions, regressions dominate total quality loss—accounting for **$57\%$ ($4/7$) of `ShadowKV`'s regressions**, **$50\%$ ($5/10$) of `CacheGen`'s**, **$53\%$ ($10/19$) of `H2O`'s**, and **$47\%$ ($7/15$) of `FlexGen-KV`'s**.
2. **Why Single-Fact Retrieval (`fact_recall`) Masks Failure:** Simple benchmarks like 2K/4K NIAH or `fact_recall` (where `H2O` and `CacheGen` both score $90.0\%$, and `TurboQuant` scores $73.3\%$) only require locating one isolated needle. In contrast, `cross_session_reasoning` requires the decode query to simultaneously attend to **multiple temporally separated evidence spans** across disconnected conversation turns (e.g., comparing an early user preference in Session 2 against a schedule update in Session 14).
3. **Failure Mechanism by Axis:**
   - *Eviction (`StreamingLLM` $3.3\%$, `EpiCache` $6.7\%$, `H2O` $16.7\%$):* Even when attention-score eviction retains one dominant heavy-hitter turn, it discards complementary evidence turns that received lower cumulative attention earlier in the prompt.
   - *Quantization (`HeadQ` $0.0\%$, `QServe KV4` $20.0\%$, `TurboQuant` $20.0\%$):* Uniform or aggressive 2-bit Key quantization noise flattens subtle logit margins between competing mid-context turns, causing the model to miss secondary hops even though `unanswerable_refusal` remains strong ($83.3\%\text{--}93.3\%$), whereas `CacheGen`'s context-aware encoder preserves $36.7\%$ CSR.
   - *Selective Offload (`InfiniGen` $46.7\%$, `ShadowKV` $33.3\%$, `FlexGen-KV` $26.7\%$, `ArkVale` $23.3\%$):* Retaining the full KV history in CPU RAM and dynamically recalling relevant blocks/pages preserves multi-turn evidence far better than fixed-window eviction (`InfiniGen` even exceeds the $43.3\%$ BF16 baseline)—confirming why Spatial + Temporal selective recall must anchor our WP-4 co-design.

---

## 5.4 Follow-Up & Semester 2 Transition

### 5.4.1 Immediate Pre-Defense Action Plan
Ahead of the Semester 1 Progress Defense, the team will execute two closing actions:
1. Deliver the synced Semester 1 Progress Report (incorporating the verified WP-3 telemetry, updated Tables 5.2–5.3, and refreshed Figures) to advisors Dr. Aye Hninn Khine and Dr. Boonyarit Changaival.
2. Conduct WP-4 micro-benchmarks across our modular 3-axis candidate directions (`TriCache`, `EpiCache-3Axis`, `ShadowKV-Q4`) against Table 4.2's falsification gates to select the winning architecture(s) for Semester 2.

### 5.4.2 Semester 2 Work Packages & Technical Roadmap (WP-6 to WP-9)
Table 5.4 outlines the transition plan into Semester 2.

---

**Table 5.4: Immediate Action Plan and Semester 2 Transition Roadmap.**

| Work Package | Technical Focus | Core Milestones & Engineering Deliverables | Target Horizon |
| :---: | :--- | :--- | :---: |
| **WP-6** | Runtime Engine Integration | Integrate the WP-4-validated 3-axis policy into our target runtime engine (vLLM / Triton / CUDA); integrate async CUDA delta transfers and fused 4-bit INT4 kernels. | Jan–Feb 2027 |
| **WP-7** | Long-Context Stress & Quality | Scale context evaluation to $64\text{K}\text{--}128\text{K}$ tokens; execute full RULER, LongMemEval, and Multi-Needle benchmark suites. | Mar–Apr 2027 |
| **WP-8** | Ablation & Cross-Model Validation | Perform 3-axis ablation study (removing Structural, Spatial, or Temporal tiers); validate across `Qwen3-1.7B` and `Llama-3.1-8B`. | Apr 2027 |
| **WP-9** | Thesis Defense & Artifact Release | Complete final B.Eng. thesis dissertation; prepare conference manuscript; publish fully reproducible GitHub repository. | May 2027 |

---

# REFERENCES

1. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 4801–4810.
2. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 16344–16359.
3. Dao, T. (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *arXiv preprint arXiv:2307.08691*.
4. Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 30318–30332.
5. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. *arXiv preprint arXiv:2210.17323*.
6. Hsieh, C. Y., Sun, S., Kriman, S., Kant, N., Bhojanapalli, S., Shen, H. T., & Kuchaiev, B. (2024). RULER: What’s the Real Context Size of Your Long-Context Language Models? *arXiv preprint arXiv:2404.06654*.
7. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)*, 611–626.
8. Lin, J., Tang, J., Tang, H., Yang, S., Chen, W. M., Wang, W. C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). QServe: W4A8KV4 Quantization for Efficient LLM Serving with SmoothAttention. *arXiv preprint arXiv:2405.04532*.
9. Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). CacheGen: KV Cache Compression and Streaming for Fast Language Model Serving. *Proceedings of the ACM SIGCOMM 2024 Conference*, 124–139.
10. Sheng, Y., Zheng, L., Yuan, B., Li, Z., Max, P., Svyatkovskiy, A., Chen, B., Chen, T., Xu, T., Wang, E., & Stoica, I. (2023). FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. *Proceedings of the 40th International Conference on Machine Learning (ICML)*, 31094–31116.
11. Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. *arXiv preprint arXiv:1911.02150*.
12. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing*, 568, 127063.
13. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 5998–6008.
14. Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., & Yu, D. (2025). LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. *International Conference on Learning Representations (ICLR)*, arXiv:2410.10813v2.
15. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. *International Conference on Learning Representations (ICLR)*.
16. Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). $\text{H}_2\text{O}$: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, 34661–34680.
17. Zheng, L., Li, Z., Zhang, H., Zhuang, S., Chen, Z., Yan, H., Sheng, Y., Tuan, T., Huang, J., Lin, D., Xing, E. P., Gonzalez, J. E., & Stoica, I. (2024). SGLang: Efficient Execution of Structured Language Model Programs. *arXiv preprint arXiv:2312.07104*.
18. Chen, R., Wang, Z., Cao, B., Wu, T., Zheng, S., Li, X., Wei, X., Yan, S., Li, M., & Liang, Y. (2024). ArkVale: Efficient Generative LLM Inference with Recallable Key-Value Eviction. *Advances in Neural Information Processing Systems (NeurIPS)*, 37.
19. D'Alberto, P. (2026). TurboQuant: High-Fidelity KV-Cache Quantization via Randomized Hadamard Rotations and QJL Sketching. *arXiv preprint arXiv:2605.08114v1*.
20. Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). The Llama 3 Herd of Models. *arXiv preprint arXiv:2407.21783*.
21. Jiang, A. Q., Sablayrolles, A., Mensch, A., et al. (2023). Mistral 7B. *arXiv preprint arXiv:2310.06825*.
22. Kim, M., Kundu, A., Kim, H.-B., Dixit, R., & Cho, M. (2026). EpiCache: Episodic KV Cache Management for Long-Term Conversation on Resource-Constrained Environments. *Proceedings of the 43rd International Conference on Machine Learning (ICML)*, PMLR 306, arXiv:2509.17396v4.
23. Lee, W., Lee, J., Seo, J., & Sim, J. (2024). InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management. *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI '24)*, arXiv:2406.19707v1.
24. NVIDIA Corporation. (2023). Mastering LLM Techniques: Inference Optimization. *NVIDIA Technical Blog*. https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
25. Qwen Team. (2025). Qwen3 Technical Report. *arXiv preprint arXiv:2505.09388*.
26. Ruiz Williams, J. L. (2026). HeadQ: Model-Visible Distortion-Aware 2-Bit KV Cache Quantization with Query PCA Side-Codes. *arXiv preprint arXiv:2605.03562v2*.
27. Sun, H., Chang, L.-W., Bao, W., Zheng, S., Zheng, N., Liu, X., Dong, H., Chi, Y., & Chen, B. (2025). ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. *arXiv preprint arXiv:2410.21465v3*.
28. PyTorch Contributors. (2024). `torch.nn.functional.scaled_dot_product_attention` — PyTorch 2.x Documentation. https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
29. Li, H., Li, Y., Tian, A., Tang, T., Xu, Z., Chen, X., Hu, N., Dong, W., Li, Q., & Chen, L. (2024). A Survey on Large Language Model Acceleration based on KV Cache Management. *arXiv preprint arXiv:2412.19442* (Awesome-KV-Cache-Management).
30. Jiang, J., Yang, P., Zhang, R., & Liu, F. (2026). Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization. *Findings of the Association for Computational Linguistics (ACL)*, arXiv:2607.08057.

---

# APPENDIX A: LongMemEval 150-Question Sample Breakdown

The 150 LongMemEval evaluation questions (`xiaowu0162/longmemeval-cleaned`) were deterministically length-quantile-sampled across context bins up to 32,768 tokens, stratified into 30 questions across each of the five core conversational memory capabilities:
1. **`fact_recall` (Questions `1`–`30`):** Single-hop factual extraction verifying whether specific user attributes, preferences, or technical configurations are retained across intervening turns.
2. **`information_update` (Questions `31`–`60`):** Temporal state superseding verifying that the model respects the most recent declaration over obsolete past declarations.
3. **`relative_timeframe` (Questions `61`–`90`):** Relational temporal reasoning measuring the elapsed time or relative sequence between disparate events.
4. **`cross_session_reasoning` (Questions `91`–`120`):** Multi-hop reasoning requiring joint attention over $\ge 2$ distant conversational sessions.
5. **`unanswerable_refusal` (Questions `121`–`150`):** Negative constraint verification testing whether the model appropriately refuses to answer when information was never provided.

Semantic scoring is executed via `scripts/longmem_grades.py` using the `semantic-grade-v2` offline judge evaluating strict binary adherence against reference answers.

---

# APPENDIX B: Full Slurm Hardware Metric Sweeps (512–32,768 Tokens)

All hardware metric sweeps were executed on CPE Slurm cluster node `gpu06.slurm.cpe.kmutt.ac.th` equipped with an NVIDIA GeForce RTX 4090 ($24\text{ GB}$ VRAM, driver $535.183.01$, CUDA $12.2$), enforcing `torch.cuda.set_per_process_memory_fraction(0.680)` ($16.00\text{ GiB}$ allocator cap). All canonical WP-3 telemetry reported in Chapters 4–5 is pinned to `kv_bench@1cdd9db7a1448fa1768228a0e280c25023ea5604`, recorded in `results/manifests/run_manifest_wp3_30984.json`, and executed under Slurm Jobs `30984`, `31056`, and `31058`.

For each candidate technique, sweeps evaluated sequences scaling across:
- **Batch Size:** $B = 1$ *(isolates per-request KV-cache memory scaling up to 32K under the $16.0\text{ GiB}$ cap without shared-prefix batching or cross-request memory amortization; concurrency is profiled separately in `WP-2` vLLM sweeps)*.
- **Prompt Context Lengths ($S$):** $512, 1024, 2048, 4096, 8192, 16384, 32768$ tokens.
- **Generation Length:** $64$ output tokens ($T=64$) in hardware scaling sweeps ($128$ max tokens in LongMemEval) with greedy decoding ($T=0.0$).
- **Logged Telemetry:** Warm TTFT (s), Cold TTFT (s), TPOT Mean (ms), TPOT P95 (ms), Throughput (tok/s), Peak Allocated VRAM (MB), Peak Reserved VRAM (MB), Host DRAM RSS Delta (MB), PCIe Memcpy Rate (bytes/tok), Mean/P99 KL Divergence ($D_{\text{KL}}$), and Top-1 Token Agreement.

Raw JSON telemetry files reside in `results/runs/wp3/` on `khemingkapat/kv_co-op_hub`, backed by cryptographic run manifests in `results/manifests/`.

---

# APPENDIX C: Provenance Manifest Directory and Checksums

To guarantee zero data tampering and full academic reproducibility, every empirical artifact committed to the repository is registered within a cryptographic manifest in `results/manifests/`:

1. `results/manifests/run_manifest_baseline_16gb.json` — WP-2 Native vLLM baseline runs.
2. `results/manifests/run_manifest_baseline_pytorch_16gb.json` — PyTorch Native SDPA baseline runs.
3. `results/manifests/run_manifest_wp3_qserve_kv4.json` — QServe KV4 hardware, LongMemEval, and NIAH runs.
4. `results/manifests/run_manifest_wp3_headq.json` — HeadQ runs.
5. `results/manifests/run_manifest_wp3_cachegen.json` — CacheGen runs.
6. `results/manifests/run_manifest_wp3_arkvale.json` — ArkVale runs.
7. `results/manifests/run_manifest_wp3_epicache.json` — EpiCache runs.
8. `results/manifests/run_manifest_wp3_streamingllm_pytorch.json` — StreamingLLM PyTorch runs.
9. `results/manifests/run_manifest_wp3_h2o_pytorch.json` — H2O PyTorch runs.
10. `results/manifests/run_manifest_wp3_turboquant.json` — TurboQuant runs.
11. `results/manifests/run_manifest_wp3_shadowkv.json` — ShadowKV runs.
12. `results/manifests/run_manifest_wp3_infinigen.json` — InfiniGen runs.
13. `results/manifests/run_manifest_wp3_flexgen_kv.json` — FlexGen-KV runs.
14. `results/manifests/dataset_manifest.json` — PG-19, LongMemEval, and NIAH dataset hashes.

All manifests verify against repository files with zero SHA256 discrepancies via GitHub Actions Hub CI (`.github/workflows/hub-ci.yml`).

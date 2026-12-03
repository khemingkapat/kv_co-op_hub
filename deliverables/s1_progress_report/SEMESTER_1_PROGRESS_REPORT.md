**CO-OPTIMIZATION OF KEY-VALUE CACHE MANAGEMENT FOR LARGE LANGUAGE MODEL INFERENCE ON CONSUMER GPUS**

**BY**

**KANTAWICH LIMWILAI**

**KHEM INGKAPAT**

**SIRAWAT SANBOONSONG**

**RUN PRAJUNBAN**


**A PROJECT SUBMITTED IN PARTIAL FULFILLMENT OF THE REQUIREMENTS**

**FOR THE DEGREE OF BACHELOR OF ENGINEERING IN COMPUTER ENGINEERING**

**DEPARTMENT OF COMPUTER ENGINEERING, FACULTY OF ENGINEERING**

**KING MONGKUT'S UNIVERSITY OF TECHNOLOGY THONBURI**

**ACADEMIC YEAR 2026**


**CO-OPTIMIZATION OF KEY-VALUE CACHE MANAGEMENT FOR LARGE LANGUAGE MODEL INFERENCE ON CONSUMER GPUS**

**KANTAWICH LIMWILAI  (66070503406)**

**KHEM INGKAPAT  (66070503408)**

**SIRAWAT SANBOONSONG  (66070503456)**

**RUN PRAJUNBAN  (66070503480)**

**A PROJECT SUBMITTED IN PARTIAL FULFILLMENT OF THE REQUIREMENTS**

**FOR THE DEGREE OF BACHELOR OF ENGINEERING IN COMPUTER ENGINEERING**

**DEPARTMENT OF COMPUTER ENGINEERING, FACULTY OF ENGINEERING**

**KING MONGKUT'S UNIVERSITY OF TECHNOLOGY THONBURI**

**ACADEMIC YEAR 2026**

**Project Committee**


| ................................................................................ | Committee Chairperson |
| --- | --- |
| ................................................................................ | Committee Member |
| ................................................................................ | Project Advisor (Dr. Aye Hninn Khine, Ph.D.) |
| ................................................................................ | Project Co-Advisor (Dr. Boonyarit Changaival, Ph.D.) |

Copyright reserved



| Project Title | Co-Optimization of Key-Value Cache Management for Large Language Model Inference on Consumer GPUs |
| --- | --- |
| Project Code / Credits | CPE401 Senior Project I  (3 Credits) |
| Member(s) | 1. Kantawich Limwilai (66070503406) 2. Khem Ingkapat (66070503408) 3. Sirawat Sanboonsong (66070503456) 4. Run Prajunban (66070503480) |
| Project Advisor | Dr. Aye Hninn Khine, Ph.D. |
| Project Co-Advisor | Dr. Boonyarit Changaival, Ph.D. |
| Program | Bachelor of Engineering (Computer Engineering) |
| Department / Faculty | Department of Computer Engineering, Faculty of Engineering King Mongkut's University of Technology Thonburi (KMUTT) |
| Academic Year | 2026–2027 (B.E. 2568–2569) |

# **Abstract**

Serving long-context large language models (LLMs) on memory-constrained GPUs is increasingly limited by the capacity and bandwidth requirements of the key-value (KV) cache. Existing KV cache optimization techniques employ eviction, quantization, or CPU offloading to alleviate GPU memory pressure. However, reducing GPU memory consumption does not necessarily translate into improved serving efficiency, as these techniques introduce competing costs in generation quality, data movement, and runtime overhead.


In this work, we systematically characterize these trade-offs across three dimensions of KV cache management: structural compression, spatial placement, and temporal scheduling. We evaluate 11 representative KV cache optimization techniques using Qwen3-4B-Instruct on a consumer-grade NVIDIA RTX 4090 GPU, with context lengths ranging from 512 to 32,768 tokens and workloads covering long-context retrieval, conversational memory, and concurrent inference. Our evaluation reveals three key findings. First, eviction-based methods achieve low decoding latency but substantially degrade long-context retrieval accuracy, reducing needle-in-a-haystack accuracy to 10–40%. Second, quantization-based methods better preserve generation quality but incur substantial dequantization overhead in native PyTorch implementations, with decoding latency ranging from 67 to 229 ms per token. Third, CPU offloading can preserve accuracy comparable to full-precision inference but shifts the resource bottleneck to host memory capacity and CPU–GPU data movement, introducing up to 611.5 MB of transfer traffic per generated token.


These findings motivate a three-axis KV cache co-optimization design space that jointly considers cache representation, hierarchical memory placement, and predictive data movement. Based on our empirical characterization, we identify modular optimization strategies and establish quantitative evaluation criteria for their integration into LLM serving runtimes. Our study provides an empirical foundation for developing memory-efficient, accuracy-preserving, and bandwidth-aware long-context LLM serving systems on resource-constrained hardware.

**Keywords:** Key-Value Cache Management, Large Language Model Inference, Consumer GPUs, 3-Axis Co-Optimization, Grouped-Query Attention, Long-Context Memory Adherence, Paged Attention.



## **CONTENTS**


| **Section** | **Page** |
| --- | ---: |
| Abstract | ii |
| Contents | iii |
| List of Tables / List of Figures | iv |
| List of Abbreviations | v |
| CHAPTER 1: INTRODUCTION | **1** |
| 1.1 Background and Motivation | 1 |
| 1.2 Problem Statement | 1 |
| 1.3 Research Questions | 2 |
| 1.4 Research Objectives | 2 |
| 1.5 Project Contributions | 3 |
| 1.6 Scope and Limitations | 3 |
| CHAPTER 2: THEORETICAL BACKGROUND AND RELATED WORK | **4** |
| 2.1 Transformer Architecture and Autoregressive Inference | 4 |
| 2.2 Multi-Head, Multi-Query, and Grouped-Query Attention | 5 |
| 2.3 KV-Cache Memory Capacity and Bandwidth Analysis | 5 |
| 2.4 Existing KV-Cache Optimization Techniques | 6 |
| 2.5 Comparative Analysis of Existing Approaches | 7 |
| 2.6 Research Gap and Design Opportunities | 8 |
| CHAPTER 3: RESEARCH METHODOLOGY AND EXPERIMENTAL WORKFLOW | **9** |
| 3.1 Overall Research Workflow & Two-Tier Governance | 9 |
| 3.2 Hardware and Software Environment | 9 |
| 3.3 Model Selection and Experimental Controls | 10 |
| 3.4 Baseline Hardware Profiling on vLLM (WP-2) | 10 |
| 3.5 Migration to Unified PyTorch Native SDPA Framework | 11 |
| 3.6 Reproduced Baseline Technique Formulations | 12 |
| 3.7 Benchmark Datasets and Workloads | 13 |
| 3.8 Evaluation Metrics | 14 |
| 3.9 Scientific Failure Analysis & Reproducibility | 15 |
| CHAPTER 4: EMPIRICAL CHARACTERIZATION & 3-AXIS TRILEMMA | **16** |
| 4.1 Baseline Hardware Bottleneck & Concurrency Scaling (WP-2) | 16 |
| 4.2 Consolidated 12-Entry Telemetry & LongMemEval Synthesis (WP-3) | 17 |
| 4.3 Long-Context Capability Analysis & Universal Stress Test | 19 |
| 4.4 The 3-Axis Trade-Off Trilemma & Stacking Analysis | 20 |
| CHAPTER 5: PROPOSED 3-AXIS CO-OPTIMIZATION FRAMEWORK (WP-4) | **21** |
| 5.1 Design Motivation & Engine-Agnostic Philosophy | 21 |
| 5.2 Shared 3-Axis Architecture Scheme | 22 |
| 5.3 Modular Candidate Variants | 23 |
| CHAPTER 6: SYSTEM EVALUATION PLAN (SEMESTER 2) | **24** |
| 6.1 Candidate Selection & Runtime Integration Verification (WP-4 / WP-6) | 24 |
| 6.2 Multi-Session Serving & Long-Context Stress Evaluation (WP-7) | 24 |
| 6.3 Ablation Studies & Cross-Model Validation (WP-8) | 25 |
| CHAPTER 7: PROJECT PROGRESS AND FUTURE WORK | **26** |
| 7.1 Objective Achievement & Semester 1 Completion Status | 26 |
| 7.2 Semester 2 Roadmap & Work Breakdown Structure | 27 |
| 7.3 Master Project Gantt Chart | 29 |
| 7.4 Team Responsibilities | 30 |
| 7.5 Risks and Mitigation Strategies | 31 |
| REFERENCES | **32** |
| APPENDIX A: Detailed Per-Technique Evaluation Results (11 Methods) | **34** |
| APPENDIX B: LongMemEval 150-Question Sample Breakdown | **46** |
| APPENDIX C: Full Slurm Hardware Metric Sweeps (512–32,768 Tokens) | **46** |
| APPENDIX D: Provenance Manifest Directory and Checksums | **46** |


## **LIST OF TABLES**


| **Table** | **Page** |
| --- | ---: |
| Table 1.1: Theoretical BF16 Model Weight and KV-Cache Memory Footprint Scaling Matrix. | 1 |
| Table 2.1: Architectural Specifications and Self-Calculated KV Cache Rates of Open-Weight LLMs (dimensions from HuggingFace config.json \[Qwen Team, 2025; Grattafiori et al., 2024; Jiang et al., 2023\]; KV rates computed via Eq. (1.1) \[NVIDIA Corp., 2023\]; only Qwen3-4B-Instruct was run in S1). | 5 |
| Table 2.2: Systematic Comparative Survey of 11 Published Single-Axis KV-Cache Optimization Techniques. | 7 |
| Table 3.1: Hardware Budget, Memory Allocation Caps, and Cluster Node Configurations. | 9 |
| Table 3.2: Controlled Model Suite with Exact HuggingFace Commit SHAs and GQA Specifications. | 10 |
| Table 3.3: Mathematical Formulations, Codec Rules, and Placement Policies for the 11 WP-3 Techniques. | 12 |
| Table 3.4: Categorization of the 5 Core Memory Capabilities within LongMemEval. | 13 |
| Table 4.1: Master 12-Entry Telemetry & LongMemEval 150-Question Benchmark Synthesis Matrix. | 17 |
| Table 4.2: 5-Capability LongMemEval Semantic Accuracy and Regression Breakdown across 150 Questions. | 19 |
| Table 4.3: Empirical Pattern of Single-Axis vs. Multi-Axis Stacking in WP-3 (Qwen3-4B-Instruct-2507, 16.0 GiB Cap). | 20 |
| Table 7.1: Objective-to-Deliverable Achievement Summary. | 26 |
| Table 7.2: Semester 1 Work Package Completion and Artifact Verification Summary. | 26 |
| Table 7.3: Comprehensive Work Breakdown Structure (WBS) across Semester 1 and Semester 2 (WP-1 to WP-9). | 27 |
| Table 7.4: Immediate Action Plan and Semester 2 Transition Roadmap. | 28 |
| Table 7.5: Team Workload Allocation, Core Responsibilities, and Technical Ownership Matrix. | 30 |
| Table 7.6: Risk Assessment, Technical Failure Modes, and Defensive Mitigation Strategies. | 31 |

## **LIST OF FIGURES**


| **Figure** | **Page** |
| --- | ---: |
| Figure 2.1: The Transformer Model Architecture (Vaswani et al., 2017). | 4 |
| Figure 2.2: The 3-Axis Trade-Off Space: Structural Compression, Spatial Placement, and Temporal Scheduling. | 6 |
| Figure 3.1: Evaluation Harness Architecture (Primary PyTorch Native SDPA Diagnostic Engine vs. Supplementary vLLM Profiler). | 11 |
| Figure 3.2: Causal Attribution Decision Tree for Post-Hoc Scientific Error Diagnostics. | 15 |
| Figure 4.1: VRAM Scaling Cliff and Multi-User Concurrency Saturation Curves on 16.0 GiB GPU (WP-2). | 16 |
| Figure 4.2: Latency-Throughput Roofline and PCIe Bus Saturation under Scaling Batch Sizes (WP-2). | 16 |
| Figure 4.3: WP-3 Pareto Frontier: Peak Allocated VRAM vs. Macro LongMemEval Pass Rate at 32K Context. | 18 |
| Figure 4.4: 32K Decode Latency (TPOT Mean) Overview across All 11 Candidate Techniques. | 18 |
| Figure 5.1: Modular 3-Axis WP-4 Candidate Framework Sharing a Common Hot Tier and Runtime-Agnostic Execution Interface. | 22 |
| Figure 7.1: Master Project Gantt Chart (WP-1 through WP-9 across Semesters 1 and 2). | 29 |
| Figure A.1: H2O Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 34 |
| Figure A.2: SnapKV Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 35 |
| Figure A.3: StreamingLLM Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 36 |
| Figure A.4: PyramidKV Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 37 |
| Figure A.5: DuoAttention Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 38 |
| Figure A.6: KIVI-2bit Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 39 |
| Figure A.7: KVQuant Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 40 |
| Figure A.8: TurboQuant Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 41 |
| Figure A.9: HeadQ Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 42 |
| Figure A.10: FlexGen-Offload Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 43 |
| Figure A.11: ShadowKV-Offload Per-Technique Diagnostic Telemetry and LongMemEval Breakdown. | 44 |


## **LIST OF ABBREVIATIONS**


| **Abbreviation** | **Definition** | **Abbreviation** | **Definition** |
| :---: | :---: | :---: | :---: |
| AABB | Axis-Aligned Bounding Box | NIAH | Needle-In-A-Haystack |
| BF16 | Brain Floating Point (16-bit) | NVLink | Nvidia High-Speed Interconnect Protocol |
| CUDA | Compute Unified Device Architecture | OOM | Out-of-Memory |
| DRAM | Dynamic Random-Access Memory | PCIe | Peripheral Component Interconnect Express |
| FIFO | First-In, First-Out | PPL | Perplexity |
| FLOP | Floating-Point Operation | QJL | Quantized Johnson-Lindenstrauss (Transform) |
| FWHT | Fast Walsh-Hadamard Transform | RAG | Retrieval-Augmented Generation |
| GQA | Grouped-Query Attention | RoPE | Rotary Position Embedding |
| HBM | High Bandwidth Memory | RSS | Resident Set Size |
| HF | Hugging Face | SDPA | Scaled Dot-Product Attention |
| INT4 / INT8 | 4-bit / 8-bit Integer Quantization | SME | Small and Medium-sized Enterprises |
| KL | Kullback-Leibler (Divergence) | SVD | Singular Value Decomposition |
| KMUTT | King Mongkut's University of Technology Thonburi | SWA | Sliding Window Attention |
| KV | Key-Value (Cache) | TPOT | Time Per Output Token |
| LLM | Large Language Model | TTFT | Time To First Token |
| LRU | Least Recently Used | VRAM | Video Random-Access Memory |
| MHA | Multi-Head Attention | WBS | Work Breakdown Structure |
| MQA | Multi-Query Attention | WP | Work Package |

## **CHAPTER 1: INTRODUCTION**

### **1.1 Background and Motivation**

Autoregressive Large Language Models (LLMs)—spanning foundational architectures such as Llama, Qwen, Mistral, and Gemma—have established unprecedented capabilities across technical problem-solving, multi-turn dialogue, codebase reasoning, and long-document analysis. To deliver contextual utility in production, these systems rely upon prompt context windows scaling from 8K to 32K, 64K, and 128K tokens. However, democratizing these capabilities on local consumer GPUs (e.g., NVIDIA GeForce RTX 4090 with 24 GB VRAM, capped at 16.0 GiB under containerized shared cluster environments) remains severely impeded by an acute, fundamental physical bottleneck: the **Key-Value (KV) Cache Memory Wall**.

In standard autoregressive generation, self-attention requires projecting every input and generated token into Query (Q), Key (K), and Value (V) tensors. To avoid recomputing past key and value projections at every generation step, inference engines cache the past K and V activation states in high-speed GPU Video RAM (VRAM). While the initial prompt processing (the prefill phase) is highly parallelized and compute-bound (saturating GPU tensor cores), subsequent autoregressive generation (the decode phase) proceeds strictly token-by-token. In this phase, arithmetic intensity collapses to less than 1.0 FLOP/byte, rendering execution strictly **memory-bandwidth bound**.

#### **The Linear KV-Cache Memory Wall (O(S\_context × N))**

For a transformer model operating under 16-bit precision (BF16 or FP16), the memory consumed by the KV cache scales linearly with context length S\_context and the number of concurrent generation sessions N (following the standard formulation in NVIDIA's Inference Optimization guide, NVIDIA Corp., 2023):

*Memory\_KV = 2 × L × H\_KV × D × sizeof(dtype) × S\_context × N          (1.1)*

where L denotes the number of transformer layers, H\_KV represents the number of Key-Value attention heads, D is the per-head hidden dimension (D = H\_dim / H\_Q), and sizeof(dtype) = 2 bytes for BF16.

To anchor this constraint to representative consumer workloads, we evaluate Qwen/Qwen3-4B-Instruct-2507, a modern, highly optimized open-weight dense architecture featuring L=36 layers, H\_Q=32 query heads, H\_KV=8 key-value heads (Grouped-Query Attention), and D=128. Its static model weights in BF16 occupy 8.06 GB (7,688 MiB). The KV cache memory accumulation rate is exactly:

*KV Rate = 2 × 36 × 8 × 128 × 2 = 147,456 bytes/token = 144.0 KiB/token          (1.2)*

As detailed in Table 1.1, while a short context (2K tokens) incurs an unassuming 288 MB of KV cache, scaling to 32K tokens requires 4.50 GB (4,608 MiB) of KV cache for a **single** user session. When deploying an on-premise inference gateway for an SME, laboratory, or development team serving N=10 concurrent streams at 32K context, the KV cache alone demands **45.0 GB of VRAM**. Added to static weights, this requires over 53 GB of VRAM, triggering catastrophic, immediate CUDA Out-of-Memory (OOM) aborts on any consumer hardware.


**Table 1.1: Theoretical BF16 Model Weight and KV-Cache Memory Footprint Scaling Matrix.**

*(Calculated via Eq. (1.1) \[**NVIDIA Corp., 2023**\] from official HuggingFace config.json parameters \[Qwen Team, 2025; Grattafiori et al., 2024\]. Static BF16 weights ≈ params × 2 bytes: 4B = 8.06 GB, 1.7B = 3.48 GB, 8B = 16.04 GB. Qwen3-1.7B and Llama-3.1-8B rows are analytical projections, not measured runs.)*


| **Model Architecture** | **Params / Dtype** | **KV Rate (KiB/tok)** | **1 Session @ 2K** | **1 Session @ 8K** | **1 Session @ 32K** | **5 Sessions @ 32K** | **10 Sessions @ 32K** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B (L=28, H\_KV=8, D=128) | 1.7B / BF16 | 112.0 | 0.22 GB | 0.88 GB | 3.50 GB | 17.50 GB (OOM 8/16G) | 35.00 GB (OOM 8/16G) |
| Qwen3-4B-Instruct-2507 (L=36, H\_KV=8, D=128) | 4.0B / BF16 | 144.0 | 0.28 GB | 1.13 GB | 4.50 GB | 22.50 GB (OOM 16G) | 45.00 GB (OOM 16G) |
| Llama-3.1-8B (L=32, H\_KV=8, D=128) | 8.0B / BF16 | 128.0 | 0.25 GB | 1.00 GB | 4.00 GB | 20.00 GB (OOM 16G) | 40.00 GB (OOM 16G) |

### **1.2 Problem Statement**

#### **The Bandwidth Wall & The Failure of Isolated Mitigations**

To prevent OOM, researchers have proposed numerous single-axis optimizations. However, as demonstrated by our empirical investigations in Semester 1, isolated techniques fail under the strict latency and accuracy demands of consumer hardware:

1. **The Structural Eviction Trap (Amnesia):** Methods like StreamingLLM (Xiao et al., 2024), H2O (Zhang et al., 2023), and EpiCache (Kim et al., 2026) bound VRAM by discarding tokens based on recency or accumulated attention. However, when evaluated across realistic conversational workloads requiring multi-session reasoning, factual retention collapses. Evicting intermediate tokens reduces memory but permanently destroys non-local needle retrieval (4K NIAH accuracy drops to 40% in StreamingLLM and 0% in EpiCache).

2. **The Structural Quantization Trap (Kernel & Software Divergence):** Compressing K and V tensors to low-bit integers (e.g., INT4 in QServe, 2-bit in HeadQ, or Lloyd-Max in TurboQuant) preserves token presence. However, in consumer PyTorch environments lacking fused sub-byte GEMM kernels, dequantizing full sequences back to BF16 prior to attention calculation inflates decode latency (67.32 ms/tok in QServe KV4 vs. 29.17 ms/tok in baseline; 228.57 ms/tok in TurboQuant), while 2-bit Keys (HeadQ) severely degrade multi-turn attention routing (42.7% LongMemEval overall; 0.0% on cross_session_reasoning).

3. **The Spatial Offloading Trap (PCIe Bandwidth Thrashing):** Offloading KV pages to CPU host DRAM (FlexGen-KV, ArkVale) expands physical capacity. However, the host-to-device PCIe bus (Gen4 x16 theoretical peak: 31.5 GB/s, empirical: ≈ 22 GB/s) is over an order of magnitude slower than on-chip GPU VRAM bandwidth (RTX 4090: 1,008 GB/s). Streaming full sequence caches across PCIe on every generation step consumes > 1,600 MB/token, creating severe compute stall bubbles (229.6 ms/tok TPOT).

4. **The Host RAM & PCIe Wall on Uncompressed CPU Pools:** Selective offloading engines (InfiniGen, ShadowKV, ArkVale) preserve near-lossless accuracy (64.7%–66.7%) and fit within 16 GiB VRAM (9.28–9.66 GiB Peak Alloc), yet uncompressed BF16 CPU backing pools inflate 32K host DRAM RSS to 11.2–20.2 GiB—overflowing 16 GiB consumer system RAM—and incur 54.8–150.0 ms/tok decode latency over PCIe.

#### **The Co-Optimization Opportunity**

These empirical realities reveal that **no single optimization axis can conquer the KV-cache bottleneck alone**. Structural compression is required to shrink the data payload, spatial tiering is necessary to expand capacity into inexpensive host RAM, and temporal scheduling is critical to overlap transfers and hide PCIe latency. Therefore, a unified, cross-layer framework that **co-optimizes** structural format, spatial placement, and temporal data movement represents the vital, unaddressed research gap.

### **1.3 Research Questions**

To resolve this co-optimization gap, this Senior Project investigates three fundamental research questions:

- **RQ1 (Bottleneck Characterization):** *Where do memory capacity ceilings, tail latency spikes (P95/P99), and PCIe transfer bottlenecks manifest when serving unmodified long-context LLMs across varying concurrency levels on 8–16 GB consumer GPUs?*
- **RQ2 (Single-Axis Failure Attribution):** *How do isolated structural, spatial, and temporal KV-cache techniques trade VRAM savings and decode speed against logit fidelity and macro conversational memory adherence?*
- **RQ3 (3-Axis Co-Optimization):** *Can a unified co-optimization engine—jointly coordinating hot-window preservation, sub-byte group quantization, paged CPU host storage, and predictive lookahead prefetching—achieve Pareto dominance over isolated baselines without incurring prohibitive CPU or PCIe transfer overhead?*

### **1.4 Research Objectives**

In direct alignment with these research questions, the project defines three primary engineering and scientific objectives:

1. **Obj 1 — Comprehensive Bottleneck Profiling (WP-1, WP-2):** Empirically profile the VRAM OOM cliff, Time-to-First-Token (TTFT), Time-Per-Output-Token (TPOT) tail latency, host DRAM RSS drift, and PCIe bus transfer saturation on a 16 GiB-capped consumer GPU (RTX 4090) using production-grade vLLM and PyTorch backends across contexts scaling from 512 to 32,768 tokens and concurrency up to 15 streams.

2. **Obj 2 — Systematic Candidate Benchmarking & White-Box Synthesis (WP-3, WP-4):** Reproduce and benchmark 11 representative single-axis KV-cache optimization techniques under a standardized, white-box PyTorch Native SDPA harness; establish an empirical taxonomy and diagnostic inspector; and design a modular 3-axis co-optimization policy engine (TriCache-CG) that coordinates structural, spatial, and temporal policies.

3. **Obj 3 — Rigorous End-to-End Evaluation & Reproducible Artifact Release (WP-6, WP-7, WP-8, WP-9):** Implement the co-optimized runtime engine, micro-benchmark its performance against isolated state-of-the-art baselines across consumer hardware tiers, evaluate quality preservation via the Two Primary Quality Pillars (Micro Logit Divergence and Macro LongMemEval), and release fully audited, open-source code and data manifests.

### **1.5 Project Contributions**

This Senior Project delivers four primary contributions across research governance, benchmarking infrastructure, empirical characterization, and system design:

- **Two-Tier Reproducible Research Workflow:** Establishes a strict separation between the scientific coordination hub (`kv_co-op_hub`) and the Slurm-backed execution engine (`kv_bench`), enforcing SHA-pinned HuggingFace models, deterministic 16.0 GiB VRAM caps, and automated provenance manifests.
- **Unified PyTorch Native SDPA Harness & 11-Technique Reproduction:** Provides a standardized, white-box `DynamicCache` and SDPA hook interface (`src/core/technique.py`) that reproduces 11 representative structural, spatial, and temporal KV-cache methods under identical hardware and workload controls.
- **Consolidated Empirical Characterization:** Quantifies the 3-axis trade-off trilemma across 512–32,768 tokens, 150-question LongMemEval conversational memory, and 2D NIAH retrieval, exposing eviction amnesia, un-fused quantization latency, and PCIe/host-RAM saturation.
- **Modular 3-Axis Co-Optimization Framework (WP-4):** Synthesizes empirical findings into a shared hot-tier architecture with four modular candidate variants (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, and SpecCache-Q4) prepared for Semester 2 runtime integration.

### **1.6 Scope and Limitations**

To maintain rigorous scientific focus and ensure high-impact deliverables within the two-semester timeline, the project establishes explicit scope boundaries:

1. **Hardware Scope:**

- **Cluster Tier (Primary Consumer Ceiling):** NVIDIA GeForce RTX 4090 (24 GB physical VRAM) deployed on the KMUTT CPE Slurm cluster, strictly enforcing a process allocator cap of **16.00 GiB** (`--max-vram-gb 16.0` in `benchmark.sbatch`, dynamically capping the 23.52 GiB physical RTX 4090 at fraction ≈ 0.680) to emulate high-end consumer workstation constraints.

2. **Model Scope:**

- Evaluated models are strictly pinned to exact HuggingFace revision commit SHAs to guarantee mathematical reproducibility.
- **Primary Evaluated Architecture:** `Qwen/Qwen3-4B-Instruct-2507` (Revision `cdbee75f`, 36 layers, 8 KV heads, 32 Q heads, D=128, Pure Dense GQA, BF16 unmodified weights).
- **Architectural Control Rule:** Base model weights remain unmodified in BF16 precision. The project explicitly excludes arbitrary pre-quantized weight formats (e.g., AWQ, GGUF) to isolate the causal impacts of KV-cache management.

3. **Software & Infrastructure Scope:**

- Dual-backend implementation: (a) **vLLM (v0.6.3+)** for production PagedAttention concurrency profiling; (b) **PyTorch Native SDPA (v2.6.0, CUDA 12.2/12.4)** for white-box KV-cache cache-class prototyping, layer-wise retention inspection, and logit divergence tracking.

4. **Evaluation Scope:**

- Quality preservation is governed strictly by the **Two Primary Quality Pillars**:
  - *Pillar 1 (Micro-Level Logit Divergence):* Mean KL Divergence, P99 KL Divergence, and Top-1 Token Agreement relative to uncompressed BF16 baseline references over 32K PG-19 sequences.
  - *Pillar 2 (Macro-Level Conversational Adherence):* Task accuracy and macro F1 across 150 length-quantile-sampled queries from LongMemEval, evaluated via an offline semantic LLM judge (`semantic-grade-v2`).
- *Auxiliary Diagnostic:* 2D Needle-In-A-Haystack (NIAH) exact-match retrieval across 10 depth bins (0.0–0.9) at 2K and 4K contexts. Perplexity (ΔPPL) is demoted to an opt-in supplementary metric.

## **CHAPTER 2: THEORETICAL BACKGROUND AND RELATED WORK**

### **2.1 Transformer Architecture and Autoregressive Inference**

The self-attention mechanism, introduced in the seminal Transformer architecture by Vaswani et al. (2017) (Figure 2.1), serves as the foundational backbone of modern generative language modeling. Given an input sequence of hidden representations X ∈ R^(S × D\_model), multi-head attention computes context-aware representations by projecting tokens into Queries (Q), Keys (K), and Values (V):

*Q = XW\_Q,   K = XW\_K,   V = XW\_V          (2.1)*

*Attention(Q, K, V) = Softmax(QK^T / √D)V          (2.2)*

During autoregressive generation, tokens are emitted sequentially. To generate token t+1, the model requires attention over all previous tokens 1, …, t. Recomputing K\_{1:t} and V\_{1:t} from raw activations at every step would require O(S²) projections, rendering long-sequence inference computationally intractable. The standard engineering solution—the **Key-Value (KV) Cache**—retains previously computed key and value states in GPU memory, appending only the newly projected key k\_t and value v\_t at step t.


**Figure 2.1: The Transformer Model Architecture (Vaswani et al., 2017).**

While effective for short sequences, this mechanism transforms memory scaling from static to dynamic. In multi-turn chat assistants, codebase generation, and multi-document synthesis, context lengths routinely reach 32,768 tokens and beyond, causing the KV cache to outgrow static model weights.

#### **Autoregressive Decoding vs. Prefill Dynamics:**

Inference operates across two fundamentally distinct operational regimes:

1. **Prefill Phase (Prompt Processing):** The entire input prompt of length S\_prompt is processed simultaneously in a single forward pass. Matrix multiplications (QK^T and AV) exhibit high batch dimensions, achieving high arithmetic intensity and saturating GPU Tensor Cores (> 100 TFLOPS).

2. **Decode Phase (Token Generation):** At each decoding step, the Query tensor possesses a sequence dimension of exactly **one** (q\_len = 1). To generate a single token, the GPU must load the entire accumulated history of Keys and Values (K\_{1:t}, V\_{1:t}) from high-bandwidth memory (HBM/VRAM) into on-chip registers.

### **2.2 Multi-Head, Multi-Query, and Grouped-Query Attention**

Early transformer architectures utilized Multi-Head Attention (MHA), where the number of KV heads equaled query heads (H\_KV = H\_Q). To alleviate memory pressure, Shazeer (2019) proposed Multi-Query Attention (MQA, H\_KV = 1), which drastically shrunk cache size but degraded expressivity. Ainslie et al. (2023) standardized **Grouped-Query Attention (GQA)**, partitioning query heads into H\_KV groups, each sharing a single key-value head (H\_Q / H\_KV = G).

As shown in Table 2.1, contemporary open-weight LLMs uniformly adopt GQA. For Qwen3-4B, GQA compresses the KV cache by 4× relative to MHA. However, this architectural feature introduces a critical systems implication: **auxiliary indexing structures must scale with H\_KV, not H\_Q**. In datacenter models (H\_KV=8, D=128, total KV dim = 1,024), adding low-rank projection proxies or landmark digests can easily inflate memory if the structures do not compress below the native 8-head footprint.

**Table 2.1: Architectural Specifications and Self-Calculated KV Cache Rates of Open-Weight LLMs (dimensions from HuggingFace config.json \[Qwen Team, 2025; Grattafiori et al., 2024; Jiang et al., 2023\]; KV rates computed via Eq. (1.1) \[NVIDIA Corp., 2023\]; only Qwen3-4B-Instruct was run in S1).**


| **Model** | **Layers (L)** | **H\_Q** | **H\_KV** | **Head Dim (D)** | **GQA Ratio (G)** | **KV Rate (KiB/tok)** | **Net KV @ 32K** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | 28 | 16 | 8 | 128 | 2 | 112.0 | 3.50 GB |
| Qwen3-4B-Instruct | 36 | 32 | 8 | 128 | 4 | 144.0 | 4.50 GB |
| Llama-3.1-8B | 32 | 32 | 8 | 128 | 4 | 128.0 | 4.00 GB |
| Mistral-7B-v0.3 | 32 | 32 | 8 | 128 | 4 | 128.0 | 4.00 GB |

### **2.3 KV-Cache Memory Capacity and Bandwidth Analysis**

#### **Memory-Bandwidth Bound & Arithmetic Intensity:**

Arithmetic intensity is defined as the ratio of floating-point operations performed to bytes of data transferred from memory:

*I = FLOPs / (Bytes Transferred)          (2.3)*

For a single decode step with q\_len = 1, the attention operation computes an inner product between the single query vector q\_t ∈ R^(1 × D) and all cached key vectors K ∈ R^(S × D), followed by a weighted sum over value vectors V ∈ R^(S × D). The total computational work across L layers and H\_Q heads is:

*Work\_FLOPs ≈ 4 × L × H\_Q × D × S          (2.4)*

Meanwhile, the data that must be transferred from GPU memory across all layers and H\_KV heads is:

*Data\_Bytes ≈ 2 × L × H\_KV × D × sizeof(dtype) × S          (2.5)*

For a Grouped-Query Attention architecture with group ratio G = H\_Q / H\_KV = 4 and sizeof(dtype) = 2 bytes (BF16), the operational arithmetic intensity is:

*I\_decode = (4 × L × (G · H\_KV) × D × S) / (2 × L × H\_KV × D × 2 × S) = (4 · G) / 4 = G = 4 FLOPs/byte          (2.6)*

On an NVIDIA RTX 4090 (Theoretical peak: 82.6 TFLOPS FP16/BF16 dense compute, 1,008 GB/s memory bandwidth), the hardware roofline knee occurs at:

*I\_knee = (82.6 × 10^12 FLOP/s) / (1.008 × 10^12 Byte/s) ≈ 81.9 FLOPs/byte          (2.7)*

Because I\_decode = 4 ≪ 81.9 FLOPs/byte, decode execution resides deeply within the **memory-bandwidth bound regime**. The GPU compute cores spend the vast majority of execution time idling while waiting for KV tensors to traverse the memory bus. Consequently, Time-Per-Output-Token (TPOT) is directly proportional to the total bytes read from the KV cache:

*TPOT ∝ (Total Bytes of KV Cache) / (Memory Bandwidth)          (2.8)*

### **2.4 Existing KV-Cache Optimization Techniques**

Prior literature addresses the KV-cache bottleneck along three orthogonal optimization axes, as conceptualized in Figure 2.2.


**Figure 2.2: The 3-Axis Trade-Off Space: Structural Compression, Spatial Placement, and Temporal Scheduling.**

#### **Structural Axis — Token Eviction vs. Precision Quantization:**

- **Token Eviction (Sparsity):** Exploits attention sparsity by retaining only high-impact tokens. Xiao et al. (2024) demonstrated that initial tokens act as "attention sinks" absorbing massive attention scores regardless of semantic relevance. Retaining 4 sink tokens alongside a local sliding window (StreamingLLM) bounds memory to O(1). Zhang et al. (2023) augmented this in H2O by dynamically tracking cumulative attention scores to retain "heavy hitters." However, both approaches suffer from intrinsic amnesia: discarded tokens cannot be recovered when conversational turns query past details.
- **Precision Quantization:** Shrinks representation bitwidth rather than discarding tokens. Because key activations exhibit severe channel-wise outlier magnitudes that distort standard uniform quantization, Lin et al. (2024) introduced SmoothAttention in QServe, mathematically scaling outlier channels into Queries prior to symmetric 4-bit quantization. TurboQuant (D'Alberto, 2026) employs randomized Walsh-Hadamard rotations to disperse outliers without offline calibration, while HeadQ (Ruiz Williams, 2026) compresses keys to 2 bits using PCA residual side-codes.

#### **Spatial Axis — Hierarchical Memory Tiering & CPU Swapping:**

Sheng et al. (2023) established FlexGen, formalizing linear programming models to tier activations, weights, and KV caches across GPU VRAM, CPU host DRAM, and NVMe SSDs. While effective for bulk offline throughput, applying spatial swapping to interactive single-user decoding incurs crippling PCIe latency penalties unless data transfer volumes are strictly minimized via selective retrieval (e.g., ArkVale \[Chen et al., 2024\], ShadowKV \[Sun et al., 2025\], and InfiniGen \[Lee et al., 2024\]).

#### **Temporal Axis — Asynchronous Prefetching & Prefix Reuse:**

InfiniGen predicts KV block utility one layer ahead, issuing asynchronous PCIe transfers to overlap copy operations with layer computation. ShadowKV maintains compact SVD-compressed key representations on the GPU to evaluate chunk relevance online, fetching only the top-k most relevant value chunks from CPU RAM.

### **2.5 Comparative Analysis of Existing Approaches**

Table 2.2 provides a systematic literature comparison of the 11 candidate techniques across their primary optimization axes and reported architectural trade-offs (empirically benchmarked under our unified consumer-GPU harness in Chapter 4).

**Table 2.2: Systematic Comparative Survey of 11 Published Single-Axis KV-Cache Optimization Techniques.**


| **Technique** | **Primary Axis** | **Core Algorithmic Mechanism** | **Target Compression** | **Primary Systems Bottleneck / Trade-off** |
| :---: | :---: | :---: | :---: | :---: |
| StreamingLLM (Xiao et al., 2024) | STRUCTURAL | 4 Attention Sinks + FIFO sliding window (e.g., 2,048 tokens). | O(1) memory | Permanent deletion of intermediate tokens; risk of unrecoverable factual amnesia on distant context. |
| H2O (Zhang et al., 2023) | STRUCTURAL | Cumulative attention score tracking; greedy eviction of non-heavy hitters. | 2× –4× VRAM | Per-step attention sorting overhead; factual amnesia in multi-session tasks. |
| EpiCache (Kim et al., 2026) | STRUCTURAL | Semantic episode clustering; layer-sensitivity token budget allocation. | 3× –4× VRAM | Key-L2 eviction without local window causes catastrophic retrieval failure. |
| QServe KV4 (Lin et al., 2024) | STRUCTURAL | SmoothAttention outlier migration to Queries + group-wise INT4 K/V. | 4× KV memory | Requires fused sub-byte dequantization kernels to avoid runtime overhead; 4-bit floor. |
| HeadQ (Ruiz Williams, 2026) | STRUCTURAL | Asymmetric 2-bit Keys with PCA residual side-code + 4-bit Values. | 4.9× KV memory | Aggressive 2-bit key compression relies heavily on offline calibration accuracy. |
| TurboQuant (D'Alberto, 2026) | STRUCTURAL | Fast Walsh-Hadamard outlier rotation + Lloyd-Max 3/4-bit + QJL sketch. | 3.66× KV memory | Randomized Hadamard transform adds compute overhead without fused GPU kernels. |
| CacheGen (Liu et al., 2024) | STRUCTURAL | Anchor-delta post-RoPE encoding + layer-tiered bit allocation (8/4/2-bit). | 3× –4× VRAM | Bitstream entropy coding and CPU decompression can bottleneck decode latency. |
| FlexGen-KV (Sheng et al., 2023) | SPATIAL | Block-based CPU DRAM offloading with group-wise 4-bit quantization. | CPU DRAM capacity | Bulk CPU-to-GPU streaming transfers saturate consumer PCIe bandwidth. |
| ArkVale (Chen et al., 2024) | SPATIAL | Paged CPU DRAM storage with GPU Axis-Aligned Bounding Box (AABB) recall. | Bound GPU pages | Page-level recall accuracy depends on bounding-box tightness and PCIe bandwidth. |
| ShadowKV (Sun et al., 2025) | SPATIAL | Low-rank SVD Keys on GPU; full Values on CPU; top-k chunk recall. | Bound GPU Values | Uncompressed CPU Value storage strains host RAM; SVD prefill cost. |
| InfiniGen (Lee et al., 2024) | TEMPORAL | Layer-ahead speculative prefetching from CPU via low-rank key proxies. | Hide PCIe latency | Speculative prefetch accuracy and PCIe transfer volume bound decode speedup. |

### **2.6 Research Gap and Design Opportunities**

Our review of published literature exposes three fundamental systemic limitations:

1. **The Datacenter Bias:** Coupled offloading systems such as InfiniGen (Lee et al., 2024), ShadowKV (Sun et al., 2025), and ArkVale (Chen et al., 2024) are designed around datacenter servers equipped with PCIe Gen5, NVLink, or high-throughput host memory channels. On single consumer GPUs (e.g., PCIe Gen4 x16 and 16 GiB VRAM/RAM ceilings), uncompressed CPU Value pools and per-step host transfers saturate the bus.

2. **The Layer-Retention Disconnect:** Token-eviction methods such as H2O (Zhang et al., 2023) and StreamingLLM (Xiao et al., 2024) apply uniform or heuristic per-step dropping over opaque cache tensors, whereas layer-sensitive methods like EpiCache (Kim et al., 2026) and CacheGen (Liu et al., 2024) show that shallow, middle, and deep layers exhibit sharply different compression tolerances.

3. **The Co-Optimization Gap:** As highlighted in recent KV-cache surveys — including Awesome-KV-Cache-Management (Li et al., 2024) and system-aware serving taxonomies (Jiang et al., 2026) — existing systems optimize either token-level representation (quantization/eviction) or spatial/temporal placement in isolation. Survey analyses explicitly recommend joint multi-axis co-optimization (coordinating compressed GPU/CPU states and scheduling under a shared memory budget) rather than isolated single-axis fixes.

#### **3-Axis Co-Design Rationale:**

To bridge this gap, our design rationale combines the complementary strengths of the three axes:

- **Structural:** Candidate options include keeping an initial attention sink and local window at higher precision while compressing the remaining tokens (for example to 4-bit); the exact scheme will be chosen after the Semester 2 WP-6 evaluation.
- **Spatial:** Expand effective context capacity by placing dormant or cold KV tiers in host CPU DRAM rather than exhausting limited GPU VRAM.
- **Temporal:** Use lightweight metadata/routing (e.g., page summaries or episode/block selectors) to fetch only relevant context asynchronously ahead of attention computation, hiding PCIe transfer latency.

## **CHAPTER 3: RESEARCH METHODOLOGY AND EXPERIMENTAL WORKFLOW**

### **3.1 Overall Research Workflow & Two-Tier Governance**

To keep experimental execution decoupled from curated academic artifacts, the project separates responsibilities across two repositories: `khemingkapat/kv_co-op_hub` (storing pinned specs, dataset/run SHA256 manifests, literature reviews, and deliverables) and `khemingkapat/kv_bench` (housing the PyTorch/vLLM benchmark runners, cache wrappers, and Slurm scripts).

Methodologically, our Semester 1 investigation progresses through five sequential stages: (1) formalizing theoretical memory-bandwidth bounds and the 3-axis taxonomy from literature (Chapter 2); (2) establishing production baseline bottlenecks and multi-user concurrency limits on vLLM (WP-2, Section 3.4); (3) pivoting to a unified PyTorch Native SDPA diagnostic harness to enable white-box cache and attention hook inspection (Section 3.5); (4) reproducing and benchmarking 11 representative single-axis techniques across standardized long-context workloads (Sections 3.6–3.9); and (5) synthesizing empirical findings into a modular 3-axis co-optimization framework (WP-4, Chapter 5).

### **3.2 Hardware and Software Environment**

Experiments strictly adhere to consumer hardware ceilings, as formalized in Table 3.1.

**Table 3.1: Hardware Budget, Memory Allocation Caps, and Cluster Node Configurations.**


| **Hardware Tier** | **GPU Model** | **Physical VRAM** | **Allocator Cap** | **PCIe Bandwidth** | **CUDA / Driver** | **Target Role** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cluster Tier | NVIDIA RTX 4090 | 24.0 GB | 16.00 GiB (`--max-vram-gb 16.0`) | Gen4 x16 (31.5 GB/s) | CUDA 12.2 / 535.x | High-end workstation / SME Gateway (WP-1–WP-4) |

To guarantee industrial reproducibility, the project utilizes standard deep learning and systems infrastructures:

- **Core Languages:** Python 3.11/3.12, C++17/CUDA 12.2+, and PyTorch 2.6.0.
- **Serving Engines:** vLLM v0.6.3+ (leveraging PagedAttention kernels for production baseline profiling).
- **Evaluation Toolchains:** HuggingFace Transformers (v4.49.0+), Accelerated PyTorch Native SDPA (`torch.nn.functional.scaled_dot_product_attention`), and OpenAI Eval formatting.
- **Cluster & Environment Management:** CPE Slurm Workload Manager on KMUTT GPU compute nodes (`gpu01`–`gpu06`), containerized with deterministic CUDA memory allocators.
- **Data Provenance:** Git-backed manifest governance (`run_manifest_*.json`) with automated SHA256 integrity verification.

### **3.3 Model Selection and Experimental Controls**

Models are pinned to HuggingFace revision commit hashes (Table 3.2). Only `Qwen/Qwen3-4B-Instruct-2507` was empirically executed in Semester 1; the `Qwen3-1.7B` and `Llama-3.1-8B` rows list HuggingFace `config.json` parameters and self-calculated KV rates (Eq. 1.1) as analytical references only.

We standardize Semester 1 empirical benchmarking on `Qwen/Qwen3-4B-Instruct-2507` for three methodological reasons: (1) **Pure Dense GQA Alignment:** Unlike newer hybrid linear-attention or sliding-window architectures that suppress KV growth structurally, all 36 layers of Qwen3-4B-Instruct-2507 employ standard global Grouped-Query Attention (`H_Q=32`, `H_KV=8`, `D=128`, 144.0 KiB/token), matching the uniform dense transformer assumptions used across all 11 surveyed KV-cache optimization papers and exposing the unmodified KV-cache memory wall cleanly; (2) **Consumer 16.0 GiB Headroom:** In unmodified BF16, static weights occupy ~8.06 GB, leaving ~7.94 GB of dedicated VRAM headroom under the 16.0 GiB cap—enough to execute a full 32,768-token uncompressed baseline (within its 262,144-token native context window) while still triggering multi-session OOM cliffs (`N >= 2`) that necessitate co-optimization; and (3) **Controlled Causal Isolation:** Fixing a single dense model across all 11 reproduced methods eliminates cross-model variance during S1 white-box characterization, deferring cross-model validation (`Qwen3-1.7B` and `Llama-3.1-8B`) to WP-8 in Semester 2.

**Table 3.2: Controlled Model Suite with Exact HuggingFace Commit SHAs and GQA Specifications.**


| **Family** | **Model Identifier** | **HuggingFace Commit SHA** | **Layers (L)** | **H\_Q** | **H\_KV** | **Head Dim (D)** | **KV Rate** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3 (Primary) | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | 36 | 32 | 8 | 128 | 144.0 KiB/tok |
| Qwen3 (Computed Only — Not Run in S1) | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 28 | 16 | 8 | 128 | 112.0 KiB/tok |
| Llama-3.1 (S2 Target — Computed Only, Not Run in S1) | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a800d59418eeb3d31b0138c22d184b` | 32 | 32 | 8 | 128 | 128.0 KiB/tok |

### **3.4 Baseline Hardware Profiling on vLLM (WP-2)**

The production vLLM engine is utilized in WP-2 to establish industry-standard baselines under optimized PagedAttention memory management. It benchmarks memory fragmentation, TTFT, TPOT, and serving throughput under scaling concurrent user streams (N=1–15).

All WP-3 sweeps run at batch size B = 1 for two reasons: under the 16.00 GiB cap, a single uncompressed 32K BF16 session (`Qwen3-4B-Instruct-2507`) already consumes 13,224.9 MiB (PyTorch) / 13,904.3 MiB (vLLM), so B ≥ 2 at 32K immediately OOMs; fixing B = 1 also isolates algorithmic quality fidelity (Logit Divergence and LongMemEval) from continuous-batching scheduler jitter, while multi-user baseline scaling (N = 1–16 up to 8K) was profiled separately in WP-2.

### **3.5 Migration to Unified PyTorch Native SDPA Framework**

While vLLM provides an accurate production baseline for concurrency and PagedAttention profiling in WP-2, its compiled CUDA graphs and opaque block-table memory layouts prevent fine-grained, layer-by-layer inspection of token eviction, sub-byte dequantization, and host-to-device transfer hooks. Consequently, to reproduce and compare all 11 candidate techniques under identical algorithmic controls, we pivoted the primary evaluation harness from vLLM to a unified PyTorch Native SDPA diagnostic engine (Figure 3.1).

**Figure 3.1: Evaluation Harness Architecture (Primary PyTorch Native SDPA Diagnostic Engine vs. Supplementary vLLM Profiler).**

Because vLLM compiles execution graphs and restricts custom memory layouts, candidate evaluation in WP-3 and WP-4 utilizes our unified PyTorch harness (`src/core/pytorch_runner.py`). Specifically, the harness registers custom attention wrappers into HuggingFace Transformers' `ALL_ATTENTION_FUNCTIONS["sdpa"]` (wrapping `torch.nn.functional.scaled_dot_product_attention` \[PyTorch Documentation, 2024\]) alongside modular `DynamicCache` subclasses (implementing custom `update()` and `prune_after_chunk()` hooks). This enables transparent pre-/post-SDPA inspection, exact per-step token retention tracking, PCIe transfer accounting, and direct logit divergence logging without kernel compilation opacity.

The experimental testbed implements a modular software architecture decoupling harness orchestration from candidate cache algorithms. Every candidate inherits from a unified base class (`src/core/technique.py`), exposing three mandatory interfaces:

1. `setup(model, context_length)`: Calibrates offline outlier scales, initializes CPU pinned memory pools, and pre-allocates GPU page tables.

2. `get_cache(batch_size, dtype)`: Instantiates a custom `DynamicCache` subclass managing step-by-step tensor mutation.

3. `teardown()`: Synchronizes CUDA streams, clears allocated cache buffers, and resets peak memory tracking.

### **3.6 Reproduced Baseline Technique Formulations**

Table 3.3 summarizes the mathematical formulations and operational mechanics implemented across the 11 candidate techniques in `kv_bench`.

**Table 3.3: Mathematical Formulations, Codec Rules, and Placement Policies for the 11 WP-3 Techniques.**


| **Technique** | **Key Formulation / Tensor Mutation** | **Storage Dtype** | **Placement** |
| :---: | :---: | :---: | :---: |
| StreamingLLM | K\_active = \[K\_1:4, K\_t-2044:t\], V\_active = \[V\_1:4, V\_t-2044:t\] | BF16 | GPU Only |
| H2O | s\_i = ∑\_τ α\_(τ, i), Keep Top-k(s) ∪ Recent(1024) | BF16 | GPU Only |
| TurboQuant | K̃ = FWHT(K), K̂ = Quant\_Lloyd(K̃, 4b), V̂ = QJL(V, 3b) | INT4/INT3 | GPU Only |
| HeadQ | K̂ = Quant(K, 2b) + U\_pca S\_side, V̂ = Quant(V, 4b) | 2b+Side/4b | GPU Only |
| QServe KV4 | K' = K · diag(s)⁻¹, Q' = Q · diag(s), K̂, V̂ = INT4\_g=32 | INT4 (4.5b) | GPU Only |
| FlexGen-KV | GPU: Recent(1024), CPU: Offload(K̂, V̂, INT4\_g=64) | INT4 (4.5b) | GPU + CPU |
| ShadowKV | K\_proxy = KV\_svd^T (rank 160), V on CPU; Fetch Top-k chunks | BF16 | GPU + CPU |
| CacheGen | ΔK\_t = K\_t - K\_anchor, Quant(Δ, \[8b, 4b, 2b\]) | Tiered INT | GPU + CPU |
| InfiniGen | K\_proxy = KR\_qr, Prefetch Layer l+1 ahead of compute | BF16 | GPU + CPU |
| ArkVale | AABB\_p = \[min(K\_p), max(K\_p)\], Recall Pages on GPU | BF16 | GPU + CPU |
| EpiCache | Cluster(K) → Episodes; Prune by Layer Cosine Sim | BF16 | GPU Only |

As detailed in Table 3.3, the 11 implemented methods partition cleanly into three operational families: GPU-only eviction caches (StreamingLLM, H2O, EpiCache) that prune tokens in BF16; compressed quantizers (TurboQuant, HeadQ, QServe KV4, CacheGen) that reduce per-scalar bitwidth at the cost of dequantization overhead; and CPU-offloading selectors (FlexGen-KV, ShadowKV, InfiniGen, ArkVale) that preserve full context off-device while using GPU-resident summaries or proxies to bound PCIe transfers.

### **3.7 Benchmark Datasets and Workloads**

Evaluating KV-cache optimization algorithms requires testing both numerical fidelity and long-range memory retention. We standardize evaluation across three complementary benchmark suites:

1. **Hardware Context Scaling & Micro Logit Divergence Sweep (PG-19):** Sequences extracted from Project Gutenberg 19th Century English texts (`deepmind/pg19`), scaled across 512, 1024, 2048, 4096, 8192, 16384, and 32768 context lengths. Beyond measuring hardware scaling (VRAM, TTFT, TPOT, host RSS, and PCIe traffic), PG-19 serves as our standardized **Micro-Level Logit Divergence** workload (Pillar 1), capturing token-level KL divergence (`kl_div_mean`, `kl_div_p99`) and Top-1 token agreement against uncompressed BF16 reference logits at 32K context.

2. **Conversational Memory Sweep (LongMemEval):** LongMemEval (Wu et al., 2025) serves as our primary **Macro-Level** quality evaluation (Pillar 2), benchmarking long-term conversational memory across multi-session user–assistant chat histories up to 32,768 tokens across five core capabilities (Table 3.4): fact recall, information updates, relative temporal reasoning, cross-session multi-hop reasoning, and unanswerable refusal. Rather than executing all 500 queries in the full `xiaowu0162/longmemeval-cleaned` (SHA `98d7416c`) dataset, we evaluate a **150-query length-quantile-sampled subset** (30 per capability) graded via an offline semantic judge (`semantic-grade-v2`). This stratified sampling is motivated by shared-cluster tractability and reproducibility: throughput-oriented CPU-offloading baselines such as FlexGen-KV incur extreme interactive decode latency (`7,111.32 ms/token` at 32K vs. `29.17 ms/token` for the BF16 baseline), meaning full 500-query sweeps across all 11 candidate techniques would approach Slurm job wall-time limits and block shared GPU queues. Sampling 30 length-stratified queries per capability preserves balanced coverage across context lengths and failure patterns while keeping full 11-technique reproduction deterministic and queue-friendly.

**Table 3.4: Categorization of the 5 Core Memory Capabilities within LongMemEval.**


| **Capability** | **Sample Count** | **Evaluated Cognitive Mechanism** | **Typical Failure Mode under Cache Optimization** |
| :---: | :---: | :---: | :---: |
| `fact_recall` | 30 | Direct factual extraction of localized attributes across multi-turn chats. | High-frequency token eviction deletes isolated proper nouns. |
| `information_update` | 30 | Tracking evolving state changes across time; superseding outdated facts. | Stale anchor tokens dominate attention over updated tokens. |
| `relative_timeframe` | 30 | Temporal ordering and temporal distance reasoning between dispersed events. | Loss of positional embeddings or distorted attention distance. |
| `cross_session_reasoning` | 30 | Multi-hop synthesis requiring joint attention over ≥ 2 distant sessions. | Universal Stress Test: Selective top-k sparsity misses bridging facts. |
| `unanswerable_refusal` | 30 | Explicit refusal when queried information was never provided in context. | Hallucination induced by distorted or incomplete attention softmax. |

3. **2D Needle-In-A-Haystack (NIAH) Diagnostic Matrix:** Synthetic evaluation placing unique UUID passcodes into background text across 10 uniform depth intervals (0.0–0.9) at 2,048 and 4,096 context lengths, evaluating exact-match retrieval accuracy.

### **3.8 Evaluation Metrics**

#### **Computational & Memory Efficiency Metrics**

1. **Peak Allocated VRAM (M\_alloc):** Maximum GPU memory allocated by PyTorch tensors during generation:

*M\_alloc = max\_t (torch.cuda.max\_memory\_allocated()) / (1024²)   \[MiB\]          (3.1)*

2. **Time-To-First-Token (TTFT):** Duration between request arrival and emission of the first token, isolating prefill speed:

*TTFT = t\_token\_1 - t\_request   \[seconds\]          (3.2)*

3. **Time-Per-Output-Token (TPOT):** Average generation latency across all decode tokens 2, …, T:

*TPOT = (t\_token\_T - t\_token\_1) / (T - 1) × 1000   \[ms/token\]          (3.3)*

4. **PCIe Memcpy Volume:** Total bytes transferred across the host-to-device bus per decode step:

*Memcpy Rate = (∑ Bytes\_HtoD + ∑ Bytes\_DtoH) / T   \[MB/token\]          (3.4)*

5. **Host DRAM RSS Drift (ΔRSS):** Increase in host CPU RAM consumed by offloaded pages:

*ΔRSS = RSS\_peak - RSS\_initial   \[MiB\]          (3.5)*

#### **Quality Assurance & Fidelity Metrics (Two Primary Quality Pillars)**

Rather than relying solely on unweighted Perplexity (ΔPPL), we govern quality preservation via the Two Primary Quality Pillars formalized in `docs/METRICS_AND_AXES.md`:

- **Micro-Level Logit Divergence (Pillar 1):** Evaluates token-level mathematical divergence between candidate logits ẑ\_t and dense uncompressed BF16 baseline logits z\_t across 32K context sequences on the standard PG-19 benchmark:
  - **Kullback-Leibler (KL) Divergence:**

*D\_KL(P\_t ∥ P̂\_t) = ∑\_(v ∈ V) P\_t(v) log (P\_t(v) / P̂\_t(v))          (3.6)*

  We record both Mean KL Divergence (μ\_KL) and 99th Percentile Tail Divergence (P99\_KL) to detect localized generation instability.

  - **Top-1 Token Agreement:** The percentage of decoding steps where the candidate model selects the identical top-1 greedy token as the uncompressed baseline:

*Top-1 Agreement = 1 / T ∑\_(t=1..T) I(argmax\_v ẑ\_t(v) = argmax\_v z\_t(v)) × 100%          (3.7)*

- **Macro-Level LongMemEval Semantic Pass Rate (Pillar 2):** Outputs across the 150-question LongMemEval suite are graded using an offline semantic LLM judge (`semantic-grade-v2`) executing standardized prompt criteria to produce deterministic binary accuracy (0 or 1) and macro F1 scores (`Acc_macro`).

### **3.9 Scientific Failure Analysis & Reproducibility**

When a candidate technique produces an incorrect output on LongMemEval, standard benchmarks record a generic failure. To achieve scientific interpretability, we developed a **Post-Hoc Causal Attribution Inspector** (`src/core/diagnostic.py`), structured as a deterministic decision tree (Figure 3.2).

**Figure 3.2: Causal Attribution Decision Tree for Post-Hoc Scientific Error Diagnostics.**

Every evaluated sample is classified into:

- **Pass:** Correct semantic answer matching oracle truth.
- **Baseline Limitation:** Both candidate and dense baseline failed; failure stems from base model reasoning capacity, not cache compression.
- **Quality Regression:** Baseline passed, but candidate failed. Further sub-classified into *Eviction Amnesia* (needle missing from cache) versus *Precision Distortion* (needle present, but corrupted by quantization noise).

To ensure full end-to-end reproducibility, every benchmark execution emits a Git-backed provenance manifest (`run_manifest_*.json`) recording the Slurm job ID, hardware configuration, `kv_bench` commit SHA, and SHA256 checksums of all result artifacts. The complete directory of provenance manifests and checksums is archived in Appendix D.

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

## **CHAPTER 5: PROPOSED 3-AXIS CO-OPTIMIZATION FRAMEWORK (WP-4)**

### **5.1 Design Motivation & Engine-Agnostic Philosophy**

Table 4.3 demonstrates why co-design across all three axes is essential: isolated structural methods either hit an eviction amnesia wall or require >= 6-bit precision with eager dequantization latency, while unquantized CPU offloading suffers PCIe stalls and host RAM exhaustion. Pairing selective recall with compressed host pages and bounded GPU caching resolves each isolated failure mode.

*Design Note:* Rather than locking the entire system onto a single untested runtime before WP-4 micro-benchmarks run, this section presents a **modular, engine-agnostic 3-axis candidate shortlist** targeting our controlled Qwen/Qwen3-4B-Instruct-2507 model (16.0 GiB cluster cap). Each candidate shares a common 3-axis infrastructure skeleton—allowing variants to be cleanly pruned—or selectively combined during exploratory testing—after WP-4 validation without altering the surrounding architecture.


### **5.2 Shared 3-Axis Architecture Scheme**

All four proposed WP-4 designs share a common 3-axis architectural scheme combining Sink Pinning, Low-Bit Quantized CPU Offloading, and Async Prefetch:

1. Sink & Local Window Pinning (STRUCTURAL): Retains initial attention sinks and a rolling local window in uncompressed BF16 to stabilize softmax normalization and preserve recent syntax.

2. Quantized CPU Offloading (STRUCTURAL + SPATIAL): Compresses cold/dormant KV entries via low-bit quantization (4-bit INT4 or CacheGen 8/4/4 layer-tiered anchor-delta encoding) and offloads them into pinned host CPU DRAM, shrinking host memory footprint by \~2.5×–3.6× compared to BF16.

3. Online Relevance Determiner & Async Prefetch (TEMPORAL): Uses a lightweight GPU-resident determiner (e.g., page bounding-box digests, episode centroids, or low-rank SVD key proxies) to select only relevant cold context and stream it asynchronously via CUDA copy streams.

Figure 5.1 illustrates the shared 3-axis architectural skeleton.

**Figure 5.1: Modular 3-Axis WP-4 Candidate Framework Sharing a Common Hot Tier and Runtime-Agnostic Execution Interface.**

Each variant below instantiates this shared scheme with a different Determiner and offload granularity:


### **5.3 Modular Candidate Variants**

- **Variant A — TriCache-CG (Page-Level AABB Recall):** Builds on ArkVale's page-level recall and uses vectorized 16-token Axis-Aligned Bounding Box (AABB) digests (c ± r\_mean) with GQA max-pooled query scoring to fetch only missing delta pages from a CacheGen 8/4/4 layer-tiered anchor-delta CPU page pool (addressing ArkVale's 15.37 GiB Host RSS delta and 32K paging limit while preserving CacheGen's 64.0% LongMemEval fidelity; pinned ArkVale anchor: 45.3% LongMemEval, 100%/100% NIAH).
- **Variant B — EpiCache-3Axis (Latency-First, Turn-Level Episode Routing):** Segments multi-turn history into semantic episodes routed once per user turn via single-pass in-model centroids, loading composable Top-k (k=2) 4-bit CPU episodes asynchronously during query prefill (addressing EpiCache's 28.7% LongMemEval / 269.33 ms TPOT, targeting 0 MB/tok decode PCIe).
- **Variant C — ShadowKV-Q4 (Quality-First, Cross-Head SVD + 4-Bit CPU Values):** Retains 6.4×-compressed cross-head pre-RoPE SVD Keys (r=160) on GPU with a bounded LRU sparse cache and quantizes only the offloaded CPU Value bank to 4-bit INT4 (building on ShadowKV, our top-fidelity offload anchor at 63.3% LongMemEval, 7 regressions, 0.5924 Top-1 agreement, and 13,224.9 MiB prefill peak VRAM).
- **Variant D — SpecCache-Q4 (InfiniGen-3Axis, Speculative Skewed-SVD + 4-Bit CPU Pool):** Combines InfiniGen's skewed-SVD speculative prefetching (which achieved the highest overall LongMemEval accuracy at 67.3% with only 4 regressions) with 4-bit INT4 CPU KV compression and a pinned BF16 hot window (eliminating InfiniGen's 8.22 GiB 16K host RAM paging ceiling and 585.99 MB/tok PCIe bottleneck to unlock full 32K execution).

**Standalone & Compositional Exploration Note:** Because all four variants share the same 3-axis architectural interface, our Semester 2 WP-4/WP-8 evaluation is not restricted to benchmarking Variants A, B, C, and D strictly in isolation. Beyond testing each standalone variant, we can also explore potential combinations among them—ranging from pairwise pairings (e.g., A+B) to higher-order combinations (e.g., A+B+C or A+B+C+D), such as combining variants hierarchically. Because each variant is already formulated as a standalone 3-axis synthesis of prior techniques from the literature survey, we do not assume that combining variants will automatically improve performance, as stacking may introduce redundant overhead. Accordingly, multi-variant combinations are treated as an exploratory extension to check whether any unexpected synergy emerges, while confirming that a standalone variant achieves the best efficiency frontier equally fulfills our goal of proposing the most efficient consumer-GPU technique.

## **CHAPTER 6: SEMESTER 2 EVALUATION & VALIDATION PLAN (WP-6 – WP-8)**

### **6.1 Candidate Selection & Runtime Integration Verification (WP-4 / WP-6)**

Rather than locking the entire system onto a single untested runtime before WP-4 micro-benchmarks run, the WP-4 candidate shortlist (Section 5.3) shares a common 3-axis infrastructure skeleton—allowing variants to be cleanly pruned—or selectively combined during exploratory testing—after WP-4 validation without altering the surrounding architecture.

- **WP-4 (Co-Optimization Policy Design):** White-box component synthesis, 4 falsifiable candidate hypotheses, architectural specification of the modular 3-axis candidate framework (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4).
- **WP-6 (Runtime Engine Integration & Verification, Jan–Feb 2027):** Integrate the WP-4-validated 3-axis policy into our target runtime engine (vLLM / Triton / CUDA); integrate async CUDA delta transfers, Paged CPU storage, and fused 4-bit INT4 kernels.


### **6.2 Multi-Session Serving & Long-Context Stress Evaluation (WP-7)**

In Semester 2 (WP-6/WP-7), once WP-4 reduces per-session KV VRAM by 3×–4× and integrates with paged continuous batching (vLLM V1), we will extend evaluation to B > 1 via 32K B\_max sweeps, shared PCIe/host-RAM contention profiling, and B > 1 vs. B = 1 quality isolation.

- **WP-7 (End-to-End Stress & Long-Context Quality, Mar–Apr 2027):** Scale context evaluation to 64K–128K tokens (32K–64K asymptotic stress testing); execute full-suite LongMemEval, RULER, and Multi-Needle benchmark suites.


### **6.3 Ablation Studies & Cross-Model Validation (WP-8)**

- **WP-8 (Ablation Studies & Cross-Model Validation, Apr 2027):** Perform systematic 3-axis ablation study (removing Structural, Spatial, or Temporal tiers); validate across Qwen3-1.7B and Llama-3.1-8B.

## **CHAPTER 7: PROJECT PROGRESS, ROADMAP & RISK MANAGEMENT**

### **7.1 Objective Achievement & Semester 1 Completion Status**

Table 7.1 maps the three core project objectives (Section 1.4) to their target Work Packages and verified Semester 1 evidence.

**Table 7.1: Project Objective Achievement Mapping and Semester 1 Verification Status.**

| **Objective** | **Target WPs** | **S1 Status / Verified Evidence** |
| :---: | :---: | :--- |
| **Obj 1** | WP-1, WP-2 | **Completed (100%):** Standardized PyTorch SDPA & vLLM V1 testbeds; profiled 512–32,768 token VRAM scaling cliff and PCIe saturation (Section 4.1, `run_manifest_baseline_16gb.json`). |
| **Obj 2** | WP-3 | **Completed (100%):** Reproduced and benchmarked 11 KV-cache techniques under a 16.0 GiB cap across 32K sweeps, 2D NIAH, and 150-question LongMemEval (Section 4.2, 11 `run_manifest_wp3_*.json`). |
| **Obj 3** | WP-4, WP-6–8 | **In Progress (S1 Design Complete):** Formulated modular 3-axis candidate shortlist (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4; Chapter 5); runtime integration & stress testing scheduled in Semester 2 (Chapter 6). |

During Semester 1, the research team achieved 100% completion across Work Packages 1, 2, and 3:

- **WP-1 (Testbed Setup & Baseline Infrastructure):** Standardized dual-backend testbed on Slurm nodes gpu01–gpu06, pinned HuggingFace model revisions, established dataset downloaders with SHA256 validation, and implemented the PyTorch Native SDPA diagnostic runner.
- **WP-2 (Hardware & Bottleneck Profiling):** Profiled native vLLM V1 across contexts 512–32,768 and concurrency 1–15 streams, discovering the empirical VRAM scaling cliff and PCIe throughput wall.
- **WP-3 (Multi-Axis Strategy Exploration):** Implemented, debugged, and benchmarked all 11 published candidate techniques under identical hardware budgets (16.0 GiB cap), executing 32K hardware sweeps, 2D NIAH grids, and 150-question semantic LongMemEval evaluations.
- **WP-4 (Preliminary Co-Optimization Directions):** Completed white-box component synthesis across the 11 pinned WP-3 techniques, formulated a modular shortlist of preliminary 3-axis candidate directions (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4) governed by qualitative Semester 2 evaluation criteria.

Table 7.2 confirms the verification and audit status of all Semester 1 repository artifacts.

**Table 7.2: Semester 1 Work Package Completion and Artifact Verification Summary.**


| **WP ID** | **Milestone Objective** | **Primary Code Repository** | **Scientific Authority Manifest** | **Audit Verdict** |
| :---: | :---: | :---: | :---: | :---: |
| WP-1 | Testbed Setup & PyTorch Harness | kv\_bench (src/core/pytorch\_runner.py) | results/manifests/run\_manifest\_baseline\_pytorch\_16gb.json | Verified |
| WP-2 | Native vLLM Hardware Profiling | kv\_bench (src/core/vllm\_runner.py) | results/manifests/run\_manifest\_baseline\_16gb.json | Verified |
| WP-3 | 11-Candidate Strategy Benchmarks | kv\_bench (src/techniques/\*\_cache.py) | results/manifests/run\_manifest\_wp3\_\*.json (13 manifests: 11 techniques + consolidated Job 30984) | Verified |
| WP-4 | 3-Axis Synthesis & Preliminary Candidates | kv\_co-op\_hub (analysis/wp3/) | analysis/wp3/CONSOLIDATED\_PATTERN\_REPORT.md | In Progress (Design) |
| WP-5 | Progress Report & Defense | kv\_co-op\_hub (deliverables/) | deliverables/s1\_progress\_report/ | Active |

The project delivers tangible engineering, experimental, and academic deliverables at each milestone:

- **Deliverable D1 (Semester 1 Defense — Completed):** Formal Proposal Defense presentation slides (KV-Cache Co-optimization.pdf) and executive architectural summary.
- **Deliverable D2 (Scientific Authority Repository — Completed):** Central coordination plane (khemingkapat/kv\_co-op\_hub (https://github.com/khemingkapat/kv\_co-op\_hub)) housing dataset manifests, SHA256 provenance checksums, 20 literature reviews, and empirical baseline reports.
- **Deliverable D3 (Benchmarking Harness — Completed):** Dual-backend benchmark suite (khemingkapat/kv\_bench (https://github.com/khemingkapat/kv\_bench)) implementing standardized PyTorch Native SDPA harnesses, diagnostic profilers, and 11 candidate techniques.
- **Deliverable D4 (Consolidated Empirical Dataset — Completed):** 20 golden benchmark JSON files and 13 run manifests (11 techniques + consolidated Job 30984) recording unified Slurm cluster sweeps on RTX 4090 and 150-question LongMemEval evaluations.
- **Deliverable D5 (Semester 1 Progress Report — Active):** This comprehensive academic progress report documenting Semester 1 empirical findings, white-box failure attribution, and the architectural design of the modular 3-axis WP-4 candidate framework.
- **Deliverable D6 (Co-Optimized Engine Prototype — Semester 2):** Fully functional, modular 3-axis co-optimization engine (selected from the WP-4 candidate shortlist) integrating paged CPU storage, low-bit quantization, and async predictive recall.
- **Deliverable D7 (Final Undergraduate Thesis & Manuscript — Semester 2):** Comprehensive senior project thesis report, accompanied by a conference-ready manuscript.


### **7.2 Semester 2 Roadmap & Work Breakdown Structure**

The project is structured into nine sequential and interconnected Work Packages (WPs) spanning Semester 1 (Foundation, Profiling, and Candidate Benchmarking) and Semester 2 (Engine Integration, Stress Testing, and Final Thesis Defense), as detailed in Table 7.3.

**Table 7.3: Comprehensive Work Breakdown Structure (WBS) across Semester 1 and Semester 2.**


| **WP ID** | **Work Package Title** | **Phase / Term** | **Core Deliverables & Key Activities** | **Status** |
| :---: | :---: | :---: | :---: | :---: |
| WP-1 | Testbed Setup & Baseline Instrumentation | Phase 1 (S1) | Model SHA pinning (WP1-1), Slurm HPC runner (WP1-2), dataset SHA256 staging (WP1-3), unified metric harness (WP1-4), and 32K/NIAH diagnostic testbed (WP1-4-1). | Completed |
| WP-2 | Hardware & Bottleneck Profiling | Phase 2 (S1) | Theoretical capacity modeling (WP2-1), OOM scaling & concurrency sweeps (WP2-2), LongMemEval ground-truth capture (WP2-3), baseline profiling report (WP2-4), and PyTorch SDPA control baseline (WP2-5). | Completed |
| WP-3 | Multi-Axis Strategy Exploration & Benchmarking | Phase 3 (S1) | 11 technique reproduction issues (WP3-1 to WP3-11), PyTorch SDPA migration (WP3-1-3), 150q LongMemEval, and comparative candidate synthesis (WP3-12). | Completed |
| WP-4 | Co-Optimization Policy Design | Phase 3 (S1) | White-box component synthesis, 4 falsifiable candidate hypotheses, architectural specification of the modular 3-axis candidate framework (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4). | In Progress |
| WP-5 | Semester 1 Progress Report & Defense | Phase 3 (S1) | Comprehensive Semester 1 progress report, proposal defense slides, advisor review draft. | Active |
| WP-6 | Runtime Engine Integration & Verification | Phase 4 (S2) | Implementation of the WP-4-validated 3-axis runtime engine (vLLM / Triton / CUDA), paged CPU storage, low-bit kernels, and async CUDA transfer streams. | Planned (S2) |
| WP-7 | End-to-End Stress & Long-Context Quality | Phase 5 (S2) | 32K–64K asymptotic stress testing, full-suite LongMemEval, RULER, and Multi-Needle evaluations. | Planned (S2) |
| WP-8 | Ablation Studies & Cross-Model Validation | Phase 5 (S2) | Systematic 3-axis ablation (dropping structural, spatial, or temporal layers); validation on Qwen3-1.7B and Llama-3.1-8B. | Planned (S2) |
| WP-9 | Thesis Defense & Artifact Release | Phase 6 (S2) | Final undergraduate thesis report, peer-reviewed manuscript submission, public open-source repository release. | Planned (S2) |

Table 7.4 outlines the transition plan into Semester 2.

**Table 7.4: Immediate Action Plan and Semester 2 Transition Roadmap.**


| **Work Package** | **Technical Focus** | **Core Milestones & Engineering Deliverables** | **Target Horizon** |
| :---: | :---: | :---: | :---: |
| WP-6 | Runtime Engine Integration | Integrate the WP-4-validated 3-axis policy into our target runtime engine (vLLM / Triton / CUDA); integrate async CUDA delta transfers and fused 4-bit INT4 kernels. | Jan–Feb 2027 |
| WP-7 | Long-Context Stress & Quality | Scale context evaluation to 64K–128K tokens; execute full RULER, LongMemEval, and Multi-Needle benchmark suites. | Mar–Apr 2027 |
| WP-8 | Ablation & Cross-Model Validation | Perform 3-axis ablation study (removing Structural, Spatial, or Temporal tiers); validate across Qwen3-1.7B and Llama-3.1-8B. | Apr 2027 |
| WP-9 | Thesis Defense & Artifact Release | Complete final B.Eng. thesis dissertation; prepare conference manuscript; publish fully reproducible GitHub repository. | May 2027 |


### **7.3 Master Project Gantt Chart**

Figure 7.1 illustrates the master project schedule across both academic terms, depicting completed Semester 1 milestones and scheduled Semester 2 deliverables.

**Figure 7.1: Master Project Gantt Chart covering Semester 1 (Phases 1–3) and Semester 2 (Phases 4–6).**


### **7.4 Team Responsibilities**

To ensure rigorous technical accountability, the project enforces a clear division of engineering responsibilities between team members, summarized in Table 7.5.

**Table 7.5: Team Workload Allocation, Core Responsibilities, and Technical Ownership Matrix.**


| **Team Member** | **Primary Engineering Ownership** | **Work Packages** | **Core Technical Focus & Semester 1 Contributions** |
| :---: | :---: | :---: | :---: |
| Khem Ingkapat (66070503408) | Central Hub Governance & Co-Design | WP-1, WP-2, WP-3, WP-4, WP-5 | Hub repository orchestration (kv\_co-op\_hub), vLLM concurrency profiler, Slurm automated harness, white-box component analysis (CONSOLIDATED\_PATTERN\_REPORT.md), EpiCache-3Axis & ShadowKV-Q4 candidates. |
| Sirawat Sanboonsong (66070503456) | Diagnostic Testbed & Quantization/Paging | WP-1, WP-3, WP-4, WP-5 | PyTorch SDPA diagnostic testbed, reproduction and benchmarking of QServe KV4, HeadQ, CacheGen, ArkVale, EpiCache; semantic grading pipeline; TriCache-CG & SpecCache-Q4 candidate designs & S1 draft synthesis. |
| Kantawich Limwilai (66070503406) | Quality Evaluation & Benchmark Toolchains | WP-3, WP-7, WP-8 | LongMemEval and NIAH evaluation pipelines, offline semantic judge (semantic-grade-v2) integration, dataset curation, baseline logprob reference verification. |
| Run Prajunban (66070503480) | Hardware Telemetry & Kernel Integration | WP-2, WP-6, WP-8 | PCIe bandwidth instrumentation, host DRAM RSS tracking, CUDA stream orchestration, kernel prototyping, cross-model portability testing. |


### **7.5 Risks and Mitigation Strategies**

Developing low-level systems optimizations for rapidly evolving LLM architectures carries inherent engineering risks. Table 7.6 details our risk mitigation matrix.

**Table 7.6: Risk Assessment, Technical Failure Modes, and Defensive Mitigation Strategies.**


| **Risk Category** | **Identified Failure Mode / Bottleneck** | **Severity** | **Likelihood** | **Technical Mitigation & Architectural Defense** |
| :---: | :---: | :---: | :---: | :---: |
| Algorithmic | Quality Loss from Compression/Eviction: Removing or compressing older KV entries can degrade multi-turn factual recall. | High | Medium | Keep initial attention-sink tokens and the most recent local window in full BF16 precision, while compressing or offloading only older context tokens (Xiao et al., 2024 \[StreamingLLM\]; Zhang et al., 2023 \[H2O\]; verified in Appendix A). |
| System / Latency | PCIe Bottleneck During Offload: Transferring large uncompressed KV caches from CPU RAM to GPU stalls decode latency. | High | High | Store offloaded CPU caches in compact low-bit format (4-bit INT4 or CacheGen 8/4/4), fetch only needed pages/episodes, and overlap CPU->GPU transfers with GPU computation using async CUDA streams (Lee et al., 2024 \[InfiniGen\]; Chen et al., 2024 \[ArkVale\]; verified in Section 4.2). |
| Hardware | Long-context sweeps (up to 32K tokens) on shared Slurm GPUs can trigger sudden CUDA OOM crashes. | High | Low | Enforce --max-vram-gb 16.0 (benchmark.sbatch) with per-step cache cleanup and leak guards to stay within the 16.00 GiB budget (our kv\_bench testbed, Section 3.5 & 7.1). |
| Methodological | VRAM Measurement Drift: Hand-calculated KV estimates omit runtime workspace and auxiliary index buffers. | Medium | High | Measure PyTorch peak allocated VRAM directly and subtract the empirical static weights+runtime floor (\~7.56 GiB) to isolate net KV + auxiliary overhead (our WP-2 baseline profiling, Section 7.1). |

## **REFERENCES**

1. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 4895–4901.

2. Hsieh, C. Y., Sun, S., Kriman, S., Kant, N., Bhojanapalli, S., Shen, H. T., & Kuchaiev, B. (2024). RULER: What’s the Real Context Size of Your Long-Context Language Models? *arXiv preprint arXiv:2404.06654*.

3. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)*, 611–626.

4. Lin, J., Tang, J., Tang, H., Yang, S., Chen, W. M., Wang, W. C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). QServe: W4A8KV4 Quantization for Efficient LLM Serving with SmoothAttention. *arXiv preprint arXiv:2405.04532*.

5. Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). CacheGen: KV Cache Compression and Streaming for Fast Language Model Serving. *Proceedings of the ACM SIGCOMM 2024 Conference*, 124–139.

6. Sheng, Y., Zheng, L., Yuan, B., Li, Z., Max, P., Svyatkovskiy, A., Chen, B., Chen, T., Xu, T., Wang, E., & Stoica, I. (2023). FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. *Proceedings of the 40th International Conference on Machine Learning (ICML)*, 31094–31116.

7. Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. *arXiv preprint arXiv:1911.02150*.

8. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing*, 568, 127063.

9. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 5998–6008.

10. Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., & Yu, D. (2025). LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. *International Conference on Learning Representations (ICLR), arXiv:2410.10813v2.*

11. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. International Conference on Learning Representations (ICLR).

12. Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, 34661–34680.

13. Chen, R., Wang, Z., Cao, B., Wu, T., Zheng, S., Li, X., Wei, X., Yan, S., Li, M., & Liang, Y. (2024). ArkVale: Efficient Generative LLM Inference with Recallable Key-Value Eviction. *Advances in Neural Information Processing Systems (NeurIPS), 37*.

14. D'Alberto, P. (2026). TurboQuant: High-Fidelity KV-Cache Quantization via Randomized Hadamard Rotations and QJL Sketching. *arXiv preprint arXiv:2605.08114v1*.

15. Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). The Llama 3 Herd of Models. *arXiv preprint arXiv:2407.21783*.

16. Jiang, A. Q., Sablayrolles, A., Mensch, A., et al. (2023). Mistral 7B. *arXiv preprint arXiv:2310.06825*.

17. Kim, M., Kundu, A., Kim, H.-B., Dixit, R., & Cho, M. (2026). EpiCache: Episodic KV Cache Management for Long-Term Conversation on Resource-Constrained Environments. *Proceedings of the 43rd International Conference on Machine Learning (ICML)*, PMLR 306, arXiv:2509.17396v4.

18. Lee, W., Lee, J., Seo, J., & Sim, J. (2024). InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management. *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI '24)*, arXiv:2406.19707v1.

19. NVIDIA Corporation. (2023). Mastering LLM Techniques: Inference Optimization. *NVIDIA Technical Blog*. [https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)

20. Qwen Team. (2025). Qwen3 Technical Report. *arXiv preprint arXiv:2505.09388*.

21. Ruiz Williams, J. L. (2026). HeadQ: Model-Visible Distortion-Aware 2-Bit KV Cache Quantization with Query PCA Side-Codes. *arXiv preprint arXiv:2605.03562v2*.

22. Sun, H., Chang, L.-W., Bao, W., Zheng, S., Zheng, N., Liu, X., Dong, H., Chi, Y., & Chen, B. (2025). ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. *arXiv preprint arXiv:2410.21465v3*.

23. PyTorch Contributors. (2024). torch.nn.functional.scaled\_dot\_product\_attention — *PyTorch 2.x Documentation*. https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled\_dot\_product\_attention.html

24. Li, H., Li, Y., Tian, A., Tang, T., Xu, Z., Chen, X., Hu, N., Dong, W., Li, Q., & Chen, L. (2024). A Survey on Large Language Model Acceleration based on KV Cache Management. *arXiv preprint arXiv:2412.19442 (Awesome-KV-Cache-Management)*.

25. Jiang, J., Yang, P., Zhang, R., & Liu, F. (2026). Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization. *Findings of the Association for Computational Linguistics (ACL)*, arXiv:2607.08057.


## **APPENDIX A: Detailed Per-Technique Evaluation Results (11 Methods)**

### **A.1 Structural Eviction**

1. StreamingLLM (STRUCTURAL)

StreamingLLM bounds active GPU memory to 8,711.7 MiB peak VRAM (973 MiB net KV+Aux, 1.30 GiB Host RSS Δ) with negligible PCIe traffic (0.01 MB/tok) by retaining only 4 initial attention sinks and a rolling 2,048-token local window, delivering the fastest decode latency across all evaluated candidates at 20.95 ms/tok (47.73 tok/s). However, because mid-context tokens are permanently evicted FIFO once the window fills, logit fidelity degrades sharply (KL = 12.9800, Top-1 agreement = 0.1318) and factual recall collapses whenever relevant evidence falls outside the recent window—dropping 4K NIAH from 100% (2K) to 40% and LongMemEval accuracy to 44.0% (66/150, 37 regressions, with cross\_session\_reasoning at 3.3%).

**Figure A.1: StreamingLLM Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

2. H2O (STRUCTURAL)

H2O retains 1,024 cumulative-attention heavy hitters alongside 1,024 recent tokens, keeping 32K peak VRAM at 9,441.1 MiB (1,702 MiB net KV+Aux, 1.53 GiB Host RSS Δ, 0.01 MB/tok PCIe) while maintaining faster-than-baseline decode speed at 24.26 ms/tok (41.22 tok/s). Preserving high-attention tokens raises LongMemEval accuracy to 54.7% (82/150, 19 regressions, KL = 8.3997, Top-1 = 0.4250) and sustains 90.0% fact\_recall; nevertheless, irreversible eviction of low-cumulative-score tokens causes severe middle-context amnesia on synthetic retrieval (100% 2K vs. 20% 4K NIAH) and multi-hop cross\_session\_reasoning (16.7%, 10 regressions).

**Figure A.2: H2O Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

3. EpiCache (STRUCTURAL + SPATIAL)

EpiCache achieves the lowest peak VRAM across all 12 evaluated configurations at 8,567.4 MiB (829 MiB net KV+Aux) by banking conversation episodes in CPU DRAM (10.21 GiB Host RSS Δ) and loading a single routed episode per turn (77.91 MB/tok PCIe, 269.33 ms/tok TPOT, 3.71 tok/s). However, aggressive single-episode routing starves cross-turn attention (KL = 14.2542, Top-1 = 0.0488), yielding 28.7% LongMemEval accuracy (43/150, 58 regressions, 0.0% relative\_timeframe, 6.7% cross\_session\_reasoning) and 20% / 10% NIAH—motivating composable Top-k (k = 2) 4-bit episode loading in WP-4 EpiCache-3Axis.

**Figure A.3: EpiCache Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**


### **A.2 Structural Quantization**

4. CacheGen (STRUCTURAL)

CacheGen applies context-aware adaptive mixed-precision quantization (6.39 b/scalar) to keep the full 32K context resident in VRAM (10,777.7 MiB peak, 3,039 MiB net KV+Aux) with minimal host memory overhead (2.29 GiB Host RSS Δ, 0.01 MB/tok PCIe). By preserving all token positions in compressed form, it achieves the highest LongMemEval accuracy among all 32K-resident methods at 64.0% (96/150, 10 regressions, 76.7% information\_update, KL = 8.2132, Top-1 = 0.4338) alongside 100% / 100% NIAH, though PyTorch-eager dequantization increases decode latency to 80.20 ms/tok (12.47 tok/s).

**Figure A.4: CacheGen Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

5. TurboQuant (STRUCTURAL)

TurboQuant combines PolarQuant and QJL inner-product residual correction (4.38 b/scalar) to fit 32K context within 10,247.2 MiB peak VRAM (2,508 MiB net KV+Aux, 2.68 GiB Host RSS Δ, 0.01 MB/tok PCIe) while preserving 100% / 100% NIAH retrieval. Although avoiding eviction prevents total needle loss, un-fused PyTorch reconstruction inflates decode latency to 228.57 ms/tok (4.37 tok/s) and quantization noise (KL = 11.2887, Top-1 = 0.2289) limits LongMemEval accuracy to 54.0% (81/150, 20 regressions, 20.0% cross\_session\_reasoning).

**Figure A.5: TurboQuant Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

6. QServe KV4 (STRUCTURAL)

QServe KV4 applies per-channel INT4 Key and per-token INT4 Value quantization (4.50 b/scalar), bounding 32K peak VRAM to 10,185.0 MiB (2,446 MiB net KV+Aux, 1.98 GiB Host RSS Δ, 0.01 MB/tok PCIe) with moderate eager decode latency (67.32 ms/tok, 14.86 tok/s) and 100% / 100% NIAH. However, symmetric INT4 without outlier-aware rotation introduces noticeable logit drift (KL = 10.6804, Top-1 = 0.2705), reducing LongMemEval accuracy to 48.7% (73/150, 29 regressions).

**Figure A.6: QServe KV4 Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

7. HeadQ (STRUCTURAL)

HeadQ assigns asymmetric 2-bit/4-bit precision across attention heads (3.25 b/scalar), keeping 32K peak VRAM at 10,151.5 MiB (2,413 MiB net KV+Aux, 3.38 GiB Host RSS Δ, 0.01 MB/tok PCIe, 172.84 ms/tok TPOT, 5.79 tok/s) and preserving 100% / 100% NIAH. However, aggressive 2-bit Key quantization severely distorts attention score rankings (KL = 12.7675, Top-1 = 0.1340), dropping LongMemEval accuracy to 42.7% (64/150, 39 regressions) and collapsing cross\_session\_reasoning to 0.0%.

**Figure A.7: HeadQ Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**


### **A.3 Spatial & Temporal Offloading**

8. InfiniGen (SPATIAL + TEMPORAL, capped at 16K)

InfiniGen uses skewed-SVD speculative prefetching to recall only high-importance KV columns from CPU DRAM, achieving the highest overall LongMemEval accuracy across all 12 evaluated entries at 67.3% (101/150, only 4 regressions, 46.7% cross\_session\_reasoning, KL = 6.3559, Top-1 = 0.5596) alongside 100% / 100% NIAH. Its primary bottlenecks are uncompressed BF16 CPU storage (11,724.9 MiB peak VRAM, 3,986 MiB net KV+Aux, and 8.22 GiB Host RSS Δ at 16K, hitting host -9 SIGKILL at 32K) and heavy PCIe traffic (585.99 MB/tok, 375.48 ms/tok TPOT, 2.66 tok/s), directly motivating 4-bit CPU compression in WP-4 SpecCache-Q4.

**Figure A.8: InfiniGen Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

9. ShadowKV (SPATIAL + STRUCTURAL + TEMPORAL)

ShadowKV stores low-rank pre-RoPE SVD Keys on GPU and offloads sparse Value landmarks to CPU DRAM (6.49 GiB Host RSS Δ, 197.00 MB/tok PCIe, 145.24 ms/tok TPOT, 6.89 tok/s), achieving the lowest KL divergence (5.8674), highest Top-1 agreement (0.5924), 100% / 100% NIAH, and fewest regressions among 32K-capable methods (7 regressions, 63.3% LongMemEval, 95/150). Full prefill cache materialization keeps peak VRAM at 13,224.9 MiB (5,486 MiB net KV+Aux), which WP-4 ShadowKV-Q4 addresses via 4-bit CPU Value quantization and bounded LRU caching.

**Figure A.9: ShadowKV Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

10. FlexGen-KV (SPATIAL + STRUCTURAL)

FlexGen-KV streams 4-bit compressed CPU KV blocks layer-by-layer (3.59 GiB Host RSS Δ), achieving the second-lowest peak VRAM (8,609.0 MiB, 870 MiB net KV+Aux) alongside 100% / 100% NIAH and strong LongMemEval accuracy (61.3%, 92/150, 15 regressions, KL = 10.0923, Top-1 = 0.3088). However, uncached per-step CPU→GPU streaming saturates PCIe (611.47 MB/tok) and explodes decode latency to 7,111.32 ms/tok (0.14 tok/s), rendering naive layer-by-layer streaming unusable for interactive serving.

**Figure A.10: FlexGen-KV Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**

11. ArkVale (SPATIAL, capped at 16K)

ArkVale recalls 16-token KV pages from CPU DRAM using GPU-resident Axis-Aligned Bounding Box (AABB) digests (10,761.0 MiB peak VRAM, 3,022 MiB net KV+Aux, 124.59 MB/tok PCIe, 524.22 ms/tok TPOT, 1.91 tok/s), preserving 100% / 100% NIAH and 45.3% LongMemEval (68/150, 34 regressions, KL = 6.6275, Top-1 = 0.3549). Because offloaded CPU pages remain in uncompressed BF16, Host RSS Δ reaches 15.37 GiB at 16K and triggers host -9 SIGKILL at 32K—directly motivating CacheGen 8/4/4 CPU page compression in WP-4 TriCache-CG.

**Figure A.11: ArkVale Hardware Scaling, PG-19 Logit Fidelity (2×2), and LongMemEval Per-Question Diagnostics.**


## **APPENDIX B: LongMemEval 150-Question Sample Breakdown**

The 150 LongMemEval evaluation questions (xiaowu0162/longmemeval-cleaned) were deterministically length-quantile-sampled across context bins up to 32,768 tokens, stratified into 30 questions across each of the five core conversational memory capabilities:

1. **fact\_recall (Questions 1–30):** Single-hop factual extraction verifying whether specific user attributes, preferences, or technical configurations are retained across intervening turns.

2. **information\_update (Questions 31–60):** Temporal state superseding verifying that the model respects the most recent declaration over obsolete past declarations.

3. **relative\_timeframe (Questions 61–90):** Relational temporal reasoning measuring the elapsed time or relative sequence between disparate events.

4. **cross\_session\_reasoning (Questions 91–120):** Multi-hop reasoning requiring joint attention over ≥ 2 distant conversational sessions.

5. **unanswerable\_refusal (Questions 121–150):** Negative constraint verification testing whether the model appropriately refuses to answer when information was never provided.

Semantic scoring is executed via scripts/longmem\_grades.py using the semantic-grade-v2 offline judge evaluating strict binary adherence against reference answers.


## **APPENDIX C: Full Slurm Hardware Metric Sweeps (512–32,768 Tokens)**

All hardware metric sweeps were executed on CPE Slurm cluster nodes gpu01 (Job 30984) and gpu06 (standalone Jobs 31056 & 31058) equipped with an NVIDIA GeForce RTX 4090 (24 GB VRAM, driver 535.183.01, CUDA 12.2), enforcing --max-vram-gb 16.0 in benchmark.sbatch (16.00 GiB allocator cap; fraction ≈ 0.680 on the 23.52 GiB physical RTX 4090).

For each candidate technique, sweeps evaluated sequences scaling across:

- **Batch Size: B = 1 (isolates per-request KV-cache memory scaling up to 32K under the 16.0 GiB cap without shared-prefix batching or cross-request memory amortization; concurrency is profiled separately in WP-2 vLLM sweeps).**
- **Prompt Context Lengths (S):** 512, 1024, 2048, 4096, 8192, 16384, 32768 tokens.
- **Generation Length:** 64 output tokens (T=64) in hardware scaling sweeps (128 max tokens in LongMemEval) with greedy decoding (T=0.0).
- **Logged Telemetry: Warm TTFT (s), Cold TTFT (s), TPOT Mean (ms), TPOT P95 (ms), Throughput (tok/s), Peak Allocated VRAM (MB), Peak Reserved VRAM (MB), Host DRAM RSS Delta (MB), PCIe Memcpy Rate (bytes/tok), Mean/P99 KL Divergence (D\_KL), and Top-1 Token Agreement.**

Raw JSON telemetry files reside in results/runs/wp3/ on khemingkapat/kv\_co-op\_hub, backed by cryptographic run manifests in results/manifests/.


## **APPENDIX D: Provenance Manifest Directory and Checksums**

To guarantee zero data tampering and full academic reproducibility, every empirical artifact committed to the repository is registered within a cryptographic manifest in results/manifests/:

1. results/manifests/run\_manifest\_baseline\_16gb.json — WP-2 Native vLLM baseline runs.

2. results/manifests/run\_manifest\_baseline\_pytorch\_16gb.json — PyTorch Native SDPA baseline runs.

3. results/manifests/run\_manifest\_wp3\_qserve\_kv4.json — QServe KV4 hardware, LongMemEval, and NIAH runs.

4. results/manifests/run\_manifest\_wp3\_headq.json — HeadQ runs.

5. results/manifests/run\_manifest\_wp3\_cachegen.json — CacheGen runs.

6. results/manifests/run\_manifest\_wp3\_arkvale.json — ArkVale runs.

7. results/manifests/run\_manifest\_wp3\_epicache.json — EpiCache runs.

8. results/manifests/run\_manifest\_wp3\_streamingllm\_pytorch.json — StreamingLLM PyTorch runs.

9. results/manifests/run\_manifest\_wp3\_h2o\_pytorch.json — H2O PyTorch runs.

10. results/manifests/run\_manifest\_wp3\_turboquant.json — TurboQuant runs.

11. results/manifests/run\_manifest\_wp3\_shadowkv.json — ShadowKV runs.

12. results/manifests/run\_manifest\_wp3\_infinigen.json — InfiniGen runs.

13. results/manifests/run\_manifest\_wp3\_flexgen\_kv.json — FlexGen-KV runs.

14. results/manifests/dataset\_manifest.json — PG-19, LongMemEval, and NIAH dataset hashes.

-  — Consolidated WP-3 paper-fidelity manifest covering Jobs 30984, 31056, and 31058 ( commit ).

- `results/manifests/run_manifest_wp3_30984.json` — Consolidated WP-3 paper-fidelity manifest covering Jobs 30984, 31056, and 31058 (`kv_bench` commit `1cdd9db`).

All manifests verify against repository files with zero SHA256 discrepancies via GitHub Actions Hub CI (.github/workflows/hub-ci.yml).


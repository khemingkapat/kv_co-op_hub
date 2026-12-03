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

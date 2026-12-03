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

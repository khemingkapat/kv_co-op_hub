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

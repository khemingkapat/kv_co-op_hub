Computer Engineering Senior Project Proposal

B. Eng. Computer Engineering

Academic Year 2568

Project Title: Co-optimization of KV-Cache Management for LLM Inference on Consumer GPUs

Group Members:

1.  Kantawich   Limwilai                   Student ID:  66070503406

2.  Khem      Ingkapat                   Student ID:  66070503408

3.  Sirawat   Sanboonsong           Student ID:  66070503456

4.  Run         Prajunban            Student ID:  66070503480

Advisor:         Dr.Aye Hninn Khine

Co-Advisor:     Dr.Boonyarit Changaival

Signature: ____________________________________________________________ (Advisor)

( Dr.Aye Hninn Khine)

Signature: __________________________________________________________ (Co-Advisor)

( Dr.Boonyarit Changaival)

---

# 1. Introduction

## 1.1 Project Introduction & Problem Statement

**The Problem** Large Language Models (LLMs) need Key-Value (KV) caches that grow linearly with input length [1], [16], [20], [21]. For example, Llama-2-7B requires 16 GB of memory for a 32K-token cache, and Llama-3.1-8B needs ~16 GB for a 128K context [20]. This exceeds the 8–16 GB VRAM available on standard consumer GPUs.

**Limitations of Current Solutions** Moving the cache to host memory creates a speed bottleneck due to slow PCIe connections (e.g., an RTX 4060 reads VRAM at 272 GB/s but transfers from the host at ~16 GB/s) [4], [6]. Existing methods have drawbacks because they optimize problems in isolation:

- **Eviction** (H2O [5], StreamingLLM [3]): Permanently discards tokens, resulting in unrecoverable context [2].

- **Quantization** (QServe [8], HeadQ [10]): Compresses data, but the cache size still grows linearly and adds processing overhead [8], [21].

- **Offloading** (FlexGen [6]): Moves cache to the CPU but is still limited by PCIe bandwidth [4], [6].

- **Coupled Systems** (ArkVale [2], InfiniGen [4], ShadowKV [1], CacheGen [7]): These combine two methods (such as backing up data [2], prefetching [4], offloading values [1], or compressing [7]), but they are built for datacenter GPUs, batch processing, or networks rather than consumer hardware.

**Project Goal** Optimizing only one dimension (what is stored, where it is stored, or when it is moved) often cancels performance gains, creating a "co-optimization gap" [21]. This project addresses this gap by jointly managing compression, placement, and transfer scheduling. The goal is to reduce the KV cache VRAM footprint to enable long-context inference on 8–16 GB consumer GPUs while maintaining acceptable speed and model quality [21].

## 1.2 Objectives

1.   To profile the memory, compute, and PCIe transfer bottlenecks of LLM inference on single consumer-grade GPUs (8–16 GB VRAM) across varying model sizes and context lengths.

2.   To develop a modular policy layer that jointly combines KV-cache compression, placement, and transfer scheduling, reducing VRAM footprint without introducing offsetting transfer or compute overhead.

3.   To evaluate the proposed configurations against eviction, quantization, and offloading baselines, measuring end-to-end latency, throughput, VRAM usage, PCIe overhead, and model quality, and to consolidate the findings into a benchmarking report.

## 1.3 Scope

### 1.3.1 Solutions

To solve the KV cache memory bottleneck, this project experimentally co-optimizes techniques across structural, spatial, and temporal dimensions [20]. This joint approach aims to reduce the overall memory footprint without causing new data-transfer delays or processing overhead.

### 1.3.2 Features

The system strictly runs standard, unmodified open models (such as Llama-3, Qwen-3.5, Gemma 3, and Mistral) on single consumer GPUs (8GB locally or 16GB via cloud/clusters) using a baseline of 16 GB system RAM over standard PCIe. It features a modular policy layer that dynamically combines compression, placement, and scheduling strategies under strict VRAM limits to manage dynamic cache growth safely. Finally, it provides comprehensive benchmarking to measure memory and I/O bottlenecks, latency, throughput, and model reasoning quality.

### 1.3.3 Target Users and Operating Environment

Designed for students, researchers, and Small and Medium Enterprises (SMEs) without enterprise server budgets, the system runs on local desktops, laptops, or basic cloud virtual machines. It operates as a shared internal tool to manage tasks that accumulate long contexts over time, including ongoing multi-turn conversations, document reviews, and codebase analysis.

### 1.3.4 Workload Specification

The core evaluation workload centers on multi-turn conversations that linearly accumulate context. The system is tested under a simulated operational load of 10 to 15 SME staff members sharing a single machine, aiming to handle bursty, intermittent user requests and sustain multiple active chat histories concurrently without exhausting GPU VRAM.

## 1.4 Project Plan

- 1.4.1 First Semester (Research, Profiling & Core Implementation)

- 1.4.1.1 Literature Review & Workload Definition

- Study state-of-the-art KV-cache compression, eviction, and offloading mechanisms.

- Analyze system requirements, profile target workloads, and select appropriate benchmark datasets.

- 1.4.1.2 Environment Setup & Baseline Replication

- Build an experimental testbed on target consumer hardware (RTX 4060 8GB / RTX 16GB) and install necessary frameworks.

- Replicate and profile standard baseline systems (vLLM default, FlexGen uniform offload, StreamingLLM sliding window) to establish initial targets.

- Perform system-level bottleneck profiling to map exact Compute, Memory, and I/O constraints.

- 1.4.1.3 Architecture Co-Design & System Implementation

- Design the 3-axis co-optimization strategy (structural, spatial, and temporal) encompassing an attention-based priority engine, selective compression/quantization, and CPU offloading.

- Implement the memory tiering hierarchy and the dynamic KV Cache Manager.

- Integrate the asynchronous transfer pipeline, overlapping CPU execution and PCIe copy with GPU decode execution via kernel and stream pipelining.

- 1.4.1.4 Milestones & Reporting

- Complete the CITI Program Ethics Exam and submit the formal proposal documentation.

- Deliver the onsite proposal defense.

- Refine the prototype for initial validation, draft the Semester 1 Progress Report, and deliver the onsite progress presentation.

- 1.4.2 Second Semester (Evaluation Testing & Results Synthesis)

- 1.4.2.1 System Validation & Output Correctness

- Execute numerical verification (e.g., final-logit KL divergence and Perplexity Delta) to ensure model output correctness is preserved.

- Conduct initial end-to-end system tuning and memory defragmentation checks.

- 1.4.2.2 Comprehensive Performance Benchmarking

- Benchmark macro latency metrics, including Time-To-First-Token (TTFT), Time-Per-Output-Token (TPOT), and tail latency.

- Conduct stress testing across varying batch concurrency (1 to 8 active sessions) and scaling context windows (up to 32K).

- Evaluate synthetic long-context positional retrieval using the RULER suite and task-oriented long-term memory adherence using LongMemEval.

- 1.4.2.3 Ablation Studies & Kernel Optimization

- Isolate performance gains attributable to priority scoring vs. offloading vs. compression strategies.

- Analyze system trade-offs (e.g., CPU delegation vs. PCIe transfer bottlenecks).

- Apply final performance bottleneck tuning and kernel optimizations based on the aggregated test data.

- 1.4.2.4 Final Thesis & Artifact Preparation

- Aggregate experimental data and generate publication-grade chart visualizations.

- Draft the comprehensive technical thesis and submit open-source benchmarking artifacts and reproducibility documentation.

- Prepare the slide deck, conduct rehearsals, and deliver the final Senior Project Defense.

## 1.5 GANTT Chart

![fig1_1_s1_gantt](./figures/fig1_1_s1_gantt.png)

### 1.5.1 First Semester GANTT Chart

**Figure 1.1**: First Semester’s GANTT Chart

![fig1_2_s2_gantt](./figures/fig1_2_s2_gantt.png)

1.5.2 Second Semester Gantt Chart

**Figure 1.2**: Second Semester’s GANTT Chart

## 1.6 Deliverables

### 1.6.1 First Semester

1.   Formal Proposal Document & Oral Defense Presentation.

2.   Empirical Baseline Profiling Report: Documenting exact TTFT, decoding throughput, PCIe saturation points, and VRAM OOM thresholds for standard vLLM, FlexGen, and StreamingLLM.

3.   Hardware Profiling Artifacts: Micro-benchmarks measuring CPU dequantization throughput and PCIe transmission latency.

### 1.6.2 Second Semester

1.   Dynamic Tiered KV-Cache Management Engine: A functional software module / policy layer integrating with an open-source inference runtime (e.g., vLLM).

2.   Comprehensive Benchmarking Suite & Empirical Report: Comparative performance curves covering VRAM reduction, throughput scaling, latency, and quality preservation across multi-turn workloads.

3.   Reproducible Code Repository & Configuration Scripts: Fully documented scripts for testbed setup, baseline reproduction, and evaluation.

4.   Final Senior Project Thesis Report.

---

# 2. Background and Literature Review

## 2.1 Current State of Modern LLM and Memory Wall Challenges

Modern LLMs and Two-Phase Inference Modern LLMs (like Llama and Qwen) predict tokens sequentially using self-attention [20]. This inference process splits into two phases. First is the *prefill phase*, a highly parallel and compute-bound operation that processes all input tokens at once to compute initial states [20]. Second is the *decode phase*, which generates output tokens one at a time [20]. Because the decode phase requires constantly pulling data from memory rather than doing heavy math, it is memory-bandwidth bound. Therefore, this project's co-optimization strategies (priority scoring, selective quantization, and CPU offload) specifically target the decode phase, where PCIe and memory bottlenecks actually happen.

**The KV Cache and Memory Footprint**

To avoid wasting time recomputing past states during the decode phase, the model stores past key and value vectors in a Key-Value (KV) cache on the GPU so they can be reused [20]. However, this cache consumes VRAM that grows linearly with the context size. The exact KV cache size per token (in bytes) is calculated as:

**2 * ****num_layers**** * (****num_heads**** * ****dim_head****) * ****precision_in_bytes**

The factor of 2 accounts for storing both the key and value matrices, **and ****num_heads**** * ****dim_head** equals the model's hidden size [20]. Extending this across a full sequence and batch, the total KV cache size calculation is:

**batch_size**** * ****sequence_length**** * 2 * ****num_layers**** * ****hidden_size**** * ****precision_in_bytes**

**The Memory Wall Challenge**

This linear growth formula is the root cause of the "long-context memory wall." Existing mitigations attempt to break this linear relationship between context length and VRAM consumption. Approaches include changing the attention mechanism (like grouped-query attention) [20], evicting tokens (like H2O) [5], or offloading data to the CPU (like FlexGen) [6]. Each method manages the trade-off by either shrinking, deleting, or relocating the stored data [21], which will be reviewed further in Section 2.1.3.

## 2.2 The Three Axes of Co-Optimization (Spatial, Temporal, and Structural)

**The Three Dimensions of Optimization**

Recent survey work organizes KV cache optimizations into three fundamental dimensions [21]:

- **Temporal Axis:** Controls *when* data is scheduled, computed, or accessed. This includes overlapping data transfers with computation to minimize system stalls [6], [20], [21].

- **Spatial Axis:** Controls *where* data physically resides and how it moves across different memory tiers (GPU, CPU, and disk). This includes importance-aware offloading, which keeps critical entries on the GPU and fetches the rest on demand [1], [2], [4], [6], [7], [21].

- **Structural Axis:** Controls *how* data is represented or compressed. It covers techniques like quantization, low-rank approximation, token eviction, and virtualized allocation [1], [3], [5], [7], [8], [12], [20], [22]. Structural methods are the most studied and provide the majority of GPU memory savings [21].

**The Co-Optimization Gap**

The main difficulty is that most existing techniques optimize these behaviors in isolation, leaving compression disconnected from scheduling and migration [21]. Optimizing a single axis often creates a bottleneck on another. For example, compressing data (structural) can cause processing stalls (temporal) due to dequantization costs, and offloading data (spatial) can become blocked by PCIe transfer limits [4], [6], [21].

**The Unified Solution**

To solve this, the survey recommends three-axis co-optimization: managing the KV cache using intermediate states (e.g., moving an entry from "active on GPU" to "compressed on GPU" to "compressed on CPU") under a shared hardware budget [21]. While prior systems handle individual pieces of this process [1], [2], [7], none manage the full state space together. This project builds on that principle with the proposed Dynamic Tiered KV Cache, which treats priority scoring (temporal/structural), selective quantization (structural), and CPU offload (spatial) as one coordinated pipeline rather than separate fixes.

## 2.3 Trade-Off Analysis: Efficiency, Tail Latency, and Trustworthy Serving

Although sKis techniques substantially reduce resource demands, they introduce trade-offs that cut across three concerns simultaneously: raw efficiency, latency predictability, and the trustworthiness of the model's outputs [21].

**Throughput versus tail latency.** Temporal and spatial optimizations reliably improve average throughput and mean latency by hiding data movement behind computation [21], for example by prefetching offloaded KV entries while the current layer computes [4], [1]. Under long-context workloads or bursts of concurrent requests, however, uncoordinated KV generation, migration, and compression can interfere with one another. The result is sharp spikes in tail latency, commonly measured at the P99 percentile, which translate into frequent violations of service-level objectives even when average-case performance looks healthy [21]. Tail latency is also rarely reported in this literature [21]. For our project, this matters because our target workload (10–15 SME users sharing one GPU) is explicitly a bursty, multi-turn setting, so average-case throughput numbers alone would not tell the full story.

**Memory savings versus decoding overhead.** Structural compression offers the most direct reduction in memory footprint [21] and, in principle, enables larger batch sizes [22], [8]. That saving is only realized in practice if the runtime cost of quantizing and dequantizing, or of applying low-rank projections, can be fully fused with or overlapped by the attention kernels [21], [8]. If it cannot, the added computational delay can cancel out the throughput gains during the memory-bound decode phase [20], [21]. This is directly relevant to our CPU-offload design. Prior offloading systems compress KV before transfer to cut I/O [6] or keep a compressed representation on the GPU while fetching the rest [1], but both depend on reconstruction cost staying hidden. The entire premise of Phase 2's CPU-dequantization profiling is to verify that this overlap actually holds on consumer hardware rather than assuming it.

**Efficiency versus trustworthiness.** Structural retention strategies such as token eviction prune tokens based on statistical importance scores, most commonly accumulated attention weight [5]. These methods tend to preserve stable average accuracy on benchmark tasks, but they may evict or compress low-salience but crucial context, such as a contract's exception clause or a numerical limit in a financial document. That can cause severe errors precisely when the workload shifts away from the distribution the scoring method was tuned on [21]. The same failure appears in two other forms. Tokens judged unimportant at eviction time can become important later in decoding [2]. Query-dependent eviction also narrows the cache to a single query, which breaks follow-up turns in multi-turn conversation [12]. Compression has an analogous blind spot: storage-level reconstruction error poorly predicts the attention distortion the model actually sees [10], [9]. The literature's response is to argue that trustworthy serving needs to be evaluated against worst-case failures and quality lower bounds under stress, not average-case quality metrics alone [21]. This is consistent with why our own evaluation plan pairs system-level metrics (VRAM, throughput, PCIe transfer) with quality-side metrics like needle-in-a-haystack recall [18], [16] and multi-turn constraint adherence [14], [13], rather than relying on perplexity alone.

## 2.4 Related Works & State-of-the-Art Approaches

**Spatial and Temporal Offloading** FlexGen [6] combines GPU, CPU, and disk memory with 4-bit quantization to maximize batch throughput, but suffers heavy PCIe transfer delays during single-query decoding. ShadowKV [1] reduces GPU memory by storing compressed keys on the device while dynamically fetching full-precision values from the CPU. InfiniGen [4] fully offloads the cache to the CPU and attempts to hide latency by prefetching data for layer i while computing layer i-1 , though mispredictions can cause pipeline stalls.

**Token Eviction and Recall** H2O [5] permanently evicts all but the top 5–20% of tokens and recent context, causing unrecoverable accuracy loss if deleted facts are needed later. StreamingLLM [3] similarly discards middle context to process infinite lengths, keeping only initial "attention sinks" and recent tokens, which breaks long-term recall in multi-turn chats. ArkVale [2] prevents permanent data loss by backing up evicted pages to the CPU and recalling them when needed, but continuously scoring page importance adds processing overhead. EpiCache [12] manages memory by clustering conversation history into topics for block-wise eviction, though it depends heavily on clustering accuracy.

**Cache Compression and Quantization** QServe [8] utilizes 4-bit KV cache quantization and custom GPU kernels to speed up large batch processing, but it lacks CPU offloading support when sequence lengths exceed VRAM capacity. HeadQ [10] achieves high accuracy with 2-bit key compression by correcting attention calculation errors directly, but it requires extra memory for side-code storage. CacheGen [7] compresses cache tensors into compact bitstreams to improve network streaming, focusing on transmission speeds rather than local on-device memory limits.

### 2.5 Comparison Matrix of State-of-the-Art KV-Cache Techniques

| System / Method | Primary Axis | Compression Policy | Storage Hierarchy | Accuracy Preservation | Hardware Bottleneck Targeted |
| --- | --- | --- | --- | --- | --- |
| Standard vLLM | Baseline | None (FP16 / BF16) | GPU VRAM | 100% (Lossless) | Memory Fragmentation |
| FlexGen [6] | Spatial + Structural | Uniform 4-bit (Weights + KV) | GPU → CPU → Disk | Minor loss (ΔPPL ≈ 0.1-0.3) | High throughput via batch offloading |
| StreamingLLM [3] | Structural | Sink + Sliding Window Eviction | GPU VRAM only | Drops outside local window | Unbounded context window growth |
| H2O [5] | Structural | Heavy-Hitter Token Eviction (5–20%) | GPU VRAM only | Irreversible loss on evicted facts | GPU VRAM capacity limits |
| ShadowKV [1] | Structural + Spatial | Low-rank Key + Value Offload | GPU (Keys) + CPU (Values) | High (ΔPPL < 0.1) | PCIe bandwidth via value-only transfer |
| ArkVale [2] | Spatial + Temporal | Page Bounding-Box + CPU Recall | GPU (Summaries) + CPU (Full) | High across long contexts | Eviction accuracy loss via dynamic recall |
| CacheGen [7] | Spatial | Bitstream Arithmetic Coding | Storage Server → GPU | High (Near-lossless decoding) | Network bandwidth & context loading delay |
| EpiCache [12] | Structural + Spatial | Block Prefill + Episodic Eviction | GPU VRAM only | High in multi-turn dialogues | Peak memory scaling during prefill |
| HeadQ [10] | Structural | Score-Space Residual Correction | GPU VRAM only | High down to 2-bit keys | Quantization distortion in attention logits |
| QServe [8] | Structural | W4A8KV4 + SmoothAttention | GPU VRAM only | High down to 4-bit KV cache | Dequantization latency on CUDA cores |
| InfiniGen [4] | Spatial + Temporal | Rehearsal-Based KV Prefetching | GPU (Proxy) + CPU (Pool) | High across diverse models | PCIe transfer overhead in offloaded serving |

---

# 3. Methodology

This section describes how the project moves from problem to validated solution: the engineering process used to build the system (3.1), the datasets used to drive that process and its evaluation (3.2), and the metrics used to judge the result (3.3).

## 3.1 High-Level Research Process

Rather than pre-defining a strict final architecture, this project follows a step-by-step engineering process to solve the memory bottleneck on consumer GPUs. The core focus of this semester is to design the logic that allows different memory-saving techniques to work together smoothly.

The research process is divided into four main steps:

**Step 1: Baseline Profiling & Bottleneck Analysis** Before building the new method, we will set up the hardware testbed (the RTX 4060 8GB and a 16GB GPU). We will test standard baseline systems like vLLM and FlexGen to measure exactly when the GPU runs out of VRAM (Out-Of-Memory errors) and where PCIe data transfer slows down the system. This step gives us the target numbers we need to beat, and it is where the Reproduction-Only metrics (Section 3.3.3) are used to confirm each baseline is implemented correctly before it becomes a point of comparison.

**Step 2: Component Investigation** We will separately study and build the three main parts of our proposed system to understand how they behave:

- **Attention-Based Priority Engine:** design a scoring function to decide which tokens are high-priority and which are low-priority.

- **Selective Quantization:** keep high-priority tokens in full 16-bit precision (FP16) on the GPU, while compressing low-priority tokens into 4-bit formats to save space.

- **CPU Offloading:** measure the time it takes to move compressed 4-bit tokens to the host computer's RAM and decompress them using the CPU.

**Step 3: Methodological Co-Design (Core Focus)** This is the main work of the project. Because optimizing only one component often slows down another, we will design a "policy layer" (the control logic) that manages all three components together. The goal is to safely compress and move low-priority tokens to CPU RAM without stalling the GPU while it generates new text.

**Step 4: Evaluation & Validation** Finally, we will test the co-designed method using the datasets in Section 3.2 and the metrics in Section 3.3. We will check whether VRAM usage is reduced, whether generation speed stays fast, and whether the model still gives accurate answers in long conversations.

![fig3_1_research_pipeline](./figures/fig3_1_research_pipeline.png)

**Figure 3.1**: Research Pipeline Visualization

## 3.2 Datasets

**LongMemEval**** [14]:** used for the Long-Term Memory Adherence metric (Section 3.3.2) and, as a diagnostic follow-up, the Positional Retrieval metric (Section 3.3.4). It is built around task-oriented human-to-AI dialogue rather than casual social chat, matching our target workload of accumulating multi-turn conversation. We use a subset covering its five core capabilities: recalling stated facts, reasoning across sessions, updating outdated information, resolving relative timeframes, and declining to answer unanswerable questions.

**PG-19 (primary) and WikiText-2 (secondary):** used for the Perplexity Delta reproduction check (Section 3.3.3). Since this check only measures the relative change in perplexity against an uncompressed baseline, the specific corpus is not load-bearing, and the two datasets are used for different reasons rather than as interchangeable choices.

PG-19 is the primary corpus because it is composed of full books, so a single document comfortably exceeds our 32K-token target context. This lets the sliding-window decoding protocol be tested on genuinely long, continuous text, matching the long-sequence stability precedent set by StreamingLLM [3] and H2O [5]. WikiText-2 is used only as a narrow, secondary check when specifically reproducing baselines that validated on it, namely QServe [8] and InfiniGen [4], since its articles are far shorter than 32K tokens and are not suited to testing our target context length directly.

## 3.3 Evaluation Metrics

Metrics here serve three roles. **Final Report Metrics** are reported for every configuration and test the core claim: memory savings should not be cancelled out by transfer or compute overhead, and quality should stay acceptable. **Reproduction-Only Metrics** confirm our baseline implementations match published results; they don't appear in the final comparison. **Diagnostic Metrics** only run when a Final Report Metric flags a problem, to trace the cause without bloating the main report.

### 3.3.1 Final Report Metrics — Systems Performance

Evaluated on our testbeds (RTX 4060 8GB locally, 16GB GPU on GCP):

**Peak VRAM:** Maximum GPU memory used, and the longest context that runs without an Out-Of-Memory error (target: 32K). Measures the footprint reduction directly.

**Time-to-****First-Token**** (TTFT):** Time to first output token, cold-start and warm-start (prefix reuse). Also reported: 95th-percentile TTFT under 10-15 simulated users, since a shared machine is judged by its worst waits, not its average.

**Throughput & Inter-Token Latency:** Tokens/sec and ms between tokens; confirms offloading doesn't stall generation. 95th-percentile latency is reported if stalls appear.

**PCIe Transfer Volume:** Bytes moved between host and GPU per token/turn, and % reduction vs. baselines. Tests whether compression actually cuts data movement (~75% expected), the direct test of whether memory savings survive the transfer cost.

**Host RAM Delta:** Host memory at launch vs. peak while holding offloaded data (16 GB baseline). Offloaded cache doesn't disappear, it moves here, so this completes the memory picture alongside VRAM.

### 3.3.2 Final Report Metrics — Model Quality

**Logit Divergence (fidelity check):** Compares the compressed model's next-token predictions against the full-precision baseline on the same input. Reported: KL divergence (mean and 99th percentile, so rare bad cases aren't hidden by the average) and top-1 agreement (how often both pick the same top token). This catches errors from the whole pipeline, eviction, offloading, transfer, dequantization, at the output level, without needing to inspect internals layer by layer. Thresholds aren't fixed in advance; they're calibrated against the memory-adherence results below.

**Long-Term Memory Adherence (task quality check):** Run on the LongMemEval subset described in Section 3.2. Reported: overall accuracy plus accuracy per task type, so a drop can be traced to a specific weakness. We first run the uncompressed model on the same set to make sure the comparison is meaningful.

### 3.3.3 Reproduction-Only Metrics

Used to confirm our baseline implementations behave as published, before those baselines enter the final comparison. Not part of the final report.

**Perplexity Delta:** Change in perplexity vs. the uncompressed model, measured with a sliding window under a fixed cache budget, on the WikiText-2 and PG-19 datasets described in Section 3.2. This is the standard check used across prior work (QServe [8], InfiniGen [4], StreamingLLM [3], H2O [5]), so matching it is the cheapest way to confirm our implementation is correct. It's left out of the final report because stable perplexity doesn't guarantee long-range recall survives compression [15].

**Other Baseline-Native Metrics:** Where a baseline's own paper validates against something specific (e.g., accuracy vs. cache-budget curves), we reproduce that same check at small scale before running the method through our own metrics.

### 3.3.4 Diagnostic Metrics

Only run when a Final Report Metric flags something unusual, to isolate the cause without expanding what's reported by default.

**Positional Retrieval:** Uses RULER [16], adapted to turn-based conversation boundaries, to test recall of specific facts placed at controlled positions and depths in long context. Chosen over simple needle-in-haystack tests because it also covers multiple concurrent facts and value tracking [19], though its word-counting subtasks are skipped as irrelevant to dialogue.

**Triggered when:** (1) memory-adherence accuracy drops significantly below the uncompressed baseline, or (2) the logit-divergence check flags a configuration that memory adherence doesn't, meaning the threshold needs recalibrating. Because this test controls length and depth directly, it can tell whether a failure is "the fact got evicted or lost in transfer" versus "the model just can't do this at this length," a distinction memory adherence alone can't make.

---

# References

1.   Hanshi Sun et al., *"**ShadowKV**: KV Cache in Shadows for High-Throughput Long-Context LLM Inference,"* 2024.

2.   Renze Chen et al., *"**ArkVale**: Efficient Generative LLM Inference with Recallable Key-Value Eviction,"* NeurIPS 2024.

3.   Guangxuan Xiao et al., *"Efficient Streaming Language Models with Attention Sinks,"* ICLR 2024.

4.   Wonbeom Lee et al., *"**InfiniGen**: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management,"* OSDI 2024.

5.   Zhenyu Zhang et al., *"H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models,"* NeurIPS 2023.

6.   Ying Sheng et al., *"**FlexGen**: High-Throughput Generative Inference of Large Language Models with a Single GPU,"* ICML 2023.

7.   Yuhan Liu et al., *"**CacheGen**: KV Cache Compression and Streaming for Fast Large Language Model Serving,"* ACM SIGCOMM 2024.

8.   Yujun Lin et al., *"**QServe**: W4A8KV4 Quantization and System Co-Design for Efficient LLM Serving,"* MLSys 2025.

9.   Paolo D'Alberto, *"Statistical Inference and Quality Measures of KV Cache **Quantisations** Inspired by **TurboQuant**,"* 2026.

10.   Jorge L. Ruiz Williams, *"**HeadQ**: Model-Visible Distortion and a Prototype KV Quantizer-Corrector Codec,"* 2026.

11.   Ranjith Chodavarapu & Lei Xu, *"The Illusion of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive Inference,"* 2026.

12.   Minsoo Kim et al., *"**EpiCache**: Episodic KV Cache Management for Long-Term Conversation on Resource-Constrained Environments,"* ICML 2026.

13.   Dong-Ho Lee et al., *"**RealTalk**: A 21-Day Real-World Dataset for Long-Term Conversation,"* 2025.

14.   Di Wu et al., *"**LongMemEval**: Benchmarking Chat Assistants on Long-Term Interactive Memory,"* ICLR 2025.

15.   Dacheng Li et al., *"How Long Can Open-Source LLMs Truly Promise on Context Length?"* LMSYS Org Blog, 2023.

16.   Cheng-Ping Hsieh et al., *"RULER: What’s the Real Context Size of Your Long-Context Language Models?"* 2024.

17.   Elliot Nelson et al., *"Needle in the Haystack for Memory Based Large Language Models,"* 2024.

18.   Greg Kamradt, *"Needle **In** **A** Haystack — Pressure Testing LLMs,"* GitHub Repository, 2023.

19.   Changhun Lee et al., *"SEAL: Scaling to Emphasize Attention for Long-Context Retrieval,"* 2024.

20.   S. Verma and N. Vaidya, "Mastering LLM Techniques: Inference Optimization," NVIDIA Technical Blog, Nov. 2023. [Online].

21.   J. Jiang, P. Yang, R. Zhang, and F. Liu, "Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization," in *Findings of ACL*, 2026.

22.   W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proc. 29th ACM Symp. Operating Systems Principles (SOSP)*, 2023, pp. 611–626. [Online].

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

# LLM Serving Workload Types & Co-Optimization Guide

**Context:** Senior Project — *Co-optimization of KV-Cache Management for LLM Inference on Consumer GPUs (8–16 GB VRAM)*
**Target Environment:** Non-tech Small & Medium Enterprise (SME) consisting of 10–15 office workers sharing a single consumer-grade desktop or laptop workstation (RTX 4060 8GB local / 16GB GPU instance, 32GB Host System RAM, standard PCIe Gen3/Gen4 bus).
**Purpose:** This document catalogs all potential LLM serving workload types within an SME operational setting, detailing how each behaves computationally, what breaks when using default serving engines (e.g., standard vLLM or Ollama), and the required co-optimization strategies across the structural, spatial, and temporal axes.


## 1. System Behavioral Dimensions

Every LLM serving workload under limited hardware memory is defined by four core dimensions:

1. **Input vs. Output Token Ratio ($L\_{in} \text{ vs. } L\_{out}$):** Dictates whether the system is compute-bound during prefill ($O(N^2)$ prompt ingestion) or memory-bandwidth bound during autoregressive decoding ($O(N)$ token generation).
1. **Context Growth Pattern:** How the Key-Value (KV) cache accumulates over time (static prompt, linear multi-turn growth, dynamic branching tree, or unbounded token accumulation).
1. **Primary System Bottleneck:** The specific physical wall encountered on consumer hardware (GPU VRAM capacity, PCIe transfer bandwidth, CPU compute cycles, or host DRAM capacity).
1. **Latency vs. Throughput Objective:** Whether human users are waiting interactively for streamed tokens (strict TTFT and Inter-Token Latency constraints) or jobs can be asynchronously batched (throughput-centric).


## 2. Comprehensive SME Workload Comparison Matrix

| **\#** | **Workload Type** | **Input ($L\_{in}$)** | **Output ($L\_{out}$)** | **Growth Pattern** | **Primary Hardware Bottleneck** | **What Breaks on Default Serving?** |
| --- | --- | --- | --- | --- | --- | --- |
| **1** | **Multi-Turn Conversational Chat** | Med (500–2K) | Med (150–500) | Linear per turn | Decode bandwidth + Multi-user KV capacity | GPU OOM when 3–5 users chat simultaneously; idle sessions hoard VRAM |
| **2** | **Document Q&A / Internal RAG** | High (8K–32K+) | Low–Med (100–300) | Massive static input | Prefill compute ($O(N^2)$) + Prompt activation spike | Immediate OOM during prompt ingestion of long PDFs or employee handbooks |
| **3** | **Structured Extraction & Form Filling** | Med–High (2K–8K) | Low (50–200) | Static schema + raw text | Memory bandwidth + Prefix redundant recompute | Wasteful recomputation of identical corporate schemas and instructions |
| **4** | **Long Document Summarization** | High (4K–16K) | High (500–1.5K) | Static long input, long generation | Dual-phase: Prefill OOM risk + Decode VRAM exhaustion | Context window capped at 4K–8K tokens; cannot fit input plus long output |
| **5** | **Batch Classification & Triage** | Low–Med (200–1K) | Very Low (1–10) | One-shot, stateless | Scheduler queuing & Batch throughput capacity | Low hardware saturation; sequential processing leaves GPU underutilized |
| **6** | **Coding Assistant / Repo Tool** | High (4K–32K) | Med (200–800) | Tree-structured / Branching | VRAM capacity under repeated context rollbacks | Excessive TTFT latency as shared codebase context is re-prefilled on every edit |
| **7** | **Multi-Step Reasoning / Thinking Agent** | Low–Med (512–1K) | Very High (2K–8K) | Unbounded decode expansion | Autoregressive memory bandwidth & Decode OOM | Decode phase aborts midway as chain-of-thought tokens exhaust available VRAM |

---


## 3. Detailed Workload Profiles & Co-Optimization Requirements

### 1. Multi-Turn Conversational Chat (General Office Assistant)

- **SME Scenario:** 10–15 office employees using a shared internal chat interface for drafting emails, proofreading memos, translating correspondence, and answering ad-hoc daily questions.
- **Computational Profile:** Moderate prompt size, moderate generation length. The conversational context grows linearly with every user reply. Users spend 30–90 seconds reading or typing between turns (bursty, interactive traffic).
- **What Breaks on Default Serving:** Default engines keep each user's complete FP16 KV cache resident in GPU VRAM even while they are idle. Concurrency of just 3–5 simultaneous conversations triggers an Out-Of-Memory (OOM) crash or request rejection on an 8GB/16GB card.
- **Additional Co-Optimization Steps:**
    - **Spatial (Active vs. Idle Session Swapping):** Virtualize session memory. Detect inactive sessions (idle users typing) and swap their KV caches out to 32GB host system RAM, reserving active GPU VRAM strictly for users actively receiving generation streams.
    - **Structural (Attention Sinks + Multi-Turn History Quantization):** Protect initial system prompt sink tokens at FP16. Quantize historical turns to 4-bit, keeping only the most recent user turn at full precision.
    - **Temporal (Prefix Caching & CPU Dequantization Pipeline):** Retain common corporate guidelines as an immutable pinned prefix. When an idle user wakes up, use host CPU cycles to dequantize 4-bit data back to 16-bit while streaming across PCIe, hiding bus latency behind GPU compute.

---

### 2. Document Q&A / Internal Knowledge Retrieval (RAG)

- **SME Scenario:** Employees querying company policy manuals, compliance documents, technical handbooks, or historical contracts.
- **Computational Profile:** Massive input prompt length (retrieved context chunks from 8K to 32K+ tokens) followed by a short, factual answer (100–300 tokens). Heavily **prefill-bound**.
- **What Breaks on Default Serving:** The quadratic $O(N^2)$ memory cost of large prefill activations exceeds 8GB/16GB limits before a single output token is produced, causing an instantaneous prefill OOM.
- **Additional Co-Optimization Steps:**
    - **Spatial (Chunked Prefill & Offload):** Process the large document in non-blocking chunks (e.g., 512 or 1024 tokens) to cap intermediate activation memory. Offload completed KV chunks to host RAM immediately.
    - **Structural (Heavy-Hitter Priority Scoring):** In long document retrieval, over 85–90% of injected filler text is never referenced during decoding. Identify high-attention clusters; keep only top-attended tokens in GPU VRAM and store remaining background context in 4-bit on CPU RAM.
    - **Temporal (Asynchronous Recall):** As the decode phase begins, use lightweight proxy embeddings on the GPU to prefetch candidate text chunks from CPU memory prior to execution of deeper attention layers.

---

### 3. Structured Data Extraction & Form Filling

- **SME Scenario:** Administrative and accounting personnel converting unstructured documents (invoices, purchase orders, scanned vendor receipts, customer support forms) into structured JSON or database records.
- **Computational Profile:** Fixed system instructions and complex JSON schemas paired with varying input text. Output is deterministic, short, and schema-constrained.
- **What Breaks on Default Serving:** Default engines re-prefill the large schema and extraction rules for every single document, wasting compute cycles and inflating Time-To-First-Token (TTFT).
- **Additional Co-Optimization Steps:**
    - **Temporal (Static Schema Pinning):** Permanently pin the immutable JSON schema, validation rules, and few-shot examples into GPU VRAM as a shared zero-cost prefix across all requests.
    - **Structural (Constrained Grammar Masking):** Integrate grammar constraints (e.g., via finite state automata logit masking) directly into the decode cycle, eliminating hallucinated formatting errors and avoiding wasted correction loops.
    - **Spatial (Ragged Micro-Batching):** Pack multiple independent invoice extraction requests into a single ragged memory buffer to maximize consumer GPU compute utilization.

---

### 4. Long Document Summarization & Meeting Minutes

- **SME Scenario:** Generating executive summaries or action items from lengthy meeting transcripts, vendor proposals, or legal agreements.
- **Computational Profile:** High input context (4K–16K tokens) and sustained multi-paragraph output generation (500–1,500 tokens). Stresses both prefill activation limits and continuous decode memory capacity.
- **What Breaks on Default Serving:** Context length is strictly truncated. If an 8K input document is accepted, the growing output KV cache quickly exhausts the remaining VRAM during generation, causing mid-generation OOM aborts.
- **Additional Co-Optimization Steps:**
    - **Spatial-Temporal (Progressive Source Demotion):** As output summary tokens are progressively generated, degrade the raw source transcript KV cache from FP16 to 4-bit and migrate it to CPU memory, freeing GPU VRAM for the newly generated output tokens.
    - **Structural (Salience Anchoring):** Maintain sentence boundaries, section headers, and key named entities in full precision, while aggressively compressing narrative filler.

---

### 5. Batch Document Classification & Triage

- **SME Scenario:** Automated triaging of incoming customer service inquiries, department routing of emails, and sentiment classification of feedback.
- **Computational Profile:** High arrival volume of short-to-medium prompts (200–1,000 tokens) requiring extremely short outputs (1–10 tokens for class labels). Throughput-oriented workload.
- **What Breaks on Default Serving:** Default serving either queues requests serially (leading to massive processing backlogs) or attempts to batch all requests simultaneously, causing allocation fragmentation on low-VRAM GPUs.
- **Additional Co-Optimization Steps:**
    - **Spatial (Aggressive In-Flight Batching):** Maximize the batch pool ceiling. Because generation lasts only a few tokens, request lifecycles are brief, enabling rapid allocation and deallocation without VRAM accumulation.
    - **Structural (Uniform Low-Bit Quantization):** Quantize the entire KV cache uniformly to 4-bit. Broad categorization tasks do not require needle-like token precision, allowing batch capacity on an 8GB/16GB card to double with negligible accuracy loss.
    - **Temporal (Request Clustering):** Group incoming requests by common category schemas to maximize prompt prefix sharing across concurrent batches.

---

### 6. Coding Assistant / Repository Tool

- **SME Scenario:** An internal developer or technical analyst debugging code, generating internal automation scripts, or querying a multi-file repository.
- **Computational Profile:** Very long context windows (entire codebases, AST definitions, build logs) paired with iterative, branching edits.
- **What Breaks on Default Serving:** Switching between files or testing alternative edits forces the engine to recompute the entire multi-thousand-token codebase prefix, causing frustrating multi-second delays.
- **Additional Co-Optimization Steps:**
    - **Temporal (Tree-Structured Prefix Caching):** Implement tree-based KV sharing so exploratory edits or debugging branches fork from a single parent codebase state without memory duplication.
    - **Structural (Syntax-Aware Precision Allocation):** Retain full FP16 precision on indentation, braces, type signatures, and keywords, while quantizing comments and docstrings to 4-bit to protect code compilation integrity.
    - **Spatial (Modular File Staging):** Pin the active function context in GPU VRAM while paging inactive library files out to host RAM over PCIe.

---

### 7. Multi-Step Reasoning / Test-Time Search (Thinking Agent)

- **SME Scenario:** Complex spreadsheet logic checking, multi-step financial reconciliation, or algorithmic scheduling.
- **Computational Profile:** Short to medium input prompt, but generates an extensive chain-of-thought ("thinking tokens") spanning 2,000 to 8,000+ output tokens before producing a final answer. Heavily **decode-bound**.
- **What Breaks on Default Serving:** Unbounded autoregressive generation fills the KV cache block pool. Once the card's 8GB/16GB limit is hit, generation fails before the final conclusion is reached.
- **Additional Co-Optimization Steps:**
    - **Spatial (Dynamic KV Tiered Swapping):** Set up a continuous memory spilling mechanism. As intermediate deduction tokens accumulate, push older reasoning steps over PCIe to host RAM.
    - **Structural (Step-Wise Token Pruning):** Once an intermediate deduction is verified, compress or prune intermediate scratchpad tokens, retaining only the derived intermediate fact in high precision.
    - **Temporal (Shared Search Beam Management):** When running parallel thinking branches, fork child search paths from existing parent KV-cache nodes to eliminate redundant beam allocation.

## 4. Workload Trade-Off Analysis for SME Thesis Selection

| **Workload Type** | **Realistic for Non-Tech SME?** | **Experimental Complexity** | **Alignment with 3 Co-Optimization Axes** | **Recommended for 1-Year Scope?** |
| --- | --- | --- | --- | --- |
| **1. Multi-Turn Chat** | **High** (Standard daily tool for all 10–15 staff) | **Manageable** (Standardized traces like ShareGPT) | **Direct** (Spatial: Swapping; Structural: Quant; Temporal: Prefetch) | **Top Choice** |
| **2. Document Q&A (RAG)** | **High** (Policy & document search) | Moderate to High (Requires RAG retrieval pipeline setup) | **Strong** (Spatial: Chunking; Structural: Heavy Hitters) | Strong Alternative |
| **3. Structured Extraction** | Moderate (Admin-specific) | Low to Moderate (Requires grammar engines) | Moderate (Heavy temporal prefix, light decode) | Secondary |
| **4. Long Summarization** | Moderate (Occasional meeting notes) | Moderate | Strong (Dual-phase memory pressure) | Complex for undergrad |
| **5. Batch Classification** | Low to Moderate (Only if high ticket volume) | Low | Skewed (Pure throughput, minimal structural nuance) | Weak thesis contrast |
| **6. Coding Assistant** | Low (Assumes technical development staff) | High (Branching cache logic is complex) | Strong | Too specialized for non-tech SME |
| **7. Multi-Step Reasoning** | Low to Moderate (Niche planning tasks) | High (Long decode runs take significant time) | Strong | Slow experiment turnaround on 8GB |


## 5. Next Discussion Points for Advisors & Team

1. **Workload Selection Finalization:** Confirm whether to lock in **Workload 1 (Concurrent Multi-Turn Chat)** as the single benchmark scenario representing the 10–15 person SME office.
1. **Traffic Simulation Strategy:** How to simulate 10–15 office users on a single machine (e.g., using a synthetic Poisson arrival process replay of the `ShareGPT` multi-turn dataset with 3, 5, and 8 concurrent active sessions).
1. **Primary Baseline Comparisons:**
    - *Baseline A:* Default serving engine (vLLM/Ollama standard allocation) showing OOM limits and session queuing under concurrency.
    - *Baseline B:* Uniform offloading (FlexGen-style flat 4-bit) showing latency bottlenecks over consumer PCIe.
    - *Proposed System:* Dynamic tiered KV cache showing sustained interactive latency and zero OOM under multi-user concurrency.

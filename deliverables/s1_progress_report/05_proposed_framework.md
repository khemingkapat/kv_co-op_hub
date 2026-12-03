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

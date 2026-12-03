# WP-4 Co-Optimization Candidate Proposals

> **Status:** Completed (Semester 1 Architectural Design & Policy Specification)  
> **Empirical Anchor:** [`analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md) (`kv_bench@2a9338a`, Job 30984)  
> **Target Runtime & Model:** **vLLM** PagedAttention (`block_size = 16`) on `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, BF16 unmodified weights) under `16.0 GiB` RTX 4090 Slurm cap, scaling to `8.0 GiB` RTX 4060 / `16 GiB` Host RAM.

---

## 1. Master Index & Design Lineage

All five WP-4 proposals share a unified 6-section specification schema and ~70% common vLLM infrastructure (`block_size = 16` paged pool, pinned host DRAM, async CUDA copy streams, and a lossless BF16 hot tier). Four variants are **Active** for Semester 2 (`WP-6`) screening; the fifth (`05_tricache_qserve_superseded.md`) is preserved in full for historical design lineage.

| File | Method Name | Variant Role | Status | Primary Lead | Lineage / Notes |
|---|---|---|---|---|---|
| [`01_tricache_cg.md`](01_tricache_cg.md) | **`TriCache-CG`** | **Variant A** (Page-Level AABB + `CacheGen 8/4/4`) | **Active** | Sirawat & Khemingkapat | Supersedes `05_tricache_qserve_superseded.md` after WP-3 fidelity synthesis (`64.0%` vs. `48.7%`) |
| [`02_epicache_3axis.md`](02_epicache_3axis.md) | **`EpiCache-3Axis`** | **Variant B** (Latency-First, Turn-Level Episodes) | **Active** | Khemingkapat | Extends `EpiCache` with `g=32` INT4 CPU bank, composable Top-$k$, and in-model centroid routing |
| [`03_shadowkv_q4.md`](03_shadowkv_q4.md) | **`ShadowKV-Q4`** | **Variant C** (Quality-First, Cross-Head SVD + 4-Bit Values) | **Active** | Khemingkapat | Extends `ShadowKV` with `g=32` INT4 CPU Value bank and 16-token vLLM block alignment |
| [`04_speccache_q4.md`](04_speccache_q4.md) | **`SpecCache-Q4`** (`InfiniGen-3Axis`) | **Variant D** (Inter-Layer Speculative Proxy + 4-Bit Pool) | **Active** | Sirawat | Extends `InfiniGen` (`67.3%`, `4` reg) with `g=32` INT4 CPU pool and inter-layer ($\ell-1 \to \ell$) async DMA |
| [`05_tricache_qserve_superseded.md`](05_tricache_qserve_superseded.md) | **`TriCache` (`QServe KV4`)** | Initial Page-Level AABB + `QServe KV4` | **`[SUPERSEDED]`** | Sirawat | Original 4.5-bit `TriCache` proposal; superseded by `01_tricache_cg.md` (`TriCache-CG`) |

---

## 2. Shared 3-Axis Architectural Skeleton

Every active WP-4 candidate instantiates the same three-axis co-design contract:
1. **`STRUCTURAL` Axis (Lossless Hot Tier + Low-Bit Cold Codec):** Pins initial attention sinks (`4`) and a rolling local window (`256–1024`) in lossless BF16; compresses cold/dormant KV entries via `g=32` INT4 (`4.5 b/scalar`, `3.56×`) or `CacheGen 8/4/4` (`6.392 b/scalar`, `2.50×`).
2. **`SPATIAL` Axis (Paged Host DRAM Tier):** Aligns offloaded KV entries to vLLM's `block_size = 16` physical block table in pinned host CPU DRAM, eliminating fragmentation and keeping 32K Host RSS $\Delta \le 4.5\text{ GiB}$.
3. **`TEMPORAL` Axis (Online Determiner + Async CUDA Prefetch):** Uses a lightweight GPU-resident determiner (AABB digests, in-model centroids, SVD keys, or skewed-channel proxies) to stream only missing delta blocks asynchronously over CUDA copy streams.

---

## 3. Side-by-Side Comparison & Quantitative Falsification Gates (`Qwen3-4B`, 32K)

| Metric / Dimension | PyTorch BF16 Baseline | **A: `TriCache-CG`** *(Active)* | **B: `EpiCache-3Axis`** *(Active)* | **C: `ShadowKV-Q4`** *(Active)* | **D: `SpecCache-Q4`** *(Active)* | **Hist: `TriCache` (`QServe`)** *(`[SUPERSEDED]`)* |
|---|---|---|---|---|---|---|
| **Core Determiner & Granularity** | Full dense attention | `query_states` AABB (16-tok pages) | In-model centroid (turn-level) | Cross-head SVD Keys ($r=160$, 16-tok) | Inter-layer ($\ell-1 \to \ell$) 30% Key proxy | `query_states` AABB (16-tok pages) |
| **Offload Payload** | None | `CacheGen 8/4/4` K+V (`2.50×`) | `g=32` INT4 K+V (`3.56×`) | `g=32` INT4 **V-only** (`3.56×`) | `g=32` INT4 K+V (`3.56×`) | `QServe KV4` K+V (`3.56×`) |
| **LongMemEval Gate (150q)** | `99/150` (`66.0%`) | `>= 94/150` (`>= 62.7%`) | `>= 90/150` (`>= 60.0%`) | `>= 95/150` (`>= 63.3%`) | `>= 95/150` (`>= 63.3%`) | `>= 94/150` (`>= 62.7%`) *(missed by KV4 `48.7%`)* |
| **Max Quality Regressions** | `0` | `<= 5–7` | `<= 10` | `<= 4` | `<= 4` | `<= 5` |
| **NIAH Exact Match (2K / 4K)** | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` |
| **32K Net KV+Aux VRAM Gate** | `5,486 MiB` | `<= 1,600 MiB` | `<= 1,300 MiB` | `<= 1,800 MiB` | `<= 1,400 MiB` | `<= 1,600 MiB` |
| **32K Host DRAM RSS $\Delta$** | `1,082 MiB` | `<= 4.5 GiB` | `<= 2.5 GiB` | `<= 3.5 GiB` | `<= 4.5 GiB` | `<= 4.5 GiB` |
| **32K Decode TPOT Gate** | `29.17 ms` | `<= 40–55 ms` | `<= 1.15×` native vLLM | `<= 55 ms` | `<= 45 ms` | `<= 38.0 ms` |
| **32K Decode PCIe Gate** | `0 MB/tok` | `<= 100 MB/tok` | `0 MB/tok` *(turn burst `<= 100 MiB`)* | `<= 40 MB/tok` | `<= 180 MB/tok` | `<= 100 MB/tok` |

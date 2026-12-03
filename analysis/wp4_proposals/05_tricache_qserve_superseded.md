# Proposal (Historical Lineage): `TriCache` (`QServe KV4`) — Initial Tri-Axis Paged KV Co-Optimization

> **Status:** **`[SUPERSEDED]`** — Preserved for historical design lineage  
> **Variant Role:** Initial Page-Level AABB + `QServe KV4` (`4.5 b/scalar`) Co-Optimization  
> **Lineage / Superseded By:** Superseded by [`01_tricache_cg.md`](01_tricache_cg.md) (`TriCache-CG`, which substitutes `CacheGen 8/4/4` `6.392 b/scalar` following WP-3 fidelity synthesis: `QServe KV4` `48.7%` vs. `CacheGen` `64.0%`)  
> **Empirical Anchor:** [`analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md) (PR #21)  
> **Target Runtime & Hardware Budget:** `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, GQA) on RTX 4090 (`16.0 GiB` Slurm cap) and RTX 4060 (`8.0 GiB` local tier)  
> **Authors:** Sirawat (`@New-Sirawat`)

---

## 1. Executive Summary & Design Motivation

*(Translated into the unified English WP-4 schema from the original `PROPOSAL_WP4_TRI_AXIS_CO_OPTIMIZATION.md` to preserve full design lineage.)*

Following the white-box dissection of 38 sub-components in [`CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md), **Unified 3-Axis Co-Design (`TriCache`)** was proposed to solve three major WP-3 failure modes simultaneously:
1. **Eviction Amnesia (`StreamingLLM` / `H2O`):** `StreamingLLM` suffered `37` regressions (`40%` NIAH 4K) by permanently evicting tokens. `TriCache` retains all tokens in a 4-bit CPU DRAM tier and recalls needed pages via AABB indexing.
2. **PCIe Bottleneck & Decode Latency (`FlexGen-KV` / `ArkVale`):** `FlexGen-KV` and `ArkVale` reached `524.22–7,111.32 ms/tok` TPOT due to `124.59–611.47 MB/tok` redundant PCIe traffic. `TriCache` shrinks payloads `3.56×` via 4-bit compression and fetches only missing delta pages (`<= 120 MB/tok`).
3. **Auxiliary VRAM Bloat (`ShadowKV` / `InfiniGen`):** AABB digests require only two `[min, max]` vectors per 16-token page (`64 B/page`), keeping auxiliary index VRAM `< 20 MiB` at 32K context.

*Why Superseded:* Canonical WP-3 LongMemEval grading later showed `QServe KV4` (`4.5 b/scalar`) dropped to `48.7%` (`73/150`, `29` regressions), motivating the upgrade to `CacheGen 8/4/4` in [`01_tricache_cg.md`](01_tricache_cg.md).

---

## 2. Architectural Blueprint

```mermaid
flowchart TD
    Q["Current Query Token Q (Layer l)"] --> Split{"GQA Attention Scope"}

    subgraph STRUCTURAL_TIER["1. STRUCTURAL AXIS (GPU Resident Hot Tier)"]
        direction TB
        Sink["4 Attention Sinks (BF16)"]
        Window["512 Local Recent Window (BF16)"]
        SmoothQ["Resident Active Pages (4-Bit INT4 SmoothAttention)"]
    end

    subgraph TEMPORAL_TIER["2. TEMPORAL AXIS (GPU Predictive Recall Index)"]
        direction TB
        AABB["Vectorized 16-Token AABB Digests<br/>(Query-Driven Max-Pooled Scoring)"]
        TopK["Top-K Relevant Page Selector<br/>(Only Missing Delta Pages)"]
    end

    subgraph SPATIAL_TIER["3. SPATIAL AXIS (Host DRAM Hierarchical Tier)"]
        direction TB
        CPUPool["Pinned CPU Page Pool<br/>(4.5-Bit Group-Quantized K/V, g=32)"]
        AsyncStream["Async Non-Blocking CUDA Stream<br/>(PCIe Transfer Overlapped with Layer Compute)"]
    end

    Split -->|"Immediate Dense Attention"| STRUCTURAL_TIER
    Q -->|"Layer l-1 Lookahead / Online Proxy"| AABB
    AABB --> TopK
    TopK -->|"Page Fault / Delta Request"| AsyncStream
    CPUPool <-->|"Staged 4-Bit Payload (3.56x smaller)"| AsyncStream
    AsyncStream -->|"Paging In Only Needed Blocks"| SmoothQ
    STRUCTURAL_TIER --> SDPA["Fused / Chunked SDPA Compute"]
```

---

## 3. 3-Axis Component Allocation

| Axis | Component | Source | Role in `TriCache` | WP-3 Fix Applied |
|---|---|---|---|---|
| **`STRUCTURAL`** | Attention Sink (`4`) + Local Window (`512`) | `StreamingLLM` (`C1`/`C2`) | Guarantees recent-context accuracy and softmax stability in 100% BF16 | Right-sizes window (`512`) to free VRAM for paging pool |
| **`STRUCTURAL`** | SmoothAttention + 4-Bit Group INT4 (`4.50 b/scalar`, `g=32`) | `QServe KV4` (`C1`/`C2`) | Compresses all active/dormant pages `3.56×` | Moves $\lambda_i$ scaling to RoPE-paired offline calibration |
| **`SPATIAL`** | Paged KV Management (`block_size=16`) + Group-Wise 4-Bit CPU Host Storage | `ArkVale` + `FlexGen-KV` (`C1`) | Eliminates fragmentation; stores dormant pages in 4-bit CPU DRAM | Pins Layers `0–1` on GPU (`~256 MiB`); cuts Host RSS from `15.37 GiB` (`ArkVale`) to `< 4.5 GiB` |
| **`TEMPORAL`** | Vectorized `query_states` AABB Digest + Async Delta Fetching | `ArkVale` (`C1`) + Co-Design | Scores 16-token pages on GPU (`64 B/page`); fetches only missing delta pages ($K \le 8$) | Fixes `ArkVale`'s `key_states` bug via `query_states` + GQA Max-Pooling; cuts PCIe to `< 120 MB/tok` |

---

## 4. Consumer-GPU Resource & Memory Accounting (`Qwen3-4B`, 32K Context)

- **GPU Static Weights + CUDA Runtime:** `7,738.8 MiB` (`7.56 GiB`)
- **Pinned BF16 Hot Tier (`4` sinks + `512` window) + Layers `0–1` + AABB Digests (`< 20 MiB`):** `~350 MiB`
- **Target 32K Net KV+Aux VRAM:** `<= 1,600 MiB` (total peak `<= 9,350 MiB`)
- **32K Host CPU Pool (`g=32` INT4, `3.56×` compression):** `~1.29 GiB` raw KV tensors (`<= 4,500 MiB` Host RSS $\Delta$)

---

## 5. Exposed Engineering Knobs & Open Assumptions

1. **Knob 1 — Structural Codec:** `QServe KV4` (`4.5 b/scalar`) — *empirically falsified for LongMemEval (`48.7%`) and replaced by `CacheGen 8/4/4` in `01_tricache_cg.md`.*
2. **Knob 2 — Delta Page Cap:** `K <= 8` missing pages per decode step.
3. **Knob 3 — Pinned Early Layers:** Layers `0–1` pinned in BF16 on GPU (`~256 MiB`).

---

## 6. Quantitative Falsification Gates

| Metric | BF16 Baseline | Best WP-3 (Single) | `TriCache` Target Gate | Falsification Threshold |
|---|---:|---:|---:|---|
| **LongMemEval (150q)** | `99/150` (`66.0%`) | `101/150` (`InfiniGen` 16K) / `96/150` (`CacheGen` 32K) | **`>= 94/150` (`62.7%`)** | `< 90/150` (`< 60.0%`) |
| **Quality Regressions** | `0` | `4` (`InfiniGen` 16K) / `7` (`ShadowKV` 32K) | **`<= 5` Regressions** | `> 8` Regressions |
| **NIAH Exact Match (2K / 4K)** | `100% / 100%` | `100% / 100%` | **`100% / 100%`** | `< 100%` at any depth |
| **32K Net KV+Aux VRAM** | `5,486 MiB` | `829 MiB` (`EpiCache`) | **`<= 1,600 MiB`** | `> 1,900 MiB` |
| **32K Total Peak VRAM** | `13,225 MiB` | `8,567.4 MiB` (`EpiCache`) | **`<= 9,350 MiB`** | `> 9,650 MiB` |
| **32K Decode TPOT** | `29.17 ms` | `20.95 ms` (`StreamingLLM`) | **`<= 38.0 ms`** | `> 45.0 ms/tok` |
| **32K Decode PCIe** | `0 MB/tok` | `0.01 MB/tok` (`CacheGen`) | **`<= 100 MB/tok`** | `> 150 MB/tok` |
| **32K Host DRAM RSS $\Delta$** | `1,082.4 MiB` | `2,341.3 MiB` (`CacheGen`) | **`<= 4,500 MiB`** | `> 6,000 MiB` |

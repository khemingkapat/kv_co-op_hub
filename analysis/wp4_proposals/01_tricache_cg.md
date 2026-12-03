# Proposal (Variant A): `TriCache-CG` — Query-AABB Paging + `CacheGen` Layer-Tiered Anchor-Delta Co-Optimization

> **Status:** Active WP-4 Candidate Proposal (Variant A)  
> **Variant Role:** Balanced Page-Level Recall (`query_states` AABB + `CacheGen 8/4/4` Anchor-Delta)  
> **Lineage / Supersedes:** Supersedes [`05_tricache_qserve_superseded.md`](05_tricache_qserve_superseded.md) (`TriCache` w/ `QServe KV4`) following WP-3 fidelity synthesis  
> **Empirical Anchor:** [`analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md) & [`results/wp3_reference/wp3_profiles/cachegen.md`](../../results/wp3_reference/wp3_profiles/cachegen.md)  
> **Target Runtime & Hardware Budget:** **vLLM** PagedAttention (`block_size = 16`) on `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, BF16 unmodified weights) under `16.0 GiB` RTX 4090 Slurm cap, scaling to `8.0 GiB` RTX 4060 / `16 GiB` Host RAM  
> **Authors:** Sirawat (`@New-Sirawat`) & Khemingkapat (`@khemingkapat`)

---

## 1. Executive Summary & Design Motivation

In the initial `TriCache` proposal ([`05_tricache_qserve_superseded.md`](05_tricache_qserve_superseded.md)), dormant and recalled 16-token pages were compressed using `QServe KV4` (`4.5 b/scalar`, $g=32$ INT4 + SmoothAttention). However, the canonical WP-3 evaluation revealed a sharp precision cliff:
- **`QServe KV4` (`4.5 b/scalar`):** Dropped to **`48.7%` LongMemEval (`73/150`, `29` regressions, `20.0%` `cross_session_reasoning`)**—well below `TriCache`'s `>= 62.7%` (`94/150`) target gate.
- **`CacheGen` (`6.392 b/scalar`, `shallow=8, mid=4, deep=4`, `anchor_group_size=10`):** Achieved **`64.0%` LongMemEval (`96/150`, `10` regressions, `36.7%` `cross_session_reasoning`, `90.0%` `fact_recall`, `76.7%` `information_update`, `96.7%` `unanswerable_refusal`, `100%/100%` NIAH)**—a **`+15.3 pp`** fidelity advantage.

**`TriCache-CG`** keeps `TriCache`'s **ArkVale `query_states` AABB selection + async delta prefetch + BF16 hot tier**, and substitutes `QServe KV4` with **`CacheGen` `8/4/4` layer-tiered anchor-delta compression** aligned to 16-token pages:
1. **Fixes `CacheGen`'s VRAM & Decode Bottleneck:** Standalone `CacheGen` keeps all 32K tokens on GPU (`3,039 MiB` Net KV+Aux VRAM) and dequantizes all 32K tokens every step (`80.20 ms` TPOT). `TriCache-CG` caps active GPU tokens at `<= 2,048` (`<= 1,600 MiB` Net KV+Aux), running anchor-delta dequantization on **`~16×` fewer tokens**.
2. **Fixes `ArkVale`'s 16K Host-RAM OOM & Indexing Bug:** `CacheGen` `8/4/4` compresses CPU pages **`2.50×`** (`~1.84 GiB` raw 32K CPU KV vs. `ArkVale`'s `15.37 GiB` Host RSS $\Delta$ at 16K), unblocking 32K within `<= 4.5 GiB` Host RSS $\Delta$, while `query_states` + GQA max-pooled AABB scoring fixes `ArkVale`'s `key_states` bug (`34` regressions).

---

## 2. Architectural Blueprint

```mermaid
flowchart TD
    Q["Current Query Token Q (Layer l)"] --> Split{"GQA Attention Scope"}

    subgraph STRUCTURAL_TIER["1. STRUCTURAL AXIS (GPU Hot Tier + CacheGen 8/4/4)"]
        direction TB
        Sink["4 Attention Sinks (BF16)"]
        Window["512 Local Recent Window (BF16)"]
        ActiveCG["Resident Active Pages (<= 2,048 tok)<br/>(CacheGen 8/4/4 Anchor-Delta Unpacked)"]
    end

    subgraph TEMPORAL_TIER["2. TEMPORAL AXIS (GPU Predictive Recall Index)"]
        direction TB
        AABB["Vectorized 16-Token AABB Digests<br/>(query_states + GQA Max-Pooling, <20 MiB)"]
        TopK["Top-K Relevant Page Selector<br/>(Only Missing Delta Pages, K <= 8)"]
    end

    subgraph SPATIAL_TIER["3. SPATIAL AXIS (Host DRAM Paged Pool)"]
        direction TB
        CPUPool["Pinned CPU Page Pool<br/>(CacheGen 8/4/4: 6.392 b/scalar, ~1.84 GiB @ 32K)"]
        AsyncStream["Async Non-Blocking CUDA Stream<br/>(2.5x Smaller Payload Overlapped with Compute)"]
    end

    Split -->|"Immediate Dense Attention"| STRUCTURAL_TIER
    Q -->|"Online Query Scoring"| AABB
    AABB --> TopK
    TopK -->|"Page Fault / Delta Request"| AsyncStream
    CPUPool <-->|"Staged CacheGen 8/4/4 Pages"| AsyncStream
    AsyncStream -->|"Paging In Only Needed Blocks"| ActiveCG
    STRUCTURAL_TIER --> SDPA["vLLM PagedAttention / SDPA Compute"]
```

---

## 3. 3-Axis Component Allocation

| Axis | Component | Source | Role in `TriCache-CG` | WP-3 Fix Applied |
|---|---|---|---|---|
| **`STRUCTURAL`** | Attention Sinks (`4`) + Local Window (`512`) + Pinned Layers `0–1` | `StreamingLLM` | Guarantees local syntax, `relative_timeframe`, and softmax stability in lossless BF16 | Prevents `CacheGen`'s local quantization drift and `ArkVale`'s missing hot window |
| **`STRUCTURAL`** | Layer-Tiered Anchor-Delta Compression (`shallow=8, mid=4, deep=4`, `6.392 b/scalar`) | `CacheGen` | Compresses dormant & recalled 16-token pages (`1–2` anchors + deltas per page) | Replaces `QServe KV4` (`48.7%`) with proven `64.0%` (`10` reg) fidelity |
| **`SPATIAL`** | Paged KV Pool (`block_size=16`) in Pinned Host DRAM | `ArkVale` + vLLM | Eliminates fragmentation and stores dormant `CacheGen` pages in CPU RAM | Cuts `ArkVale`'s `15.37 GiB` Host RSS $\Delta$ (`-9` at 32K) to `<= 4.5 GiB` (`~1.84 GiB` raw KV) |
| **`TEMPORAL`** | Vectorized `query_states` AABB Digest (`64 B/page`) + Async Delta Fetching | `ArkVale` + Co-Design | Recalls only Top-$K$ missing pages asynchronously; dequantizes `<= 2,048` active tokens | Fixes `ArkVale`'s `key_states` bug; cuts `CacheGen`'s `80.20 ms` TPOT by `~16×` fewer active tokens |

---

## 4. Consumer-GPU Resource & Memory Accounting (`Qwen3-4B`, 32K Context)

- **GPU Static Weights + CUDA Runtime:** `7,738.8 MiB` (`7.56 GiB`)
- **Pinned BF16 Hot Tier (`4` sinks + `512` window) + Layers `0–1`:** `~330 MiB`
- **Resident Active Pages (`<= 2,048` tokens, `CacheGen 8/4/4` unpacked):** `~288 MiB`
- **Vectorized AABB Digests (`64 B/page` across 2,048 pages):** `< 20 MiB`
- **Target 32K Net KV+Aux VRAM:** **`<= 1,600 MiB`** (total peak `<= 9,350 MiB`, fitting comfortably inside `16.0 GiB` RTX 4090 and scaling to `8.0 GiB` RTX 4060 with `Qwen3-1.7B`)
- **32K Host CPU Pool (`CacheGen 8/4/4`, `2.50×` compression):** `~1.84 GiB` raw KV tensors (`<= 4.5 GiB` Host RSS $\Delta$, safely under `16 GiB` consumer RAM)

---

## 5. Exposed Engineering Knobs & Open Assumptions

1. **Knob 1 — Active GPU Page Budget:** `<= 2,048` active tokens (`K <= 8` delta pages/step) *vs.* `<= 3,072` tokens.
2. **Knob 2 — `CacheGen` Anchor-Group Alignment:** Aligning `anchor_group_size` (`8` or `16`) cleanly to vLLM's `block_size = 16` page boundaries.
3. **Knob 3 — Pinned Early Layers:** Pinning Layers `0–1` in BF16 on GPU (`~256 MiB`) *vs.* Layer `0` only.
4. **Primary Assumption to Test:** *Does `query_states` AABB selection + `CacheGen 8/4/4` preserve `>= 62.7%` LongMemEval (`<= 5–7` regressions) while cutting `CacheGen`'s `80.20 ms` TPOT to `<= 40–55 ms`?*

---

## 6. Quantitative Falsification Gates

| Metric | Dense Baseline | Standalone `CacheGen` (32K) | `TriCache-CG` Target Gate | Falsification Threshold (Reject If Violated) |
|---|---:|---:|---:|---|
| **LongMemEval (150q)** | `99/150` (`66.0%`) | `96/150` (`64.0%`) | **`>= 94/150` (`>= 62.7%`)** | `< 90/150` (`< 60.0%`) |
| **Quality Regressions** | `0` | `10` | **`<= 5–7` Regressions** | `> 8` Regressions |
| **NIAH Exact Match (2K / 4K)** | `—` | `100% / 100%` | **`100% / 100%`** | `< 100%` at any depth |
| **32K Net KV+Aux VRAM** | `5,486 MiB` | `3,039 MiB` | **`<= 1,600 MiB`** | `> 2,000 MiB` |
| **32K Host DRAM RSS $\Delta$** | `1,082 MiB` | `2.29 GiB` | **`<= 4.5 GiB`** | `> 6.0 GiB` |
| **32K Decode TPOT / PCIe** | `29.17 ms` / `0` | `80.20 ms` / `0.01 MB/tok` | **`<= 40–55 ms` / `<= 100 MB/tok`** | TPOT `> 60 ms` or decode PCIe `> 150 MB/tok` |

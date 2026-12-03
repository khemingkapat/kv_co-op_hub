# Proposal (Variant B): `EpiCache-3Axis` — Latency-First Turn-Level Episode Routing + 4-Bit CPU Bank

> **Status:** Active WP-4 Candidate Proposal (Variant B)  
> **Variant Role:** Latency-First Pole (Turn-Level Co-Design, `0 MB/tok` Decode PCIe)  
> **Lineage / Supersedes:** Extracted from [`PROPOSAL_WP4_KHEM_METHODS.md`](README.md) into unified WP-4 schema  
> **Empirical Anchor:** [`analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md) (`kv_bench@2a9338a`)  
> **Target Runtime & Hardware Budget:** **vLLM** PagedAttention (`block_size = 16`) on `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, BF16 unmodified weights) under `16.0 GiB` RTX 4090 Slurm cap, scaling to `8.0 GiB` RTX 4060 / `16 GiB` Host RAM  
> **Authors:** Khemingkapat (`@khemingkapat`)

---

## 1. Executive Summary & Design Motivation

**`EpiCache-3Axis`** is the **Latency-First Pole** of the WP-4 candidate suite. Its core bet is to move all CPU↔GPU PCIe transfers to the **user-turn boundary** (once per query, overlapped with prompt prefill) by routing composable semantic episodes onto vLLM's 16-token blocks—achieving **`0 MB/tok` PCIe during autoregressive decode** and near-native vLLM TPOT.

In WP-3, standalone `EpiCache` achieved the lowest GPU memory footprint (`8,567.4 MiB` peak VRAM, `829 MiB` net KV+aux, `4.02 s` TTFT), but suffered `269.33 ms` TPOT (`77.91 MB/tok` PCIe) and a `28.7%` (`43/150`, `58` regressions) LongMemEval ceiling due to single-window eviction without multi-episode routing. **`EpiCache-3Axis`** resolves these consumer-GPU blind spots by pairing `g=32` INT4 CPU episodes with composable Top-$k$ (`k=2`) vLLM block routing and a single-pass in-model centroid router.

---

## 2. Architectural Blueprint

```mermaid
flowchart TD
    UserQ["Incoming User Query (Turn t)"] --> Router["In-Model Centroid Router<br/>(Zero External 0.6B Embedder)"]
    UserQ --> Prefill["GPU Query Prefill<br/>(Compute Stream)"]

    subgraph SPATIAL_TIER["SPATIAL AXIS: 4-Bit CPU Episode Bank (Pinned Host RAM)"]
        EpBank["Dormant Semantic Episodes<br/>(4-Bit g=32 INT4 K+V, 3.56x Smaller)"]
    end

    subgraph TEMPORAL_TIER["TEMPORAL AXIS: Turn-Boundary Async Prefetch"]
        TopKEp["Top-k Episode Selector<br/>(k=2-3 for Cross-Session Synthesis)"]
        AsyncLoad["Non-Blocking CUDA Copy Stream<br/>(Overlapped with Query Prefill)"]
    end

    subgraph STRUCTURAL_TIER["STRUCTURAL AXIS: vLLM GPU Active Block Table (block_size=16)"]
        HotTier["Pinned BF16 Hot Tier<br/>(4 Sinks + 512-1024 Recent Window)"]
        ActiveEp["Composed Top-k Episode Blocks<br/>(Dequantized/Active vLLM KV Blocks)"]
    end

    Router -->|"Cosine Match (<1 ms)"| TopKEp
    TopKEp -->|"Fetch Only Unloaded Episodes (~7-25 ms)"| AsyncLoad
    EpBank <-->|"4-Bit HtoD Payload (~81 MiB / 2K tok)"| AsyncLoad
    AsyncLoad --> ActiveEp
    Prefill --> HotTier
    HotTier --> Decode["vLLM PagedAttention Decode<br/>(ZERO Decode PCIe, Native TPOT)"]
    ActiveEp --> Decode
```

---

## 3. 3-Axis Component Allocation

| Axis | Component | Source | Role in `EpiCache-3Axis` | Extension Beyond Original Paper (ICML '26) |
|---|---|---|---|---|
| **`STRUCTURAL`** | Pinned BF16 Hot Tier (`4` sinks + `512–1024` recent) | `StreamingLLM` (`C1`) | Guarantees syntactic stability & protects current query/decode tokens | Prevents WP-3 single-window collapse |
| **`STRUCTURAL`** | Group-Wise INT4 (`g=32`) + Optional Layer-Sensitivity Budget | `QServe KV4` (`C2`) + `EpiCache` | Compresses dormant CPU episodes `3.56×`; optionally allocates more blocks to sensitive layers | Cuts Host RAM `3.56×` and consumer PCIe swap time `3.56×` (`~81 MiB` / 2K tok ≈ `7–10 ms`) |
| **`SPATIAL`** | Pinned 4-Bit CPU Episode Bank + vLLM 16-Token Block Pool | `FlexGen-KV` (`C1/C2`) + vLLM | Maps composable Top-$k$ (`k=2`) episodes directly onto vLLM physical blocks (`block_size=16`) | Replaces monolithic Top-1 swap, directly targeting `cross_session_reasoning` |
| **`TEMPORAL`** | Single-Pass In-Model Centroid Router + Prefill-Overlapped Async DMA | New Co-Design | Routes once per turn (`<1 ms`), prefetches missing episodes asynchronously → **`0 MB/tok` decode PCIe** | Eliminates separate `0.6B` embedder (`~1.2 GiB` VRAM) and $E\times$ offline prefill passes |

---

## 4. Consumer-GPU Resource & Memory Accounting (`Qwen3-4B`, 32K Context)

- **GPU Static Weights + CUDA Runtime:** `7,738.8 MiB` (`7.56 GiB`)
- **Active GPU Budget (`M ∈ {2048, 3072, 4096}` tokens: BF16 hot window + composed Top-$k$ episodes):** `~288–576 MiB`
- **Target 32K Net KV+Aux VRAM:** **`<= 1,300 MiB`** (lowest GPU footprint among all WP-4 variants)
- **32K Host CPU Pool (`g=32` INT4 episodes, `3.56×` compression):** `~1.29 GiB` raw KV tensors (`<= 2,500 MiB` Host RSS $\Delta$)
- **32K Decode PCIe Traffic:** **`0 MB/tok` during decode** (turn-switch burst `<= 100 MiB`, overlapped with prefill)

---

## 5. Exposed Engineering Knobs & Open Assumptions

1. **Knob 1 — Episode Segmentation:** Natural conversation turn/session boundaries *vs.* fixed-size chunk K-Means (`E = 4, 8, 16`).
2. **Knob 2 — Multi-Episode Composition ($k$):** `k = 1` *vs.* `k = 2` *vs.* cosine-similarity threshold (critical for `cross_session_reasoning`).
3. **Knob 3 — Active GPU Budget:** Total active GPU tokens `M ∈ {2048, 3072, 4096}`.
4. **Knob 4 — Layer Sensitivity Allocation:** Uniform per-layer budget (vLLM-native) *vs.* offline cosine-calibrated sensitivity $s_\ell = 1 - \sigma_\ell$.
5. **Primary Assumption to Test:** *Can Top-$k$ multi-episode routing + a BF16 recent window achieve $\ge 60\%$ on LongMemEval (`cross_session_reasoning` included) without per-token PCIe fetching?*

---

## 6. Quantitative Falsification Gates

| Metric | PyTorch BF16 Baseline | `EpiCache-3Axis` Target Gate | Falsification Threshold (Reject If Violated) |
|---|---:|---:|---|
| **LongMemEval (150q)** | `99/150` (`66.0%`) | **`>= 90/150` (`>= 60.0%`)** | `< 87/150` (`< 58.0%`) |
| **Quality Regressions** | `0` | **`<= 10` Regressions** | `> 13` Regressions |
| **NIAH Exact Match (2K / 4K)** | `100% / 100%` | **`100% / 100%`** | `< 100%` at any depth |
| **32K Net KV+Aux VRAM** | `5,486 MiB` | **`<= 1,300 MiB`** | `> 1,600 MiB` |
| **32K Host DRAM RSS $\Delta$** | `1,082 MiB` | **`<= 2,500 MiB`** | `> 3,500 MiB` |
| **32K Decode TPOT** | `29.17 ms` *(PyTorch)* | **`<= 1.15×` native vLLM** | `> 1.35×` native vLLM |
| **32K Decode PCIe Traffic** | `0 MB/tok` | **`0 MB/tok`** *(turn burst `<= 100 MiB`)* | `> 0 MB/tok` during decode |

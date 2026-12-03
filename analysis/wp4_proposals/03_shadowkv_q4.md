# Proposal (Variant C): `ShadowKV-Q4` — Quality-First Cross-Head SVD Keys + 4-Bit Paged CPU Value Bank

> **Status:** Active WP-4 Candidate Proposal (Variant C)  
> **Variant Role:** Quality-First Pole (Block-Level Co-Design, Value-Only 4-Bit Offload)  
> **Lineage / Supersedes:** Extracted from [`PROPOSAL_WP4_KHEM_METHODS.md`](README.md) into unified WP-4 schema  
> **Empirical Anchor:** [`analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md) (`kv_bench@2a9338a`)  
> **Target Runtime & Hardware Budget:** **vLLM** PagedAttention (`block_size = 16`) on `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, BF16 unmodified weights) under `16.0 GiB` RTX 4090 Slurm cap, scaling to `8.0 GiB` RTX 4060 / `16 GiB` Host RAM  
> **Authors:** Khemingkapat (`@khemingkapat`)

---

## 1. Executive Summary & Design Motivation

**`ShadowKV-Q4`** is the **Quality-First Pole** of the WP-4 candidate suite. Its core bet is to keep **100% of 32K context searchable at every decode step** via cross-head pre-RoPE SVD Keys on GPU + a **4-bit quantized CPU Value bank** aligned to vLLM's 16-token blocks—preserving `ShadowKV`'s LongMemEval accuracy (`95/150 = 63.3%`, `7` regressions) while slashing its `6.49 GiB` (`6,645.5 MiB`) Host RSS and `197.0 MB/tok` PCIe traffic by `3.56×` and cutting its `145.24 ms` TPOT.

In WP-3, standalone `ShadowKV` exposed `13,224.9 MiB` Peak VRAM (`5,486 MiB` net KV+aux), `6,645.5 MiB` Host RSS, `197.0 MB/tok` PCIe, `145.24 ms` TPOT, and `7.32 s` TTFT. **`ShadowKV-Q4`** resolves these consumer-GPU and vLLM blind spots by quantizing only the offloaded CPU Value bank (`g=32` INT4), aligning to 16-token vLLM blocks, expanding the BF16 anchor tier (`4` sinks + `0.3%` outliers + `256` local window), and accelerating prefill SVD.

---

## 2. Architectural Blueprint

```mermaid
flowchart TD
    Q["Decode Query Q (Layer l)"] --> Landmarks["GPU Block Digest Scoring<br/>(GQA Max-Pooled over 16-Tok Blocks)"]
    Landmarks --> TopK["Top-K Block Selector + LRU Hit/Miss Diff<br/>(~60% Step-to-Step Reuse)"]

    subgraph STRUCTURAL_TIER["STRUCTURAL AXIS: GPU Compressed Keys & Lossless Anchors"]
        Anchors["Expanded BF16 Anchor Tier<br/>(4 Sinks + 0.3% Outliers + 256 Local Window)"]
        SVDKeys["Cross-Head Pre-RoPE SVD Keys<br/>(r=160 across 1024-dim = 6.4x Smaller, real rope_theta)"]
    end

    subgraph SPATIAL_TIER["SPATIAL AXIS: 4-Bit CPU Value Bank (Pinned Host RAM)"]
        CPUVal["4-Bit Group-Quantized Values Only<br/>(g=32 INT4, 3.56x Less Host RAM & PCIe)"]
    end

    subgraph TEMPORAL_TIER["TEMPORAL AXIS: Dual-Stream Overlap & Bounded LRU Cache"]
        StreamV["CUDA Copy Stream<br/>(Async HtoD 4-Bit Value Fetch: <=40 MB/tok)"]
        StreamK["CUDA Compute Stream<br/>(Concurrent Key Recon: A @ B + RoPE)"]
        LRU["Fixed-Capacity LRU GPU Block Cache<br/>(vLLM 16-Tok Blocks, Capped <= 2K Tokens)"]
    end

    TopK -->|"Missed Blocks (~40%)"| StreamV
    TopK -->|"Missed Blocks (~40%)"| StreamK
    CPUVal -->|"4-Bit Value Slice"| StreamV
    SVDKeys -->|"A_slice @ B + RoPE"| StreamK
    StreamV -->|"Dequant & Insert"| LRU
    StreamK -->|"Insert Reconstructed K"| LRU
    Anchors --> Attn["vLLM PagedAttention Decode"]
    LRU --> Attn
```

---

## 3. 3-Axis Component Allocation

| Axis | Component | Source | Role in `ShadowKV-Q4` | Extension Beyond Original Paper (A100 Server) |
|---|---|---|---|---|
| **`STRUCTURAL`** | Cross-Head Pre-RoPE SVD Keys (`r=160`, `1024 → 160`) + Expanded BF16 Anchors (`4` sinks + `0.3%` outliers + `256` local) | `ShadowKV` (`C1/C2`) | Compresses all 32K Keys `6.4×` on GPU with real `rope_theta = 1,000,000`; protects multi-turn recent context | Expands tiny `32`-tok local window to `256` to prevent `cross_session_reasoning` / `information_update` regressions |
| **`SPATIAL`** | 4-Bit (`g=32` INT4) Pinned CPU Value Bank + vLLM 16-Token Block Alignment | `ShadowKV` (`C3`) + `QServe/FlexGen` | Keeps 100% of Values offloaded in `3.56×` smaller Host RAM (`~1.5 GiB` at 32K) aligned to vLLM blocks | Cuts Host RSS (`6.49 GiB → <= 3.5 GiB`) & HtoD PCIe `3.56×`; replaces `chunk_size=8` non-paged buffers |
| **`TEMPORAL`** | Bounded LRU GPU Block Cache (`<= 2,048` tok) + Dual-Stream Async Overlap + Fast SVD | `ShadowKV` (`C3`) + New Co-Design | Overlaps 4-bit `V` DMA (`<= 40 MB/tok`) with `A @ B + RoPE` on compute stream | Uses `svd_lowrank` / offline-calibrated shared basis $B$ to cut prefill SVD TTFT |

---

## 4. Consumer-GPU Resource & Memory Accounting (`Qwen3-4B`, 32K Context)

- **GPU Static Weights + CUDA Runtime:** `7,738.8 MiB` (`7.56 GiB`)
- **Cross-Head Pre-RoPE SVD Keys (`r=160`, `6.4×` smaller) + Landmarks + Expanded BF16 Anchors:** `~720 MiB`
- **Bounded LRU GPU Block Cache (`<= 2,048` active tokens):** `~288 MiB`
- **Target 32K Net KV+Aux VRAM:** **`<= 1,800 MiB`** (down from `5,486 MiB` in standalone `ShadowKV`)
- **32K Host CPU Value Bank (`g=32` INT4, `3.56×` compression):** `~5.3 GiB → ~1.5 GiB` raw Values (**`<= 3,500 MiB` Host RSS $\Delta$**, down from `6,645.5 MiB`)
- **32K Decode PCIe Traffic:** **`<= 40 MB/tok`** (down from `197.0 MB/tok`)

---

## 5. Exposed Engineering Knobs & Open Assumptions

1. **Knob 1 — CPU Value Precision:** `INT4 (g=32)` *vs.* `FP8` *vs.* `BF16` fallback.
2. **Knob 2 — Block Scoring Digest:** Paired `2×8` mean landmarks *vs.* 16-token AABB box digest (`c ± r_mean`).
3. **Knob 3 — SVD Rank & Basis Mode:** `r ∈ {128, 160}` and exact `svd` *vs.* `svd_lowrank` *vs.* offline-calibrated shared $B$.
4. **Knob 4 — Active LRU Budget & Local Anchor:** `topk_tokens ∈ {1024, 2048}` and `local_window ∈ {32, 256}`.
5. **Primary Assumption to Test:** *Does 4-bit CPU Value quantization + `r=160` cross-head SVD keep LongMemEval $\ge 63.3\%$ (`≥ 95/150`, `≤ 4` regressions) while keeping 32K Net KV VRAM $\le 1.8\text{ GiB}$, Host RSS $\le 3.5\text{ GiB}$, and decode PCIe $\le 40\text{ MB/tok}$?*

---

## 6. Quantitative Falsification Gates

| Metric | PyTorch BF16 Baseline | `ShadowKV-Q4` Target Gate | Falsification Threshold (Reject If Violated) |
|---|---:|---:|---|
| **LongMemEval (150q)** | `99/150` (`66.0%`) | **`>= 95/150` (`>= 63.3%`)** | `< 94/150` (`< 62.7%`) |
| **Quality Regressions** | `0` | **`<= 4` Regressions** | `> 7` Regressions |
| **NIAH Exact Match (2K / 4K)** | `100% / 100%` | **`100% / 100%`** | `< 100%` at any depth |
| **32K Net KV+Aux VRAM** | `5,486 MiB` | **`<= 1,800 MiB`** | `> 2,000 MiB` |
| **32K Host DRAM RSS $\Delta$** | `1,082 MiB` | **`<= 3,500 MiB`** | `> 4,500 MiB` |
| **32K Decode TPOT** | `29.17 ms` *(PyTorch)* | **`<= 55 ms/tok`** | `> 60 ms/tok` |
| **32K Decode PCIe Traffic** | `0 MB/tok` | **`<= 40 MB/tok`** | `> 55 MB/tok` |

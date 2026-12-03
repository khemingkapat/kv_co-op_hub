# Proposal (Variant D): `SpecCache-Q4` (`InfiniGen-3Axis`) — Inter-Layer Speculative Channel Proxy + 4-Bit Paged CPU Pool

> **Status:** Active WP-4 Candidate Proposal (Variant D)  
> **Variant Role:** Inter-Layer Speculative Lookahead ($\ell-1 \to \ell$) + Zero Online SVD Prefill Cost  
> **Lineage / Supersedes:** Standardized from `PROPOSAL_WP4_SPECCACHE_INFINIGEN_3AXIS.md` into unified WP-4 schema  
> **Empirical Anchor:** [`analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md) & [`analysis/wp3/techniques/infinigen.md`](../wp3/techniques/infinigen.md)  
> **Target Runtime & Hardware Budget:** **vLLM** PagedAttention (`block_size = 16`) on `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, BF16 unmodified weights) under `16.0 GiB` RTX 4090 Slurm cap, scaling to `8.0 GiB` RTX 4060 / `16 GiB` Host RAM  
> **Authors:** Sirawat (`@New-Sirawat`)

---

## 1. Executive Summary & Design Motivation

In the canonical WP-3 evaluation, `InfiniGen` emerged as the **single highest-quality, lowest-regression method across all 11 WP-3 techniques**:
- **#1 Overall Accuracy:** **`101/150 (67.3%)`** on LongMemEval (beating `CacheGen` `64.0%`, `ShadowKV` `63.3%`, and Dense BF16 Baseline `99/150 = 66.0%`), though capped at **`16K` (`16,384` tokens)** due to host-RAM OOM.
- **Lowest Regression Count in WP-3:** Only **`4` quality regressions** (vs. `7` for `ShadowKV`, `10` for `CacheGen`, and `34` for `ArkVale`), with **`0` regressions** on `fact_recall` (`90.0%`), and the **highest `cross_session_reasoning` score in the entire study (`46.7%`**, `+3.4 pp` above Dense BF16).

**`SpecCache-Q4`** (`InfiniGen-3Axis`) complements Variants A–C without redundancy:
1. **Zero Online Prefill SVD:** Eliminates `ShadowKV`'s `15.22 s` SVD TTFT overhead via offline orthogonal weight skewing ($W'_Q = W_Q A, W'_K = W_K A$).
2. **Inter-Layer ($\ell-1 \to \ell$) Speculative Lookahead:** Hides async 4-bit page DMA behind Layer $\ell-1$'s entire FFN compute.
3. **Unblocks 32K Execution:** Replaces `InfiniGen`'s uncompressed `8.22 GiB` 16K CPU pool and `585.99 MB/tok` scattered gather with a `g=32` INT4 (`3.56×`) 16-token paged CPU pool and bounded GPU LRU cache.

---

## 2. Architectural Blueprint

```mermaid
flowchart TD
    ActPrev["Layer l-1 Post-Attention Residual (X_a^(l-1))"] --> SpecProj["Speculative Partial Query<br/>Q_hat_l = X_a^(l-1) * W_Q,l^partial<br/>(Concurrent with Layer l-1 FFN)"]
    SpecProj --> ProxyScore["Layer l GPU Proxy Scoring<br/>Score_l = Q_hat_l @ (K_l^partial)^T<br/>(30% Skewed Key Channels + 16-Tok Page Max-Pool)"]
    ProxyScore --> DeltaDiff["Dynamic Cutoff (tau = max - alpha)<br/>+ GPU LRU Hit/Miss Diff"]

    subgraph STRUCTURAL_TIER["STRUCTURAL AXIS: GPU Proxy & Lossless Hot Anchors"]
        HotTier["Pinned BF16 Hot Tier<br/>(4 Sinks + 256 Recent Window)"]
        KeyProxy["30% Skewed GPU Key Proxy<br/>(d_proxy=38/128, ~684 MiB @ 32K)<br/>+ Zero Prefill SVD Cost"]
    end

    subgraph SPATIAL_TIER["SPATIAL AXIS: 4-Bit Paged CPU Bank (vLLM 16-Tok Pages)"]
        CPUPool["4-Bit Group-Quantized K+V Pages<br/>(g=32 INT4, 3.56x Smaller: ~4.3 GiB RSS @ 32K)"]
    end

    subgraph TEMPORAL_TIER["TEMPORAL AXIS: Inter-Layer Async DMA + Bounded LRU"]
        AsyncDMA["CUDA Copy Stream<br/>(Prefetch Missed 4-Bit Pages Layer l<br/>Overlapped Behind Layer l-1 FFN)"]
        LRU["Fixed-Capacity GPU LRU Cache<br/>(vLLM 16-Tok Blocks, Capped <= 2K Tokens)"]
    end

    DeltaDiff -->|"Missed Pages Only (Delta)"| AsyncDMA
    CPUPool <-->|"4-Bit HtoD DMA (~100-180 MB/tok)"| AsyncDMA
    AsyncDMA -->|"Dequant & Insert"| LRU
    HotTier --> Attn["Layer l vLLM PagedAttention Decode<br/>(Zero Stall When DMA <= FFN Time)"]
    LRU --> Attn
    KeyProxy -.->|"Offline Skewed W'_Q, W'_K (Zero Loss)"| ProxyScore
```

---

## 3. 3-Axis Component Allocation

| Axis | Component | Source | Role in `SpecCache-Q4` | Consumer-GPU Fix Applied |
|---|---|---|---|---|
| **`STRUCTURAL`** | Offline Orthogonal Weight Rotation ($W'_Q = W_Q A, W'_K = W_K A$) + **30% Skewed GPU Key Proxy** (`d_proxy=38/128`) | `InfiniGen` (`C1`) | Concentrates dot-product energy into top 30% Key channels (`~684 MiB` at 32K) with zero online SVD cost | Preserves `InfiniGen`'s `4` regressions & `46.7%` `cross_session_reasoning` |
| **`STRUCTURAL`** | Pinned BF16 Hot Tier (`4` sinks + `256` recent, optional `H2O`) + **INT4 (`g=32`) SmoothQuant CPU Packing** | `StreamingLLM` + `QServe KV4` (`C2`) | Prevents recent/sink tokens from crossing PCIe; shrinks cold K+V `3.56×` | Fixes `InfiniGen`'s `8.22 GiB` 16K host-RAM OOM |
| **`SPATIAL`** | **vLLM 16-Token Paged CPU Pool** + **Bounded GPU LRU Cache (`<= 2,048` active tokens)** | `FlexGen-KV` (`C1`) + `ArkVale` / vLLM | Eliminates scattered token DMA overhead & caps Net KV+Aux VRAM at `~1.15–1.35 GiB` | Cuts `585.99 MB/tok` scattered gather to `<= 180 MB/tok` coalesced DMA |
| **`TEMPORAL`** | **Inter-Layer Lookahead ($\ell-1 \to \ell$)** ($\tau = \max(\hat{S}) - \alpha$) + **Delta-Only Async CUDA Copy Stream** | `InfiniGen` (`C3`) + New Co-Design | Overlaps missed 4-bit page DMA behind Layer $\ell-1$ FFN compute | Eliminates synchronous CPU gather stall (`375.48 ms` → `<= 45 ms`) |

---

## 4. Consumer-GPU Resource & Memory Accounting (`Qwen3-4B`, 32K Context)

- **GPU Static Weights + CUDA Runtime:** `7,738.8 MiB` (`7.56 GiB`)
- **30% GPU Key Proxy ($L=36, H_{KV}=8, d_{\text{proxy}}=38$, BF16):** $32,768 \times 36 \times 8 \times 38 \times 2\text{ B} \approx \mathbf{684\text{ MiB}}$
- **Partial Query Weights ($W_{Q,\ell}^{\text{partial}}$) + Metadata:** $\mathbf{\approx 45\text{ MiB}}$
- **Pinned BF16 Hot Tier + Bounded GPU LRU Cache (`2,048` total active tokens @ `144 KiB/tok`):** $\mathbf{288\text{ MiB}}$
- **Target 32K Net KV+Aux VRAM:** **`~1,017–1,350 MiB`** (`<= 1,400 MiB` gate, total peak `~8.55 GiB` vs. `16.0 GiB` cap)
- **32K Host CPU Pool (`g=32` INT4 K+V):** $4,608\text{ MiB} / 3.56 \approx \mathbf{1,294\text{ MiB}}$ cache tensors + runtime RSS (**`<= 4,500 MiB` Host RSS $\Delta$**, safely under `16 GiB` consumer RAM)

---

## 5. Exposed Engineering Knobs & Open Assumptions

1. **Knob 1 — Proxy Channel Ratio (`k_proxy_ratio`):** `0.20` (`456 MiB` @ 32K) *vs.* `0.25` *vs.* `0.30` (`684 MiB` @ 32K).
2. **Knob 2 — Speculative Selection Granularity:** Exact token indices aggregated to **16-token vLLM pages** (max-score per page) *vs.* page-mean proxy.
3. **Knob 3 — Prefetch Cap & Cutoff:** Relative softmax cutoff `alpha ∈ {4.0, 5.0}` with bounded GPU LRU cache `topk_tokens ∈ {1024, 2048}`.
4. **Knob 4 — Layer-0 Handling:** Keep Layer `0` (no $\ell-1$ predecessor FFN) exempt on GPU (`~128 MiB`) or scored synchronously with $Q_0$.

---

## 6. Quantitative Falsification Gates

| Metric | PyTorch BF16 Baseline | `SpecCache-Q4` Target Gate | Falsification Threshold (Reject If Violated) |
|---|---:|---:|---|
| **LongMemEval (150q)** | `99/150` (`66.0%`) | **`>= 95/150` (`>= 63.3%`)** | `< 91/150` (`< 60.7%`) |
| **Quality Regressions** | `0` | **`<= 4` Regressions** | `> 7` Regressions |
| **NIAH Exact Match (2K / 4K)** | `100% / 100%` | **`100% / 100%`** | `< 100%` at any depth |
| **32K Net KV+Aux VRAM** | `5,486 MiB` | **`<= 1,400 MiB`** | `> 1,750 MiB` |
| **32K Host DRAM RSS $\Delta$** | `1,082 MiB` | **`<= 4,500 MiB`** | `> 6,000 MiB` |
| **32K Decode TPOT** | `29.17 ms` *(PyTorch)* | **`<= 45 ms/tok`** (`<= 1.6×` native vLLM) | `> 60 ms/tok` |
| **32K Decode PCIe Traffic** | `0 MB/tok` | **`<= 180 MB/tok`** | `> 250 MB/tok` |

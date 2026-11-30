# Proposal (Candidate 4/5): `SpecCache-Q4` (`InfiniGen-3Axis`) — Inter-Layer Speculative Channel Proxy + 4-Bit Paged CPU Pool for WP-4

> **Prepared by:** Sirawat (`@New-Sirawat`) & Team Discussion Draft *(follow-up to [`PROPOSAL_WP4_TRI_AXIS_CO_OPTIMIZATION.md`](PROPOSAL_WP4_TRI_AXIS_CO_OPTIMIZATION.md) & [`PROPOSAL_WP4_KHEM_METHODS.md`](PROPOSAL_WP4_KHEM_METHODS.md))*  
> **Status:** New Candidate Proposal *(completing the $\le 5$ advisor hypothesis bound alongside `EpiCache-3Axis`, `TriCache`, `ShadowKV-Q4`, and `Hot-BF16 + SmoothINT4`)*  
> **Empirical Anchor:** [`analysis/wp3/CONSOLIDATED_PATTERN_REPORT.md`](../wp3/CONSOLIDATED_PATTERN_REPORT.md) & [`analysis/wp3/techniques/infinigen.md`](../wp3/techniques/infinigen.md) (`kv_bench@78ce018`, PR #60 / Slurm Job `30848`)  
> **Target Runtime & Model:** **vLLM** PagedAttention (`block_size = 16`) on `Qwen/Qwen3-4B-Instruct-2507` ($L=36,\; H_Q=32,\; H_{KV}=8,\; D=128$, BF16 unmodified weights) under `16.0 GiB` RTX 4090 Slurm cap, scaling to `8.0 GiB` RTX 4060 / `16 GiB` Host RAM.

---

## Executive Summary: Why `SpecCache-Q4` (`InfiniGen-3Axis`) Fills the Missing WP-4 Gap

In our **pre-PR #60** WP-4 proposals (`TriCache`, `EpiCache-3Axis`, `ShadowKV-Q4`), `InfiniGen` was overlooked because it still suffered from an unfixed `key_states` proxy bug (`13` regressions) and prefill VRAM bloat (`13,910 MiB`).

However, **after PR #60 (`kv_bench@78ce018`, Job `30848`)**, `InfiniGen` emerged as the **single highest-quality, lowest-regression method across all 11 WP-3 techniques**:
- **#1 Overall Accuracy:** **`100/150 (66.67%)`** on LongMemEval (matching `ShadowKV` at #1 and beating Dense BF16 Baseline `99/150 = 66.00%`).
- **Lowest Regression Count in WP-3:** Only **`2` quality regressions** (vs. `3` for `ShadowKV` and `7` for `ArkVale`), with **`0` regressions** on `fact_recall` (`90.0%`), `information_update` (`66.7%`), and `relative_timeframe` (`30.0%`), and the **highest `cross_session_reasoning` score in the entire study (`50.0%`**, `+6.67 pp` above Dense BF16!).
- **VRAM Efficiency Confirmed:** Eliminating prefill bloat dropped 32K Peak Alloc by `-4,253.5 MiB` (`13,910 -> 9,656.5 MiB`; **`1,918 MiB`** net KV+Aux VRAM).

**Why `SpecCache-Q4` (`InfiniGen-3Axis`) complements our existing 3 proposals without redundancy:**
1. **Vs. `EpiCache-3Axis` (Turn-Level):** Keeps **100% of 32K context searchable at every decode step** (`2` QR, `50.0%` `cross_session_reasoning`) instead of risking coarse turn-boundary routing drops.
2. **Vs. `ShadowKV-Q4` (Intra-Layer SVD):** Requires **zero online SVD during prefill** (eliminating `ShadowKV`'s `15.22 s` SVD TTFT overhead via offline orthogonal weight skewing $W'_Q = W_Q A, W'_K = W_K A$) and unlocks **inter-layer ($\ell-1 \to \ell$) speculative lookahead**, giving a much wider async PCIe prefetch window hidden behind Layer $\ell-1$'s entire FFN compute.
3. **Vs. `TriCache` (Intra-Layer AABB):** Uses **30% SVD-skewed Key channel dot-product rehearsal** (`2` QR, `50.0%` cross-session reasoning) rather than geometric AABB bounding boxes (`7` QR, `36.7%` cross-session reasoning), while still reusing the exact same **70% Shared Infrastructure** (`vLLM` 16-token blocks, `g=32` INT4 quantizer, Pinned Host RAM, Async CUDA Stream, BF16 Hot Tier).

---

## 1. Architectural Blueprint (`SpecCache-Q4`)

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

## 2. Addressing `InfiniGen`'s Consumer-GPU Bottlenecks via 3-Axis Co-Design

In PR #60 ([`analysis/wp3/techniques/infinigen.md`](../wp3/techniques/infinigen.md)), plain `InfiniGen` exposed three concrete `[INTRINSIC]` consumer-hardware bottlenecks that 3-axis co-design resolves directly:

| Plain InfiniGen (OSDI '24 / WP-3 PR #60) | Our 3-Axis Extension (`SpecCache-Q4`) | Axis & Consumer-GPU Impact |
|---|---|---|
| **Uncompressed BF16 CPU K+V Pool** (`20,196.9 MiB` Host RSS $\Delta$ at 32K — overflows 16 GB consumer RAM!) | **Group-Wise INT4 (`g=32`) Paged CPU Pool** (`4.50 bits/scalar`) | **`STRUCTURAL` + `SPATIAL`:** Cuts 32K Host RAM **3.56×** (`~20.2 GiB -> ~4.3–5.0 GiB`), fitting inside 16 GB consumer system RAM alongside weights and OS overhead. |
| **Token-level non-contiguous gather every decode step** (`1,875.5 MB/tok` PCIe, `131.51 ms` TPOT in PyTorch eager) | **vLLM 16-Token Page Alignment** + **GPU LRU Resident Cache (`≤ 2,048` tok)** + **Pinned BF16 Hot Tier (`4 + 256`)** | **`SPATIAL` + `TEMPORAL`:** Converts scattered single-token gathers into coalesced 16-token DMA pages, filters ~60% repeated pages via LRU delta diffing, and keeps recent/sink tokens permanently on GPU → cuts PCIe **`~10×`** (`1,875 -> ≤ 180 MB/tok`) and caps Net KV+Aux VRAM at **`≤ 1,350 MiB`** (down from `1,918 MiB` at `0.35` active budget). |
| **Synchronous CPU gather before Layer $\ell$ attention** (blocks GPU compute) | **True Inter-Layer Async CUDA Stream (`\ell-1 -> \ell`)** overlapped behind Layer $\ell-1$ FFN | **`TEMPORAL`:** Exploits consecutive-layer input invariance ($\cos \approx 0.89\text{--}0.97$) so Layer $\ell$'s missed 4-bit pages transfer over PCIe while Layer $\ell-1$'s FFN computes on GPU. |
| **Static `30%` channel slice with fixed $\alpha$** | **GQA Head-Averaged Page Score + Optional H2O Heavy-Hitter Pinning in Hot Tier** | **`STRUCTURAL`:** Respects `Qwen3-4B`'s 4:1 GQA layout (`H_Q=32, H_KV=8`) cleanly when scoring 16-token pages so shared KV pages serve all 4 query heads uniformly. |

---

## 3. Exact 3-Axis Component Allocation (`SpecCache-Q4`)

| Axis | Component | Role in `SpecCache-Q4` | Source / Inspiration |
|---|---|---|---|
| **`STRUCTURAL`** | Offline Orthogonal Weight Rotation ($W'_Q = W_Q A, W'_K = W_K A$) + **30% Skewed GPU Key Proxy** (`d_proxy=38/128`) | Concentrates dot-product energy into top 30% Key channels (`~684 MiB` at 32K) with **zero online SVD prefill cost** | `InfiniGen` (`C1`, PR #60) |
| **`STRUCTURAL`** | **Pinned BF16 Hot Tier** (`4` sinks + `256` recent, optional `H2O` heavy-hitter) + **INT4 (`g=32`) SmoothQuant CPU Packing** | Prevents recent/sink tokens from crossing PCIe; shrinks cold K+V `3.56×` | `StreamingLLM` / `H2O` + `QServe KV4` (`C2`) |
| **`SPATIAL`** | **vLLM 16-Token Paged CPU Pool** + **Bounded GPU LRU Cache (`≤ 2,048` active tokens)** | Eliminates scattered token DMA overhead & caps Net KV+Aux VRAM at **`~1.15–1.35 GiB`** at 32K | `FlexGen-KV` (`C1`) + `ArkVale` / vLLM PagedAttention |
| **`TEMPORAL`** | **Inter-Layer Lookahead ($\ell-1 \to \ell$)** ($\tau = \max(\hat{S}) - \alpha$) + **Delta-Only Async CUDA Copy Stream** | Overlaps missed 4-bit page DMA behind Layer $\ell-1$ FFN compute | `InfiniGen` (`C3`) + New Delta LRU Co-Design |

### Consumer GPU VRAM & Host RAM Budget Accounting (`Qwen3-4B`, 32K Context)
- **GPU Static Weights + CUDA Runtime:** `7,738.8 MiB` (`7.56 GiB`)
- **30% GPU Key Proxy ($L=36, H_{KV}=8, d_{\text{proxy}}=38$, BF16):** $32,768 \times 36 \times 8 \times 38 \times 2\text{ B} \approx \mathbf{684\text{ MiB}}$
- **Partial Query Weights ($W_{Q,\ell}^{\text{partial}}$) + Metadata:** $\mathbf{\approx 45\text{ MiB}}$
- **Pinned BF16 Hot Tier + Bounded GPU LRU Cache (`2,048` total active tokens @ `144 KiB/tok`):** $\mathbf{288\text{ MiB}}$
- **Estimated Total 32K Peak VRAM:** $7,739 + (684 + 45 + 288) \approx \mathbf{8,756\text{ MiB}}$ (**`8.55 GiB`**, **`~1,017–1,350 MiB` Net KV+Aux** vs. `16.0 GiB` cap!)
- **Estimated 32K Host CPU Pool (4-bit INT4 `g=32` K+V):** $4,608\text{ MiB} / 3.56 \approx \mathbf{1,294\text{ MiB}}$ cache tensors + runtime RSS (**`≤ 4,500 MiB` Host RSS $\Delta$**, safely under `16 GiB` consumer RAM!).

---

## 4. Flexible Knobs & Quantitative Falsification Gates

### Exposed Engineering Knobs (For WP-4 Micro-Benchmarking)
1. **Knob 1 — Proxy Channel Ratio (`k_proxy_ratio`):** `0.20` (`456 MiB` @ 32K) *vs.* `0.25` *vs.* `0.30` (`684 MiB` @ 32K) — tests whether `20%–25%` channels suffice when paired with a `256`-token BF16 local window.
2. **Knob 2 — Speculative Selection Granularity:** Exact token indices aggregated to **16-token vLLM pages** (max-score per page) *vs.* page-mean proxy — avoids needle washout inside 16-token blocks.
3. **Knob 3 — Prefetch Cap & Cutoff:** Relative softmax cutoff `alpha ∈ {4.0, 5.0}` with bounded GPU LRU cache `topk_tokens ∈ {1024, 2048}` (down from WP-3's generous `0.35` = 11.4K active budget).
4. **Knob 4 — Layer-0 / First-Layer Handling:** Keep Layer `0` (which has no $\ell-1$ predecessor FFN window) either exempt on GPU (`ArkVale` rule: `~128 MiB` for 1 layer at 32K) or scored synchronously with $Q_0$.

### Quantitative Falsification Gates
- **Quality Target (LongMemEval 150q @ 32K):** **`≥ 95/150` (`≥ 63.3%`, `≤ 4` regressions)** *(Falsified if `< 91/150` or `> 7` regressions)*.
- **NIAH Exact Match (`2K / 4K`):** **`100% / 100%`**.
- **32K Net KV+Aux VRAM:** **`≤ 1,400 MiB`** *(Falsified if `> 1,750 MiB`)*.
- **32K Host DRAM RSS $\Delta$:** **`≤ 4,500 MiB`** *(Falsified if `> 6,000 MiB`)*.
- **32K Decode PCIe Traffic:** **`≤ 180 MB/tok`** *(Falsified if `> 250 MB/tok` — $\ge 10\times$ lower than WP-3 `InfiniGen` `1,875 MB/tok`)*.
- **32K Decode TPOT:** **`≤ 1.6×` native vLLM baseline** (`≤ 45 ms/tok` target in integrated runtime; *Falsified if `> 60 ms/tok`*).

---

## 5. How All 4 Methods Span the WP-4 Space (With 70% Shared Infrastructure)

| Candidate Proposal | Author / Lead | Core Selector & Granularity | Offload Payload | Prefill Cost | Target Trade-Off Niche |
|---|---|---|---|---|---|
| **1. `EpiCache-3Axis`** | Khem | Coarse / Turn-level semantic centroid | 4-bit `K+V` episodes (turn-switch only) | Clustering / centroid pass | **Fastest TPOT (`0 MB/tok` decode PCIe)** |
| **2. `TriCache`** | Sirawat | Mid / Intra-layer Query AABB boxes | 4-bit `K+V` 16-tok pages | Lightweight AABB min/max | **Balanced latency/recall, simple index** |
| **3. `ShadowKV-Q4`** | Khem | Fine / Intra-layer SVD Keys (`r=160`) | **4-bit `V`-only** 16-tok pages | Online SVD (`15.2 s` -> `svd_lowrank`) | **Smallest decode PCIe (`≤ 25 MB/tok`), `#1` tie quality** |
| **4. `SpecCache-Q4` *(New)* ** | Sirawat *(Post-PR #60)* | Fine / **Inter-layer ($\ell-1 \to \ell$) 30% Key proxy** | 4-bit `K+V` 16-tok pages (delta LRU) | **Zero online SVD** (offline $W_Q, W_K$ skew) | **Lowest regressions (`2` QR, `50%` cross-session) + widest async overlap window** |

**Maximum Engineering Reuse:** Like the first 3 methods, `SpecCache-Q4` builds on the **exact same 70% shared vLLM infrastructure**: (1) `block_size = 16` PagedAttention block pool, (2) `g=32` INT4 group quantizer/dequantizer, (3) pinned CPU pool + async CUDA copy stream + bounded GPU LRU cache, and (4) BF16 Sink + Recent Window hot tier.

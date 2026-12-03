## **CHAPTER 2: THEORETICAL BACKGROUND AND RELATED WORK**

### **2.1 Transformer Architecture and Autoregressive Inference**

The self-attention mechanism, introduced in the seminal Transformer architecture by Vaswani et al. (2017) (Figure 2.1), serves as the foundational backbone of modern generative language modeling. Given an input sequence of hidden representations X ∈ R^(S × D\_model), multi-head attention computes context-aware representations by projecting tokens into Queries (Q), Keys (K), and Values (V):

*Q = XW\_Q,   K = XW\_K,   V = XW\_V          (2.1)*

*Attention(Q, K, V) = Softmax(QK^T / √D)V          (2.2)*

During autoregressive generation, tokens are emitted sequentially. To generate token t+1, the model requires attention over all previous tokens 1, …, t. Recomputing K\_{1:t} and V\_{1:t} from raw activations at every step would require O(S²) projections, rendering long-sequence inference computationally intractable. The standard engineering solution—the **Key-Value (KV) Cache**—retains previously computed key and value states in GPU memory, appending only the newly projected key k\_t and value v\_t at step t.


**Figure 2.1: The Transformer Model Architecture (Vaswani et al., 2017).**

While effective for short sequences, this mechanism transforms memory scaling from static to dynamic. In multi-turn chat assistants, codebase generation, and multi-document synthesis, context lengths routinely reach 32,768 tokens and beyond, causing the KV cache to outgrow static model weights.

#### **Autoregressive Decoding vs. Prefill Dynamics:**

Inference operates across two fundamentally distinct operational regimes:

1. **Prefill Phase (Prompt Processing):** The entire input prompt of length S\_prompt is processed simultaneously in a single forward pass. Matrix multiplications (QK^T and AV) exhibit high batch dimensions, achieving high arithmetic intensity and saturating GPU Tensor Cores (> 100 TFLOPS).

2. **Decode Phase (Token Generation):** At each decoding step, the Query tensor possesses a sequence dimension of exactly **one** (q\_len = 1). To generate a single token, the GPU must load the entire accumulated history of Keys and Values (K\_{1:t}, V\_{1:t}) from high-bandwidth memory (HBM/VRAM) into on-chip registers.

### **2.2 Multi-Head, Multi-Query, and Grouped-Query Attention**

Early transformer architectures utilized Multi-Head Attention (MHA), where the number of KV heads equaled query heads (H\_KV = H\_Q). To alleviate memory pressure, Shazeer (2019) proposed Multi-Query Attention (MQA, H\_KV = 1), which drastically shrunk cache size but degraded expressivity. Ainslie et al. (2023) standardized **Grouped-Query Attention (GQA)**, partitioning query heads into H\_KV groups, each sharing a single key-value head (H\_Q / H\_KV = G).

As shown in Table 2.1, contemporary open-weight LLMs uniformly adopt GQA. For Qwen3-4B, GQA compresses the KV cache by 4× relative to MHA. However, this architectural feature introduces a critical systems implication: **auxiliary indexing structures must scale with H\_KV, not H\_Q**. In datacenter models (H\_KV=8, D=128, total KV dim = 1,024), adding low-rank projection proxies or landmark digests can easily inflate memory if the structures do not compress below the native 8-head footprint.

**Table 2.1: Architectural Specifications and Self-Calculated KV Cache Rates of Open-Weight LLMs (dimensions from HuggingFace config.json \[Qwen Team, 2025; Grattafiori et al., 2024; Jiang et al., 2023\]; KV rates computed via Eq. (1.1) \[NVIDIA Corp., 2023\]; only Qwen3-4B-Instruct was run in S1).**


| **Model** | **Layers (L)** | **H\_Q** | **H\_KV** | **Head Dim (D)** | **GQA Ratio (G)** | **KV Rate (KiB/tok)** | **Net KV @ 32K** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | 28 | 16 | 8 | 128 | 2 | 112.0 | 3.50 GB |
| Qwen3-4B-Instruct | 36 | 32 | 8 | 128 | 4 | 144.0 | 4.50 GB |
| Llama-3.1-8B | 32 | 32 | 8 | 128 | 4 | 128.0 | 4.00 GB |
| Mistral-7B-v0.3 | 32 | 32 | 8 | 128 | 4 | 128.0 | 4.00 GB |

### **2.3 KV-Cache Memory Capacity and Bandwidth Analysis**

#### **Memory-Bandwidth Bound & Arithmetic Intensity:**

Arithmetic intensity is defined as the ratio of floating-point operations performed to bytes of data transferred from memory:

*I = FLOPs / (Bytes Transferred)          (2.3)*

For a single decode step with q\_len = 1, the attention operation computes an inner product between the single query vector q\_t ∈ R^(1 × D) and all cached key vectors K ∈ R^(S × D), followed by a weighted sum over value vectors V ∈ R^(S × D). The total computational work across L layers and H\_Q heads is:

*Work\_FLOPs ≈ 4 × L × H\_Q × D × S          (2.4)*

Meanwhile, the data that must be transferred from GPU memory across all layers and H\_KV heads is:

*Data\_Bytes ≈ 2 × L × H\_KV × D × sizeof(dtype) × S          (2.5)*

For a Grouped-Query Attention architecture with group ratio G = H\_Q / H\_KV = 4 and sizeof(dtype) = 2 bytes (BF16), the operational arithmetic intensity is:

*I\_decode = (4 × L × (G · H\_KV) × D × S) / (2 × L × H\_KV × D × 2 × S) = (4 · G) / 4 = G = 4 FLOPs/byte          (2.6)*

On an NVIDIA RTX 4090 (Theoretical peak: 82.6 TFLOPS FP16/BF16 dense compute, 1,008 GB/s memory bandwidth), the hardware roofline knee occurs at:

*I\_knee = (82.6 × 10^12 FLOP/s) / (1.008 × 10^12 Byte/s) ≈ 81.9 FLOPs/byte          (2.7)*

Because I\_decode = 4 ≪ 81.9 FLOPs/byte, decode execution resides deeply within the **memory-bandwidth bound regime**. The GPU compute cores spend the vast majority of execution time idling while waiting for KV tensors to traverse the memory bus. Consequently, Time-Per-Output-Token (TPOT) is directly proportional to the total bytes read from the KV cache:

*TPOT ∝ (Total Bytes of KV Cache) / (Memory Bandwidth)          (2.8)*

### **2.4 Existing KV-Cache Optimization Techniques**

Prior literature addresses the KV-cache bottleneck along three orthogonal optimization axes, as conceptualized in Figure 2.2.


**Figure 2.2: The 3-Axis Trade-Off Space: Structural Compression, Spatial Placement, and Temporal Scheduling.**

#### **Structural Axis — Token Eviction vs. Precision Quantization:**

- **Token Eviction (Sparsity):** Exploits attention sparsity by retaining only high-impact tokens. Xiao et al. (2024) demonstrated that initial tokens act as "attention sinks" absorbing massive attention scores regardless of semantic relevance. Retaining 4 sink tokens alongside a local sliding window (StreamingLLM) bounds memory to O(1). Zhang et al. (2023) augmented this in H2O by dynamically tracking cumulative attention scores to retain "heavy hitters." However, both approaches suffer from intrinsic amnesia: discarded tokens cannot be recovered when conversational turns query past details.
- **Precision Quantization:** Shrinks representation bitwidth rather than discarding tokens. Because key activations exhibit severe channel-wise outlier magnitudes that distort standard uniform quantization, Lin et al. (2024) introduced SmoothAttention in QServe, mathematically scaling outlier channels into Queries prior to symmetric 4-bit quantization. TurboQuant (D'Alberto, 2026) employs randomized Walsh-Hadamard rotations to disperse outliers without offline calibration, while HeadQ (Ruiz Williams, 2026) compresses keys to 2 bits using PCA residual side-codes.

#### **Spatial Axis — Hierarchical Memory Tiering & CPU Swapping:**

Sheng et al. (2023) established FlexGen, formalizing linear programming models to tier activations, weights, and KV caches across GPU VRAM, CPU host DRAM, and NVMe SSDs. While effective for bulk offline throughput, applying spatial swapping to interactive single-user decoding incurs crippling PCIe latency penalties unless data transfer volumes are strictly minimized via selective retrieval (e.g., ArkVale \[Chen et al., 2024\], ShadowKV \[Sun et al., 2025\], and InfiniGen \[Lee et al., 2024\]).

#### **Temporal Axis — Asynchronous Prefetching & Prefix Reuse:**

InfiniGen predicts KV block utility one layer ahead, issuing asynchronous PCIe transfers to overlap copy operations with layer computation. ShadowKV maintains compact SVD-compressed key representations on the GPU to evaluate chunk relevance online, fetching only the top-k most relevant value chunks from CPU RAM.

### **2.5 Comparative Analysis of Existing Approaches**

Table 2.2 provides a systematic literature comparison of the 11 candidate techniques across their primary optimization axes and reported architectural trade-offs (empirically benchmarked under our unified consumer-GPU harness in Chapter 4).

**Table 2.2: Systematic Comparative Survey of 11 Published Single-Axis KV-Cache Optimization Techniques.**


| **Technique** | **Primary Axis** | **Core Algorithmic Mechanism** | **Target Compression** | **Primary Systems Bottleneck / Trade-off** |
| :---: | :---: | :---: | :---: | :---: |
| StreamingLLM (Xiao et al., 2024) | STRUCTURAL | 4 Attention Sinks + FIFO sliding window (e.g., 2,048 tokens). | O(1) memory | Permanent deletion of intermediate tokens; risk of unrecoverable factual amnesia on distant context. |
| H2O (Zhang et al., 2023) | STRUCTURAL | Cumulative attention score tracking; greedy eviction of non-heavy hitters. | 2× –4× VRAM | Per-step attention sorting overhead; factual amnesia in multi-session tasks. |
| EpiCache (Kim et al., 2026) | STRUCTURAL | Semantic episode clustering; layer-sensitivity token budget allocation. | 3× –4× VRAM | Key-L2 eviction without local window causes catastrophic retrieval failure. |
| QServe KV4 (Lin et al., 2024) | STRUCTURAL | SmoothAttention outlier migration to Queries + group-wise INT4 K/V. | 4× KV memory | Requires fused sub-byte dequantization kernels to avoid runtime overhead; 4-bit floor. |
| HeadQ (Ruiz Williams, 2026) | STRUCTURAL | Asymmetric 2-bit Keys with PCA residual side-code + 4-bit Values. | 4.9× KV memory | Aggressive 2-bit key compression relies heavily on offline calibration accuracy. |
| TurboQuant (D'Alberto, 2026) | STRUCTURAL | Fast Walsh-Hadamard outlier rotation + Lloyd-Max 3/4-bit + QJL sketch. | 3.66× KV memory | Randomized Hadamard transform adds compute overhead without fused GPU kernels. |
| CacheGen (Liu et al., 2024) | STRUCTURAL | Anchor-delta post-RoPE encoding + layer-tiered bit allocation (8/4/2-bit). | 3× –4× VRAM | Bitstream entropy coding and CPU decompression can bottleneck decode latency. |
| FlexGen-KV (Sheng et al., 2023) | SPATIAL | Block-based CPU DRAM offloading with group-wise 4-bit quantization. | CPU DRAM capacity | Bulk CPU-to-GPU streaming transfers saturate consumer PCIe bandwidth. |
| ArkVale (Chen et al., 2024) | SPATIAL | Paged CPU DRAM storage with GPU Axis-Aligned Bounding Box (AABB) recall. | Bound GPU pages | Page-level recall accuracy depends on bounding-box tightness and PCIe bandwidth. |
| ShadowKV (Sun et al., 2025) | SPATIAL | Low-rank SVD Keys on GPU; full Values on CPU; top-k chunk recall. | Bound GPU Values | Uncompressed CPU Value storage strains host RAM; SVD prefill cost. |
| InfiniGen (Lee et al., 2024) | TEMPORAL | Layer-ahead speculative prefetching from CPU via low-rank key proxies. | Hide PCIe latency | Speculative prefetch accuracy and PCIe transfer volume bound decode speedup. |

### **2.6 Research Gap and Design Opportunities**

Our review of published literature exposes three fundamental systemic limitations:

1. **The Datacenter Bias:** Coupled offloading systems such as InfiniGen (Lee et al., 2024), ShadowKV (Sun et al., 2025), and ArkVale (Chen et al., 2024) are designed around datacenter servers equipped with PCIe Gen5, NVLink, or high-throughput host memory channels. On single consumer GPUs (e.g., PCIe Gen4 x16 and 16 GiB VRAM/RAM ceilings), uncompressed CPU Value pools and per-step host transfers saturate the bus.

2. **The Layer-Retention Disconnect:** Token-eviction methods such as H2O (Zhang et al., 2023) and StreamingLLM (Xiao et al., 2024) apply uniform or heuristic per-step dropping over opaque cache tensors, whereas layer-sensitive methods like EpiCache (Kim et al., 2026) and CacheGen (Liu et al., 2024) show that shallow, middle, and deep layers exhibit sharply different compression tolerances.

3. **The Co-Optimization Gap:** As highlighted in recent KV-cache surveys — including Awesome-KV-Cache-Management (Li et al., 2024) and system-aware serving taxonomies (Jiang et al., 2026) — existing systems optimize either token-level representation (quantization/eviction) or spatial/temporal placement in isolation. Survey analyses explicitly recommend joint multi-axis co-optimization (coordinating compressed GPU/CPU states and scheduling under a shared memory budget) rather than isolated single-axis fixes.

#### **3-Axis Co-Design Rationale:**

To bridge this gap, our design rationale combines the complementary strengths of the three axes:

- **Structural:** Candidate options include keeping an initial attention sink and local window at higher precision while compressing the remaining tokens (for example to 4-bit); the exact scheme will be chosen after the Semester 2 WP-6 evaluation.
- **Spatial:** Expand effective context capacity by placing dormant or cold KV tiers in host CPU DRAM rather than exhausting limited GPU VRAM.
- **Temporal:** Use lightweight metadata/routing (e.g., page summaries or episode/block selectors) to fetch only relevant context asynchronously ahead of attention computation, hiding PCIe transfer latency.

# 2. Background and Literature Review

## 2.1 Current State of Modern LLM and Memory Wall Challenges

Modern LLMs and Two-Phase Inference Modern LLMs (like Llama and Qwen) predict tokens sequentially using self-attention [20]. This inference process splits into two phases. First is the *prefill phase*, a highly parallel and compute-bound operation that processes all input tokens at once to compute initial states [20]. Second is the *decode phase*, which generates output tokens one at a time [20]. Because the decode phase requires constantly pulling data from memory rather than doing heavy math, it is memory-bandwidth bound. Therefore, this project's co-optimization strategies (priority scoring, selective quantization, and CPU offload) specifically target the decode phase, where PCIe and memory bottlenecks actually happen.

**The KV Cache and Memory Footprint**

To avoid wasting time recomputing past states during the decode phase, the model stores past key and value vectors in a Key-Value (KV) cache on the GPU so they can be reused [20]. However, this cache consumes VRAM that grows linearly with the context size. The exact KV cache size per token (in bytes) is calculated as:

**2 * ****num_layers**** * (****num_heads**** * ****dim_head****) * ****precision_in_bytes**

The factor of 2 accounts for storing both the key and value matrices, **and ****num_heads**** * ****dim_head** equals the model's hidden size [20]. Extending this across a full sequence and batch, the total KV cache size calculation is:

**batch_size**** * ****sequence_length**** * 2 * ****num_layers**** * ****hidden_size**** * ****precision_in_bytes**

**The Memory Wall Challenge**

This linear growth formula is the root cause of the "long-context memory wall." Existing mitigations attempt to break this linear relationship between context length and VRAM consumption. Approaches include changing the attention mechanism (like grouped-query attention) [20], evicting tokens (like H2O) [5], or offloading data to the CPU (like FlexGen) [6]. Each method manages the trade-off by either shrinking, deleting, or relocating the stored data [21], which will be reviewed further in Section 2.1.3.

## 2.2 The Three Axes of Co-Optimization (Spatial, Temporal, and Structural)

**The Three Dimensions of Optimization**

Recent survey work organizes KV cache optimizations into three fundamental dimensions [21]:

- **Temporal Axis:** Controls *when* data is scheduled, computed, or accessed. This includes overlapping data transfers with computation to minimize system stalls [6], [20], [21].

- **Spatial Axis:** Controls *where* data physically resides and how it moves across different memory tiers (GPU, CPU, and disk). This includes importance-aware offloading, which keeps critical entries on the GPU and fetches the rest on demand [1], [2], [4], [6], [7], [21].

- **Structural Axis:** Controls *how* data is represented or compressed. It covers techniques like quantization, low-rank approximation, token eviction, and virtualized allocation [1], [3], [5], [7], [8], [12], [20], [22]. Structural methods are the most studied and provide the majority of GPU memory savings [21].

**The Co-Optimization Gap**

The main difficulty is that most existing techniques optimize these behaviors in isolation, leaving compression disconnected from scheduling and migration [21]. Optimizing a single axis often creates a bottleneck on another. For example, compressing data (structural) can cause processing stalls (temporal) due to dequantization costs, and offloading data (spatial) can become blocked by PCIe transfer limits [4], [6], [21].

**The Unified Solution**

To solve this, the survey recommends three-axis co-optimization: managing the KV cache using intermediate states (e.g., moving an entry from "active on GPU" to "compressed on GPU" to "compressed on CPU") under a shared hardware budget [21]. While prior systems handle individual pieces of this process [1], [2], [7], none manage the full state space together. This project builds on that principle with the proposed Dynamic Tiered KV Cache, which treats priority scoring (temporal/structural), selective quantization (structural), and CPU offload (spatial) as one coordinated pipeline rather than separate fixes.

## 2.3 Trade-Off Analysis: Efficiency, Tail Latency, and Trustworthy Serving

Although sKis techniques substantially reduce resource demands, they introduce trade-offs that cut across three concerns simultaneously: raw efficiency, latency predictability, and the trustworthiness of the model's outputs [21].

**Throughput versus tail latency.** Temporal and spatial optimizations reliably improve average throughput and mean latency by hiding data movement behind computation [21], for example by prefetching offloaded KV entries while the current layer computes [4], [1]. Under long-context workloads or bursts of concurrent requests, however, uncoordinated KV generation, migration, and compression can interfere with one another. The result is sharp spikes in tail latency, commonly measured at the P99 percentile, which translate into frequent violations of service-level objectives even when average-case performance looks healthy [21]. Tail latency is also rarely reported in this literature [21]. For our project, this matters because our target workload (10–15 SME users sharing one GPU) is explicitly a bursty, multi-turn setting, so average-case throughput numbers alone would not tell the full story.

**Memory savings versus decoding overhead.** Structural compression offers the most direct reduction in memory footprint [21] and, in principle, enables larger batch sizes [22], [8]. That saving is only realized in practice if the runtime cost of quantizing and dequantizing, or of applying low-rank projections, can be fully fused with or overlapped by the attention kernels [21], [8]. If it cannot, the added computational delay can cancel out the throughput gains during the memory-bound decode phase [20], [21]. This is directly relevant to our CPU-offload design. Prior offloading systems compress KV before transfer to cut I/O [6] or keep a compressed representation on the GPU while fetching the rest [1], but both depend on reconstruction cost staying hidden. The entire premise of Phase 2's CPU-dequantization profiling is to verify that this overlap actually holds on consumer hardware rather than assuming it.

**Efficiency versus trustworthiness.** Structural retention strategies such as token eviction prune tokens based on statistical importance scores, most commonly accumulated attention weight [5]. These methods tend to preserve stable average accuracy on benchmark tasks, but they may evict or compress low-salience but crucial context, such as a contract's exception clause or a numerical limit in a financial document. That can cause severe errors precisely when the workload shifts away from the distribution the scoring method was tuned on [21]. The same failure appears in two other forms. Tokens judged unimportant at eviction time can become important later in decoding [2]. Query-dependent eviction also narrows the cache to a single query, which breaks follow-up turns in multi-turn conversation [12]. Compression has an analogous blind spot: storage-level reconstruction error poorly predicts the attention distortion the model actually sees [10], [9]. The literature's response is to argue that trustworthy serving needs to be evaluated against worst-case failures and quality lower bounds under stress, not average-case quality metrics alone [21]. This is consistent with why our own evaluation plan pairs system-level metrics (VRAM, throughput, PCIe transfer) with quality-side metrics like needle-in-a-haystack recall [18], [16] and multi-turn constraint adherence [14], [13], rather than relying on perplexity alone.

## 2.4 Related Works & State-of-the-Art Approaches

**Spatial and Temporal Offloading** FlexGen [6] combines GPU, CPU, and disk memory with 4-bit quantization to maximize batch throughput, but suffers heavy PCIe transfer delays during single-query decoding. ShadowKV [1] reduces GPU memory by storing compressed keys on the device while dynamically fetching full-precision values from the CPU. InfiniGen [4] fully offloads the cache to the CPU and attempts to hide latency by prefetching data for layer i while computing layer i-1 , though mispredictions can cause pipeline stalls.

**Token Eviction and Recall** H2O [5] permanently evicts all but the top 5–20% of tokens and recent context, causing unrecoverable accuracy loss if deleted facts are needed later. StreamingLLM [3] similarly discards middle context to process infinite lengths, keeping only initial "attention sinks" and recent tokens, which breaks long-term recall in multi-turn chats. ArkVale [2] prevents permanent data loss by backing up evicted pages to the CPU and recalling them when needed, but continuously scoring page importance adds processing overhead. EpiCache [12] manages memory by clustering conversation history into topics for block-wise eviction, though it depends heavily on clustering accuracy.

**Cache Compression and Quantization** QServe [8] utilizes 4-bit KV cache quantization and custom GPU kernels to speed up large batch processing, but it lacks CPU offloading support when sequence lengths exceed VRAM capacity. HeadQ [10] achieves high accuracy with 2-bit key compression by correcting attention calculation errors directly, but it requires extra memory for side-code storage. CacheGen [7] compresses cache tensors into compact bitstreams to improve network streaming, focusing on transmission speeds rather than local on-device memory limits.

### 2.5 Comparison Matrix of State-of-the-Art KV-Cache Techniques

| System / Method | Primary Axis | Compression Policy | Storage Hierarchy | Accuracy Preservation | Hardware Bottleneck Targeted |
| --- | --- | --- | --- | --- | --- |
| Standard vLLM | Baseline | None (FP16 / BF16) | GPU VRAM | 100% (Lossless) | Memory Fragmentation |
| FlexGen [6] | Spatial + Structural | Uniform 4-bit (Weights + KV) | GPU → CPU → Disk | Minor loss (ΔPPL ≈ 0.1-0.3) | High throughput via batch offloading |
| StreamingLLM [3] | Structural | Sink + Sliding Window Eviction | GPU VRAM only | Drops outside local window | Unbounded context window growth |
| H2O [5] | Structural | Heavy-Hitter Token Eviction (5–20%) | GPU VRAM only | Irreversible loss on evicted facts | GPU VRAM capacity limits |
| ShadowKV [1] | Structural + Spatial | Low-rank Key + Value Offload | GPU (Keys) + CPU (Values) | High (ΔPPL < 0.1) | PCIe bandwidth via value-only transfer |
| ArkVale [2] | Spatial + Temporal | Page Bounding-Box + CPU Recall | GPU (Summaries) + CPU (Full) | High across long contexts | Eviction accuracy loss via dynamic recall |
| CacheGen [7] | Spatial | Bitstream Arithmetic Coding | Storage Server → GPU | High (Near-lossless decoding) | Network bandwidth & context loading delay |
| EpiCache [12] | Structural + Spatial | Block Prefill + Episodic Eviction | GPU VRAM only | High in multi-turn dialogues | Peak memory scaling during prefill |
| HeadQ [10] | Structural | Score-Space Residual Correction | GPU VRAM only | High down to 2-bit keys | Quantization distortion in attention logits |
| QServe [8] | Structural | W4A8KV4 + SmoothAttention | GPU VRAM only | High down to 4-bit KV cache | Dequantization latency on CUDA cores |
| InfiniGen [4] | Spatial + Temporal | Rehearsal-Based KV Prefetching | GPU (Proxy) + CPU (Pool) | High across diverse models | PCIe transfer overhead in offloaded serving |

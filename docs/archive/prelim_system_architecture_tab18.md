## 2.2 Preliminary System Architecture

The proposed system addresses the long-context memory wall on consumer GPUs by co-optimizing three core components in a unified pipeline: 


- Attention-Based Priority Engine: Dynamically calculates an importance score for each token based on its attention weight and recency, partitioning the KV cache into a High-Priority Tier and a Low-Priority Tier.
- Selective Quantization (Structural Optimization): Retains critical tokens in full 16-bit precision (FP16) inside GPU VRAM to preserve model reasoning, while compressing low-priority tokens to 4-bit to cut memory usage by 75%.
- CPU Offloading & Compute Delegation (Spatial/Temporal Optimization): Moves 4-bit low-priority tokens to host CPU RAM to reduce PCIe transfer volume by , and utilizes idle CPU cores to dequantize tokens back to 16-bit before transferring them back, preventing GPU decode stalls.


**End-to-End Operational Flow**

1. Prefill Phase: The model ingests the initial prompt in parallel, populating the initial KV cache in GPU VRAM and establishing baseline attention scores.
1. Dynamic Prioritization: As decoding proceeds, the Priority Engine evaluates token attention scores and identifies candidates for tiering.
1. Selective Tiering & Offload: Low-priority tokens are quantized to 4-bit and transferred to host CPU DRAM, freeing up GPU VRAM for upcoming tokens.
1. Decode & CPU-Assisted Recall: During autoregressive decoding, high-priority tokens are accessed locally in VRAM, while required offloaded tokens are decompressed by the CPU and streamed back across PCIe without stalling GPU attention kernels.

## Archived Architecture Diagrams

![Preliminary System Architecture 1](assets/prelim_arch_1.png)

![Preliminary System Architecture 2](assets/prelim_arch_2.png)

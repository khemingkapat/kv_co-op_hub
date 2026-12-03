**EMPIRICAL BASELINE PROFILING REPORT**

Multi-Model KV-Cache Scaling & Dual OOM Ceiling Mapping (8GB & 16GB Targets)

CPE401 Senior Project I · Computer Engineering, KMUTT
Testbed: NVIDIA RTX 4090 (24GB) @ CPE Slurm Cluster · Date: 19 Oct 2026

**1. Executive Summary & Dual OOM Breakthroughs**

This empirical report documents native FP16/BF16 autoregressive LLM inference benchmarks across four representative open models (Qwen2.5-1.5B, Qwen2.5-3B, Phi-3.5-mini 3.8B, and Qwen2.5-7B) on the KMUTT CPE Slurm Cluster. The findings prove the existence of dual hardware bottlenecks outlined in the project proposal:

**The 8GB Consumer OOM Ceiling (Qwen2.5-3B):** At 32K context, total peak VRAM hits 9,747.98 MB, exceeding the 8GB limit (8,192 MB) by +1,555.98 MB (+19.0%), guaranteeing a fatal CUDA OOM on local RTX 4060 GPUs.

**The 16GB Cluster/Cloud OOM Ceiling (Qwen2.5-7B):** Static model weights consume 14,568.65 MB (\~14.23 GB). At 16K context, VRAM reaches 17,705.46 MB (+1,321 MB over 16GB), and at 32K context reaches 20,834.15 MB (+4,450 MB / +27.2% over 16GB).

**Cross-Architecture MHA Vulnerability (Phi-3.5-mini 3.8B):** Due to eager attention and standard MHA overhead, Phi-3.5 breaches the 8GB limit at just 1,024 tokens (8,410.93 MB) and crashes with CUDA OOM at 8K tokens even on a 24GB RTX 4090.

**Severe Latency Degradation (TPOT Inflation):** At 32K context, Qwen2.5-7B token decoding latency slows down to 130.39 ms/token (a 6.6× slowdown compared to 19.81 ms at 1K tokens), illustrating heavy memory bandwidth saturation.

**2. Hardware & Software Telemetry**

| **Compute Host** | **gpu01.slurm.cpe.kmutt.ac.th (KMUTT CPE Slurm Cluster)** |
| :---: | :---: |
| **GPU Hardware** | NVIDIA GeForce RTX 4090 (24,080.88 MB Total VRAM) |
| **Driver & CUDA Stack** | Driver 580.178.04 | CUDA 13.0 (PyTorch CUDA 12.1 runtime) |
| **Execution Environment** | Python 3.12 | PyTorch 2.5.1+cu121 | Transformers 4.47.1 | nvidia-ml-py |
| **Slurm Execution** | Job IDs: 22091 (Qwen 1.5B/3B) & 22094 (Phi-3.5 3.8B & Qwen 7B) |

**3. Tier 1: Qwen2.5-1.5B-Instruct (Consumer 8GB Small Model)**

Static Model Weights: 2,945.29 MB (\~2.88 GB) | Headroom on 8GB GPU: 5,246.71 MB

| **Context** | **Peak VRAM (MB)** | **Est. KV-Cache (MB)** | **KV Share** | **TPOT (ms/token)** | **Status on 8GB GPU (RTX 4060)** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 3,000.94 | 55.65 | 1.9% | 16.67 | PASS (36.6% VRAM) |
| 1,024 | 3,046.96 | 101.67 | 3.3% | 8.69 | PASS (37.2% VRAM) |
| 2,048 | 3,142.50 | 197.21 | 6.3% | 9.07 | PASS (38.4% VRAM) |
| 4,096 | 3,325.59 | 380.30 | 11.4% | 9.85 | PASS (40.6% VRAM) |
| 8,192 | 3,697.76 | 752.47 | 20.4% | 12.29 | PASS (45.1% VRAM) |
| 16,384 | 4,442.11 | 1,496.81 | 33.7% | 21.29 | PASS (54.2% VRAM) |
| 32,768 | 5,930.79 | 2,985.50 | 50.3% | 44.24 | PASS (72.4% VRAM - TPOT 5.1x slow) |


**4. Tier 2: Qwen2.5-3B-Instruct (Consumer 8GB OOM Proof)**

Static Model Weights: 5,994.48 MB (\~5.85 GB) | Headroom on 8GB GPU: Only 2,197.52 MB

| **Context** | **Peak VRAM (MB)** | **Est. KV-Cache (MB)** | **KV Share** | **TPOT (ms/token)** | **Status on 8GB GPU (RTX 4060)** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 6,061.13 | 66.65 | 1.1% | 13.56 | PASS (74.0% VRAM) |
| 1,024 | 6,121.15 | 126.67 | 2.1% | 11.44 | PASS (74.7% VRAM) |
| 2,048 | 6,239.69 | 245.21 | 3.9% | 12.69 | PASS (76.2% VRAM) |
| 4,096 | 6,470.78 | 476.30 | 7.4% | 15.27 | PASS (79.0% VRAM) |
| 8,192 | 6,938.95 | 944.47 | 13.6% | 21.31 | High Stress (84.7% VRAM) |
| 16,384 | 7,875.29 | 1,880.81 | 23.9% | 38.64 | Danger Zone (96.1% VRAM) |
| 32,768 | 9,747.98 | 3,753.50 | 38.5% | 76.74 | **FATAL OOM CRASH (+1.55 GB)** |


**5. Tier 3: Phi-3.5-mini-instruct (3.8B Cross-Architecture Comparison)**

Static Model Weights: 7,288.38 MB (\~7.12 GB) | Headroom on 8GB GPU: Only 903.62 MB

| **Context** | **Peak VRAM (MB)** | **Est. KV-Cache (MB)** | **TPOT (ms/token)** | **Status on 8GB GPU** | **Status on 24GB RTX 4090** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 7,780.16 | 491.78 | 34.46 | Near Limit (95.0%) | PASS |
| 1,024 | 8,410.93 | 1,122.55 | 22.28 | FATAL OOM CRASH (1K) | PASS |
| 2,048 | 10,169.34 | 2,880.96 | 25.23 | FATAL OOM CRASH | PASS |
| 4,096 | 18,695.64 | 11,407.26 | 51.04 | FATAL OOM CRASH | Heavy Load (77.6%) |
| 8,192 | - | - | - | FATAL OOM CRASH | **FATAL OOM CRASH (24GB)** |


**6. Tier 4: Qwen2.5-7B-Instruct (Cluster/Cloud 16GB Tier)**

Static Model Weights: 14,568.65 MB (\~14.23 GB) | Headroom on 16GB GPU: Only 1,815.35 MB

| **Context** | **Peak VRAM (MB)** | **Est. KV-Cache (MB)** | **KV Share** | **TPOT (ms/token)** | **Status on 16GB Cluster GPU** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 14,674.55 | 105.90 | 0.7% | 28.49 | PASS (89.6% VRAM) |
| 1,024 | 14,775.32 | 206.67 | 1.4% | 19.81 | PASS (90.2% VRAM) |
| 2,048 | 14,974.24 | 405.59 | 2.7% | 22.08 | PASS (91.4% VRAM) |
| 4,096 | 15,359.82 | 791.17 | 5.2% | 27.52 | High Stress (93.7% VRAM) |
| 8,192 | 16,142.12 | 1,573.47 | 9.8% | 39.97 | Danger Zone (98.5% VRAM) |
| 16,384 | 17,705.46 | 3,136.81 | 17.7% | 67.07 | **FATAL OOM CRASH (+1.32 GB)** |
| 32,768 | 20,834.15 | 6,265.50 | 30.1% | 130.39 | **FATAL OOM CRASH (+4.45 GB)** |

**7. Research Significance & Proposal Alignment**

These comprehensive results firmly establish the necessity and commercial viability of the proposed Co-Optimization system:
1. Consumer Local GPUs (8GB): Selective 4-bit compression is mandatory to compress the 32K KV-Cache of 3B models from 3.75 GB down to \~1.1 GB, preventing fatal OOM.
2. Cluster/Cloud GPUs (16GB): For 7B models, 32K KV-Cache (6.27 GB) causes total VRAM to reach 20.83 GB (+27.2% above limit). Asynchronous PCIe host RAM offload combined with 4-bit compression will compress and page out older context tokens, enabling full 32K execution on a single 16GB instance without crashing.

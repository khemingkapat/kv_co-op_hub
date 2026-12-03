Senior Project IDEA


**Topic** : Co-optimization of KV-Cache Management for LLM Inference on Consumer GPUs


**Members:**	Kantawich	Limwilai		66070503406

                	Khem		Ingkapat		66070503408

		Sirawat            Sanboonsong		66070503456

                	Run		Prajunban		66070503480


**Advisor:** 	Dr.Aye Hninn Khine                   


**Co. Advisor:**  Dr.Boonyarit Changaival             


**Idea of project & Background:**


Large Language Models (LLMs) are now used for tasks with very long inputs, such as reading whole documents or entire code repositories. To generate output tokens, the model must retain the state of every token it has already read in a memory structure called the Key-Value (KV) cache, and this cache grows with the length of the input text. For a 7-billion-parameter model such as Llama-2-7B, it takes roughly 0.5 megabytes per token, so a 32,000-token input needs around 16 gigabytes of VRAM for the cache alone — more than most consumer graphics cards have in total. Newer designs shrink this cost but do not remove it; the same limit reappears at longer inputs. Long-context inference therefore stays out of reach for students, researchers, and small organizations who own only consumer-grade GPUs.


Existing research attacks this bottleneck from separate directions, and each approach pays for its gains elsewhere. Eviction methods such as H2O shrink the cache by permanently discarding low-attention tokens (Zhang et al., 2023), based on the observation that a small subset of tokens — termed "Heavy Hitters" — contributes most of the value in attention computation; this preserves speed, but the deleted context cannot be recovered, and accuracy degrades once that context becomes relevant again. Offloading systems such as FlexGen instead relocate the cache into host CPU memory (Sheng et al., 2023), aggregating memory and computation across the GPU, CPU, and disk and using linear programming to decide how tensors are stored and accessed, but they impose a single, uniform bit-width on all offloaded data regardless of each token's importance, and that data must still travel back over the PCIe bus, which on consumer motherboards offers only a small fraction of on-board VRAM bandwidth. Each technique optimizes one dimension in isolation — structural, spatial, or temporal — so the benefit gained in one is often cancelled out by the cost incurred in the others. This "co-optimization gap" is what our project targets.


To address this, our project will combine techniques that existing work has applied only in isolation. Rather than proposing a new compression method, we aim to co-optimize the structural, spatial, and temporal dimensions together, so that gains in memory footprint are not cancelled out by the transfer and compute costs they introduce.


**Objective:**

    1. To analyze and profile the memory walls, compute bottlenecks, and I/O stall characteristics of LLM inference on single consumer-grade GPUs(8–16GB VRAM)  across varying model scales and context lengths.
    1. To conduct experimental direction is to jointly tune techniques from the structural, spatial, and temporal dimensions with the aim of reducing memory footprint without introducing offsetting data-transfer and compute overhead. With an attempt to find and record techniques or combinations that could reduce memory footprint.
    1. To evaluate performance-quality trade-offs and consolidate findings into a benchmarking report**,** measuring end-to-end latency, throughput, VRAM footprint, PCIe transfer overhead, and model reasoning quality to validate the effectiveness of the proposed co-optimization strategy. 


**Scope of work:**

- **Hardware Adaptation :** Operates on consumer-grade GPUs (**NVIDIA RTX GPU 16GB VRAM on GCP** and **NVIDIA RTX 4060 8GB VRAM on local PCs/laptops**).
- **Model Scaling & Support :** Executes standard autoregressive architectures across varying parameter sizes without requiring architecture rewrites, full retraining, or multi-device distributed infrastructure.
- **Workload & Context Handling:** Manages dynamic cache growth across variable sequence lengths and multi-turn generation without running out of device memory.


**Expected Result:**

	Report of comparison of memory footprint reduced from experiment with regard to latency for the work, which will also compose of


- **Systemic Profiling Insights:** Comprehensive benchmarking data identifying exact memory and I/O bottlenecks for LLM inference on consumer hardware.
- **Flexible Optimization Framework:** A modular policy layer allowing dynamic combination of compression, placement, and scheduling strategies under strict VRAM limits.
- **Trade-off Analysis:** Empirical validation demonstrating that the optimized configuration maximizes context capacity and latency performance without causing severe model accuracy loss.



             ………………………………….                         ………………………………….

                    (Dr.Aye Hninn Khine)                                   (Dr.Boonyarit Changaival)

                             Advisor                                                     	      Co. Advisor

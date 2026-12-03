**Student Project Self-Assessment: 
Attributes of Complex Engineering Problems**

**Student Information**

Group Number: 5

Project Title: Co-optimization of KV-Cache Management for LLM Inference on Consumer GPUs

Project Advisor: Dr.Aye Hninn Khine

**The advisor has reviewed the assessment.**

**Assessment approved:**

\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_


**Assessment Instructions**

This form is intended to help students assess whether their undergraduate engineering project demonstrates the attributes of a complex engineering problem. Students should carefully consider each attribute and assess how it applies to their project.
For each item, indicate how the attribute applies to your project and briefly explain why. The explanation should be specific to your project and refer to concrete aspects of its problem, system, design, development, or evaluation. If the attribute does not apply, write “Not applicable.”



**Attributes**

1. Involves a wide range of technologies and engineering disciplines, or presents conflicting technical, engineering, and other considerations.

Explanation: This project spans several areas of computer engineering, including GPU architecture (memory hierarchy, bandwidth limits, and PCIe transfer overhead), machine learning systems (transformer attention mechanics and LLM inference dynamics), and systems software (memory management, quantization, cache eviction, and compression). It also involves conflicting technical goals: reducing the KV cache memory footprint and transfer overhead directly competes with output accuracy, latency, and throughput on consumer GPUs with limited VRAM.

2. Has no obvious solution and requires abstract and original thinking, as well as analysis to formulate appropriate solution models.

Explanation: Most current KV cache techniques focus on a single angle - like compressing cache states, dropping tokens, or offloading data to system RAM. This leaves other bottlenecks unresolved, especially on memory-constrained consumer hardware. There is no off-the-shelf blueprint that unifies these approaches, so this project requires designing a co-optimized framework from scratch while analyzing the trade-offs between memory footprint, inference speed, and model quality.

3. Requires research-based knowledge at the forefront of a specific engineering discipline, while allowing the investigation and analysis to begin with fundamental engineering knowledge.

Explanation: KV cache optimization is an active and rapidly moving research field. The project starts from foundational engineering principles - standard attention computation and GPU memory behavior - and builds directly on recent research papers to extend state-of-the-art inference techniques.

4. Involves problems or issues that are rarely or unexpectedly encountered.

Explanation: Not applicable at this stage. High VRAM consumption from the KV cache during long-context inference is a known, expected engineering problem rather than an unforeseen anomaly.

5. Involves problems that are not covered by established engineering professional standards or codes of practice.

Explanation: Yes, because no standardized engineering specifications or industry codes govern KV cache management for LLM inference on consumer hardware. The implementation relies on experimental systems designs and recent research methods rather than established professional guidelines.

6. Involves conflicting requirements from diverse stakeholders and has significant consequences across a wide range of activities or areas.

Explanation: Not applicable at this stage. The core conflicts are purely technical constraints - balancing memory capacity, inference latency, and model accuracy - rather than competing priorities from external user groups or organizations.

7. Involves high-level problems consisting of multiple components and interconnected sub-problems.

Explanation: Yes, because the project connects several interdependent subsystems: eviction policies, memory layout, CPU-GPU transfer pipelines, and the LLM runtime engine. Changes in one part directly impact the rest. For instance, aggressive compression cuts memory usage but introduces kernel compute overhead, meaning these sub-problems must be designed and evaluated together as a complete system.

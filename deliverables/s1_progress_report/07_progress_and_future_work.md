## **CHAPTER 7: PROJECT PROGRESS, ROADMAP & RISK MANAGEMENT**

### **7.1 Objective Achievement & Semester 1 Completion Status**

Table 7.1 maps the three core project objectives (Section 1.4) to their target Work Packages and verified Semester 1 evidence.

**Table 7.1: Project Objective Achievement Mapping and Semester 1 Verification Status.**

| **Objective** | **Target WPs** | **S1 Status / Verified Evidence** |
| :---: | :---: | :--- |
| **Obj 1** | WP-1, WP-2 | **Completed (100%):** Standardized PyTorch SDPA & vLLM V1 testbeds; profiled 512–32,768 token VRAM scaling cliff and PCIe saturation (Section 4.1, `run_manifest_baseline_16gb.json`). |
| **Obj 2** | WP-3 | **Completed (100%):** Reproduced and benchmarked 11 KV-cache techniques under a 16.0 GiB cap across 32K sweeps, 2D NIAH, and 150-question LongMemEval (Section 4.2, 11 `run_manifest_wp3_*.json`). |
| **Obj 3** | WP-4, WP-6–8 | **In Progress (S1 Design Complete):** Formulated modular 3-axis candidate shortlist (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4; Chapter 5); runtime integration & stress testing scheduled in Semester 2 (Chapter 6). |

During Semester 1, the research team achieved 100% completion across Work Packages 1, 2, and 3:

- **WP-1 (Testbed Setup & Baseline Infrastructure):** Standardized dual-backend testbed on Slurm nodes gpu01–gpu06, pinned HuggingFace model revisions, established dataset downloaders with SHA256 validation, and implemented the PyTorch Native SDPA diagnostic runner.
- **WP-2 (Hardware & Bottleneck Profiling):** Profiled native vLLM V1 across contexts 512–32,768 and concurrency 1–15 streams, discovering the empirical VRAM scaling cliff and PCIe throughput wall.
- **WP-3 (Multi-Axis Strategy Exploration):** Implemented, debugged, and benchmarked all 11 published candidate techniques under identical hardware budgets (16.0 GiB cap), executing 32K hardware sweeps, 2D NIAH grids, and 150-question semantic LongMemEval evaluations.
- **WP-4 (Preliminary Co-Optimization Directions):** Completed white-box component synthesis across the 11 pinned WP-3 techniques, formulated a modular shortlist of preliminary 3-axis candidate directions (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4) governed by qualitative Semester 2 evaluation criteria.

Table 7.2 confirms the verification and audit status of all Semester 1 repository artifacts.

**Table 7.2: Semester 1 Work Package Completion and Artifact Verification Summary.**


| **WP ID** | **Milestone Objective** | **Primary Code Repository** | **Scientific Authority Manifest** | **Audit Verdict** |
| :---: | :---: | :---: | :---: | :---: |
| WP-1 | Testbed Setup & PyTorch Harness | kv\_bench (src/core/pytorch\_runner.py) | results/manifests/run\_manifest\_baseline\_pytorch\_16gb.json | Verified |
| WP-2 | Native vLLM Hardware Profiling | kv\_bench (src/core/vllm\_runner.py) | results/manifests/run\_manifest\_baseline\_16gb.json | Verified |
| WP-3 | 11-Candidate Strategy Benchmarks | kv\_bench (src/techniques/\*\_cache.py) | results/manifests/run\_manifest\_wp3\_\*.json (13 manifests: 11 techniques + consolidated Job 30984) | Verified |
| WP-4 | 3-Axis Synthesis & Preliminary Candidates | kv\_co-op\_hub (analysis/wp3/) | analysis/wp3/CONSOLIDATED\_PATTERN\_REPORT.md | In Progress (Design) |
| WP-5 | Progress Report & Defense | kv\_co-op\_hub (deliverables/) | deliverables/s1\_progress\_report/ | Active |

The project delivers tangible engineering, experimental, and academic deliverables at each milestone:

- **Deliverable D1 (Semester 1 Defense — Completed):** Formal Proposal Defense presentation slides (KV-Cache Co-optimization.pdf) and executive architectural summary.
- **Deliverable D2 (Scientific Authority Repository — Completed):** Central coordination plane (khemingkapat/kv\_co-op\_hub (https://github.com/khemingkapat/kv\_co-op\_hub)) housing dataset manifests, SHA256 provenance checksums, 20 literature reviews, and empirical baseline reports.
- **Deliverable D3 (Benchmarking Harness — Completed):** Dual-backend benchmark suite (khemingkapat/kv\_bench (https://github.com/khemingkapat/kv\_bench)) implementing standardized PyTorch Native SDPA harnesses, diagnostic profilers, and 11 candidate techniques.
- **Deliverable D4 (Consolidated Empirical Dataset — Completed):** 20 golden benchmark JSON files and 13 run manifests (11 techniques + consolidated Job 30984) recording unified Slurm cluster sweeps on RTX 4090 and 150-question LongMemEval evaluations.
- **Deliverable D5 (Semester 1 Progress Report — Active):** This comprehensive academic progress report documenting Semester 1 empirical findings, white-box failure attribution, and the architectural design of the modular 3-axis WP-4 candidate framework.
- **Deliverable D6 (Co-Optimized Engine Prototype — Semester 2):** Fully functional, modular 3-axis co-optimization engine (selected from the WP-4 candidate shortlist) integrating paged CPU storage, low-bit quantization, and async predictive recall.
- **Deliverable D7 (Final Undergraduate Thesis & Manuscript — Semester 2):** Comprehensive senior project thesis report, accompanied by a conference-ready manuscript.


### **7.2 Semester 2 Roadmap & Work Breakdown Structure**

The project is structured into nine sequential and interconnected Work Packages (WPs) spanning Semester 1 (Foundation, Profiling, and Candidate Benchmarking) and Semester 2 (Engine Integration, Stress Testing, and Final Thesis Defense), as detailed in Table 7.3.

**Table 7.3: Comprehensive Work Breakdown Structure (WBS) across Semester 1 and Semester 2.**


| **WP ID** | **Work Package Title** | **Phase / Term** | **Core Deliverables & Key Activities** | **Status** |
| :---: | :---: | :---: | :---: | :---: |
| WP-1 | Testbed Setup & Baseline Instrumentation | Phase 1 (S1) | Model SHA pinning (WP1-1), Slurm HPC runner (WP1-2), dataset SHA256 staging (WP1-3), unified metric harness (WP1-4), and 32K/NIAH diagnostic testbed (WP1-4-1). | Completed |
| WP-2 | Hardware & Bottleneck Profiling | Phase 2 (S1) | Theoretical capacity modeling (WP2-1), OOM scaling & concurrency sweeps (WP2-2), LongMemEval ground-truth capture (WP2-3), baseline profiling report (WP2-4), and PyTorch SDPA control baseline (WP2-5). | Completed |
| WP-3 | Multi-Axis Strategy Exploration & Benchmarking | Phase 3 (S1) | 11 technique reproduction issues (WP3-1 to WP3-11), PyTorch SDPA migration (WP3-1-3), 150q LongMemEval, and comparative candidate synthesis (WP3-12). | Completed |
| WP-4 | Co-Optimization Policy Design | Phase 3 (S1) | White-box component synthesis, 4 falsifiable candidate hypotheses, architectural specification of the modular 3-axis candidate framework (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4). | In Progress |
| WP-5 | Semester 1 Progress Report & Defense | Phase 3 (S1) | Comprehensive Semester 1 progress report, proposal defense slides, advisor review draft. | Active |
| WP-6 | Runtime Engine Integration & Verification | Phase 4 (S2) | Implementation of the WP-4-validated 3-axis runtime engine (vLLM / Triton / CUDA), paged CPU storage, low-bit kernels, and async CUDA transfer streams. | Planned (S2) |
| WP-7 | End-to-End Stress & Long-Context Quality | Phase 5 (S2) | 32K–64K asymptotic stress testing, full-suite LongMemEval, RULER, and Multi-Needle evaluations. | Planned (S2) |
| WP-8 | Ablation Studies & Cross-Model Validation | Phase 5 (S2) | Systematic 3-axis ablation (dropping structural, spatial, or temporal layers); validation on Qwen3-1.7B and Llama-3.1-8B. | Planned (S2) |
| WP-9 | Thesis Defense & Artifact Release | Phase 6 (S2) | Final undergraduate thesis report, peer-reviewed manuscript submission, public open-source repository release. | Planned (S2) |

Table 7.4 outlines the transition plan into Semester 2.

**Table 7.4: Immediate Action Plan and Semester 2 Transition Roadmap.**


| **Work Package** | **Technical Focus** | **Core Milestones & Engineering Deliverables** | **Target Horizon** |
| :---: | :---: | :---: | :---: |
| WP-6 | Runtime Engine Integration | Integrate the WP-4-validated 3-axis policy into our target runtime engine (vLLM / Triton / CUDA); integrate async CUDA delta transfers and fused 4-bit INT4 kernels. | Jan–Feb 2027 |
| WP-7 | Long-Context Stress & Quality | Scale context evaluation to 64K–128K tokens; execute full RULER, LongMemEval, and Multi-Needle benchmark suites. | Mar–Apr 2027 |
| WP-8 | Ablation & Cross-Model Validation | Perform 3-axis ablation study (removing Structural, Spatial, or Temporal tiers); validate across Qwen3-1.7B and Llama-3.1-8B. | Apr 2027 |
| WP-9 | Thesis Defense & Artifact Release | Complete final B.Eng. thesis dissertation; prepare conference manuscript; publish fully reproducible GitHub repository. | May 2027 |


### **7.3 Master Project Gantt Chart**

Figure 7.1 illustrates the master project schedule across both academic terms, depicting completed Semester 1 milestones and scheduled Semester 2 deliverables.

**Figure 7.1: Master Project Gantt Chart covering Semester 1 (Phases 1–3) and Semester 2 (Phases 4–6).**


### **7.4 Team Responsibilities**

To ensure rigorous technical accountability, the project enforces a clear division of engineering responsibilities between team members, summarized in Table 7.5.

**Table 7.5: Team Workload Allocation, Core Responsibilities, and Technical Ownership Matrix.**


| **Team Member** | **Primary Engineering Ownership** | **Work Packages** | **Core Technical Focus & Semester 1 Contributions** |
| :---: | :---: | :---: | :---: |
| Khem Ingkapat (66070503408) | Central Hub Governance & Co-Design | WP-1, WP-2, WP-3, WP-4, WP-5 | Hub repository orchestration (kv\_co-op\_hub), vLLM concurrency profiler, Slurm automated harness, white-box component analysis (CONSOLIDATED\_PATTERN\_REPORT.md), EpiCache-3Axis & ShadowKV-Q4 candidates. |
| Sirawat Sanboonsong (66070503456) | Diagnostic Testbed & Quantization/Paging | WP-1, WP-3, WP-4, WP-5 | PyTorch SDPA diagnostic testbed, reproduction and benchmarking of QServe KV4, HeadQ, CacheGen, ArkVale, EpiCache; semantic grading pipeline; TriCache-CG & SpecCache-Q4 candidate designs & S1 draft synthesis. |
| Kantawich Limwilai (66070503406) | Quality Evaluation & Benchmark Toolchains | WP-3, WP-7, WP-8 | LongMemEval and NIAH evaluation pipelines, offline semantic judge (semantic-grade-v2) integration, dataset curation, baseline logprob reference verification. |
| Run Prajunban (66070503480) | Hardware Telemetry & Kernel Integration | WP-2, WP-6, WP-8 | PCIe bandwidth instrumentation, host DRAM RSS tracking, CUDA stream orchestration, kernel prototyping, cross-model portability testing. |


### **7.5 Risks and Mitigation Strategies**

Developing low-level systems optimizations for rapidly evolving LLM architectures carries inherent engineering risks. Table 7.6 details our risk mitigation matrix.

**Table 7.6: Risk Assessment, Technical Failure Modes, and Defensive Mitigation Strategies.**


| **Risk Category** | **Identified Failure Mode / Bottleneck** | **Severity** | **Likelihood** | **Technical Mitigation & Architectural Defense** |
| :---: | :---: | :---: | :---: | :---: |
| Algorithmic | Quality Loss from Compression/Eviction: Removing or compressing older KV entries can degrade multi-turn factual recall. | High | Medium | Keep initial attention-sink tokens and the most recent local window in full BF16 precision, while compressing or offloading only older context tokens (Xiao et al., 2024 \[StreamingLLM\]; Zhang et al., 2023 \[H2O\]; verified in Appendix A). |
| System / Latency | PCIe Bottleneck During Offload: Transferring large uncompressed KV caches from CPU RAM to GPU stalls decode latency. | High | High | Store offloaded CPU caches in compact low-bit format (4-bit INT4 or CacheGen 8/4/4), fetch only needed pages/episodes, and overlap CPU->GPU transfers with GPU computation using async CUDA streams (Lee et al., 2024 \[InfiniGen\]; Chen et al., 2024 \[ArkVale\]; verified in Section 4.2). |
| Hardware | Long-context sweeps (up to 32K tokens) on shared Slurm GPUs can trigger sudden CUDA OOM crashes. | High | Low | Enforce --max-vram-gb 16.0 (benchmark.sbatch) with per-step cache cleanup and leak guards to stay within the 16.00 GiB budget (our kv\_bench testbed, Section 3.5 & 7.1). |
| Methodological | VRAM Measurement Drift: Hand-calculated KV estimates omit runtime workspace and auxiliary index buffers. | Medium | High | Measure PyTorch peak allocated VRAM directly and subtract the empirical static weights+runtime floor (\~7.56 GiB) to isolate net KV + auxiliary overhead (our WP-2 baseline profiling, Section 7.1). |

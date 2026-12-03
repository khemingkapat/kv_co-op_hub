## **CHAPTER 6: SEMESTER 2 EVALUATION & VALIDATION PLAN (WP-6 – WP-8)**

### **6.1 Candidate Selection & Runtime Integration Verification (WP-4 / WP-6)**

Rather than locking the entire system onto a single untested runtime before WP-4 micro-benchmarks run, the WP-4 candidate shortlist (Section 5.3) shares a common 3-axis infrastructure skeleton—allowing variants to be cleanly pruned—or selectively combined during exploratory testing—after WP-4 validation without altering the surrounding architecture.

- **WP-4 (Co-Optimization Policy Design):** White-box component synthesis, 4 falsifiable candidate hypotheses, architectural specification of the modular 3-axis candidate framework (TriCache-CG, EpiCache-3Axis, ShadowKV-Q4, SpecCache-Q4).
- **WP-6 (Runtime Engine Integration & Verification, Jan–Feb 2027):** Integrate the WP-4-validated 3-axis policy into our target runtime engine (vLLM / Triton / CUDA); integrate async CUDA delta transfers, Paged CPU storage, and fused 4-bit INT4 kernels.


### **6.2 Multi-Session Serving & Long-Context Stress Evaluation (WP-7)**

In Semester 2 (WP-6/WP-7), once WP-4 reduces per-session KV VRAM by 3×–4× and integrates with paged continuous batching (vLLM V1), we will extend evaluation to B > 1 via 32K B\_max sweeps, shared PCIe/host-RAM contention profiling, and B > 1 vs. B = 1 quality isolation.

- **WP-7 (End-to-End Stress & Long-Context Quality, Mar–Apr 2027):** Scale context evaluation to 64K–128K tokens (32K–64K asymptotic stress testing); execute full-suite LongMemEval, RULER, and Multi-Needle benchmark suites.


### **6.3 Ablation Studies & Cross-Model Validation (WP-8)**

- **WP-8 (Ablation Studies & Cross-Model Validation, Apr 2027):** Perform systematic 3-axis ablation study (removing Structural, Spatial, or Temporal tiers); validate across Qwen3-1.7B and Llama-3.1-8B.

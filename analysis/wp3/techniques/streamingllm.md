# StreamingLLM

**Optimization Axis:** `STRUCTURAL` | **Scalar Precision:** `16.0` bits (FP16/BF16) | **Max Hardware Context:** `32,768` tokens

---

## 1. Verified Metrics Summary

Evaluated against the PyTorch SDPA Baseline (`Qwen3-4B-Instruct-2507`, 16.0 GiB VRAM cap) at 32K context and across the 150-question LongMemEval benchmark:

| Metric | StreamingLLM | PyTorch SDPA Baseline | Delta vs. Baseline |
|---|---:|---:|---:|
| **Peak VRAM (MiB)** | 8,711.7 | 13,224.9 | -4,513.2 (-34.1%) |
| **Net KV Aux Memory (MiB)** | 973 | 5,486 | -4,513 (-82.3%) |
| **Host RSS Delta (MiB / GiB)** | 1,326.5 (1.3 GiB) | 1,082.4 (1.06 GiB) | +244.1 MiB |
| **TTFT (s)** | 2.90 | 6.98 | -4.08 s (-58.5%) |
| **TPOT (ms)** | 20.95 | 29.17 | -8.22 ms (-28.2%) |
| **Throughput (tok/s)** | 47.73 | 34.28 | +13.45 tok/s (+39.2%) |
| **PCIe Transfer (MB/tok)** | 0.01 | 0.00 | +0.01 |
| **Verify Top-1 / KL Mean** | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 0.00 |
| **LongMemEval Top-1 Agreement** | 0.1318 | 1.0000 | -0.8682 |
| **LongMemEval KL Mean / P99** | 12.9800 / 15.4249 | 0.0000 / 0.0000 | +12.9800 / +15.4249 |
| **LongMemEval F1** | 0.1130 | 0.2293 | -0.1163 |
| **NIAH Accuracy (2K / 4K)** | 100.0% / 40.0% | — | — |
| **LongMemEval Semantic Acc** | **44.0%** (66/150) | **66.0%** (99/150) | -22.0% |
| **Regressions / Unexpected Gains** | 37 / 4 | 0 / 0 | +37 / +4 |

### LongMemEval 5-Capability Breakdown

| Capability | StreamingLLM Acc | Baseline Acc | Regressions |
|---|---:|---:|---:|
| `fact_recall` | 70.0% | 90.0% | 6 |
| `information_update` | 60.0% | 66.7% | 4 |
| `relative_timeframe` | 10.0% | 30.0% | 8 |
| `cross_session_reasoning` | 3.3% | 43.3% | 12 |
| `unanswerable_refusal` | 76.7% | 100.0% | 7 |

![StreamingLLM Composite Summary](../../figures/wp3/streamingllm/composite_summary.png)

---

## 2. Mechanism & White-Box Interpretation

StreamingLLM maintains a fixed-size KV cache by preserving a small set of initial attention sink tokens (`sink_tokens=4`) alongside a rolling sliding window of the most recent tokens (`window_size=2048`, `block_size=16`, `effective_cache_tokens=2052`). Once the sequence length exceeds the combined budget, intermediate tokens between the sinks and the local window are permanently evicted in FIFO order.

### Hardware Scaling
Because eviction is purely positional and requires no attention-score tracking or host-device offloading, StreamingLLM achieves $O(1)$ GPU memory scaling beyond the 2K window. At 32,768 tokens, peak VRAM is capped at **8,711.7 MiB** (a **34.1%** reduction from the 13,224.9 MiB baseline), with net KV auxiliary memory reduced by **82.3%** (973 MiB vs. 5,486 MiB). Decode latency improves to **20.95 ms/tok** (**47.73 tok/s**, 1.39x baseline throughput) and TTFT drops to **2.90 s** (vs. 6.98 s baseline), with negligible PCIe traffic (**0.01 MB/tok**) and minimal host RSS overhead (**1,326.5 MiB**).

![StreamingLLM Hardware Sweep](../../figures/wp3/streamingllm/hardware_sweep.png)

### Logit Fidelity & LongMemEval 5-Capability Failure Signatures
Positional FIFO eviction without content scoring causes severe representational drift once relevant context falls outside the 2,048-token trailing window. On LongMemEval, Top-1 logit agreement drops to **0.1318** with a mean KL divergence of **12.9800** (P99 **15.4249**), and NIAH retrieval collapses from **100.0%** at 2K to **40.0%** at 4K.

![StreamingLLM KL Fidelity](../../figures/wp3/streamingllm/kl_fidelity.png)

Across the five LongMemEval capabilities, StreamingLLM exhibits a distinct positional-eviction failure signature (**66/150**, **44.0%** overall; **37** regressions):
- **`cross_session_reasoning` (3.3% vs. 43.3% baseline, 12 regressions):** Near-total collapse, as synthesizing evidence across distant conversation turns is impossible when earlier sessions are unconditionally evicted.
- **`relative_timeframe` (10.0% vs. 30.0% baseline, 8 regressions):** Temporal ordering across long histories fails once earlier timestamps leave the 2K window.
- **`fact_recall` (70.0% vs. 90.0% baseline, 6 regressions) & `information_update` (60.0% vs. 66.7% baseline, 4 regressions):** Facts or updates positioned within the trailing 2K tokens are retained, while earlier facts are lost.
- **`unanswerable_refusal` (76.7% vs. 100.0% baseline, 7 regressions):** Evicting prior context can cause the model to lose track of what was or was not established, leading to hallucinated answers.

![StreamingLLM LongMemEval Diagnostics](../../figures/wp3/streamingllm/longmem_diagnostics.png)

---

## 3. WP-4 Co-Design Takeaway

StreamingLLM delivers the strongest raw hardware efficiency in the eviction family (**47.73 tok/s**, **8,711.7 MiB** peak VRAM, **2.90 s** TTFT) but is fundamentally unsuitable as a standalone mechanism for multi-session or long-horizon memory tasks (**44.0%** LongMemEval accuracy). In WP-4 co-design, its sink-plus-window structure should be reserved for streaming/local-context workloads or paired with a complementary retrieval or spatial offloading tier rather than used alone for long-context reasoning.

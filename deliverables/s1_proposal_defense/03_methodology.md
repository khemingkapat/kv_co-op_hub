# 3. Methodology

This section describes how the project moves from problem to validated solution: the engineering process used to build the system (3.1), the datasets used to drive that process and its evaluation (3.2), and the metrics used to judge the result (3.3).

## 3.1 High-Level Research Process

Rather than pre-defining a strict final architecture, this project follows a step-by-step engineering process to solve the memory bottleneck on consumer GPUs. The core focus of this semester is to design the logic that allows different memory-saving techniques to work together smoothly.

The research process is divided into four main steps:

**Step 1: Baseline Profiling & Bottleneck Analysis** Before building the new method, we will set up the hardware testbed (the RTX 4060 8GB and a 16GB GPU). We will test standard baseline systems like vLLM and FlexGen to measure exactly when the GPU runs out of VRAM (Out-Of-Memory errors) and where PCIe data transfer slows down the system. This step gives us the target numbers we need to beat, and it is where the Reproduction-Only metrics (Section 3.3.3) are used to confirm each baseline is implemented correctly before it becomes a point of comparison.

**Step 2: Component Investigation** We will separately study and build the three main parts of our proposed system to understand how they behave:

- **Attention-Based Priority Engine:** design a scoring function to decide which tokens are high-priority and which are low-priority.

- **Selective Quantization:** keep high-priority tokens in full 16-bit precision (FP16) on the GPU, while compressing low-priority tokens into 4-bit formats to save space.

- **CPU Offloading:** measure the time it takes to move compressed 4-bit tokens to the host computer's RAM and decompress them using the CPU.

**Step 3: Methodological Co-Design (Core Focus)** This is the main work of the project. Because optimizing only one component often slows down another, we will design a "policy layer" (the control logic) that manages all three components together. The goal is to safely compress and move low-priority tokens to CPU RAM without stalling the GPU while it generates new text.

**Step 4: Evaluation & Validation** Finally, we will test the co-designed method using the datasets in Section 3.2 and the metrics in Section 3.3. We will check whether VRAM usage is reduced, whether generation speed stays fast, and whether the model still gives accurate answers in long conversations.

![fig3_1_research_pipeline](./figures/fig3_1_research_pipeline.png)

**Figure 3.1**: Research Pipeline Visualization

## 3.2 Datasets

**LongMemEval**** [14]:** used for the Long-Term Memory Adherence metric (Section 3.3.2) and, as a diagnostic follow-up, the Positional Retrieval metric (Section 3.3.4). It is built around task-oriented human-to-AI dialogue rather than casual social chat, matching our target workload of accumulating multi-turn conversation. We use a subset covering its five core capabilities: recalling stated facts, reasoning across sessions, updating outdated information, resolving relative timeframes, and declining to answer unanswerable questions.

**PG-19 (primary) and WikiText-2 (secondary):** used for the Perplexity Delta reproduction check (Section 3.3.3). Since this check only measures the relative change in perplexity against an uncompressed baseline, the specific corpus is not load-bearing, and the two datasets are used for different reasons rather than as interchangeable choices.

PG-19 is the primary corpus because it is composed of full books, so a single document comfortably exceeds our 32K-token target context. This lets the sliding-window decoding protocol be tested on genuinely long, continuous text, matching the long-sequence stability precedent set by StreamingLLM [3] and H2O [5]. WikiText-2 is used only as a narrow, secondary check when specifically reproducing baselines that validated on it, namely QServe [8] and InfiniGen [4], since its articles are far shorter than 32K tokens and are not suited to testing our target context length directly.

## 3.3 Evaluation Metrics

Metrics here serve three roles. **Final Report Metrics** are reported for every configuration and test the core claim: memory savings should not be cancelled out by transfer or compute overhead, and quality should stay acceptable. **Reproduction-Only Metrics** confirm our baseline implementations match published results; they don't appear in the final comparison. **Diagnostic Metrics** only run when a Final Report Metric flags a problem, to trace the cause without bloating the main report.

### 3.3.1 Final Report Metrics — Systems Performance

Evaluated on our testbeds (RTX 4060 8GB locally, 16GB GPU on GCP):

**Peak VRAM:** Maximum GPU memory used, and the longest context that runs without an Out-Of-Memory error (target: 32K). Measures the footprint reduction directly.

**Time-to-****First-Token**** (TTFT):** Time to first output token, cold-start and warm-start (prefix reuse). Also reported: 95th-percentile TTFT under 10-15 simulated users, since a shared machine is judged by its worst waits, not its average.

**Throughput & Inter-Token Latency:** Tokens/sec and ms between tokens; confirms offloading doesn't stall generation. 95th-percentile latency is reported if stalls appear.

**PCIe Transfer Volume:** Bytes moved between host and GPU per token/turn, and % reduction vs. baselines. Tests whether compression actually cuts data movement (~75% expected), the direct test of whether memory savings survive the transfer cost.

**Host RAM Delta:** Host memory at launch vs. peak while holding offloaded data (16 GB baseline). Offloaded cache doesn't disappear, it moves here, so this completes the memory picture alongside VRAM.

### 3.3.2 Final Report Metrics — Model Quality

**Logit Divergence (fidelity check):** Compares the compressed model's next-token predictions against the full-precision baseline on the same input. Reported: KL divergence (mean and 99th percentile, so rare bad cases aren't hidden by the average) and top-1 agreement (how often both pick the same top token). This catches errors from the whole pipeline, eviction, offloading, transfer, dequantization, at the output level, without needing to inspect internals layer by layer. Thresholds aren't fixed in advance; they're calibrated against the memory-adherence results below.

**Long-Term Memory Adherence (task quality check):** Run on the LongMemEval subset described in Section 3.2. Reported: overall accuracy plus accuracy per task type, so a drop can be traced to a specific weakness. We first run the uncompressed model on the same set to make sure the comparison is meaningful.

### 3.3.3 Reproduction-Only Metrics

Used to confirm our baseline implementations behave as published, before those baselines enter the final comparison. Not part of the final report.

**Perplexity Delta:** Change in perplexity vs. the uncompressed model, measured with a sliding window under a fixed cache budget, on the WikiText-2 and PG-19 datasets described in Section 3.2. This is the standard check used across prior work (QServe [8], InfiniGen [4], StreamingLLM [3], H2O [5]), so matching it is the cheapest way to confirm our implementation is correct. It's left out of the final report because stable perplexity doesn't guarantee long-range recall survives compression [15].

**Other Baseline-Native Metrics:** Where a baseline's own paper validates against something specific (e.g., accuracy vs. cache-budget curves), we reproduce that same check at small scale before running the method through our own metrics.

### 3.3.4 Diagnostic Metrics

Only run when a Final Report Metric flags something unusual, to isolate the cause without expanding what's reported by default.

**Positional Retrieval:** Uses RULER [16], adapted to turn-based conversation boundaries, to test recall of specific facts placed at controlled positions and depths in long context. Chosen over simple needle-in-haystack tests because it also covers multiple concurrent facts and value tracking [19], though its word-counting subtasks are skipped as irrelevant to dialogue.

**Triggered when:** (1) memory-adherence accuracy drops significantly below the uncompressed baseline, or (2) the logit-divergence check flags a configuration that memory adherence doesn't, meaning the threshold needs recalibrating. Because this test controls length and depth directly, it can tell whether a failure is "the fact got evicted or lost in transfer" versus "the model just can't do this at this length," a distinction memory adherence alone can't make.

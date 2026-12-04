# Guidelines for Agents: kv_co-op_hub

> **Repository Role:** Coordination Plane & Scientific Authority (Hub)  
> **Agent Persona:** Research & Data Repository Manager  
> **Master Project Board:** [GitHub Project #9: KV-Cache Co-Optimization](https://github.com/users/khemingkapat/projects/9)  
> **Execution Boundary:** Never run heavy vLLM benchmarks, CUDA training, or inference loops here—all compute happens in `kv_bench` or cluster batch jobs.

---

## 1. Scientific & Academic Guardrails

- **Dual-Engine Boundary:** WP-3 paper reproductions run on the unified **PyTorch SDPA** testbed for paper fidelity; **vLLM** is retained as the industry-standard baseline reference and valid WP-4/WP-5 co-optimization target. Never conflate the two engines in reports or specs.
- **No Overclaiming:** Never present untested WP-4 hypotheses or method combinations as validated results.
- **Technical Rationales Only:** Justify experimental choices (`batch=1`, `Qwen3-4B`, `150/500 LongMemEval`, `PG-19` KL divergence) via hardware/system constraints—never "compute budget."
- **Proposal Lineage:** Preserve superseded WP-4 proposals alongside active ones (e.g., original TriCache vs. active `TriCache-CG`), with status clearly labeled.
- **Primary-Source Verification:** Treat `manual_reviews.md` as unverified team skimming notes—always cross-check claims against primary PDFs in `papers/`.

---

## 2. Deliverables, Provenance & Epics

- **Deliverables Sync & Locks:** Keep local `.md` files and Google Docs tabs bi-directionally synced after substantive edits. Read Google Doc IDs from gitignored `deliverables/.gdoc.local` (never commit doc links/IDs) and check for LibreOffice lock files (`~lock.*.docx`) before editing `.docx` exports.
- **Logprob Bloat Guardrail:** Raw per-step token logprob files (`*_ref.json`) are restricted strictly to `results/baselines/references/`. Experimental sweeps record computed summary metrics only (`top1_agreement`, `kl_div_mean`, `kl_div_p99`).
- **Epic Custody:** Keep `WORK_PACKAGES.md` updated and sync completed `kv_bench` sub-issues onto parent epic checklists (`gh issue edit <EPIC> --repo khemingkapat/kv_co-op_hub --body ...`).

---

## 3. Git, PR & Team Hygiene

- **No Direct Push to `main`:** All changes go through a feature branch (`data/*`, `docs/*`, `feat/*`, `chore/*`) and a Pull Request targeting `main` with `.github/pull_request_template.md`, `.github/workflows/hub-ci.yml`, and `@khemingkapat` approval (`.github/CODEOWNERS`).
- **Local Pre-PR CI Parity:** Before opening a PR, verify locally:
  - No forbidden binaries/logs (`.pt`, `.pth`, `.bin`, `.safetensors`, `.gguf`, `.parquet`, `.arrow`, `.log`), no file `> 10 MB`, and no tracked `.pdf` outside `deliverables/`.
  - All tracked `.json` files parse cleanly and `results/manifests/run_manifest_*.json` SHA256 checksums match staged files.
  - `python3 -m py_compile workloads/download_datasets.py && ruff check workloads/` passes.
- **Commit Prefixes:** Use `docs:`, `data:`, `chore:`, or `feat:` with `[WP-X]` tags where applicable (e.g., `data(baselines): stage WP-2 golden baseline [WP-2]`).
- **Team-Safe Specs:** Keep shared GitHub issues/epics free of personal local wrapper scripts—specify only shared cluster targets (e.g., `gpu4090 16GB`).

---

## 4. On-Demand Project Context (Read Only When Relevant)

Do not duplicate these specs here—read the canonical file when working in that area:

| Area | Canonical Source |
|---|---|
| Roadmap, WP-1..WP-9 & 2-tier Hub/`kv_bench` workflow | [`WORK_PACKAGES.md`](WORK_PACKAGES.md), [`docs/WORKFLOW_SPEC.md`](docs/WORKFLOW_SPEC.md) |
| Pinned BF16/FP16 models, 8/16 GB VRAM caps, Dense GQA vs. Hybrid | [`docs/MODELS.md`](docs/MODELS.md) |
| Two Quality Pillars (Logit Div + LongMemEval), 3 Axes, optional PPL | [`docs/METRICS_AND_AXES.md`](docs/METRICS_AND_AXES.md) |
| Report typography (`TH Sarabun New`), captions below, 50-page body cap | [`deliverables/FORMATTING_CONVENTIONS.md`](deliverables/FORMATTING_CONVENTIONS.md) |
| Literature review 3-tier folders & KV-cache templates | [`.agents/skills/literature-review/SKILL.md`](.agents/skills/literature-review/SKILL.md) |
| Exact CI integrity rules | [`.github/workflows/hub-ci.yml`](.github/workflows/hub-ci.yml) |

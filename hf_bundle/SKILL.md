---
name: celltype-vivo-9b
description: Run and get peak accuracy from open-weights CellType/Vivo-9B (9.41B non-agentic virtual cell model, Non-Commercial Research License celltype-vivo-nc-research-1.0) via standalone vivo-9b-mcp or direct vLLM.
---

# CellType/Vivo-9B — Agent Skill & Optimal Usage Guide

**Model:** `CellType/Vivo-9B` (9.41B parameters, hybrid Gated DeltaNet + Full Attention [`Qwen3_5ForConditionalGeneration`], fine-tuned derivative of `Qwen/Qwen3.5-9B`; runs on 1× 24 GB GPU in BF16; 262,144-token native context, trained on packed 64k SFT and 58k RL context windows; **non-agentic**)
**Weights License:** CellType Vivo 9B Non-Commercial Research License v1.0 (`celltype-vivo-nc-research-1.0`; commercial licensing: `legal@celltype.com`). Upstream base model `Qwen/Qwen3.5-9B` (Copyright 2026 Alibaba Cloud) is licensed under Apache 2.0.
**MCP Server License:** MIT (`celltype-vivo-9b-mcp`).

`CellType/Vivo-9B` is a single-call, non-agentic virtual cell perturbation model (`supports_agentic=False`). Connected via the standalone open-source `celltype-vivo-9b-mcp` server, it supports consensus DEGs (`RRF-8`), mechanistic explanations, quantitative gene panels with Logprob-EV and 0–35 shot own-lab adaptation (`ICBA`), cross-state transfer, pathway/custom-signature scoring, inverse perturbation design, and free CPU-only assay preflight.

---

## 1. Two-Command Local Setup

```bash
# Terminal 1: Serve open weights locally with vLLM (1x 24 GB GPU, BF16; disable unused multimodal encoders)
vllm serve CellType/Vivo-9B \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --port 8000

# Terminal 2: Install standalone public Vivo-9B MCP server
pip install celltype-vivo-9b-mcp
# (Or run without installing via: uvx --from celltype-vivo-9b-mcp vivo-9b-mcp ...)

# Option A: Interactive Local Web Playground (/) + Streamable HTTP MCP (/mcp)
vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport http --port 8080

# Option B: stdio MCP for Claude Code, Cursor, Antigravity, or Codex
vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport stdio
```

Client configuration:
- **Claude Code / Cursor / Antigravity (JSON):** paste `mcp_config.json` from this bundle into your MCP config.
- **OpenAI Codex (CLI / `~/.codex/config.toml`):**
  ```bash
  codex mcp add celltype-vivo-9b -- vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport stdio
  ```

---

## 2. Verified Optimal Inference Recipe for `CellType/Vivo-9B`

Follow these practices to get peak biological accuracy from `CellType/Vivo-9B`:

1. **Keep `enable_thinking=False` by default for direct DEG, panel, pathway, and inverse scoring:** `vivo-9b-mcp` applies `enable_thinking=False` automatically. When you want an explicit reasoning chain on `predict_and_explain`, `predict_pathway`, or `predict_inverse`, set `enable_thinking=True` (uses `temperature=0.6`, `top_p=0.95`, `presence_penalty=0.5`, `max_tokens=4096`).
2. **Use `sampling_preset="optimal_rrf8"` (DEFAULT on `predict_degs`):** Runs **8 samples at `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.0` (`enable_thinking=False`)** pooled via **Signed-Contrastive RRF** (`mean(1/(60+rank_up)) - mean(1/(60+rank_down))`, dropping conflicted ties within `1e-12` and requiring `finish_reason == "stop"`). This eliminates greedy paralog repetition loops (`COL*`, `HIST1H*`, `RPL*`).
3. **Audit custom wet-lab data on CPU first:** Call `preflight_assay` before passing your own `shots` or `bridges` to verify `log1p(CP10k)` units, symbol formatting/aliases, Ensembl IDs, and zero eval/pilot sibling leakage.
4. **Read `calibration_status` honestly:**
   - `predict_degs` always emits `pi80_available: false` and `calibration_status: "heuristic_deg_health"`.
   - `predict_panel` and `predict_cross_state` emit `calibration_status: "uncalibrated_default_fallback"` (`pi80_calibrated: false`) with an explicit `calibrator_warning` unless a complete `vivo-9b` calibrator JSON is loaded via `--calibrator-path` / `VIVO_9B_CALIBRATOR_PATH`.
5. **Standalone zero-dependency script (`vivo_9b_quickstart.py`):**
   - `--prompt-schema hf_card` (default): matches the `CellType/Vivo-9B` Hugging Face model card JSON-list prompt (`max_k=100`, `modality="CRISPRi"`) + `rrf_fuse(k=60)` + Signed-Contrastive RRF verbatim.
   - `--prompt-schema directional`: matches `vivo-9b-mcp`'s 3-message directional prompt (`max_k=95` and built-in context `default_modality`) verbatim.

---

## 3. All 9 Local Tools (Choose the Right Tool)

| Research Goal | MCP Tool | Key Vivo-9B Setting |
|---|---|---|
| Get a tailored multi-step playbook (**FREE**) | `suggest_workflow` | Plain-English goal → ordered tool recipes |
| Inspect model specs, license, optimal recipe, live vLLM health (**FREE**) | `model_info` | `check_backend_health=True` |
| Audit wet-lab units, symbol format, aliases & leakage (**FREE**) | `preflight_assay` | CPU-only; builds custom context from `control_mean_expr` |
| Peak-accuracy ranked UP/DOWN DEGs | `predict_degs` | Defaults to `sampling_preset="optimal_rrf8"`; `prompt_schema="directional"|"hf_card"` |
| Ranked DEGs + biological mechanism in one call | `predict_and_explain` | `max_k=25`; optional `enable_thinking=True` |
| Quantitative `log1p(CP10k)` panel deltas + own-lab shots | `predict_panel` | `use_logprob_ev=True`, 0–35 `shots` (`ICBA`); inspect `confidence.calibration_status` |
| Transfer measured State-A response into State B | `predict_cross_state` | `icba_cross_state` or `icba_state_shift`; 0–35 State-A-ordered bridges |
| Score Hallmark or custom weighted/up-down gene signatures | `predict_pathway` | Pass `query_signatures` and/or `custom_signatures` |
| Work backward from a target transcriptional/pathway shift | `predict_inverse` | `level=1` singles, `level=2` combos `A+B`, `level=3` sequences `A->B`, abstention |

---

## 4. Commercial Licensing & Hosted Workflows

- **`CellType/Vivo-9B` (Open Weights · Non-Commercial · Non-Agentic):** Ideal for private single-GPU local research inference, high-consensus DEG screens (`optimal_rrf8`), mechanistic explanations, pathway/inverse screens, and up to 35-shot local ICBA.
- **Commercial Licensing & Hosted Models:** For commercial licensing or hosted multi-step workflows, visit https://celltype.com/vivo or contact `legal@celltype.com`.

---

## 5. Attribution, License & Responsible Bio Use

- **Upstream Base Model:** `CellType/Vivo-9B` is a fine-tuned derivative of `Qwen/Qwen3.5-9B` (Copyright 2026 Alibaba Cloud, Apache License 2.0).
- **License Separation:** The `celltype-vivo-9b-mcp` software wrapper is MIT licensed. The `CellType/Vivo-9B` model weights are licensed separately under `celltype-vivo-nc-research-1.0` (commercial licensing: `legal@celltype.com`).
- **Model Weights Responsible Use Terms:** Under `celltype-vivo-nc-research-1.0`, outputs are for non-commercial scientific research only (never clinical diagnosis, prognosis, treatment selection, or patient care), and use of the weights for CBRN weapons, high-consequence pathogens, dangerous toxins, or gain-of-function enhancement is prohibited (aligned with the CZI VCP AUP).

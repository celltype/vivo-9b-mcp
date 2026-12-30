# CellType Vivo-9B MCP (`celltype-vivo-9b-mcp`)

Standalone open-source Model Context Protocol (MCP) server, lightweight local web Playground, and Hugging Face companion bundle for **[CellType/Vivo-9B](https://huggingface.co/CellType/Vivo-9B)** — CellType's open-weights 9.41B virtual cell perturbation model.

Connect Claude Code, Cursor, Antigravity, Codex, or any MCP-compatible client to a single local GPU (`1x 24 GB`, BF16) running `vllm serve CellType/Vivo-9B`.

---

## Quickstart (Two Commands)

### 1. Serve `CellType/Vivo-9B` locally with vLLM

```bash
vllm serve CellType/Vivo-9B \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --port 8000
```

### 2. Install & Run `vivo-9b-mcp`

```bash
pip install celltype-vivo-9b-mcp

# Option A — stdio MCP for Claude Code, Cursor, Antigravity, or Codex
vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport stdio

# Option B — Streamable HTTP MCP (/mcp) + Interactive Local Playground (/)
vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport http --port 8080
```

### MCP Client Setup

- **Claude Code / Cursor / Antigravity (JSON):** paste [`hf_bundle/mcp_config.json`](hf_bundle/mcp_config.json) into your MCP config.
- **OpenAI Codex (CLI / `~/.codex/config.toml`):**
  ```bash
  codex mcp add celltype-vivo-9b -- vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport stdio
  ```

---

## All 9 Local Tools

| # | Tool | Cost | What It Does |
|---|---|---|---|
| 1 | `suggest_workflow` | FREE CPU | Self-teaching workflow advisor turning plain-English biology goals into ordered Vivo-9B tool recipes |
| 2 | `model_info` | FREE CPU | Architecture (`9.41B`, non-agentic), license/attribution, optimal RRF-8 recipe, live vLLM health probe |
| 3 | `preflight_assay` | FREE CPU | Audits `log1p(CP10k)` units, gene symbol syntax/aliases, Ensembl IDs, low-variance genes, and sibling/eval leakage |
| 4 | `predict_degs` | GPU | Peak-accuracy consensus UP/DOWN DEGs — defaults to **`optimal_rrf8`** (`n=8`, `T=0.6`, `top_p=0.95`, `presence_penalty=1.0`, `enable_thinking=False`, Signed-Contrastive RRF `k=60`); also supports `prompt_schema="hf_card"` |
| 5 | `predict_and_explain` | GPU | Ranked UP/DOWN DEGs paired with a concise biological mechanism explanation in one call (optional `enable_thinking=True`) |
| 6 | `predict_panel` | GPU | Quantitative `log1p(CP10k)` deltas across targeted gene panels (up to 64 direct / 128 auto-chunked) with zero-cost Logprob-EV and 0–35 own-lab adaptation shots (`ICBA`) |
| 7 | `predict_cross_state` | GPU | Transfer a measured State-A response into State B (`icba_cross_state`) or predict rewiring (`icba_state_shift`) using 0–35 State-A-ordered bridges |
| 8 | `predict_pathway` | GPU | Score Hallmark/Reactome pathways or inline custom gene/up-down/weighted signatures (direction, standardized shift, top 3 drivers) |
| 9 | `predict_inverse` | GPU | Reverse-design Level 1 singles, Level 2 combinations (`A+B`), and Level 3 ordered sequences (`A->B`) with flat counter-screens and honest abstention |

The server also ships MCP `instructions`, three guide resources (`vivo9b://guide/quickstart`, `vivo9b://guide/capabilities`, `vivo9b://guide/examples`), four clickable MCP prompts, read-only MCP `ToolAnnotations`, and contextual `suggested_next_steps` on every tool response.

---

## Verified Optimal Inference & Calibration Honesty

- **Consensus DEGs (`predict_degs`):** Defaults to `sampling_preset="optimal_rrf8"` (`enable_thinking=False`, `n=8`, `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.0`) combined via **Signed-Contrastive RRF** (`mean(1/(60+rank_up)) - mean(1/(60+rank_down))`, dropping ties within `1e-12`). Only complete (`finish_reason == "stop"`) non-empty rollouts enter fusion.
- **Calibration Provenance:**
  - `predict_degs` always reports `pi80_available: false` and `calibration_status: "heuristic_deg_health"`.
  - `predict_panel` and `predict_cross_state` report `calibration_status: "uncalibrated_default_fallback"` (`pi80_calibrated: false`) with an explicit `calibrator_warning` unless a complete `vivo-9b` calibrator JSON is loaded via `--calibrator-path` or `VIVO_9B_CALIBRATOR_PATH`.
- **HTTP Security:** Loopback HTTP binds (`127.0.0.1`, `localhost`, `::1`) enforce fail-closed DNS-rebinding `Host` allowlisting, loopback `Origin` checks, `application/json` content-type checks, and a 2 MiB streamed body limit. Non-loopback binds (e.g., `0.0.0.0`) fail closed unless `VIVO_9B_MCP_API_TOKEN` or `--api-token` is provided (enforced on `/mcp`, `/api/tool`, and `/health`; Playground includes a session-only Bearer token field).

---

## Hugging Face Companion Bundle (`hf_bundle/`)

Ready-to-ship companion files for the `CellType/Vivo-9B` Hugging Face repository (publish tracked files only):

- [`hf_bundle/SKILL.md`](hf_bundle/SKILL.md) — Agent skill & optimal usage instructions
- [`hf_bundle/vivo_9b_quickstart.py`](hf_bundle/vivo_9b_quickstart.py) — Zero-dependency standalone Python CLI matching both `hf_card` and `directional` schemas
- [`hf_bundle/mcp_config.json`](hf_bundle/mcp_config.json) — Drop-in `stdio` MCP client config
- [`hf_bundle/HF_MODEL_CARD_MCP_SECTION.md`](hf_bundle/HF_MODEL_CARD_MCP_SECTION.md) — Ready-to-paste Model Card snippet

---

## Commercial Licensing & Hosted Workflows

`CellType/Vivo-9B` is open-weights, non-commercial, and **non-agentic** (`supports_agentic=False`). For commercial licensing or hosted multi-step workflows, visit [celltype.com/vivo](https://celltype.com/vivo) or contact `legal@celltype.com`.

---

## Licensing, Attribution & Responsible Bio Use

- **MCP Software License:** MIT License (see [`LICENSE`](LICENSE)).
- **Model Weights License:** `CellType/Vivo-9B` weights are licensed separately under the **CellType Vivo 9B Non-Commercial Research License v1.0** (`celltype-vivo-nc-research-1.0`). Commercial deployment requires a separate license (`legal@celltype.com`).
- **Upstream Base Model Attribution:** `CellType/Vivo-9B` is a fine-tuned derivative of `Qwen/Qwen3.5-9B` (Copyright 2026 Alibaba Cloud, Apache License 2.0). See [`NOTICE`](NOTICE).
- **Research Use Only:** Under the separate model weights license, outputs are not for clinical diagnosis, prognosis, treatment selection, or patient care, and CBRN weapons, high-consequence pathogens, dangerous toxins, and gain-of-function enhancement are prohibited.

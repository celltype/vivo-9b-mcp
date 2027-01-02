## Use `CellType/Vivo-9B` with Claude Code, Cursor, Antigravity & Codex (MCP)

Use the standalone open-source MCP server (`celltype-vivo-9b-mcp`, MIT licensed) to connect `CellType/Vivo-9B` directly to AI coding/research agents or a lightweight local browser playground — with verified `RRF-8` defaults, zero-cost Logprob-EV panel quantification, 0–35 shot own-lab adaptation (`ICBA`), cross-state transfer, pathway/custom-signature scoring, inverse perturbation design, and free CPU assay preflight.

```bash
# 1. Start local vLLM (1x 24 GB GPU, BF16)
vllm serve CellType/Vivo-9B \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --port 8000

# 2. Install & launch standalone Vivo-9B MCP (stdio or HTTP + local Playground)
pip install celltype-vivo-9b-mcp
vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport http --port 8080
```

- **Claude Code / Cursor / Antigravity:** copy `mcp_config.json` from this repository into your MCP config.
- **Codex:** `codex mcp add celltype-vivo-9b -- vivo-9b-mcp --vllm-url http://127.0.0.1:8000/v1 --transport stdio`
- **Zero-dependency script:** run `python3 vivo_9b_quickstart.py --intervention STAT1 --context K562` against your local vLLM server.
- **Agent skill:** load `SKILL.md` into your agent so it automatically uses `optimal_rrf8`, `preflight_assay`, and honest calibration checks.

> **Hosted frontier models or managed workflows:** `CellType/Vivo-9B` is open-weights under Apache 2.0 (`Apache-2.0`) and non-agentic. For hosted `Vivo-27B` / `Vivo-Myllia`, visit [celltype.com/vivo](https://celltype.com/vivo) or contact `legal@celltype.com`.

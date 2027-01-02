"""Self-teaching MCP instructions, resources, prompts, workflow advisor, and next-step guidance.

Designed specifically for open-weights `CellType/Vivo-9B` so both human researchers and AI agents
immediately discover all 9 local capabilities, follow the verified optimal `RRF-8` recipe, audit
their own data before spending GPU calls, and understand honest local 9B licensing and scope.
"""

from __future__ import annotations

import re
from typing import Any

from .config import VIVO_9B_METADATA, VLLM_SERVE_COMMAND


def build_mcp_instructions() -> str:
    """Concise, scannable MCP `initialize` instructions sent to connected AI clients."""
    return (
        "You are connected to the standalone CellType/Vivo-9B MCP server (`celltype-vivo-9b-mcp`), "
        "running open-weights CellType/Vivo-9B (9.41B, Apache 2.0, non-agentic) locally via vLLM.\n\n"
        "KEY WORKFLOW RULES:\n"
        "1. Start unsure or multi-step tasks with `suggest_workflow` (FREE, CPU-only) to get an exact "
        "step-by-step recipe.\n"
        "2. Before supplying custom lab assay data or shots, run `preflight_assay` (FREE, CPU-only) to "
        "verify `log1p(CP10k)` units, gene symbol formatting, and zero target leakage.\n"
        "3. `predict_degs` defaults automatically to Vivo-9B's verified peak recipe (`sampling_preset="
        "'optimal_rrf8'`: n=8, T=0.6, top_p=0.95, presence_penalty=1.0, enable_thinking=False, "
        "Signed-Contrastive RRF k=60). It also supports `prompt_schema='hf_card'` (matching the Hugging Face "
        "model card JSON-list prompt verbatim).\n"
        "4. Use `predict_and_explain` for ranked DEGs + mechanistic biological reasoning in one call "
        "(supports optional `enable_thinking=True`).\n"
        "5. Use `predict_panel` for quantitative `log1p(CP10k)` gene-panel deltas with zero-cost Logprob-EV "
        "and 0-35 own-lab adaptation shots (`ICBA`). Check `confidence.calibration_status` honestly — unless "
        "a complete Vivo-9B calibrator JSON is loaded, `PI80` intervals are heuristic uncalibrated estimates.\n"
        "6. Use `predict_cross_state` to transfer a measured State-A response into State B (0-35 paired bridges), "
        "`predict_pathway` for Hallmark/custom weighted signatures, and `predict_inverse` for Level 1/2/3 "
        "single, combination (`A+B`), and sequential (`A->B`) perturbation design with abstention.\n"
        "7. Scope & licensing: `CellType/Vivo-9B` open weights are licensed under Apache 2.0 (academic and "
        "commercial use permitted; single-call non-agentic model). For hosted frontier models (Vivo-27B / "
        "Vivo-Myllia) or managed workflows, see https://celltype.com/vivo.\n\n"
        "Read `vivo9b://guide/quickstart`, `vivo9b://guide/capabilities`, or `vivo9b://guide/examples` "
        "anytime for concrete tool recipes."
    )


def list_guide_resources() -> list[dict[str, str]]:
    return [
        {
            "uri": "vivo9b://guide/quickstart",
            "name": "Vivo-9B Quickstart & Optimal Recipe",
            "description": "Two-command local vLLM setup, verified RRF-8 defaults, and calibration honesty.",
            "mimeType": "text/markdown",
        },
        {
            "uri": "vivo9b://guide/capabilities",
            "name": "Vivo-9B 9-Tool Capability Matrix",
            "description": "All 9 local Vivo-9B MCP tools, inputs, outputs, and licensing boundaries.",
            "mimeType": "text/markdown",
        },
        {
            "uri": "vivo9b://guide/examples",
            "name": "Vivo-9B Copy-Paste Tool Recipes",
            "description": "Ready-to-run JSON call examples for DEGs, explanations, ICBA panels, cross-state, pathways, and inverse design.",
            "mimeType": "text/markdown",
        },
    ]


def read_guide_resource(uri: str) -> str:
    clean = str(uri or "").strip()
    if clean == "vivo9b://guide/quickstart":
        return (
            "# CellType/Vivo-9B Local Quickstart\n\n"
            "## 1. Serve `CellType/Vivo-9B` locally (1x 24 GB GPU, BF16)\n"
            "```bash\n"
            f"{VLLM_SERVE_COMMAND}\n"
            "```\n\n"
            "## 2. Verified Optimal Inference Defaults\n"
            "- **Ranked DEGs (`predict_degs`):** defaults to `sampling_preset='optimal_rrf8'` "
            "(`n=8`, `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.0`, `enable_thinking=False`, "
            "Signed-Contrastive RRF `k=60`). Also supports `prompt_schema='hf_card'` matching the Hugging Face model card.\n"
            "- **Direct vs Reasoning Mode:** Direct (`enable_thinking=False`) is default for DEGs, panels, "
            "pathways, and inverse design. Pass `enable_thinking=True` on `predict_and_explain`, `predict_pathway`, "
            "or `predict_inverse` (`temperature=0.6`, `top_p=0.95`, `presence_penalty=0.5`) for explicit reasoning traces.\n"
            "- **Calibration Honesty:** `predict_degs` emits `pi80_available=False` (`heuristic_deg_health`). "
            "`predict_panel` and `predict_cross_state` report `calibration_status='uncalibrated_default_fallback'` "
            "unless a complete `vivo-9b` calibrator JSON is loaded via `--calibrator-path` / `VIVO_9B_CALIBRATOR_PATH`.\n\n"
            "## 3. Attribution & License\n"
            f"- Weights: `{VIVO_9B_METADATA['hf_repo']}` — {VIVO_9B_METADATA['license_name']} "
            f"(`{VIVO_9B_METADATA['license_id']}`; open weights for academic and commercial use).\n"
            f"- Base model: `{VIVO_9B_METADATA['base_model']}` ({VIVO_9B_METADATA['base_model_attribution']}).\n"
            "- Computational predictions require experimental validation; not for clinical or diagnostic use.\n"
        )

    if clean == "vivo9b://guide/capabilities":
        return (
            "# CellType/Vivo-9B MCP — 9 Local Tools\n\n"
            "| # | Tool | Cost | Purpose |\n"
            "|---|---|---|---|\n"
            "| 1 | `suggest_workflow` | FREE CPU | Turn a plain-English biology goal into an ordered tool plan |\n"
            "| 2 | `model_info` | FREE CPU | Model metadata, license/attribution, optimal recipe, live vLLM health |\n"
            "| 3 | `preflight_assay` | FREE CPU | Audit `log1p(CP10k)` units, symbol formatting, aliases, and target leakage |\n"
            "| 4 | `predict_degs` | GPU | Peak-accuracy consensus UP/DOWN DEGs (`optimal_rrf8` default; `directional` or `hf_card` schema) |\n"
            "| 5 | `predict_and_explain` | GPU | Ranked UP/DOWN DEGs + mechanistic biological explanation in one call |\n"
            "| 6 | `predict_panel` | GPU | Quantitative `log1p(CP10k)` panel deltas + Logprob-EV + 0–35 shot own-lab ICBA |\n"
            "| 7 | `predict_cross_state` | GPU | State-A → State-B transfer (`icba_cross_state` or `icba_state_shift`, 0–35 paired bridges) |\n"
            "| 8 | `predict_pathway` | GPU | Score Hallmark/named pathways or inline custom weighted/up-down gene signatures |\n"
            "| 9 | `predict_inverse` | GPU | Reverse-design Level 1 singles, Level 2 combos (`A+B`), Level 3 sequences (`A->B`), or abstain |\n\n"
            "## Hosted Frontier Models & Managed Workflows\n"
            "`CellType/Vivo-9B` is open-weights under Apache 2.0 and non-agentic (`supports_agentic=False`). "
            "For hosted frontier models (`Vivo-27B`, `Vivo-Myllia`) or managed multi-step workflows, see https://celltype.com/vivo.\n"
        )

    if clean == "vivo9b://guide/examples":
        return (
            "# CellType/Vivo-9B Copy-Paste Tool Recipes\n\n"
            "## 1. Consensus DEGs (`optimal_rrf8`, default)\n"
            "```json\n"
            '{"tool": "predict_degs", "arguments": {"intervention": "STAT1", "context": "K562", "modality": "CRISPR knockout", "max_k": 50}}\n'
            "```\n\n"
            "## 2. Hugging Face Model Card JSON-List Parity\n"
            "```json\n"
            '{"tool": "predict_degs", "arguments": {"intervention": "STAT1", "context": "K562", "modality": "CRISPRi", "prompt_schema": "hf_card", "max_k": 50}}\n'
            "```\n\n"
            "## 3. Predict DEGs + Mechanistic Explanation\n"
            "```json\n"
            '{"tool": "predict_and_explain", "arguments": {"intervention": "IRF1", "context": "M1", "max_k": 25}}\n'
            "```\n\n"
            "## 4. Quantitative Gene Panel (+ Optional Own-Lab Shots)\n"
            "```json\n"
            '{"tool": "predict_panel", "arguments": {"intervention": "JAK1", "context": "M1", "panel": ["ISG15", "CXCL10", "CCL8", "IDO1", "MX1", "GBP1"]}}\n'
            "```\n\n"
            "## 5. Custom Weighted Pathway Signature\n"
            "```json\n"
            '{"tool": "predict_pathway", "arguments": {"intervention": "STAT1", "context": "M1", "query_signatures": ["HALLMARK_INTERFERON_GAMMA_RESPONSE"], "custom_signatures": {"ISG_CORE": {"genes": ["ISG15", "IFIT1", "MX1", "CXCL10"]}}}}\n'
            "```\n\n"
            "## 6. Inverse Perturbation Design (with Flat Constraint & Abstention)\n"
            "```json\n"
            '{"tool": "predict_inverse", "arguments": {"context": "M1", "level": 1, "candidates": ["STAT1", "JAK1", "IRF1", "MYD88", "TP53"], "genes_down": ["ISG15", "CXCL10"], "genes_flat": ["MKI67"]}}\n'
            "```\n"
        )

    raise ValueError(
        f"Unknown guide resource URI {uri!r}. Available: "
        + ", ".join(r["uri"] for r in list_guide_resources())
    )


def list_guide_prompts() -> list[dict[str, Any]]:
    return [
        {
            "name": "explore_vivo_9b",
            "description": "Discover what CellType/Vivo-9B can do for your specific biological question.",
            "arguments": [
                {"name": "research_goal", "description": "Plain-English biological question", "required": True}
            ],
        },
        {
            "name": "screen_perturbation_degs",
            "description": "Predict consensus UP/DOWN DEGs plus mechanistic explanation and pathway impact.",
            "arguments": [
                {"name": "intervention", "description": "Gene, drug, or cytokine perturbation", "required": True},
                {"name": "context", "description": "Cell context (e.g. K562, PBMC, THP1, M1)", "required": False},
            ],
        },
        {
            "name": "adapt_to_my_assay",
            "description": "Preflight your own wet-lab perturbation data and run in-context biological adaptation (ICBA).",
            "arguments": [
                {"name": "cell_context", "description": "Description of your cell type and condition", "required": True},
                {"name": "n_pilot_perturbations", "description": "Number of measured pilot perturbations", "required": False},
            ],
        },
        {
            "name": "design_inverse_screen",
            "description": "Work backward from a desired transcriptional/pathway shift to rank candidate perturbations.",
            "arguments": [
                {"name": "target_goal", "description": "Desired genes/pathways UP, DOWN, and FLAT", "required": True},
                {"name": "context", "description": "Starting cell state (e.g. M1, K562)", "required": False},
            ],
        },
    ]


def render_guide_prompt(name: str, arguments: dict[str, Any] | None = None) -> str:
    args = arguments or {}
    if name == "explore_vivo_9b":
        goal = str(args.get("research_goal") or "Explore perturbation biology with CellType/Vivo-9B").strip()
        return (
            f"My research goal is: {goal}\n\n"
            "Please call `suggest_workflow` first with this goal, summarize the best local CellType/Vivo-9B "
            "workflow (and note any licensing or local-scope limits), then offer to run step 1."
        )
    if name == "screen_perturbation_degs":
        pert = str(args.get("intervention") or "STAT1").strip()
        ctx = str(args.get("context") or "K562").strip()
        return (
            f"Profile perturbation `{pert}` in context `{ctx}` using local CellType/Vivo-9B:\n"
            "1. Call `predict_degs` with default `sampling_preset='optimal_rrf8'` for high-consensus UP/DOWN genes.\n"
            "2. Call `predict_and_explain` for a concise mechanistic rationale.\n"
            "3. Summarize top upregulated/downregulated programs and follow-up validation assays."
        )
    if name == "adapt_to_my_assay":
        cell_ctx = str(args.get("cell_context") or "custom human single-cell Perturb-seq").strip()
        n_pilots = str(args.get("n_pilot_perturbations") or "10").strip()
        return (
            f"I want to adapt CellType/Vivo-9B to my assay ({cell_ctx}) with ~{n_pilots} pilot perturbations.\n"
            "1. Run `preflight_assay` first to check `log1p(CP10k)` units, symbol formatting, and leakage.\n"
            "2. Once `ready_to_run=True`, run `predict_panel` with up to 35 diverse shots (ICBA) and inspect "
            "`confidence.calibration_status`."
        )
    if name == "design_inverse_screen":
        goal = str(args.get("target_goal") or "suppress interferon ISGs while keeping proliferation flat").strip()
        ctx = str(args.get("context") or "M1").strip()
        return (
            f"Design an inverse perturbation screen in `{ctx}` for target goal: {goal}.\n"
            "1. Call `predict_inverse` over the assayed candidate library (set `genes_flat`/`pathways_flat` "
            "counter-screens as needed).\n"
            "2. Validate top ranked candidates forward with `predict_pathway` and `predict_and_explain`."
        )
    raise ValueError(f"Unknown prompt name {name!r}.")


def suggest_workflow(
    goal: str,
    *,
    has_pilot_data: bool = False,
    n_pilot_perturbations: int = 0,
    has_state_a_data: bool = False,
    has_candidate_library: bool = False,
    wants_commercial_or_agentic: bool = False,
) -> dict[str, Any]:
    """FREE CPU-only workflow advisor translating plain-English biology goals into Vivo-9B tool plans."""
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("`goal` must be a non-empty plain-English description of your biological question.")
    g = goal.strip().lower()

    # Goal-aware inference of context, perturbation target, and modality
    inferred_ctx = "K562"
    if any(k in g for k in ("m1", "macrophage", "polarized macrophage")):
        inferred_ctx = "M1"
    elif any(k in g for k in ("thp-1", "thp1", "monocyte")):
        inferred_ctx = "THP1"
    elif any(k in g for k in ("pbmc", "peripheral blood", "primary immune")):
        inferred_ctx = "PBMC"
    elif any(k in g for k in ("hepg2", "hepatocyte", "liver")):
        inferred_ctx = "HEPG2"
    elif any(k in g for k in ("jurkat", "t cell", "t-cell")):
        inferred_ctx = "JURKAT"
    elif any(k in g for k in ("rpe1", "rpe-1", "retinal")):
        inferred_ctx = "RPE1"

    inferred_mod: str | None = None
    if "sirna" in g:
        inferred_mod = "siRNA knockdown"
    elif "shrna" in g:
        inferred_mod = "shRNA knockdown"
    elif "crispri" in g:
        inferred_mod = "CRISPRi knockdown"
    elif "crispra" in g or "overexpress" in g:
        inferred_mod = "CRISPRa activation"
    elif any(k in g for k in ("drug", "small molecule", "inhibitor", "compound")):
        inferred_mod = "small molecule"
    elif any(k in g for k in ("cytokine", "stimulation", "ifn", "lps")):
        inferred_mod = "Cytokine stimulation"

    _stop_caps = {
        "DNA", "RNA", "CRISPR", "SIRNA", "SHRNA", "DEG", "DEGS", "MCP", "API", "GPU", "CPU",
        "KO", "KD", "OE", "WT", "NTC", "DMSO", "PBS", "K562", "THP1", "PBMC", "HEPG2", "JURKAT",
        "RPE1", "M1", "M2", "ICBA", "RRF", "IFN", "VIVO", "CELLTYPE", "FOR", "AND", "THE", "WITH",
    }
    inferred_target = "STAT1"
    for m in re.finditer(r"\b([A-Z][A-Z0-9-]{2,10})\b", goal):
        tok = m.group(1)
        if tok not in _stop_caps:
            inferred_target = tok
            break

    def _ex(base: dict[str, Any]) -> dict[str, Any]:
        if inferred_mod:
            base["modality"] = inferred_mod
        return base

    scope_notes: list[str] = []
    if wants_commercial_or_agentic or any(k in g for k in ("commercial", "pharma", "agentic", "autonomous loop")):
        scope_notes.append(
            "CellType/Vivo-9B open weights are licensed under Apache 2.0 (academic and commercial use permitted) "
            "and run as a single-call non-agentic model; for hosted frontier models (Vivo-27B / Vivo-Myllia) or "
            "managed multi-step workflows, see https://celltype.com/vivo."
        )
    if n_pilot_perturbations > 35:
        scope_notes.append(
            "Local CellType/Vivo-9B ICBA uses up to 35 diverse in-context shots per call."
        )

    steps: list[dict[str, Any]] = []
    if (
        any(
            k in g
            for k in (
                "inverse",
                "which perturbation",
                "what should i knock",
                "find target",
                "combo",
                "combination",
                "sequence",
                "reverse",
            )
        )
        or has_candidate_library
    ):
        workflow_id = "inverse_perturbation_design"
        summary = "Work backward from a desired transcriptional/pathway goal over your candidate library, then forward-verify top hits."
        inv_ctx = inferred_ctx if inferred_ctx != "K562" or "k562" in g else "M1"
        steps = [
            {
                "step": 1,
                "tool": "predict_inverse",
                "why": "Rank single (level=1), combination (level=2, A+B), or sequential (level=3, A->B) candidates with flat counter-screens and abstention.",
                "example_args": _ex({
                    "context": inv_ctx,
                    "level": 1,
                    "candidates": ["STAT1", "JAK1", "IRF1", "MYD88", "TP53"],
                    "genes_down": ["ISG15", "CXCL10"],
                    "genes_flat": ["MKI67"],
                }),
            },
            {
                "step": 2,
                "tool": "predict_and_explain",
                "why": "Forward-verify the top candidate's UP/DOWN DEGs and inspect its mechanistic explanation.",
                "example_args": _ex({"intervention": inferred_target, "context": inv_ctx, "max_k": 25}),
            },
            {
                "step": 3,
                "tool": "predict_pathway",
                "why": "Check off-target pathway shifts (e.g., apoptosis or cell cycle) alongside your target signature.",
                "example_args": _ex({
                    "intervention": inferred_target,
                    "context": inv_ctx,
                    "query_signatures": ["HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_G2M_CHECKPOINT"],
                }),
            },
        ]
    elif has_state_a_data or any(
        k in g for k in ("cross-state", "cross state", "transfer", "cell line to primary", "state a", "state b", "rewiring")
    ):
        workflow_id = "cross_state_transfer"
        summary = "Audit your paired bridge perturbations first, then transfer measured State-A responses into State B."
        steps = [
            {
                "step": 1,
                "tool": "preflight_assay",
                "why": "Verify log1p(CP10k) units, symbol formatting, and zero leakage between query and paired bridges (FREE CPU).",
                "example_args": {"panel": ["ISG15", "CXCL10", "MX1", "GBP1"], "task": "cross_state"},
            },
            {
                "step": 2,
                "tool": "predict_cross_state",
                "why": "Predict State-B deltas (`icba_cross_state`) or differential rewiring (`icba_state_shift`) using up to 35 State-A-ordered bridges + Logprob-EV.",
                "example_args": {
                    "intervention": inferred_target,
                    "state_a": "THP1",
                    "state_b": inferred_ctx if inferred_ctx != "K562" else "M1",
                    "panel": ["ISG15", "CXCL10", "MX1", "GBP1"],
                    "delta_state_a": {"ISG15": -0.6, "CXCL10": -0.4, "MX1": -0.5, "GBP1": -0.3},
                },
            },
        ]
    elif has_pilot_data or n_pilot_perturbations > 0 or any(
        k in g for k in ("panel", "icba", "my data", "own lab", "pilot", "quantitative", "delta", "log1p")
    ):
        workflow_id = "own_lab_icba_panel"
        summary = "Preflight your wet-lab panel deltas on CPU, then adapt Vivo-9B in-context (0-35 shots) with Logprob-EV."
        p_ctx = inferred_ctx if inferred_ctx != "K562" or "k562" in g else "M1"
        steps = [
            {
                "step": 1,
                "tool": "preflight_assay",
                "why": "Catch unit mismatches (linear FC, log2FC, z-scores), Ensembl IDs, and train/eval target leakage for free.",
                "example_args": {"panel": ["ISG15", "CXCL10", "CCL8", "IDO1", "MX1", "GBP1"], "task": "singles"},
            },
            {
                "step": 2,
                "tool": "predict_panel",
                "why": "Predict quantitative log1p(CP10k) deltas with Logprob-EV and up to 35 own-lab shots.",
                "example_args": _ex({
                    "intervention": inferred_target,
                    "context": p_ctx,
                    "panel": ["ISG15", "CXCL10", "CCL8", "IDO1", "MX1", "GBP1"],
                }),
            },
            {
                "step": 3,
                "tool": "predict_degs",
                "why": "Complement targeted panel deltas with genome-wide consensus UP/DOWN DEGs via optimal RRF-8.",
                "example_args": _ex({"intervention": inferred_target, "context": p_ctx, "max_k": 50}),
            },
        ]
    elif any(k in g for k in ("pathway", "signature", "hallmark", "gene set", "program")):
        workflow_id = "pathway_signature_scoring"
        summary = "Score named Hallmark pathways or inline custom weighted gene signatures, then inspect top driving DEGs."
        pw_ctx = inferred_ctx if inferred_ctx != "K562" or "k562" in g else "M1"
        steps = [
            {
                "step": 1,
                "tool": "predict_pathway",
                "why": "Predict UP/DOWN/FLAT direction, standardized shift [-5, 5], and top 3 driver genes per signature.",
                "example_args": _ex({
                    "intervention": inferred_target,
                    "context": pw_ctx,
                    "query_signatures": ["HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_TNFA_SIGNALING_VIA_NFKB"],
                }),
            },
            {
                "step": 2,
                "tool": "predict_and_explain",
                "why": "Get ranked UP/DOWN genes and mechanistic context behind the pathway shifts.",
                "example_args": _ex({"intervention": inferred_target, "context": pw_ctx, "max_k": 25}),
            },
        ]
    else:
        workflow_id = "forward_deg_and_mechanism"
        summary = "Predict high-consensus UP/DOWN DEGs with verified RRF-8 defaults, then add mechanistic explanation and pathway/panel follow-up."
        steps = [
            {
                "step": 1,
                "tool": "predict_degs",
                "why": "Runs Vivo-9B's peak `optimal_rrf8` recipe (n=8, T=0.6, top_p=0.95, presence_penalty=1.0, Signed-Contrastive RRF) to eliminate greedy repetition.",
                "example_args": _ex({"intervention": inferred_target, "context": inferred_ctx, "max_k": 50}),
            },
            {
                "step": 2,
                "tool": "predict_and_explain",
                "why": "Generates ranked UP/DOWN DEGs paired with a concise biological mechanism explanation.",
                "example_args": _ex({"intervention": inferred_target, "context": inferred_ctx, "max_k": 25}),
            },
            {
                "step": 3,
                "tool": "predict_panel",
                "why": "Quantify exact log1p(CP10k) deltas on your favorite marker panel (add up to 35 lab shots for ICBA).",
                "example_args": _ex({
                    "intervention": inferred_target,
                    "context": inferred_ctx,
                    "panel": ["ISG15", "CXCL10", "MX1", "GBP1", "IFIT1", "IFIT3"],
                }),
            },
        ]

    return {
        "mode": "suggest_workflow",
        "workflow_id": workflow_id,
        "goal": goal.strip(),
        "summary": summary,
        "steps": steps,
        "vivo_9b_best_practices": [
            "Use `predict_degs` with default `sampling_preset='optimal_rrf8'` for highest DEG accuracy.",
            "Run `preflight_assay` (free CPU) before passing custom assay deltas or shots.",
            "Inspect `confidence.calibration_status` on panel/cross-state predictions; PI80 intervals are heuristic unless a complete Vivo-9B calibrator JSON is loaded.",
        ],
        "scope_and_licensing_notes": scope_notes,
        "commercial_licensing_url": VIVO_9B_METADATA["commercial_upgrade_url"] if scope_notes else None,
    }


def _preserve_context_arg(context: str | dict[str, Any] | None) -> Any:
    if isinstance(context, str) and context.strip():
        return context.strip()
    if isinstance(context, dict):
        # Preserve assay metadata & real baseline data; NEVER embed generic 0.50 fallback
        # percentiles as if the user supplied them (preserves generic_fallback warnings).
        allowed = {
            "id",
            "cell_type",
            "lab_context",
            "condition",
            "genotype",
            "species",
            "assay",
            "default_modality",
            "baseline_genes_ranked",
            "baseline_gene_bins",
            "n_expressed_genes",
        }
        if context.get("baseline_pathway_pct_provenance") != "generic_fallback":
            allowed.add("baseline_pathway_pct")
        keep = {k: v for k, v in context.items() if k in allowed and v is not None}
        return keep if keep else "K562"
    return "K562"


def build_next_steps(
    tool_name: str,
    *,
    intervention: str | None = None,
    context: str | dict[str, Any] = "K562",
    modality: str | None = None,
    top_genes: list[str] | None = None,
    panel: list[str] | None = None,
    task: str = "singles",
    has_shots: bool = False,
    ready_to_run: bool = True,
    abstain: bool = False,
    inverse_level: int = 1,
) -> list[dict[str, Any]]:
    """Contextual `suggested_next_steps` preserving context, modality, and required arguments."""
    ctx_arg = _preserve_context_arg(context)
    genes = [g for g in (top_genes or []) if isinstance(g, str)][:8]
    clean_panel = [g for g in (panel or []) if isinstance(g, str)][:32]

    def _with_modality(d: dict[str, Any]) -> dict[str, Any]:
        if modality:
            d["modality"] = modality
        return d

    if tool_name == "preflight_assay":
        if not ready_to_run:
            return [
                {
                    "tool": "preflight_assay",
                    "why": "Fix the reported `blocking_issues` (units, Ensembl IDs, or leakage overlaps) and re-run preflight.",
                }
            ]
        target_pert = intervention or "STAT1"
        if task == "cross_state":
            cs_args: dict[str, Any] = {
                "intervention": target_pert,
                "state_a": "THP1",
                "state_b": ctx_arg,
                "panel": clean_panel or ["ISG15", "CXCL10", "MX1", "GBP1"],
                "delta_state_a": {g: 0.0 for g in (clean_panel or ["ISG15", "CXCL10", "MX1", "GBP1"])},
            }
            if modality:
                cs_args["modality_b"] = modality
            return [
                {
                    "tool": "predict_cross_state",
                    "why": "Your cross-state assay passed preflight — replace placeholder delta_state_a/state_a with your measured State-A profile and run transfer.",
                    "example_args": cs_args,
                }
            ]
        return [
            {
                "tool": "predict_panel",
                "why": "Your assay passed preflight — run quantitative panel predictions with your clean pilot shots.",
                "example_args": _with_modality(
                    {
                        "intervention": target_pert,
                        "context": ctx_arg,
                        "panel": clean_panel or ["ISG15", "CXCL10", "MX1", "GBP1"],
                    }
                ),
            }
        ]

    if tool_name == "predict_degs" and intervention:
        steps: list[dict[str, Any]] = [
            {
                "tool": "predict_and_explain",
                "why": f"Get a concise biological mechanism explaining why {intervention} drives these DEGs.",
                "example_args": _with_modality({"intervention": intervention, "context": ctx_arg, "max_k": 25}),
            }
        ]
        if len(genes) >= 4:
            steps.append(
                {
                    "tool": "predict_panel",
                    "why": "Estimate quantitative log1p(CP10k) magnitudes on your top predicted DEGs.",
                    "example_args": _with_modality(
                        {"intervention": intervention, "context": ctx_arg, "panel": genes}
                    ),
                }
            )
        steps.append(
            {
                "tool": "predict_pathway",
                "why": "Aggregate gene-level responses into Hallmark or custom gene-signature scores.",
                "example_args": _with_modality(
                    {
                        "intervention": intervention,
                        "context": ctx_arg,
                        "query_signatures": [
                            "HALLMARK_INTERFERON_GAMMA_RESPONSE",
                            "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
                        ],
                    }
                ),
            }
        )
        return steps

    if tool_name == "predict_and_explain" and intervention:
        return [
            {
                "tool": "predict_degs",
                "why": "Run 8-sample RRF consensus (`optimal_rrf8`) for higher-recall ranked DEG lists.",
                "example_args": _with_modality({"intervention": intervention, "context": ctx_arg, "max_k": 50}),
            },
            {
                "tool": "predict_pathway",
                "why": "Score the mechanistic pathways highlighted in the explanation.",
                "example_args": _with_modality(
                    {
                        "intervention": intervention,
                        "context": ctx_arg,
                        "query_signatures": ["HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_APOPTOSIS"],
                    }
                ),
            },
        ]

    if tool_name == "predict_panel" and intervention:
        steps = []
        if not has_shots:
            steps.append(
                {
                    "tool": "preflight_assay",
                    "why": "Have measured perturbations from your lab? Audit up to 35 shots on CPU, then pass them to `predict_panel` for own-lab ICBA.",
                }
            )
        steps.append(
            {
                "tool": "predict_degs",
                "why": "See genome-wide consensus UP/DOWN DEGs beyond this targeted panel.",
                "example_args": _with_modality({"intervention": intervention, "context": ctx_arg, "max_k": 50}),
            }
        )
        return steps

    if tool_name == "predict_cross_state" and intervention:
        return [
            {
                "tool": "predict_pathway",
                "why": "Check which biological pathways shift in the target state.",
                "example_args": _with_modality(
                    {
                        "intervention": intervention,
                        "context": ctx_arg,
                        "query_signatures": ["HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_INFLAMMATORY_RESPONSE"],
                    }
                ),
            }
        ]

    if tool_name == "predict_pathway":
        return [
            {
                "tool": "predict_inverse",
                "why": "Want to reverse or amplify these pathway shifts? Rank perturbations from your library with `predict_inverse`.",
            }
        ]

    if tool_name == "predict_inverse":
        if abstain or not intervention:
            return [
                {
                    "tool": "suggest_workflow",
                    "why": (
                        "The model abstained (no feasible single candidate in the supplied library). "
                        "Consider expanding the candidate library, relaxing flat constraints, or testing Level-2 combinations."
                    ),
                    "example_args": {"goal": "Expand inverse candidate library or try combination perturbations"},
                }
            ]
        if inverse_level == 1:
            return [
                {
                    "tool": "predict_and_explain",
                    "why": f"Forward-verify top ranked candidate `{intervention}` and inspect its predicted DEGs and mechanism.",
                    "example_args": _with_modality({"intervention": intervention, "context": ctx_arg, "max_k": 25}),
                }
            ]
        return [
            {
                "tool": "predict_pathway",
                "why": f"Forward-check pathway effects for top ranked Level-{inverse_level} design `{intervention}`.",
                "example_args": {
                    "intervention": intervention,
                    "context": ctx_arg,
                    "query_signatures": ["HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_G2M_CHECKPOINT"],
                },
            }
        ]

    return [
        {
            "tool": "suggest_workflow",
            "why": "Describe your biological goal in plain English for a step-by-step CellType/Vivo-9B recipe.",
        }
    ]

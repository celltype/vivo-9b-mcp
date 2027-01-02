"""Standalone async inference and CPU intelligence engine for local CellType/Vivo-9B.

Implements all 9 local-only MCP tools:
  1. `suggest_workflow`    (FREE CPU — plain-English goal -> step-by-step Vivo-9B playbook)
  2. `model_info`          (FREE CPU — metadata, license/attribution, optimal recipe, live vLLM probe)
  3. `preflight_assay`     (FREE CPU — units, symbol format, aliases, sibling leakage, custom context)
  4. `predict_degs`        (GPU — defaults to verified `optimal_rrf8` recipe; `directional` or `hf_card`)
  5. `predict_and_explain` (GPU — ranked UP/DOWN DEGs + mechanistic explanation in one call)
  6. `predict_panel`       (GPU — quantitative `log1p(CP10k)` deltas + Logprob-EV + 0..35-shot ICBA)
  7. `predict_cross_state` (GPU — State-A -> State-B transfer, `icba_cross_state` / `icba_state_shift`)
  8. `predict_pathway`     (GPU — Hallmark/named & custom weighted/up-down gene signatures)
  9. `predict_inverse`     (GPU — Level 1/2/3 singles, combos `A+B`, sequences `A->B` + abstention)
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from typing import Any

from .client import AsyncVLLMClient, ChatChoice, ChatClientProtocol
from .confidence import (
    assess_deg_health,
    assess_panel_confidence,
    dequantize_panel_with_logprobs,
    extract_openai_logprobs_stats,
)
from .config import VIVO_9B_METADATA, Vivo9BConfig
from .guide import build_next_steps
from .guide import suggest_workflow as _guide_suggest_workflow
from .preflight import run_preflight_assay, select_informative_shots
from .prompts import (
    EXAMPLE_PANELS,
    PUBLIC_CONTEXT_META,
    InverseCandidate,
    aggregate_panel_samples,
    borda_consensus,
    build_compact_cross_state_messages,
    build_compact_singles_messages,
    build_cross_state_messages,
    build_deg_messages,
    build_explanation_followup_messages,
    build_hf_card_deg_messages,
    build_icba_singles_messages,
    build_inverse_messages,
    build_pathway_messages,
    build_predict_and_explain_messages,
    canonicalize_symbol,
    check_inverse_preflight_abstention,
    chunk_panel,
    detect_near_duplicate_state_a_bridge,
    drop_rejected_candidates_from_trace,
    extract_panel_delta,
    extract_sibling_keys,
    extract_think,
    filter_deg_gene_list,
    filter_inverse_input_candidates,
    filter_inverse_ranked_candidates,
    infer_modality_for_intervention,
    is_negative_control_intervention,
    is_non_gene_drug_or_compound,
    is_ungrounded_compound_code,
    k562_tp53_context_warning,
    normalize_intervention,
    normalize_panel,
    parse_gene_list_strict,
    parse_hf_json_gene_list,
    parse_inverse_json,
    parse_panel_json,
    parse_pathway_json,
    parse_prediction_and_explanation,
    pathway_signature_names,
    q1,
    resolve_context,
    rrf_fuse,
    sanitize_reasoning_text,
    signed_contrastive_rrf,
    strip_think,
    target_baseline_bin,
)

MAX_LEGACY_JSON_SHOTS = 20
MAX_SHOTS_9B = 35
MAX_SAMPLES = 16
MAX_PANEL_DIRECT = 64
MAX_PANEL_CHUNKED = 128

OPTIMAL_RRF8_SAMPLES = 8
OPTIMAL_RRF8_TEMPERATURE = 0.6
OPTIMAL_RRF8_TOP_P = 0.95
OPTIMAL_RRF8_PRESENCE_PENALTY = 1.0

REASONING_TEMPERATURE = 0.6
REASONING_TOP_P = 0.95
REASONING_PRESENCE_PENALTY = 0.5
REASONING_MAX_TOKENS = 4096


def _require_strict_int(name: str, val: Any, *, lo: int, hi: int) -> int:
    if type(val) is not int or not (lo <= val <= hi):
        raise ValueError(f"`{name}` must be an integer in [{lo}, {hi}].")
    return val


def _require_strict_bool(name: str, val: Any) -> bool:
    if type(val) is not bool:
        raise ValueError(f"`{name}` must be a strict boolean.")
    return val


def _require_nonneg_float(name: str, val: Any, *, hi: float = 2.0) -> float:
    if type(val) is bool or not isinstance(val, (int, float)):
        raise ValueError(f"`{name}` must be a finite number in [0.0, {hi}].")
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0 or fv > hi:
        raise ValueError(f"`{name}` must be a finite number in [0.0, {hi}].")
    return fv


def _require_optional_str_list(name: str, val: Any) -> list[str] | None:
    if val is None:
        return None
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"`{name}` must be a list of strings (or null).")
    return list(val)


def _is_valid_deg_choice(choice: ChatChoice) -> bool:
    """Require complete (`finish_reason == 'stop'`), non-empty completions for DEG fusion."""
    if choice.finish_reason != "stop":
        return False
    return bool(strip_think(choice.text))


def _resolve_modality(modality: str | None, ctx: dict[str, Any], *, hf_card: bool = False) -> str:
    if modality is not None:
        if not isinstance(modality, str) or not modality.strip():
            raise ValueError("`modality` must be a non-empty string when provided.")
        return modality.strip()
    if hf_card:
        return "CRISPRi"
    return str(ctx.get("default_modality") or "CRISPR knockout")


def _context_warnings(ctx: dict[str, Any], label: str = "context") -> list[str]:
    if ctx.get("baseline_pathway_pct_provenance") == "generic_fallback":
        return [
            f"Unrecognized or incomplete `{label}` ({ctx.get('lab_context')!r}) has no baseline expression; "
            "using neutral 0.50 generic baseline pathway percentiles. Supply `control_mean_expr` via "
            "`preflight_assay` or pass `baseline_genes_ranked` for exact assay-grounded percentiles."
        ]
    return []


class Vivo9BEngine:
    """Standalone inference engine targeting a local OpenAI-compatible CellType/Vivo-9B vLLM server."""

    def __init__(
        self,
        config: Vivo9BConfig | None = None,
        *,
        client: ChatClientProtocol | None = None,
    ) -> None:
        self.config = config or Vivo9BConfig.from_env()
        self.client: ChatClientProtocol = client or AsyncVLLMClient(self.config)

    async def aclose(self) -> None:
        await self.client.aclose()

    def _context_ref(self, context: str | dict[str, Any] | None, resolved: dict[str, Any]) -> str:
        if isinstance(context, str) and context.strip():
            return context.strip()
        return str(resolved.get("id") or "CUSTOM")

    def _context_for_next_steps(self, context: str | dict[str, Any] | None, resolved: dict[str, Any]) -> Any:
        if isinstance(context, str) and context.strip():
            return context.strip()
        if isinstance(context, dict):
            return resolved
        return str(resolved.get("id") or "K562")

    # ------------------------------------------------------------------
    # 1. FREE CPU: Workflow Advisor
    # ------------------------------------------------------------------

    def suggest_workflow(
        self,
        *,
        goal: str,
        has_pilot_data: bool = False,
        n_pilot_perturbations: int = 0,
        has_state_a_data: bool = False,
        has_candidate_library: bool = False,
        wants_commercial_or_agentic: bool = False,
    ) -> dict[str, Any]:
        _require_strict_bool("has_pilot_data", has_pilot_data)
        _require_strict_int("n_pilot_perturbations", n_pilot_perturbations, lo=0, hi=100000)
        _require_strict_bool("has_state_a_data", has_state_a_data)
        _require_strict_bool("has_candidate_library", has_candidate_library)
        _require_strict_bool("wants_commercial_or_agentic", wants_commercial_or_agentic)
        return _guide_suggest_workflow(
            goal=goal,
            has_pilot_data=has_pilot_data,
            n_pilot_perturbations=n_pilot_perturbations,
            has_state_a_data=has_state_a_data,
            has_candidate_library=has_candidate_library,
            wants_commercial_or_agentic=wants_commercial_or_agentic,
        )

    # ------------------------------------------------------------------
    # 2. FREE CPU (+ optional live vLLM health probe): Model Info
    # ------------------------------------------------------------------

    async def model_info(self, *, check_backend_health: bool = True) -> dict[str, Any]:
        _require_strict_bool("check_backend_health", check_backend_health)
        health = await self.client.probe_health() if check_backend_health else None
        return {
            "mode": "model_info",
            "model": dict(VIVO_9B_METADATA),
            "runtime": {
                "served_model": self.config.served_model,
                "supports_logprobs": self.config.supports_logprobs,
                "supports_chat_template_kwargs": self.config.supports_chat_template_kwargs,
                "calibrator_configured": self.config.calibrator_path is not None,
            },
            "backend_health": health,
            "builtin_contexts": sorted(PUBLIC_CONTEXT_META.keys()),
            "example_panels": EXAMPLE_PANELS,
            "tools": [
                "suggest_workflow",
                "model_info",
                "preflight_assay",
                "predict_degs",
                "predict_and_explain",
                "predict_panel",
                "predict_cross_state",
                "predict_pathway",
                "predict_inverse",
            ],
            "suggested_next_steps": build_next_steps("model_info"),
        }

    # ------------------------------------------------------------------
    # 3. FREE CPU: BYOD Assay Preflight
    # ------------------------------------------------------------------

    def preflight_assay(
        self,
        *,
        panel: list[str],
        pilot_records: list[dict[str, Any]] | None = None,
        eval_interventions: list[str] | None = None,
        context: str | dict[str, Any] | None = None,
        task: str = "singles",
        control_mean_expr: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if task not in ("singles", "cross_state"):
            raise ValueError("`task` must be 'singles' or 'cross_state'.")
        if not isinstance(panel, list):
            raise ValueError("`panel` must be a list of gene symbol strings.")
        if pilot_records is not None and not isinstance(pilot_records, list):
            raise ValueError("`pilot_records` must be a list of objects (or null).")
        if eval_interventions is not None and not isinstance(eval_interventions, list):
            raise ValueError("`eval_interventions` must be a list of strings (or null).")

        resolved_ctx = resolve_context(context) if context is not None else None
        res = run_preflight_assay(
            panel=panel,
            pilot_records=pilot_records or [],
            eval_interventions=eval_interventions or [],
            context=resolved_ctx,
            task=task,
            control_mean_expr=control_mean_expr,
            max_shots_9b=MAX_SHOTS_9B,
        )
        next_panel = (
            res["panel_audit"].get("recommended_panel_32")
            or [g.strip().upper() for g in panel if isinstance(g, str) and g.strip()][:32]
        )
        first_eval = (
            eval_interventions[0].strip()
            if eval_interventions and isinstance(eval_interventions[0], str) and eval_interventions[0].strip()
            else None
        )
        ctx_next = res.get("built_custom_context") or self._context_for_next_steps(
            context, resolved_ctx or resolve_context("K562")
        )
        eff_mod = (
            (res.get("built_custom_context") or {}).get("default_modality")
            or (resolved_ctx or resolve_context("K562")).get("default_modality")
        )
        res["suggested_next_steps"] = build_next_steps(
            "preflight_assay",
            intervention=first_eval,
            context=ctx_next,
            modality=str(eff_mod) if eff_mod else None,
            panel=next_panel,
            task=task,
            ready_to_run=bool(res.get("ready_to_run")),
        )
        return res

    # ------------------------------------------------------------------
    # 4. GPU: Ranked DEGs (Defaults to verified `optimal_rrf8` recipe!)
    # ------------------------------------------------------------------

    async def predict_degs(
        self,
        *,
        intervention: str,
        context: str | dict[str, Any] | None = "K562",
        modality: str | None = None,
        measured_gene_universe: list[str] | None = None,
        strip_housekeeping: bool = True,
        max_baseline_genes: int = 500,
        max_k: int | None = None,
        sampling_preset: str = "optimal_rrf8",
        prompt_schema: str = "directional",
        num_samples: int | None = None,
        temperature: float | None = None,
        consensus_method: str = "auto",
    ) -> dict[str, Any]:
        pert = normalize_intervention(intervention)
        if prompt_schema not in ("directional", "hf_card"):
            raise ValueError("`prompt_schema` must be 'directional' or 'hf_card'.")
        eff_max_k = (
            _require_strict_int("max_k", max_k, lo=1, hi=150)
            if max_k is not None
            else (100 if prompt_schema == "hf_card" else 95)
        )
        _require_strict_bool("strip_housekeeping", strip_housekeeping)
        _require_strict_int("max_baseline_genes", max_baseline_genes, lo=1, hi=2000)
        clean_universe = _require_optional_str_list("measured_gene_universe", measured_gene_universe)
        if sampling_preset not in ("optimal_rrf8", "fast"):
            raise ValueError("`sampling_preset` must be 'optimal_rrf8' or 'fast'.")
        if consensus_method not in ("auto", "signed_contrastive_rrf", "borda"):
            raise ValueError("`consensus_method` must be 'auto', 'signed_contrastive_rrf', or 'borda'.")

        n_samp = (
            _require_strict_int("num_samples", num_samples, lo=1, hi=MAX_SAMPLES)
            if num_samples is not None
            else (OPTIMAL_RRF8_SAMPLES if sampling_preset == "optimal_rrf8" else 1)
        )
        temp_in = _require_nonneg_float("temperature", temperature) if temperature is not None else None

        if sampling_preset == "optimal_rrf8":
            eff_temp = OPTIMAL_RRF8_TEMPERATURE if (temp_in is None or (n_samp > 1 and temp_in <= 0.0)) else temp_in
            eff_top_p: float | None = OPTIMAL_RRF8_TOP_P
            eff_presence: float | None = OPTIMAL_RRF8_PRESENCE_PENALTY
        else:
            if temp_in is None:
                eff_temp = 0.0 if n_samp == 1 else OPTIMAL_RRF8_TEMPERATURE
            elif n_samp > 1 and temp_in <= 0.0:
                eff_temp = OPTIMAL_RRF8_TEMPERATURE
            else:
                eff_temp = temp_in
            eff_top_p = OPTIMAL_RRF8_TOP_P if n_samp > 1 else None
            # Keep presence_penalty=1.0 even in fast single-sample DEG mode to prevent Qwen3.5 gene-list loops.
            eff_presence = OPTIMAL_RRF8_PRESENCE_PENALTY

        eff_consensus = (
            ("signed_contrastive_rrf" if n_samp > 1 else "borda")
            if consensus_method == "auto"
            else consensus_method
        )
        parse_limit = eff_max_k if eff_consensus == "borda" else 150

        t0 = time.perf_counter()
        ctx = resolve_context(context)
        eff_modality = _resolve_modality(modality, ctx, hf_card=(prompt_schema == "hf_card"))
        eff_modality, mod_auto_warn = infer_modality_for_intervention(pert, eff_modality)
        if is_negative_control_intervention(pert):
            return {
                "mode": "predict_degs",
                "model": self.config.served_model,
                "intervention": pert,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "is_negative_control": True,
                "prompt_schema": prompt_schema,
                "sampling_preset": sampling_preset,
                "recipe": {
                    "enable_thinking": False,
                    "max_k": eff_max_k,
                    "num_samples": 0,
                    "valid_up_samples": 0,
                    "valid_down_samples": 0,
                    "temperature": 0.0,
                    "top_p": None,
                    "presence_penalty": None,
                    "consensus_method": eff_consensus,
                },
                "up_genes": [],
                "down_genes": [],
                "confidence": {
                    "epistemic_confidence": "high",
                    "confidence_score": 0.9,
                    "pi80_available": False,
                    "pi80_calibrated": False,
                    "calibration_status": "negative_control_baseline",
                    "n_up": 0,
                    "n_down": 0,
                    "warnings": [f"'{pert}' is a negative control / vehicle; expected differential expression is null."],
                },
                "pi80_available": False,
                "calibration_status": "negative_control_baseline",
                "warnings": [f"'{pert}' recognized as a negative control / vehicle."],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": [],
            }
        base_ranked = list(ctx.get("baseline_genes_ranked") or [])
        u_set = {g.strip().upper() for g in (clean_universe or []) if g.strip()}

        if prompt_schema == "hf_card":
            msgs_up = build_hf_card_deg_messages(
                intervention=pert, context=ctx, direction="up", modality=eff_modality, max_k=eff_max_k
            )
            msgs_dn = build_hf_card_deg_messages(
                intervention=pert, context=ctx, direction="down", modality=eff_modality, max_k=eff_max_k
            )
            req_max_tokens = max(1024, 8 * eff_max_k)
        else:
            msgs_up = build_deg_messages(
                intervention=pert,
                cell_type=ctx["cell_type"],
                lab_context=ctx["lab_context"],
                condition=ctx["condition"],
                genotype=str(ctx.get("genotype") or "WT"),
                direction="up",
                modality=eff_modality,
                species=str(ctx.get("species") or "human"),
                assay=str(ctx.get("assay") or "single-cell RNA-seq, pseudobulk"),
                baseline_genes_ranked=base_ranked,
                measured_gene_universe=clean_universe,
                strip_housekeeping=strip_housekeeping,
                max_baseline_genes=max_baseline_genes,
                max_k=eff_max_k,
            )
            msgs_dn = build_deg_messages(
                intervention=pert,
                cell_type=ctx["cell_type"],
                lab_context=ctx["lab_context"],
                condition=ctx["condition"],
                genotype=str(ctx.get("genotype") or "WT"),
                direction="down",
                modality=eff_modality,
                species=str(ctx.get("species") or "human"),
                assay=str(ctx.get("assay") or "single-cell RNA-seq, pseudobulk"),
                baseline_genes_ranked=base_ranked,
                measured_gene_universe=clean_universe,
                strip_housekeeping=strip_housekeeping,
                max_baseline_genes=max_baseline_genes,
                max_k=eff_max_k,
            )
            req_max_tokens = max(256, 5 * eff_max_k)

        ch_up, ch_dn = await asyncio.gather(
            self.client.complete(
                messages=msgs_up,
                n=n_samp,
                temperature=eff_temp,
                top_p=eff_top_p,
                presence_penalty=eff_presence,
                max_tokens=req_max_tokens,
                enable_thinking=False,
            ),
            self.client.complete(
                messages=msgs_dn,
                n=n_samp,
                temperature=eff_temp,
                top_p=eff_top_p,
                presence_penalty=eff_presence,
                max_tokens=req_max_tokens,
                enable_thinking=False,
            ),
        )

        raw_up_lists: list[list[str]] = []
        raw_dn_lists: list[list[str]] = []
        for c in ch_up:
            if not _is_valid_deg_choice(c):
                continue
            parsed_u = (
                parse_hf_json_gene_list(c.text, max_k=parse_limit)
                if prompt_schema == "hf_card"
                else parse_gene_list_strict(c.text, max_k=parse_limit)
            )
            if parsed_u is None:
                continue
            if u_set:
                parsed_u = [g for g in parsed_u if g in u_set]
            raw_up_lists.append(parsed_u)

        for c in ch_dn:
            if not _is_valid_deg_choice(c):
                continue
            parsed_d = (
                parse_hf_json_gene_list(c.text, max_k=parse_limit)
                if prompt_schema == "hf_card"
                else parse_gene_list_strict(c.text, max_k=parse_limit)
            )
            if parsed_d is None:
                continue
            if u_set:
                parsed_d = [g for g in parsed_d if g in u_set]
            raw_dn_lists.append(parsed_d)

        if not raw_up_lists and not raw_dn_lists:
            raise RuntimeError(
                f"CellType/Vivo-9B returned no complete (finish_reason='stop') parseable DEG completions for {pert!r}."
            )

        if eff_consensus == "signed_contrastive_rrf":
            up_cons, dn_cons = signed_contrastive_rrf(raw_up_lists, raw_dn_lists, max_k=eff_max_k)
        else:
            up_cons, dn_cons = borda_consensus(raw_up_lists, raw_dn_lists, max_k=eff_max_k)

        if strip_housekeeping:
            preserve_set = set() if is_non_gene_drug_or_compound(pert) else {canonicalize_symbol(pert)}
            up_keep, _ = filter_deg_gene_list(
                [r["gene"] for r in up_cons],
                strip_housekeeping=True,
                preserve_targets=preserve_set,
                max_per_paralog_family=6,
            )
            dn_keep, _ = filter_deg_gene_list(
                [r["gene"] for r in dn_cons],
                strip_housekeeping=True,
                preserve_targets=preserve_set,
                max_per_paralog_family=6,
            )
            up_by_g = {r["gene"]: r for r in up_cons}
            dn_by_g = {r["gene"]: r for r in dn_cons}
            up_cons = [up_by_g[g] for g in up_keep if g in up_by_g][:eff_max_k]
            dn_cons = [dn_by_g[g] for g in dn_keep if g in dn_by_g][:eff_max_k]

        health = assess_deg_health(
            intervention=pert,
            up_consensus=up_cons,
            down_consensus=dn_cons,
            raw_up_lists=raw_up_lists,
            raw_down_lists=raw_dn_lists,
            consensus_method=eff_consensus,
            modality=eff_modality,
            ctx=ctx,
        )

        top_genes = [r["gene"] for r in up_cons[:4]] + [r["gene"] for r in dn_cons[:4]]
        result: dict[str, Any] = {
            "mode": "predict_degs",
            "model": self.config.served_model,
            "intervention": pert,
            "context": self._context_ref(context, ctx),
            "modality": eff_modality,
            "prompt_schema": prompt_schema,
            "sampling_preset": sampling_preset,
            "recipe": {
                "enable_thinking": False,
                "max_k": eff_max_k,
                "num_samples": n_samp,
                "valid_up_samples": len(raw_up_lists),
                "valid_down_samples": len(raw_dn_lists),
                "temperature": eff_temp,
                "top_p": eff_top_p,
                "presence_penalty": eff_presence,
                "consensus_method": eff_consensus,
            },
            "up_genes": up_cons,
            "down_genes": dn_cons,
            "confidence": health,
            "pi80_available": False,
            "calibration_status": "heuristic_deg_health",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "suggested_next_steps": build_next_steps(
                "predict_degs",
                intervention=pert,
                context=self._context_for_next_steps(context, ctx),
                modality=eff_modality,
                top_genes=top_genes,
            ),
        }
        if prompt_schema == "hf_card":
            hf_up_raw = rrf_fuse(raw_up_lists, k=60, top_n=min(150, eff_max_k + 40))
            hf_dn_raw = rrf_fuse(raw_dn_lists, k=60, top_n=min(150, eff_max_k + 40))
            if strip_housekeeping:
                preserve_set = set() if is_non_gene_drug_or_compound(pert) else {canonicalize_symbol(pert)}
                hf_up_f, _ = filter_deg_gene_list(
                    hf_up_raw, strip_housekeeping=True, preserve_targets=preserve_set, max_per_paralog_family=6
                )
                hf_dn_f, _ = filter_deg_gene_list(
                    hf_dn_raw, strip_housekeeping=True, preserve_targets=preserve_set, max_per_paralog_family=6
                )
                # Resolve UP/DOWN self-contradiction by earlier RRF rank so no gene appears in both lists
                ov_hf = set(hf_up_f).intersection(hf_dn_f)
                if ov_hf:
                    ru = {g: i for i, g in enumerate(hf_up_f)}
                    rd = {g: i for i, g in enumerate(hf_dn_f)}
                    hf_up_f = [g for g in hf_up_f if g not in ov_hf or ru[g] < rd[g]]
                    hf_dn_f = [g for g in hf_dn_f if g not in ov_hf or rd[g] < ru[g]]
                result["hf_card_rrf_up"] = hf_up_f[:eff_max_k]
                result["hf_card_rrf_down"] = hf_dn_f[:eff_max_k]
            else:
                result["hf_card_rrf_up"] = hf_up_raw[:eff_max_k]
                result["hf_card_rrf_down"] = hf_dn_raw[:eff_max_k]
        return result

    # ------------------------------------------------------------------
    # 5. GPU: Predict Ranked DEGs + Mechanistic Explanation
    # ------------------------------------------------------------------

    async def predict_and_explain(
        self,
        *,
        intervention: str,
        context: str | dict[str, Any] | None = "K562",
        modality: str | None = None,
        measured_gene_universe: list[str] | None = None,
        strip_housekeeping: bool = True,
        max_baseline_genes: int = 500,
        max_k: int = 40,
        temperature: float | None = None,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        pert = normalize_intervention(intervention)
        _require_strict_int("max_k", max_k, lo=1, hi=150)
        _require_strict_bool("strip_housekeeping", strip_housekeeping)
        _require_strict_int("max_baseline_genes", max_baseline_genes, lo=1, hi=2000)
        _require_strict_bool("enable_thinking", enable_thinking)
        clean_universe = _require_optional_str_list("measured_gene_universe", measured_gene_universe)
        temp_in = _require_nonneg_float("temperature", temperature) if temperature is not None else None

        t0 = time.perf_counter()
        ctx = resolve_context(context)
        eff_modality = _resolve_modality(modality, ctx)
        eff_modality, mod_auto_warn = infer_modality_for_intervention(pert, eff_modality)
        if is_negative_control_intervention(pert):
            return {
                "mode": "predict_and_explain",
                "model": self.config.served_model,
                "intervention": pert,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "is_negative_control": True,
                "enable_thinking": False,
                "up_genes": [],
                "down_genes": [],
                "explanation": (
                    f"{pert} is a vehicle / negative control intervention; no systematic differential expression "
                    f"relative to matched control is expected in {ctx['cell_type']}."
                ),
                "explanation_source": "negative_control_baseline",
                "reasoning_trace": None,
                "warnings": [f"'{pert}' recognized as a negative control / vehicle."],
                "pi80_available": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": [],
            }
        if is_ungrounded_compound_code(pert, eff_modality):
            return {
                "mode": "predict_and_explain",
                "model": self.config.served_model,
                "intervention": pert,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "abstain": True,
                "enable_thinking": False,
                "up_genes": [],
                "down_genes": [],
                "explanation": (
                    f"Cannot ground unindexed proprietary compound identifier '{pert}' without chemical structure, "
                    "target annotation, or pilot assay shots. Supply a known compound/gene name or pilot shots."
                ),
                "explanation_source": "abstained_ungrounded_compound",
                "reasoning_trace": None,
                "warnings": [f"Abstained on ungrounded proprietary compound code '{pert}'."],
                "pi80_available": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": [],
            }
        msgs = build_predict_and_explain_messages(
            intervention=pert,
            cell_type=ctx["cell_type"],
            lab_context=ctx["lab_context"],
            condition=ctx["condition"],
            genotype=str(ctx.get("genotype") or "WT"),
            modality=eff_modality,
            species=str(ctx.get("species") or "human"),
            assay=str(ctx.get("assay") or "single-cell RNA-seq, pseudobulk"),
            baseline_genes_ranked=list(ctx.get("baseline_genes_ranked") or []),
            measured_gene_universe=clean_universe,
            strip_housekeeping=strip_housekeeping,
            max_baseline_genes=max_baseline_genes,
            max_k=max_k,
        )
        eff_temp = 0.0 if temp_in is None else temp_in
        eff_top_p = REASONING_TOP_P if (enable_thinking and eff_temp > 0.0) else None
        eff_presence = REASONING_PRESENCE_PENALTY if enable_thinking else None
        req_max_tokens = REASONING_MAX_TOKENS if enable_thinking else (512 + 10 * max_k)

        choices = await self.client.complete(
            messages=msgs,
            n=1,
            temperature=eff_temp,
            top_p=eff_top_p,
            presence_penalty=eff_presence,
            max_tokens=req_max_tokens,
            enable_thinking=enable_thinking,
        )
        ch = choices[0]
        eff_thinking = enable_thinking
        parsed = (
            parse_prediction_and_explanation(ch.text, max_k=max_k, dedupe=True)
            if ch.finish_reason == "stop"
            else None
        )
        if parsed is None and enable_thinking:
            # Graceful fallback to direct mode if thinking trace truncated or broke Up:/Down: formatting
            fb_choices = await self.client.complete(
                messages=msgs,
                n=1,
                temperature=0.0,
                max_tokens=max(768, 512 + 12 * max_k),
                enable_thinking=False,
            )
            if fb_choices and fb_choices[0].finish_reason == "stop":
                fb_parsed = parse_prediction_and_explanation(fb_choices[0].text, max_k=max_k, dedupe=True)
                if fb_parsed is not None:
                    ch = fb_choices[0]
                    parsed = fb_parsed
                    eff_thinking = False
        if ch.finish_reason != "stop" and parsed is None:
            raise RuntimeError(
                f"CellType/Vivo-9B response was incomplete (finish_reason={ch.finish_reason!r})."
            )
        if parsed is None:
            raise RuntimeError(
                f"CellType/Vivo-9B returned an unparseable prediction+explanation for {pert!r}."
            )
        up_list, dn_list, explanation = parsed
        u_set = {g.strip().upper() for g in (clean_universe or []) if g.strip()}
        if u_set:
            up_list = [g for g in up_list if g in u_set]
            dn_list = [g for g in dn_list if g in u_set]
        if strip_housekeeping:
            preserve_set = set() if is_non_gene_drug_or_compound(pert) else {canonicalize_symbol(pert)}
            up_list, _ = filter_deg_gene_list(
                up_list, strip_housekeeping=True, preserve_targets=preserve_set, max_per_paralog_family=6
            )
            dn_list, _ = filter_deg_gene_list(
                dn_list, strip_housekeeping=True, preserve_targets=preserve_set, max_per_paralog_family=6
            )
            up_list, dn_list = up_list[:max_k], dn_list[:max_k]

        reasoning_trace = sanitize_reasoning_text(extract_think(ch.text)) if eff_thinking else None
        clean_exp = sanitize_reasoning_text(explanation) or ""

        def _is_raw_cot_scaffold(txt: str) -> bool:
            if not txt:
                return False
            if re.search(
                r"(?:update internal confidence|Activated program:|Repressed program:|Down\s*\(>-?0\.\d+\)|"
                r"Up\s*\(<0\.\d+\)|Step\s*\d+\s*:|Task\s*\()",
                txt,
                re.IGNORECASE,
            ):
                return True
            if strip_housekeeping and re.search(r"\b(?:MT-[A-Z0-9]+|RPL\d+[A-Z]?|RPS\d+[A-Z]?)\b", txt):
                return True
            return False

        if clean_exp and not _is_raw_cot_scaffold(clean_exp):
            explanation_source = "explicit_section"
            eff_explanation = clean_exp
        elif reasoning_trace and not _is_raw_cot_scaffold(reasoning_trace):
            explanation_source = "reasoning_trace"
            eff_explanation = reasoning_trace
        else:
            # Grounded 2nd-turn prose explanation strictly anchored on post-filtered up_list / dn_list
            try:
                expl_msgs = build_explanation_followup_messages(
                    intervention=pert,
                    cell_type=ctx["cell_type"],
                    condition=ctx["condition"],
                    modality=eff_modality,
                    up_genes=up_list,
                    down_genes=dn_list,
                )
                expl_ch = await self.client.complete(
                    messages=expl_msgs,
                    n=1,
                    temperature=0.0,
                    max_tokens=320,
                    enable_thinking=False,
                )
                cand_exp = sanitize_reasoning_text(strip_think(expl_ch[0].text)) if expl_ch else None
                if cand_exp and len(cand_exp) >= 20 and not re.search(r"(?im)^[ \t]*(?:up|down)\s*:", cand_exp):
                    explanation_source = "grounded_followup"
                    eff_explanation = cand_exp
                else:
                    explanation_source = "omitted_direct_mode"
                    eff_explanation = ""
            except Exception:
                explanation_source = "omitted_direct_mode"
                eff_explanation = ""
        warnings = _context_warnings(ctx)
        if mod_auto_warn:
            warnings.append(mod_auto_warn)
        k562_warn = k562_tp53_context_warning(pert, ctx)
        if k562_warn:
            warnings.append(k562_warn)
        if explanation_source == "omitted_direct_mode":
            warnings.append(
                "Model returned Up/Down gene lists without a separate Explanation line in direct mode; "
                "pass enable_thinking=True to capture CellType/Vivo-9B's mechanistic reasoning trace."
            )
        return {
            "mode": "predict_and_explain",
            "model": self.config.served_model,
            "intervention": pert,
            "context": self._context_ref(context, ctx),
            "modality": eff_modality,
            "enable_thinking": eff_thinking,
            "up_genes": up_list,
            "down_genes": dn_list,
            "explanation": eff_explanation,
            "explanation_source": explanation_source,
            "reasoning_trace": reasoning_trace,
            "warnings": warnings,
            "pi80_available": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "suggested_next_steps": build_next_steps(
                "predict_and_explain",
                intervention=pert,
                context=self._context_for_next_steps(context, ctx),
                modality=eff_modality,
                top_genes=up_list[:4] + dn_list[:4],
            ),
        }

    # ------------------------------------------------------------------
    # 6. GPU: Quantitative Gene Panel + Logprob-EV + 0..35-Shot ICBA
    # ------------------------------------------------------------------

    async def _predict_panel_chunk(
        self,
        *,
        intervention: str,
        ctx: dict[str, Any],
        panel: list[str],
        modality: str,
        shots: list[dict[str, Any]],
        n_samp: int,
        eff_temp: float,
        use_logprob_ev: bool,
        target_bin: str,
    ) -> tuple[
        list[dict[str, float]],
        list[dict[str, dict[str, float]]],
    ]:
        if len(shots) > MAX_LEGACY_JSON_SHOTS:
            msgs = build_compact_singles_messages(
                intervention=intervention,
                lab_context=ctx["lab_context"],
                condition=ctx["condition"],
                panel=panel,
                shots=shots,
                modality=modality,
            )
        else:
            msgs = build_icba_singles_messages(
                intervention=intervention,
                lab_context=ctx["lab_context"],
                condition=ctx["condition"],
                baseline_pathway_pct=ctx["baseline_pathway_pct"],
                panel=panel,
                shots=shots,
                modality=modality,
                target_bin=target_bin,
                species=str(ctx.get("species") or "human"),
                assay=str(ctx.get("assay") or "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC"),
            )

        choices = await self.client.complete(
            messages=msgs,
            n=n_samp,
            temperature=eff_temp,
            max_tokens=max(256, 18 * len(panel)),
            want_logprobs=bool(self.config.supports_logprobs and (use_logprob_ev or n_samp == 1)),
            top_logprobs=8,
            enable_thinking=False,
        )
        parsed: list[dict[str, float]] = []
        parsed_lps: list[dict[str, dict[str, float]]] = []
        for ch in choices:
            if ch.finish_reason != "stop":
                continue
            p = parse_panel_json(ch.text, panel)
            if p is not None:
                parsed.append(p)
                parsed_lps.append(
                    extract_openai_logprobs_stats(ch.text, ch.logprobs, panel) if ch.logprobs else {}
                )
        if not parsed:
            raise RuntimeError(f"CellType/Vivo-9B returned no complete valid panel JSON for {intervention!r}.")
        return parsed, parsed_lps

    async def predict_panel(
        self,
        *,
        intervention: str,
        panel: list[str],
        context: str | dict[str, Any] | None = "K562",
        modality: str | None = None,
        shots: list[dict[str, Any]] | None = None,
        num_samples: int = 1,
        temperature: float = 0.0,
        use_logprob_ev: bool = True,
        auto_chunk: bool = True,
    ) -> dict[str, Any]:
        pert = normalize_intervention(intervention)
        n_samp = _require_strict_int("num_samples", num_samples, lo=1, hi=MAX_SAMPLES)
        temp_f = _require_nonneg_float("temperature", temperature)
        _require_strict_bool("use_logprob_ev", use_logprob_ev)
        _require_strict_bool("auto_chunk", auto_chunk)
        if shots is not None and not isinstance(shots, list):
            raise ValueError("`shots` must be a list of shot objects (or null).")

        t0 = time.perf_counter()
        ctx = resolve_context(context)
        eff_modality = _resolve_modality(modality, ctx)
        eff_modality, mod_auto_warn = infer_modality_for_intervention(pert, eff_modality)
        max_len = MAX_PANEL_CHUNKED if auto_chunk else MAX_PANEL_DIRECT
        clean_panel = normalize_panel(panel, min_len=1, max_len=max_len)

        if is_negative_control_intervention(pert):
            zero_map = {g: 0.0 for g in clean_panel}
            return {
                "mode": "predict_panel",
                "model": self.config.served_model,
                "intervention": pert,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "is_negative_control": True,
                "panel": clean_panel,
                "units": "log1p(CP10k) delta (perturbed minus matched control)",
                "n_shots_used": 0,
                "n_shots_dropped": 0,
                "shot_selection_method": "negative_control_fastpath",
                "n_chunks": 1,
                "logprob_ev_applied": False,
                "predictions": dict(zero_map),
                "predictions_raw": dict(zero_map),
                "sample_std": None,
                "confidence": {
                    "predicted_activity": "inert",
                    "epistemic_confidence": "high",
                    "confidence_score": 0.9,
                    "pi80_available": True,
                    "pi80_calibrated": False,
                    "calibration_status": "negative_control_baseline",
                    "confidence_rationale": f"'{pert}' is a negative control / vehicle; expected differential expression is 0.0.",
                    "gene_intervals_80": {g: [-0.08, 0.08] for g in clean_panel},
                    "gene_halfwidth_80": {g: 0.08 for g in clean_panel},
                },
                "warnings": [f"'{pert}' recognized as a negative control / vehicle."],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": [],
            }

        if is_ungrounded_compound_code(pert, eff_modality) and not shots:
            zero_map = {g: 0.0 for g in clean_panel}
            return {
                "mode": "predict_panel",
                "model": self.config.served_model,
                "intervention": pert,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "abstained": True,
                "panel": clean_panel,
                "units": "log1p(CP10k) delta (perturbed minus matched control)",
                "n_shots_used": 0,
                "n_shots_dropped": 0,
                "shot_selection_method": "abstained_ungrounded_compound",
                "n_chunks": 1,
                "logprob_ev_applied": False,
                "predictions": dict(zero_map),
                "predictions_raw": dict(zero_map),
                "sample_std": None,
                "confidence": {
                    "predicted_activity": "inert",
                    "epistemic_confidence": "insufficient_evidence",
                    "confidence_score": 0.0,
                    "pi80_available": False,
                    "pi80_calibrated": False,
                    "calibration_status": "abstained_ungrounded_compound",
                    "confidence_rationale": (
                        f"'{pert}' matches an ungrounded proprietary/internal compound code with no chemical structure "
                        "or mechanism provided. Supply own-lab pilot shots or a known target/drug name."
                    ),
                    "gene_intervals_80": {},
                    "gene_halfwidth_80": {},
                },
                "warnings": [f"Abstained on ungrounded compound identifier '{pert}'."],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": [],
            }

        # Anti-leakage: exclude query perturbation & siblings and deduplicate shots
        q_sibs = extract_sibling_keys(pert)
        seen_sibs: set[str] = set()
        valid_shots_raw: list[dict[str, Any]] = []
        n_shots_dropped = 0
        for sh in list(shots or []):
            if not isinstance(sh, dict):
                n_shots_dropped += 1
                continue
            st = str(sh.get("intervention") or sh.get("target") or "").strip()
            st_sibs = extract_sibling_keys(st)
            if not st or (st_sibs & q_sibs) or (st_sibs & seen_sibs):
                n_shots_dropped += 1
                continue
            d_raw = sh.get("delta") if isinstance(sh.get("delta"), dict) else sh.get("deltas")
            if not isinstance(d_raw, dict):
                n_shots_dropped += 1
                continue
            try:
                _, missing = extract_panel_delta(d_raw, clean_panel, label="shot.delta")
            except ValueError:
                n_shots_dropped += 1
                continue
            if missing:
                n_shots_dropped += 1
                continue
            seen_sibs.update(st_sibs)
            valid_shots_raw.append(sh if isinstance(sh.get("delta"), dict) else {**sh, "delta": d_raw})

        sel = select_informative_shots(
            query_gene=pert,
            pilot_records=valid_shots_raw,
            panel=clean_panel,
            max_shots=MAX_SHOTS_9B,
            mode="singles",
        )
        selected_shots_raw = sel["selected"]
        n_shots_capped = max(0, len(valid_shots_raw) - len(selected_shots_raw))
        n_shots_dropped += n_shots_capped
        eff_temp = temp_f if (temp_f > 0.0 or n_samp == 1) else 0.25

        t_bin = "unknown"
        bins_map = ctx.get("baseline_gene_bins")
        if isinstance(bins_map, dict) and pert.upper() in bins_map:
            t_bin = str(bins_map[pert.upper()])
        elif ctx.get("baseline_genes_ranked"):
            t_bin = target_baseline_bin(list(ctx["baseline_genes_ranked"]), pert)

        chunks = (
            chunk_panel(clean_panel, chunk_size=32)
            if (auto_chunk and len(clean_panel) > MAX_PANEL_DIRECT)
            else [clean_panel]
        )
        chunk_parsed_list: list[
            tuple[list[str], list[dict[str, float]], list[dict[str, dict[str, float]]]]
        ] = []

        for ch_panel in chunks:
            ch_shots: list[dict[str, Any]] = []
            for sh in selected_shots_raw:
                d_q, _ = extract_panel_delta(sh["delta"], ch_panel, label="shot.delta")
                ch_shots.append(
                    {
                        "intervention": str(sh.get("intervention") or sh.get("target") or "").strip(),
                        "delta": d_q,
                    }
                )
            parsed_ch, lps_ch = await self._predict_panel_chunk(
                intervention=pert,
                ctx=ctx,
                panel=ch_panel,
                modality=eff_modality,
                shots=ch_shots,
                n_samp=n_samp,
                eff_temp=eff_temp,
                use_logprob_ev=use_logprob_ev,
                target_bin=t_bin,
            )
            chunk_parsed_list.append((ch_panel, parsed_ch, lps_ch))

        # Strictly align rollout count across ALL chunks BEFORE aggregating mean, std, logprobs, and confidence.
        common_n = min(len(p) for _, p, _ in chunk_parsed_list)
        complete_samples: list[dict[str, float]] = []
        for idx in range(common_n):
            row: dict[str, float] = {}
            for _, p_list, _ in chunk_parsed_list:
                row.update(p_list[idx])
            complete_samples.append(row)

        # Select logprobs strictly from retained rollouts AFTER alignment (never from discarded rollouts).
        merged_lp: dict[str, dict[str, float]] = {}
        for _, _, lp_list in chunk_parsed_list:
            if common_n == 1:
                if lp_list[0]:
                    merged_lp.update(lp_list[0])
            else:
                retained_lp = next((lp for lp in lp_list[:common_n] if lp), None)
                if retained_lp:
                    merged_lp.update(retained_lp)

        pred_q, pred_raw, pred_std = aggregate_panel_samples(complete_samples, clean_panel, decimals=1)
        # Clamp rare uncalibrated sentinel spikes (e.g. -9.9) to physically plausible log1p(CP10k) bounds
        sentinel_clamped = False
        for g in clean_panel:
            if abs(pred_raw[g]) >= 8.0:
                pred_raw[g] = 0.0
                pred_q[g] = 0.0
                sentinel_clamped = True
        ev_any = False
        if use_logprob_ev and common_n == 1 and merged_lp:
            pred_raw, ev_any = dequantize_panel_with_logprobs(pred_raw, merged_lp)
            pred_q = {g: q1(pred_raw[g], decimals=1) for g in clean_panel}
        shot_deltas_full = [
            extract_panel_delta(sh["delta"], clean_panel, label="shot.delta")[0]
            for sh in selected_shots_raw
        ]
        conf = assess_panel_confidence(
            intervention=pert,
            panel=clean_panel,
            predictions_raw=pred_raw,
            parsed_samples=complete_samples if len(complete_samples) >= 2 else None,
            logprob_stats=merged_lp,
            mode="singles",
            modality=eff_modality,
            n_shots=len(selected_shots_raw),
            shots_deltas=shot_deltas_full,
            ctx=ctx,
            target_bin=t_bin,
            calibrator_path=self.config.calibrator_path,
            intervals_target="panel",
        )

        warnings = _context_warnings(ctx)
        if mod_auto_warn:
            warnings.append(mod_auto_warn)
        k562_warn = k562_tp53_context_warning(pert, ctx)
        if k562_warn:
            warnings.append(k562_warn)
        if sentinel_clamped:
            warnings.append("Clamped non-physical sentinel delta (|delta| >= 8.0) to 0.0.")
        if len(selected_shots_raw) == 0:
            warnings.append(
                "Zero-shot panel prediction (n_shots=0) is uncalibrated for your assay scale; "
                "supply 5-35 own-lab pilot shots (ICBA) for calibrated magnitudes or cross-check direction with predict_degs."
            )
        if n_shots_dropped > 0:
            warnings.append(
                f"Excluded {n_shots_dropped} shot(s) due to sibling/query exclusion, duplicates, "
                f"missing/invalid panel values, or the {MAX_SHOTS_9B}-shot Vivo-9B cap."
            )

        return {
            "mode": "predict_panel",
            "model": self.config.served_model,
            "intervention": pert,
            "context": self._context_ref(context, ctx),
            "modality": eff_modality,
            "panel": clean_panel,
            "units": "log1p(CP10k) delta (perturbed minus matched control)",
            "n_shots_used": len(selected_shots_raw),
            "n_shots_dropped": n_shots_dropped,
            "shot_selection_method": sel["method"],
            "n_chunks": len(chunks),
            "logprob_ev_applied": ev_any,
            "predictions": pred_q,
            "predictions_raw": pred_raw,
            "sample_std": pred_std if len(complete_samples) >= 2 else None,
            "confidence": conf,
            "warnings": warnings,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "suggested_next_steps": build_next_steps(
                "predict_panel",
                intervention=pert,
                context=self._context_for_next_steps(context, ctx),
                modality=eff_modality,
                has_shots=len(selected_shots_raw) > 0,
            ),
        }

    # ------------------------------------------------------------------
    # 7. GPU: Cross-State Transfer (State A -> State B, 0..35 Bridges)
    # ------------------------------------------------------------------

    async def predict_cross_state(
        self,
        *,
        intervention: str,
        state_a: str | dict[str, Any],
        state_b: str | dict[str, Any],
        panel: list[str],
        delta_state_a: dict[str, float],
        bridges: list[dict[str, Any]] | None = None,
        scenario: str = "icba_cross_state",
        modality_a: str | None = None,
        modality_b: str | None = None,
        num_samples: int = 1,
        temperature: float = 0.0,
        use_logprob_ev: bool = True,
    ) -> dict[str, Any]:
        pert = normalize_intervention(intervention)
        if scenario not in ("icba_cross_state", "icba_state_shift"):
            raise ValueError("`scenario` must be 'icba_cross_state' or 'icba_state_shift'.")
        n_samp = _require_strict_int("num_samples", num_samples, lo=1, hi=MAX_SAMPLES)
        temp_f = _require_nonneg_float("temperature", temperature)
        _require_strict_bool("use_logprob_ev", use_logprob_ev)
        if bridges is not None and not isinstance(bridges, list):
            raise ValueError("`bridges` must be a list of paired bridge objects (or null).")

        t0 = time.perf_counter()
        ctx_a = resolve_context(state_a)
        ctx_b = resolve_context(state_b)
        eff_mod_a = _resolve_modality(modality_a, ctx_a)
        eff_mod_b = _resolve_modality(modality_b, ctx_b)
        clean_panel = normalize_panel(panel, min_len=1, max_len=MAX_PANEL_DIRECT)
        q_a_quant, missing_q = extract_panel_delta(delta_state_a, clean_panel, label="delta_state_a")
        if missing_q:
            raise ValueError(f"`delta_state_a` is missing panel genes: {missing_q[:8]}")

        # Exclude query perturbation & siblings (and disguised near-duplicate State-A profiles) and deduplicate bridges
        q_sibs = extract_sibling_keys(pert)
        seen_sibs: set[str] = set()
        valid_bridges_raw: list[dict[str, Any]] = []
        n_bridges_dropped = 0
        for br in list(bridges or []):
            if not isinstance(br, dict):
                n_bridges_dropped += 1
                continue
            bt = str(br.get("intervention") or br.get("target") or "").strip()
            bt_sibs = extract_sibling_keys(bt)
            if not bt or (bt_sibs & q_sibs) or (bt_sibs & seen_sibs):
                n_bridges_dropped += 1
                continue
            try:
                da_b, ma = extract_panel_delta(br.get("delta_state_a") or {}, clean_panel, label="bridge.a")
                _, mb = extract_panel_delta(br.get("delta_state_b") or {}, clean_panel, label="bridge.b")
            except ValueError:
                n_bridges_dropped += 1
                continue
            if ma or mb:
                n_bridges_dropped += 1
                continue
            if detect_near_duplicate_state_a_bridge(q_a_quant, da_b, clean_panel):
                n_bridges_dropped += 1
                continue
            seen_sibs.update(bt_sibs)
            valid_bridges_raw.append(br)

        sel = select_informative_shots(
            query_gene=pert,
            pilot_records=valid_bridges_raw,
            panel=clean_panel,
            max_shots=MAX_SHOTS_9B,
            mode="cross_state",
            query_delta_state_a=q_a_quant,
        )
        prompt_bridges: list[dict[str, Any]] = []
        n_bridges_capped = max(0, len(valid_bridges_raw) - len(sel["selected"]))
        n_bridges_dropped += n_bridges_capped
        bridge_b_deltas: list[dict[str, float]] = []
        bridge_shift_deltas: list[dict[str, float]] = []
        for br in sel["selected"]:
            da_q, _ = extract_panel_delta(br["delta_state_a"], clean_panel, label="bridge.a")
            db_q, _ = extract_panel_delta(br["delta_state_b"], clean_panel, label="bridge.b")
            prompt_bridges.append(
                {
                    "intervention": str(br.get("intervention") or br.get("target") or "").strip(),
                    "delta_state_a": da_q,
                    "delta_state_b": db_q,
                }
            )
            bridge_b_deltas.append(db_q)
            bridge_shift_deltas.append({g: round(db_q[g] - da_q[g], 4) for g in clean_panel})

        if len(prompt_bridges) > MAX_LEGACY_JSON_SHOTS:
            msgs = build_compact_cross_state_messages(
                scenario=scenario,
                intervention=pert,
                state_a=ctx_a,
                state_b=ctx_b,
                panel=clean_panel,
                delta_state_a=q_a_quant,
                bridges=prompt_bridges,
                modality_a=eff_mod_a,
                modality_b=eff_mod_b,
            )
        else:
            msgs = build_cross_state_messages(
                scenario=scenario,
                intervention=pert,
                state_a=ctx_a,
                state_b=ctx_b,
                panel=clean_panel,
                delta_state_a=q_a_quant,
                bridges=prompt_bridges,
                modality_a=eff_mod_a,
                modality_b=eff_mod_b,
            )

        eff_temp = temp_f if (temp_f > 0.0 or n_samp == 1) else 0.25
        choices = await self.client.complete(
            messages=msgs,
            n=n_samp,
            temperature=eff_temp,
            max_tokens=max(256, 18 * len(clean_panel)),
            want_logprobs=bool(self.config.supports_logprobs and (use_logprob_ev or n_samp == 1)),
            top_logprobs=8,
            enable_thinking=False,
        )
        parsed: list[dict[str, float]] = []
        parsed_lps: list[dict[str, dict[str, float]]] = []
        for ch in choices:
            if ch.finish_reason != "stop":
                continue
            p = parse_panel_json(ch.text, clean_panel)
            if p is not None:
                parsed.append(p)
                parsed_lps.append(
                    extract_openai_logprobs_stats(ch.text, ch.logprobs, clean_panel) if ch.logprobs else {}
                )
        if not parsed:
            raise RuntimeError(f"CellType/Vivo-9B returned no complete valid cross-state JSON for {pert!r}.")

        lp_stats = (
            parsed_lps[0]
            if len(parsed) == 1
            else next((lp for lp in parsed_lps if lp), {})
        )

        mean_q, mean_raw, std_d = aggregate_panel_samples(parsed, clean_panel, decimals=1)
        ev_applied = False
        if use_logprob_ev and len(parsed) == 1 and lp_stats:
            mean_raw, ev_applied = dequantize_panel_with_logprobs(mean_raw, lp_stats)
            mean_q = {g: q1(mean_raw[g], decimals=1) for g in clean_panel}

        state_b_raw = (
            {g: round(q_a_quant[g] + mean_raw[g], 4) for g in clean_panel}
            if scenario == "icba_state_shift"
            else dict(mean_raw)
        )

        # Center PI80 intervals strictly on the returned `predictions_raw` so intervals always bracket predictions!
        conf = assess_panel_confidence(
            intervention=pert,
            panel=clean_panel,
            predictions_raw=mean_raw,
            parsed_samples=parsed if len(parsed) >= 2 else None,
            logprob_stats=lp_stats,
            mode=scenario,
            modality=eff_mod_b,
            n_shots=len(prompt_bridges),
            shots_deltas=bridge_shift_deltas if scenario == "icba_state_shift" else bridge_b_deltas,
            delta_state_a=q_a_quant,
            ctx=ctx_b,
            calibrator_path=self.config.calibrator_path,
            intervals_target="state_shift" if scenario == "icba_state_shift" else "state_b",
        )

        warnings = _context_warnings(ctx_a, "state_a") + _context_warnings(ctx_b, "state_b")
        if scenario == "icba_state_shift" and len(clean_panel) >= 5:
            va_vals = [float(q_a_quant[g]) for g in clean_panel]
            vp_vals = [float(mean_raw[g]) for g in clean_panel]
            va_rms = math.sqrt(sum(x * x for x in va_vals) / len(va_vals))
            if va_rms >= 0.15:
                ma_v = sum(va_vals) / len(va_vals)
                mp_v = sum(vp_vals) / len(vp_vals)
                va_var = sum((x - ma_v) ** 2 for x in va_vals)
                vp_var = sum((y - mp_v) ** 2 for y in vp_vals)
                if va_var > 1e-12 and vp_var > 1e-12:
                    corr_id = sum((x - ma_v) * (y - mp_v) for x, y in zip(va_vals, vp_vals)) / math.sqrt(va_var * vp_var)
                    rms_diff_id = math.sqrt(sum((x - y) ** 2 for x, y in zip(va_vals, vp_vals)) / len(va_vals))
                    if math.isfinite(corr_id) and corr_id > 0.98 and rms_diff_id < 0.08:
                        warnings.append(
                            "Warning: predicted icba_state_shift vector closely echoes delta_state_a (possible identity copy); "
                            "confidence downgraded to low — verify State-B predictions with scenario='icba_cross_state'."
                        )
                        if isinstance(conf, dict):
                            conf["epistemic_confidence"] = "low"
                            conf["confidence_score"] = round(min(float(conf.get("confidence_score") or 0.0), 0.34), 4)
        if n_bridges_dropped > 0:
            warnings.append(
                f"Excluded {n_bridges_dropped} bridge(s) due to sibling/query exclusion, duplicates, "
                f"missing/invalid panel values, or the {MAX_SHOTS_9B}-bridge Vivo-9B cap."
            )

        return {
            "mode": "predict_cross_state",
            "scenario": scenario,
            "model": self.config.served_model,
            "intervention": pert,
            "state_a": self._context_ref(state_a, ctx_a),
            "state_b": self._context_ref(state_b, ctx_b),
            "modality_a": eff_mod_a,
            "modality_b": eff_mod_b,
            "panel": clean_panel,
            "n_bridges_used": len(prompt_bridges),
            "n_bridges_dropped": n_bridges_dropped,
            "bridge_selection_method": sel["method"],
            "logprob_ev_applied": ev_applied,
            "predictions": mean_q,
            "predictions_raw": mean_raw,
            "predicted_state_b_raw": state_b_raw,
            "sample_std": std_d if len(parsed) >= 2 else None,
            "confidence": conf,
            "warnings": warnings,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "suggested_next_steps": build_next_steps(
                "predict_cross_state",
                intervention=pert,
                context=self._context_for_next_steps(state_b, ctx_b),
                modality=eff_mod_b,
            ),
        }

    # ------------------------------------------------------------------
    # 8. GPU: Forward Pathway & Custom Signature Scoring
    # ------------------------------------------------------------------

    async def predict_pathway(
        self,
        *,
        intervention: str,
        context: str | dict[str, Any] | None = "K562",
        modality: str | None = None,
        query_signatures: list[str] | None = None,
        custom_signatures: dict[str, Any] | None = None,
        enable_thinking: bool = True,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        pert = normalize_intervention(intervention)
        _require_strict_bool("enable_thinking", enable_thinking)
        temp_in = _require_nonneg_float("temperature", temperature) if temperature is not None else None

        t0 = time.perf_counter()
        ctx = resolve_context(context)
        eff_modality = _resolve_modality(modality, ctx)
        eff_modality, mod_auto_warn = infer_modality_for_intervention(pert, eff_modality)
        q_names = pathway_signature_names(query_signatures, custom_signatures or {})
        if is_negative_control_intervention(pert):
            flat_scores = {sig: {"dir": "FLAT", "score": 0.0, "drivers": []} for sig in q_names}
            return {
                "mode": "predict_pathway",
                "model": self.config.served_model,
                "intervention": pert,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "is_negative_control": True,
                "enable_thinking": False,
                "scores": flat_scores,
                "reasoning_trace": f"'{pert}' is a vehicle / negative control; all pathways expected FLAT.",
                "warnings": [f"'{pert}' recognized as a negative control / vehicle."],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": [],
            }
        if is_ungrounded_compound_code(pert, eff_modality):
            return {
                "mode": "predict_pathway",
                "model": self.config.served_model,
                "intervention": pert,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "abstain": True,
                "enable_thinking": False,
                "scores": {},
                "reasoning_trace": f"Abstained on ungrounded proprietary compound identifier '{pert}'.",
                "warnings": [f"Abstained on ungrounded proprietary compound code '{pert}'."],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": [],
            }
        msgs = build_pathway_messages(
            context=ctx,
            intervention=pert,
            modality=eff_modality,
            query_signatures=query_signatures,
            custom_signatures=custom_signatures,
            enable_thinking=enable_thinking,
        )
        eff_temp = 0.0 if temp_in is None else temp_in
        eff_top_p = REASONING_TOP_P if (enable_thinking and eff_temp > 0.0) else None
        eff_presence = REASONING_PRESENCE_PENALTY if enable_thinking else None
        req_max_tokens = REASONING_MAX_TOKENS if enable_thinking else max(1024, 160 * len(q_names))

        choices = await self.client.complete(
            messages=msgs,
            n=1,
            temperature=eff_temp,
            top_p=eff_top_p,
            presence_penalty=eff_presence,
            max_tokens=req_max_tokens,
            enable_thinking=enable_thinking,
        )
        ch = choices[0]
        if ch.finish_reason != "stop":
            raise RuntimeError(
                f"CellType/Vivo-9B pathway response was incomplete (finish_reason={ch.finish_reason!r})."
            )
        parsed = parse_pathway_json(ch.text, q_names, custom_signatures=custom_signatures)
        if parsed is None:
            cs_hints: list[str] = []
            if isinstance(custom_signatures, dict):
                for cname, cspec in custom_signatures.items():
                    if isinstance(cspec, dict):
                        mems = []
                        for v in cspec.values():
                            if isinstance(v, list):
                                mems.extend(str(x).upper() for x in v)
                            elif isinstance(v, dict):
                                mems.extend(str(x).upper() for x in v.keys())
                        if mems:
                            cs_hints.append(f"For '{cname}', drivers MUST ONLY be chosen from {list(dict.fromkeys(mems))[:15]}.")
            extra_hint = (" " + " ".join(cs_hints)) if cs_hints else ""
            retry_msgs = [
                msgs[0],
                {
                    "role": "user",
                    "content": msgs[1]["content"]
                    + "\nSTRICT FORMAT REMINDER: include AT MOST 3 genes in every `drivers` list so the JSON closes cleanly."
                    + extra_hint,
                },
            ]
            ch_r = await self.client.complete(
                messages=retry_msgs,
                n=1,
                temperature=eff_temp,
                top_p=eff_top_p,
                presence_penalty=eff_presence,
                max_tokens=max(1024, 160 * len(q_names)),
                enable_thinking=False,
            )
            if ch_r and ch_r[0].finish_reason == "stop":
                ch = ch_r[0]
                parsed = parse_pathway_json(ch.text, q_names, custom_signatures=custom_signatures)
        if parsed is None:
            raise RuntimeError(f"CellType/Vivo-9B returned no valid pathway JSON for {pert!r}.")

        pw_warnings = _context_warnings(ctx)
        if mod_auto_warn:
            pw_warnings.append(mod_auto_warn)
        k562_pw = k562_tp53_context_warning(pert, ctx)
        if k562_pw:
            pw_warnings.append(k562_pw)
        # Warn if overlapping JAK-STAT / IFN Hallmark sets emit contradictory directions
        if (
            isinstance(parsed, dict)
            and "HALLMARK_IL6_JAK_STAT3_SIGNALING" in parsed
            and "HALLMARK_INTERFERON_GAMMA_RESPONSE" in parsed
        ):
            d_jak = parsed["HALLMARK_IL6_JAK_STAT3_SIGNALING"].get("dir")
            d_ifn = parsed["HALLMARK_INTERFERON_GAMMA_RESPONSE"].get("dir")
            if d_jak in ("UP", "DOWN") and d_ifn in ("UP", "DOWN") and d_jak != d_ifn:
                pw_warnings.append(
                    f"Directional tension across overlapping JAK-STAT/IFN hallmarks "
                    f"(IL6_JAK_STAT3={d_jak} vs INTERFERON_GAMMA={d_ifn}); cross-check with predict_panel or predict_degs."
                )
        return {
            "mode": "predict_pathway",
            "model": self.config.served_model,
            "intervention": pert,
            "context": self._context_ref(context, ctx),
            "modality": eff_modality,
            "enable_thinking": enable_thinking,
            "scores": parsed,
            "reasoning_trace": sanitize_reasoning_text(extract_think(ch.text)) if enable_thinking else None,
            "warnings": pw_warnings,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "suggested_next_steps": build_next_steps(
                "predict_pathway",
                intervention=pert,
                context=self._context_for_next_steps(context, ctx),
                modality=eff_modality,
            ),
        }

    # ------------------------------------------------------------------
    # 9. GPU: Inverse Perturbation Design (Level 1/2/3 + Abstention)
    # ------------------------------------------------------------------

    async def predict_inverse(
        self,
        *,
        candidates: list[InverseCandidate],
        context: str | dict[str, Any] | None = "K562",
        level: int = 1,
        modality: str | None = None,
        pathways_up: list[str] | None = None,
        pathways_down: list[str] | None = None,
        pathways_flat: list[str] | None = None,
        genes_up: list[str] | None = None,
        genes_down: list[str] | None = None,
        genes_flat: list[str] | None = None,
        custom_signatures: dict[str, Any] | None = None,
        shots: list[dict[str, Any]] | None = None,
        top_k: int = 5,
        enable_thinking: bool = False,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        _require_strict_int("level", level, lo=1, hi=3)
        _require_strict_int("top_k", top_k, lo=1, hi=50)
        _require_strict_bool("enable_thinking", enable_thinking)
        _require_optional_str_list("pathways_up", pathways_up)
        _require_optional_str_list("pathways_down", pathways_down)
        _require_optional_str_list("pathways_flat", pathways_flat)
        _require_optional_str_list("genes_up", genes_up)
        _require_optional_str_list("genes_down", genes_down)
        _require_optional_str_list("genes_flat", genes_flat)
        if shots is not None and (not isinstance(shots, list) or not all(isinstance(s, dict) for s in shots)):
            raise ValueError("`shots` must be a list of shot objects (or null).")
        temp_in = _require_nonneg_float("temperature", temperature) if temperature is not None else None

        t0 = time.perf_counter()
        ctx = resolve_context(context)
        eff_modality = _resolve_modality(modality, ctx)

        # Pre-filter ungrounded proprietary compound codes and negative-control vehicles before GPU dispatch
        active_candidates, ungrounded_dropped, vehicles_dropped = filter_inverse_input_candidates(
            candidates, level=level, modality=eff_modality,
        )
        if not active_candidates and (ungrounded_dropped or vehicles_dropped):
            abstain_msg = (
                f"Abstained before GPU dispatch: all {len(candidates)} candidate(s) were ungrounded proprietary codes "
                f"({ungrounded_dropped[:5]}) or negative-control vehicles ({vehicles_dropped[:5]})."
            )
            return {
                "mode": "predict_inverse",
                "model": self.config.served_model,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "level": level,
                "enable_thinking": False,
                "abstain": True,
                "ranked_perturbations": [],
                "out_of_library_dropped": [],
                "ungrounded_dropped": ungrounded_dropped,
                "vehicles_dropped": vehicles_dropped,
                "library_size": len(candidates),
                "reasoning_trace": abstain_msg,
                "warnings": [abstain_msg],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": build_next_steps(
                    "predict_inverse",
                    intervention=None,
                    context=self._context_for_next_steps(context, ctx),
                    modality=eff_modality,
                    abstain=True,
                    inverse_level=level,
                ),
            }
        eff_candidates = active_candidates if (ungrounded_dropped or vehicles_dropped) else candidates

        # Validate prompt structure first so invalid args still raise ValueError cleanly
        msgs = build_inverse_messages(
            context=ctx,
            candidates=eff_candidates,
            level=level,
            modality=eff_modality,
            pathways_up=pathways_up,
            pathways_down=pathways_down,
            pathways_flat=pathways_flat,
            genes_up=genes_up,
            genes_down=genes_down,
            genes_flat=genes_flat,
            custom_signatures=custom_signatures,
            shots=shots,
            top_k=top_k,
            enable_thinking=enable_thinking,
        )

        preflight_abstain = check_inverse_preflight_abstention(
            candidates=eff_candidates,
            level=level,
            context=ctx,
            pathways_up=pathways_up,
            pathways_down=pathways_down,
            pathways_flat=pathways_flat,
            genes_up=genes_up,
            genes_down=genes_down,
            genes_flat=genes_flat,
        )
        if preflight_abstain is not None:
            return {
                "mode": "predict_inverse",
                "model": self.config.served_model,
                "context": self._context_ref(context, ctx),
                "modality": eff_modality,
                "level": level,
                "enable_thinking": enable_thinking,
                "abstain": True,
                "ranked_perturbations": [],
                "out_of_library_dropped": [],
                "library_size": len(candidates),
                "reasoning_trace": preflight_abstain,
                "warnings": [preflight_abstain],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "suggested_next_steps": build_next_steps(
                    "predict_inverse",
                    intervention=None,
                    context=self._context_for_next_steps(context, ctx),
                    modality=eff_modality,
                    abstain=True,
                    inverse_level=level,
                ),
            }

        eff_temp = 0.0 if temp_in is None else temp_in
        eff_top_p = REASONING_TOP_P if (enable_thinking and eff_temp > 0.0) else None
        eff_presence = REASONING_PRESENCE_PENALTY if enable_thinking else None
        req_max_tokens = REASONING_MAX_TOKENS if enable_thinking else 2560

        choices = await self.client.complete(
            messages=msgs,
            n=1,
            temperature=eff_temp,
            top_p=eff_top_p,
            presence_penalty=eff_presence,
            max_tokens=req_max_tokens,
            enable_thinking=enable_thinking,
        )
        ch = choices[0]
        if ch.finish_reason != "stop":
            raise RuntimeError(
                f"CellType/Vivo-9B inverse-design response was incomplete (finish_reason={ch.finish_reason!r})."
            )
        parsed = parse_inverse_json(ch.text, eff_candidates, top_k=top_k, level=level)
        if parsed is None:
            retry_msgs = build_inverse_messages(
                context=ctx,
                candidates=eff_candidates,
                level=level,
                modality=eff_modality,
                pathways_up=pathways_up,
                pathways_down=pathways_down,
                pathways_flat=pathways_flat,
                genes_up=genes_up,
                genes_down=genes_down,
                genes_flat=genes_flat,
                custom_signatures=custom_signatures,
                shots=shots,
                top_k=top_k,
                enable_thinking=False,
            )
            ch_r = await self.client.complete(
                messages=retry_msgs,
                n=1,
                temperature=eff_temp,
                max_tokens=1536,
                enable_thinking=False,
            )
            if ch_r and ch_r[0].finish_reason == "stop":
                ch = ch_r[0]
                parsed = parse_inverse_json(ch.text, eff_candidates, top_k=top_k, level=level)
        if parsed is None:
            raise RuntimeError("CellType/Vivo-9B returned no valid inverse-design JSON.")

        thought = sanitize_reasoning_text(extract_think(ch.text)) if enable_thinking else None
        if not parsed["abstain"] and thought:
            if re.search(
                r"\b(?:should abstain|must abstain|no candidate (?:in (?:the |this )?library )?(?:can|is feasible|achieves)|"
                r"no combination (?:in (?:the |this )?library )?(?:can|is feasible|achieves)|"
                r"goal is (?:impossible|infeasible|contradictory)|mutually exclusive|impossible to satisfy|tp53-null|mutant/inactive tp53)\b",
                thought,
                re.IGNORECASE,
            ):
                parsed["abstain"] = True
                parsed["ranked_perturbations"] = []
        if not parsed["abstain"] and parsed["ranked_perturbations"] and thought:
            kept_tr, dropped_tr = drop_rejected_candidates_from_trace(list(parsed["ranked_perturbations"]), thought)
            if dropped_tr:
                if kept_tr:
                    parsed["ranked_perturbations"] = kept_tr
                else:
                    parsed["abstain"] = True
                    parsed["ranked_perturbations"] = []
        if not parsed["abstain"] and parsed["ranked_perturbations"]:
            kept_inv, dropped_inv = filter_inverse_ranked_candidates(
                list(parsed["ranked_perturbations"]),
                modality=eff_modality,
                pathways_up=pathways_up,
                pathways_down=pathways_down,
                genes_up=genes_up,
                genes_down=genes_down,
            )
            if dropped_inv:
                if kept_inv:
                    parsed["ranked_perturbations"] = kept_inv
                else:
                    parsed["abstain"] = True
                    parsed["ranked_perturbations"] = []

        top_hit = parsed["ranked_perturbations"][0] if (not parsed["abstain"] and parsed["ranked_perturbations"]) else None
        return {
            "mode": "predict_inverse",
            "model": self.config.served_model,
            "context": self._context_ref(context, ctx),
            "modality": eff_modality,
            "level": level,
            "enable_thinking": enable_thinking,
            "abstain": parsed["abstain"],
            "ranked_perturbations": parsed["ranked_perturbations"],
            "out_of_library_dropped": parsed["out_of_library_dropped"],
            "library_size": parsed["library_size"],
            "reasoning_trace": thought,
            "warnings": _context_warnings(ctx) if level == 1 else [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "suggested_next_steps": build_next_steps(
                "predict_inverse",
                intervention=top_hit,
                context=self._context_for_next_steps(context, ctx),
                modality=eff_modality,
                abstain=bool(parsed["abstain"]),
                inverse_level=level,
            ),
        }

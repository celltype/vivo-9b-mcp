"""Tests for Logprob-EV (compact & spaced JSON), honest PI80 provenance, DEG health, and preflight."""

from __future__ import annotations

import json
import math
from pathlib import Path

from vivo_9b_mcp.confidence import (
    assess_deg_health,
    assess_panel_confidence,
    clear_calibrator_cache,
    dequantize_panel_with_logprobs,
    extract_openai_logprobs_stats,
    lookup_biological_support,
    resolve_calibrator,
)
from vivo_9b_mcp.preflight import build_context_from_control_expression, run_preflight_assay


def test_logprob_extraction_compact_and_spaced_colon_no_sign_flip() -> None:
    # Case 1: compact JSON `":0.0"` with strong negative alternative `":-"`
    text = '{"ISG15":0.0,"STAT1":-1.4}'
    lp = {
        "content": [
            {"token": '{"ISG15"', "logprob": 0.0, "top_logprobs": []},
            {
                "token": ":",
                "logprob": math.log(0.2),
                "top_logprobs": [
                    {"token": ":", "logprob": math.log(0.2)},
                    {"token": ":-", "logprob": math.log(0.8)},
                ],
            },
            {"token": "0", "logprob": math.log(0.9), "top_logprobs": [{"token": "0", "logprob": math.log(0.9)}]},
            {"token": ".", "logprob": 0.0, "top_logprobs": []},
            {"token": "0", "logprob": math.log(0.8), "top_logprobs": [{"token": "0", "logprob": math.log(0.8)}, {"token": "1", "logprob": math.log(0.2)}]},
            {"token": ',"STAT1":-', "logprob": 0.0, "top_logprobs": []},
            {"token": "1", "logprob": 0.0, "top_logprobs": []},
            {"token": ".4}", "logprob": 0.0, "top_logprobs": []},
        ]
    }
    stats = extract_openai_logprobs_stats(text, lp, ["ISG15", "STAT1"])
    assert stats["ISG15"]["p_down"] > stats["ISG15"]["p_up"]
    refined, applied = dequantize_panel_with_logprobs({"ISG15": 0.0, "STAT1": -1.4}, stats)
    assert applied is True
    assert refined["ISG15"] < 0.0
    assert refined["STAT1"] == -1.4

    # Case 2 (P0 regression): spaced JSON `{"ISG15": 0.1}` tokenized as `": "` vs `": -"` MUST stay positive!
    spaced_text = '{"ISG15": 0.1}'
    spaced_lp = {
        "content": [
            {"token": '{"ISG15"', "logprob": 0.0, "top_logprobs": []},
            {
                "token": ": ",
                "logprob": math.log(0.7),
                "top_logprobs": [
                    {"token": ": ", "logprob": math.log(0.7)},
                    {"token": ": -", "logprob": math.log(0.3)},
                ],
            },
            {"token": "0", "logprob": math.log(0.9), "top_logprobs": [{"token": "0", "logprob": math.log(0.9)}]},
            {"token": ".", "logprob": 0.0, "top_logprobs": []},
            {"token": "1", "logprob": math.log(0.9), "top_logprobs": [{"token": "1", "logprob": math.log(0.9)}, {"token": "0", "logprob": math.log(0.1)}]},
            {"token": "}", "logprob": 0.0, "top_logprobs": []},
        ]
    }
    sp_stats = extract_openai_logprobs_stats(spaced_text, spaced_lp, ["ISG15"])
    assert sp_stats["ISG15"]["p_up"] > sp_stats["ISG15"]["p_down"]
    sp_refined, sp_applied = dequantize_panel_with_logprobs({"ISG15": 0.1}, sp_stats)
    assert sp_applied is True
    assert sp_refined["ISG15"] > 0.0

    # Case 3 (Round 2 regression): split `":"` + `" "` tokens where `" -"` competes at `k0 - 1` MUST stay positive!
    split_lp = {
        "content": [
            {"token": '{"ISG15"', "logprob": 0.0, "top_logprobs": []},
            {"token": ":", "logprob": 0.0, "top_logprobs": [{"token": ":", "logprob": 0.0}]},
            {
                "token": " ",
                "logprob": math.log(0.75),
                "top_logprobs": [
                    {"token": " ", "logprob": math.log(0.75)},
                    {"token": " -", "logprob": math.log(0.25)},
                ],
            },
            {"token": "0", "logprob": math.log(0.9), "top_logprobs": [{"token": "0", "logprob": math.log(0.9)}]},
            {"token": ".", "logprob": 0.0, "top_logprobs": []},
            {"token": "1", "logprob": math.log(0.9), "top_logprobs": [{"token": "1", "logprob": math.log(0.9)}, {"token": "0", "logprob": math.log(0.1)}]},
            {"token": "}", "logprob": 0.0, "top_logprobs": []},
        ]
    }
    spl_stats = extract_openai_logprobs_stats(spaced_text, split_lp, ["ISG15"])
    assert spl_stats["ISG15"]["p_up"] > spl_stats["ISG15"]["p_down"]
    spl_refined, spl_applied = dequantize_panel_with_logprobs({"ISG15": 0.1}, spl_stats)
    assert spl_applied is True
    assert spl_refined["ISG15"] > 0.0


def test_calibrator_strict_3regime_and_partial_threshold_validation(tmp_path: Path) -> None:
    clear_calibrator_cache()
    panel = ["ISG15", "CXCL10", "MX1", "GBP1"]
    preds = {"ISG15": -1.2, "CXCL10": -0.9, "MX1": -0.8, "GBP1": -0.7}

    # Partial q80_by_regime missing cross_state MUST be rejected
    partial_reg = tmp_path / "partial_reg.json"
    partial_reg.write_text(
        json.dumps(
            {
                "calibrator_model": "vivo-9b",
                "conformal": {
                    "sigma_coeffs": {"assay_scale": 0.5, "rollout_std": 1.0, "abs_pred": 0.25, "assay_scale_floor": 0.08},
                    "q80_by_regime": {"zero_shot_singles": 2.1},
                },
            }
        ),
        encoding="utf-8",
    )
    _, ok_partial, warn_partial = resolve_calibrator(partial_reg)
    assert ok_partial is False and warn_partial is not None

    # Complete 3-regime calibrator with partial tier_thresholds merges cleanly without KeyError
    valid_cal = tmp_path / "vivo9b_cal.json"
    valid_cal.write_text(
        json.dumps(
            {
                "calibrator_model": "vivo-9b",
                "tier_thresholds": {"high": 0.65},
                "conformal": {
                    "sigma_coeffs": {"assay_scale": 0.5, "rollout_std": 1.0, "abs_pred": 0.25, "assay_scale_floor": 0.08},
                    "q80_by_regime": {"zero_shot_singles": 2.1, "few_shot_singles": 1.95, "cross_state": 1.9},
                },
            }
        ),
        encoding="utf-8",
    )
    shots = [preds for _ in range(6)]
    c_verified = assess_panel_confidence(
        intervention="STAT1",
        panel=panel,
        predictions_raw=preds,
        n_shots=6,
        shots_deltas=shots,
        calibrator_path=valid_cal,
    )
    assert c_verified["pi80_calibrated"] is True
    assert c_verified["calibration_status"] == "calibrated_assay_scale"
    assert c_verified["calibrator_warning"] is None


def test_identical_rollouts_score_higher_than_noisy_and_missing_deg_dir_downgraded() -> None:
    panel = ["ISG15", "CXCL10", "MX1", "GBP1"]
    base = {"ISG15": -1.0, "CXCL10": -0.5, "MX1": 0.3, "GBP1": 0.8}
    noisy = {"ISG15": -0.2, "CXCL10": -0.9, "MX1": 0.9, "GBP1": 0.1}

    c_identical = assess_panel_confidence(
        intervention="STAT1", panel=panel, predictions_raw=base, parsed_samples=[base, base]
    )
    c_noisy = assess_panel_confidence(
        intervention="STAT1", panel=panel, predictions_raw=base, parsed_samples=[base, noisy]
    )
    assert c_identical["confidence_score"] > c_noisy["confidence_score"]

    # Valid lncRNA, intact SHH, and suffixed gene accepted; synthetic and Ensembl IDs rejected;
    # context_baseline is reported separately from in_core_whitelist.
    assert lookup_biological_support("LINC01234")["symbol_accepted"] is True
    assert lookup_biological_support("SHH")["symbol_accepted"] is True
    assert lookup_biological_support("STAT1_KO")["in_core_whitelist"] is True
    assert lookup_biological_support("FAKEGENE999")["symbol_accepted"] is False

    ens_sup = lookup_biological_support("ENSG00000115415")
    assert ens_sup["symbol_accepted"] is False
    assert ens_sup["symbol_check_source"] == "rejected_ensembl_id"

    ctx_only = lookup_biological_support(
        "ZNF888",
        ctx={"baseline_genes_ranked": ["ZNF888", "STAT1"], "baseline_gene_bins": {"ZNF888": "high"}},
    )
    assert ctx_only["symbol_accepted"] is True
    assert ctx_only["in_core_whitelist"] is False
    assert ctx_only["in_context_baseline"] is True
    assert ctx_only["symbol_check_source"] == "context_baseline"

    # Missing DOWN completions caps DEG health confidence to low with explicit warning
    dh = assess_deg_health(
        intervention="STAT1",
        up_consensus=[{"gene": "SOCS3", "consensus": 1.0}],
        down_consensus=[],
        raw_up_lists=[["SOCS3"], ["SOCS3"]],
        raw_down_lists=[],
    )
    assert dh["epistemic_confidence"] == "low"
    assert dh["pi80_available"] is False
    assert any("DOWN" in w for w in dh["warnings"])


def test_preflight_blocks_intervention_ensembl_cross_state_both_and_bad_control_expr() -> None:
    # Ensembl in eval_interventions and versioned Ensembl in panel MUST block
    res = run_preflight_assay(
        panel=["ISG15", "CXCL10", "MX1"],
        pilot_records=[
            {"intervention": "TP53_sg1", "delta": {"ISG15": -0.5, "CXCL10": -0.4, "MX1": -0.3}},
        ],
        eval_interventions=["TP53", "ENSG00000141510.18"],
        control_mean_expr={"ISG15": 1.2, "MX1": True},  # type: ignore[dict-item]
    )
    assert res["ready_to_run"] is False
    joined = " ".join(res["blocking_issues"])
    assert "Ensembl" in joined
    assert "Anti-leakage" in joined
    assert "control_mean_expr" in joined

    # Cross-state preflight MUST audit State A as well as State B
    cs_bad = run_preflight_assay(
        panel=["ISG15", "CXCL10", "MX1"],
        task="cross_state",
        pilot_records=[
            {
                "intervention": "IRF1",
                "delta_state_a": {"ISG15": 99.0, "CXCL10": -0.4, "MX1": -0.3},  # extreme State A!
                "delta_state_b": {"ISG15": -0.5, "CXCL10": -0.4, "MX1": -0.3},
            }
        ],
    )
    assert cs_bad["ready_to_run"] is False
    assert any("delta_state_a" in b for b in cs_bad["blocking_issues"])

    ctx = build_context_from_control_expression({"ISG15": 5.2, "STAT1": 4.1, "MT-CO1": 8.0, "MKI67": 2.3})
    assert ctx["n_expressed_genes"] == 4
    assert ctx["baseline_pathway_pct_provenance"] == "computed_from_control_expr"

    # Round 2 regression: duplicate pilot targets must NOT overwrite and hide an earlier bad row
    dup_bad = run_preflight_assay(
        panel=["ISG15", "CXCL10", "MX1"],
        pilot_records=[
            {"intervention": "IRF1", "delta": {"ISG15": 99.0, "CXCL10": -0.4, "MX1": -0.3}},
            {"intervention": "IRF1", "delta": {"ISG15": -0.5, "CXCL10": -0.4, "MX1": -0.3}},
        ],
    )
    assert dup_bad["ready_to_run"] is False
    assert any("99" in b or "large" in b.lower() or "magnitude" in b.lower() for b in dup_bad["blocking_issues"])

    # Round 2 regression: incomplete partial-panel pilot rows MUST block and NOT inflate recommended_shots
    inc_cs = run_preflight_assay(
        panel=["ISG15", "CXCL10", "MX1"],
        task="cross_state",
        pilot_records=[
            {
                "intervention": "IRF1",
                "delta_state_a": {"ISG15": -0.5},  # missing CXCL10, MX1
                "delta_state_b": {"ISG15": -0.5, "CXCL10": -0.4, "MX1": -0.3},
            }
        ],
    )
    assert inc_cs["ready_to_run"] is False
    assert inc_cs["recommended_plan"]["recommended_shots"] == 0
    assert any("missing" in b for b in inc_cs["blocking_issues"])

    # Round 2 regression: control_mean_expr preserves context metadata (PBMC Cytokine stimulation)
    pbmc_pf = run_preflight_assay(
        panel=["ISG15", "CXCL10", "MX1"],
        context={
            "id": "PBMC",
            "cell_type": "Human PBMC",
            "lab_context": "Human PBMC cytokine stimulation",
            "condition": "unstimulated",
            "species": "human",
            "assay": "single-cell RNA-seq",
            "default_modality": "Cytokine stimulation",
        },
        control_mean_expr={"ISG15": 3.0, "CXCL10": 2.0, "MX1": 4.0},
    )
    assert pbmc_pf["built_custom_context"]["default_modality"] == "Cytokine stimulation"
    assert pbmc_pf["built_custom_context"]["cell_type"] == "Human PBMC"


def test_nan_and_inf_inputs_fail_closed_in_panel_and_deg_confidence(tmp_path: Path) -> None:
    """Non-finite predictions, State A deltas, rollouts, calibrator JSON, or DEG consensus fail closed."""
    clear_calibrator_cache()

    nan_panel = assess_panel_confidence(
        intervention="STAT1",
        panel=["ISG15", "MX1"],
        predictions_raw={"ISG15": float("nan"), "MX1": 0.4},
    )
    assert nan_panel["predicted_activity"] == "inert"
    assert nan_panel["epistemic_confidence"] == "insufficient_evidence"
    assert nan_panel["confidence_score"] == 0.0
    assert nan_panel["pi80_available"] is False
    assert nan_panel["pi80_calibrated"] is False
    assert json.dumps(nan_panel, allow_nan=False)

    inf_state_a = assess_panel_confidence(
        intervention="STAT1",
        panel=["ISG15", "MX1"],
        predictions_raw={"ISG15": 0.5, "MX1": -0.3},
        delta_state_a={"ISG15": float("inf"), "MX1": 0.2},
    )
    assert inf_state_a["epistemic_confidence"] == "insufficient_evidence"
    assert inf_state_a["confidence_score"] == 0.0
    assert inf_state_a["pi80_available"] is False
    assert json.dumps(inf_state_a, allow_nan=False)

    nan_cal_file = tmp_path / "nan_cal.json"
    nan_cal_file.write_text(
        '{"calibrator_model": "vivo-9b", "conformal": {"sigma_coeffs": {"assay_scale": 0.5, '
        '"rollout_std": 1.0, "abs_pred": 0.2, "assay_scale_floor": 0.1}, '
        '"q80_by_regime": {"zero_shot_singles": NaN, "few_shot_singles": 2.0, "cross_state": 2.0}}}',
        encoding="utf-8",
    )
    cal, is_valid, _warn = resolve_calibrator(nan_cal_file)
    assert is_valid is False
    assert json.dumps(cal, allow_nan=False)

    nan_deg = assess_deg_health(
        intervention="STAT1",
        up_consensus=[{"gene": "ISG15", "consensus": float("nan")}],
        down_consensus=[{"gene": "MKI67", "consensus": 0.8}],
        raw_up_lists=[["ISG15"], ["ISG15"]],
        raw_down_lists=[["MKI67"], ["MKI67"]],
    )
    assert nan_deg["epistemic_confidence"] == "insufficient_evidence"
    assert nan_deg["confidence_score"] == 0.0
    assert nan_deg["pi80_available"] is False
    assert json.dumps(nan_deg, allow_nan=False)

    # Incomplete logprob_stats (missing p_emit_dir), overflowed huge values, and non-int n_shots must stay JSON-safe
    partial_lp = assess_panel_confidence(
        intervention="STAT1",
        panel=["ISG15", "MX1"],
        predictions_raw={"ISG15": 0.5, "MX1": -0.3},
        logprob_stats={"ISG15": {"h_num": 0.2}, "MX1": {"h_num": 0.2}},
    )
    assert json.dumps(partial_lp, allow_nan=False)

    huge_lp = assess_panel_confidence(
        intervention="STAT1",
        panel=["ISG15", "MX1"],
        predictions_raw={"ISG15": 0.5, "MX1": -0.3},
        logprob_stats={"ISG15": {"h_num": 1e200, "p_emit_dir": 0.9}, "MX1": {"h_num": 1e200, "p_emit_dir": 0.9}},
    )
    assert json.dumps(huge_lp, allow_nan=False)

    huge_deg = assess_deg_health(
        intervention="STAT1",
        up_consensus=[{"gene": "ISG15", "consensus": 1e308}, {"gene": "MX1", "consensus": 1e308}],
        down_consensus=[],
        raw_up_lists=[["ISG15", "MX1"]],
        raw_down_lists=[[]],
    )
    assert huge_deg["epistemic_confidence"] == "insufficient_evidence"
    assert json.dumps(huge_deg, allow_nan=False)

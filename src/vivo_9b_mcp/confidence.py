"""Prediction confidence, Logprob-EV decoding, and honest PI80 provenance for CellType/Vivo-9B.

Pure-Python + NumPy (<1 ms CPU) module providing:
  1. Exact OpenAI/vLLM numeric-token logprob extraction & Logprob-EV boundary dequantization
  2. Multi-sample rollout concordance & SNR scoring
  3. Built-in core gene whitelist & HGNC-format syntax check (flags synthetic/malformed targets)
  4. Honest studentized conformal `PI80` intervals with explicit provenance:
     - When a complete `vivo-9b` calibrator JSON (covering all 3 regimes) is loaded via
       `--calibrator-path` / `VIVO_9B_CALIBRATOR_PATH`, reports `pi80_calibrated=True`
       (when assay/State-A scale is present).
     - Otherwise explicitly reports `pi80_calibrated=False`,
       `calibration_status="uncalibrated_default_fallback"`, and a non-empty `calibrator_warning`.
  5. Heuristic health metrics for ranked DEG lists (`pi80_available=False`,
     `calibration_status="heuristic_deg_health"`).
"""

from __future__ import annotations

import bisect
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import (
    _strip_single_pert_decorations,
    canonicalize_symbol,
    is_ensembl_id,
    is_housekeeping_gene,
    is_non_gene_drug_or_compound,
)

_SYNTHETIC_GENE_RE = re.compile(
    r"^(?:FAKE|TEST|DUMMY|MOCK|INVALID|UNKNOWN|NOTAGENE|NOTAREAL|PLACEHOLDER|FOOBAR|"
    r"SYNTH|RANDOMGENE|NONEXISTENT|BOGUS|GARBAGE|MADEUP)[A-Z0-9_-]*$",
    re.IGNORECASE,
)
_OLFACTORY_RE = re.compile(r"^OR\d+[A-Z]\d+$", re.IGNORECASE)
_JSON_NUM_PAIR_RE = re.compile(r'"([A-Za-z0-9_.\-]+)"\s*:\s*(-?\d+(?:\.\d+)?)')
_VALID_SYMBOL_SYNTAX_RE = re.compile(
    r"^(?:(?:LINC|LOC|MIR|SNOR[AD]|RNU)\d{1,8}[A-Z0-9-]*|C\d{1,2}ORF\d{1,4}|[A-Z][A-Z0-9-]{1,14})$"
)

# Built-in curated core human Perturb-seq / immunology gene whitelist.
_CORE_GENE_WHITELIST = frozenset({
    "IRF1", "STAT1", "STAT2", "STAT3", "STAT6", "JAK1", "JAK2", "TYK2", "IFNAR1", "IFNAR2",
    "IFNGR1", "IFNGR2", "ISG15", "MX1", "MX2", "IFIT1", "IFIT2", "IFIT3", "OAS1", "OAS2",
    "OAS3", "GBP1", "GBP2", "GBP4", "GBP5", "IDO1", "CXCL9", "CXCL10", "CXCL11", "CCL2",
    "CCL5", "IL1B", "IL6", "TNF", "NFKB1", "NFKB2", "RELA", "RELB", "IKBKB", "CHUK", "MYD88",
    "TLR4", "TICAM1", "STING1", "CGAS", "TBK1", "IRF3", "IRF7", "IRF8", "IRF9", "RIGI",
    "SPI1", "CEBPB", "JUN", "FOS", "ATF3", "MAFB", "PPARG", "TP53", "MYC", "CDKN1A", "MKI67",
    "TOP2A", "TOP2B", "BRCA1", "CDK4", "CDK6", "RB1", "PTEN", "AKT1", "MTOR", "MAPK1",
    "MAPK3", "MAPK14", "KRAS", "BRAF", "EGFR", "ERBB2", "GAPDH", "ACTB", "B2M", "HLA-A",
    "HLA-B", "HLA-C", "HLA-DRA", "CD14", "CD68", "CD80", "CD86", "CD163", "MRC1", "SOCS1",
    "SOCS3", "USP18", "ADAR", "RSAD2", "BST2", "IFI44", "IFI44L", "IFI6", "IFI27", "IFITM1",
    "IFITM3", "LY6E", "PARP9", "PARP14", "IFIH1", "MAVS", "NLRP3", "CASP1", "GSDMD",
    "HIF1A", "NFE2L2", "KEAP1", "XBP1", "ATF4", "DDIT3", "HSPA5", "MED12", "EP300",
    "CREBBP", "BRD4", "EZH2", "KDM6B", "HDAC1", "HDAC2", "DNMT1", "TET2", "ASXL1", "RUNX1",
})

_REQUIRED_CONFORMAL_REGIMES: tuple[str, ...] = ("zero_shot_singles", "few_shot_singles", "cross_state")

# Round generic heuristic fallback parameters used ONLY when no vivo-9b calibrator JSON is loaded.
_HEURISTIC_FALLBACK_CALIBRATOR: dict[str, Any] = {
    "schema_version": "celltype.vivo9b.confidence_calibrator/v1",
    "calibrator_model": "uncalibrated_generic_fallback",
    "calibrator_source": "uncalibrated_heuristic_fallback",
    "monotone_weights": {
        "rollout_corr_agree": 0.40,
        "rollout_snr_tanh": 0.25,
        "rollout_rel_precision": 0.15,
        "logprob_dir_prob": 0.10,
        "state_a_anchor": 0.20,
        "shots_bonus_cap": 0.10,
    },
    "single_sample_weights": {
        "logprob_dir_prob": 0.35,
        "logprob_low_entropy": 0.25,
        "state_a_anchor": 0.25,
        "shots_bonus_cap": 0.15,
    },
    "tier_thresholds": {"high": 0.62, "medium": 0.36},
    "activity_thresholds_rms": {"inert": 0.08, "weak": 0.16, "moderate": 0.32},
    "conformal": {
        "sigma_coeffs": {
            "assay_scale": 0.50,
            "rollout_std": 1.00,
            "abs_pred": 0.25,
            "logprob_h_scale": 0.15,
            "assay_scale_floor": 0.10,
        },
        "q80_by_regime": {
            "zero_shot_singles": 2.00,
            "few_shot_singles": 2.00,
            "cross_state": 2.00,
        },
    },
}

_ACCEPTED_VIVO_9B_CALIBRATOR_IDS: frozenset[str] = frozenset(
    {"vivo-9b", "vivo_9b", "vivo9b", "celltype-vivo-9b", "celltype_vivo_9b", "celltype/vivo-9b"}
)

_CACHED_CALIBRATORS: dict[tuple[str, int], dict[str, Any]] = {}


def clear_calibrator_cache() -> None:
    _CACHED_CALIBRATORS.clear()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed in calibrator JSON")


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _is_finite_nonneg_number(val: Any) -> bool:
    return _is_finite_number(val) and float(val) >= 0.0


def _clamp_finite(val: float, lo: float = 0.0, hi: float = 1.0, *, default: float = 0.0) -> float:
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        return default
    return max(lo, min(hi, float(val)))


def _safe_rms(arr: np.ndarray) -> float:
    """Overflow-safe RMS norm (avoids `arr ** 2` overflowing float64 at ~1e154)."""
    if arr.size == 0:
        return 0.0
    if not bool(np.all(np.isfinite(arr))):
        return float("nan")
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return 0.0
    scaled = arr / scale
    val = scale * float(np.sqrt(np.mean(scaled * scaled)))
    return val if math.isfinite(val) else float("nan")


def _validate_and_merge_section(
    raw_section: Any,
    default_section: dict[str, float],
) -> dict[str, float] | None:
    if raw_section is None:
        return dict(default_section)
    if not isinstance(raw_section, dict):
        return None
    merged = dict(default_section)
    for k, v in raw_section.items():
        if k not in default_section:
            continue
        if not _is_finite_nonneg_number(v):
            return None
        merged[k] = float(v)
    return merged


def _validate_and_normalize_calibrator(data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    conformal = data.get("conformal")
    if not isinstance(conformal, dict):
        return None
    sigma = conformal.get("sigma_coeffs")
    q80 = conformal.get("q80_by_regime")
    if not isinstance(sigma, dict) or not isinstance(q80, dict):
        return None
    req_sigma = ("assay_scale", "rollout_std", "abs_pred", "assay_scale_floor")
    if not all(k in sigma and _is_finite_nonneg_number(sigma[k]) for k in req_sigma):
        return None
    if "logprob_h_scale" in sigma and not _is_finite_nonneg_number(sigma["logprob_h_scale"]):
        return None
    # Require ALL three regimes so partial files can never silently claim calibrated coverage.
    if not all(
        reg in q80 and _is_finite_nonneg_number(q80[reg]) and float(q80[reg]) > 0.0
        for reg in _REQUIRED_CONFORMAL_REGIMES
    ):
        return None

    mw = _validate_and_merge_section(
        data.get("monotone_weights"), _HEURISTIC_FALLBACK_CALIBRATOR["monotone_weights"]
    )
    sw = _validate_and_merge_section(
        data.get("single_sample_weights"), _HEURISTIC_FALLBACK_CALIBRATOR["single_sample_weights"]
    )
    th = _validate_and_merge_section(
        data.get("tier_thresholds"), _HEURISTIC_FALLBACK_CALIBRATOR["tier_thresholds"]
    )
    act = _validate_and_merge_section(
        data.get("activity_thresholds_rms"), _HEURISTIC_FALLBACK_CALIBRATOR["activity_thresholds_rms"]
    )
    if mw is None or sw is None or th is None or act is None:
        return None
    if th["high"] < th["medium"]:
        return None

    out = dict(data)
    out["monotone_weights"] = mw
    out["single_sample_weights"] = sw
    out["tier_thresholds"] = th
    out["activity_thresholds_rms"] = act
    out["conformal"] = {
        "sigma_coeffs": {
            "assay_scale": float(sigma["assay_scale"]),
            "rollout_std": float(sigma["rollout_std"]),
            "abs_pred": float(sigma["abs_pred"]),
            "logprob_h_scale": float(sigma.get("logprob_h_scale", 0.15)),
            "assay_scale_floor": float(sigma["assay_scale_floor"]),
        },
        "q80_by_regime": {reg: float(q80[reg]) for reg in _REQUIRED_CONFORMAL_REGIMES},
    }
    return out


def _calibrator_matches_vivo_9b(data: Mapping[str, Any]) -> bool:
    declared = data.get("calibrator_model") or data.get("model_id")
    if not isinstance(declared, str) or not declared.strip():
        return False
    return declared.strip().lower() in _ACCEPTED_VIVO_9B_CALIBRATOR_IDS


def resolve_calibrator(path: Path | None = None) -> tuple[dict[str, Any], bool, str | None]:
    """Load an explicit complete `vivo-9b` calibrator JSON or return `(heuristic_fallback, False, warning)`.

    Returns `(calibrator_dict, is_valid_vivo_9b_calibrator, warning_message)`.
    """
    if path is not None:
        target = Path(path)
        try:
            st = target.stat()
            cache_key = (str(target.resolve()), st.st_mtime_ns)
            data = _CACHED_CALIBRATORS.get(cache_key)
            if data is None:
                loaded = json.loads(
                    target.read_text(encoding="utf-8"),
                    parse_constant=_reject_json_constant,
                )
                normalized = _validate_and_normalize_calibrator(loaded)
                if normalized is not None:
                    _CACHED_CALIBRATORS[cache_key] = normalized
                    data = normalized
            if data is not None and _calibrator_matches_vivo_9b(data):
                out = dict(data)
                out["calibrator_source"] = "calibrated_vivo_9b"
                return out, True, None
            return (
                dict(_HEURISTIC_FALLBACK_CALIBRATOR),
                False,
                "Calibrator file did not pass CellType/Vivo-9B schema, complete 3-regime, or model-ID checks; "
                "falling back to uncalibrated heuristic PI80 intervals.",
            )
        except Exception:
            return (
                dict(_HEURISTIC_FALLBACK_CALIBRATOR),
                False,
                "Failed to load calibrator file; falling back to uncalibrated heuristic PI80 intervals.",
            )

    return (
        dict(_HEURISTIC_FALLBACK_CALIBRATOR),
        False,
        "No CellType/Vivo-9B conformal calibrator JSON loaded; PI80 intervals are "
        "heuristic uncalibrated estimates (pass --calibrator-path or VIVO_9B_CALIBRATOR_PATH when available).",
    )


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return 0.0
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return r if math.isfinite(r) else 0.0


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Signal 1: Numeric-Token Logprob Extraction & Logprob-EV Dequantization
# ---------------------------------------------------------------------------


def extract_openai_logprobs_stats(
    text: str,
    logprobs_obj: dict[str, Any] | None,
    panel: list[str],
) -> dict[str, dict[str, float]]:
    """Extract per-gene numeric-token entropy & directional sign probability from vLLM `logprobs`."""
    if not text or not isinstance(logprobs_obj, dict):
        return {}
    content = logprobs_obj.get("content")
    if not isinstance(content, list) or not content:
        return {}

    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    ends: list[int] = []
    pos = 0
    for step in content:
        if not isinstance(step, dict):
            return {}
        tok = str(step.get("token") or "")
        pieces.append(tok)
        end_pos = pos + len(tok)
        spans.append((pos, end_pos))
        ends.append(end_pos)
        pos = end_pos

    full_text = "".join(pieces)
    if not full_text:
        return {}

    def _cand_probs(step_idx: int, prefix_req: str = "") -> list[tuple[str, float]]:
        step = content[step_idx]
        tops = step.get("top_logprobs")
        cands: list[tuple[str, float]] = []
        if isinstance(tops, list) and tops:
            for item in tops:
                if not isinstance(item, dict):
                    continue
                s_c = str(item.get("token") or "")
                lp = item.get("logprob")
                if lp is None or type(lp) is bool or not math.isfinite(float(lp)):
                    continue
                if prefix_req and not s_c.startswith(prefix_req):
                    continue
                cands.append((s_c, math.exp(max(-40.0, float(lp)))))
        else:
            lp = step.get("logprob")
            if lp is not None and type(lp) is not bool and math.isfinite(float(lp)):
                s_c = str(step.get("token") or "")
                if not prefix_req or s_c.startswith(prefix_req):
                    cands.append((s_c, math.exp(max(-40.0, float(lp)))))
        return cands

    def _step_entropy(cands: list[tuple[str, float]]) -> float:
        z = sum(p for _, p in cands)
        if z <= 1e-12:
            return 0.0
        ent = 0.0
        for _, p in cands:
            q = p / z
            if q > 1e-12:
                ent -= q * math.log(q)
        return float(ent)

    panel_set = {g.upper(): g for g in panel}
    stats_out: dict[str, dict[str, float]] = {}

    for m in _JSON_NUM_PAIR_RE.finditer(full_text):
        raw_gene = m.group(1).upper()
        if raw_gene not in panel_set:
            continue
        gene = panel_set[raw_gene]
        v_str = m.group(2)
        v0, v1 = m.start(2), m.end(2)

        val_toks: list[int] = []
        idx_scan = bisect.bisect_right(ends, v0)
        n_spans = len(spans)
        while idx_scan < n_spans and spans[idx_scan][0] < v1:
            if spans[idx_scan][1] > v0:
                val_toks.append(idx_scan)
            idx_scan += 1
        if not val_toks:
            continue
        k0 = val_toks[0]
        b0, _ = spans[k0]

        if v_str.startswith("-") and b0 < v0:
            sign_step_idx = k0
            prefix_before_v0 = full_text[b0:v0]
        elif (not v_str.startswith("-")) and k0 > 0 and ":" in pieces[k0 - 1]:
            prev_cands = _cand_probs(k0 - 1)
            prev_prefix = pieces[k0 - 1]
            has_minus_alt = any(
                s.startswith(prev_prefix) and "-" in s[len(prev_prefix) :] for s, _ in prev_cands
            )
            if has_minus_alt:
                sign_step_idx = k0 - 1
                prefix_before_v0 = prev_prefix
            else:
                sign_step_idx = k0
                prefix_before_v0 = full_text[b0:v0] if b0 < v0 else ""
        elif (
            (not v_str.startswith("-"))
            and k0 >= 2
            and pieces[k0 - 1].strip() == ""
            and ":" in pieces[k0 - 2]
        ):
            # Handle split `":"` + `" "` tokens where `" -"` competes at `k0 - 1`.
            ws_cands = _cand_probs(k0 - 1)
            ws_prefix = pieces[k0 - 1]
            has_ws_minus_alt = any(
                s.startswith(ws_prefix) and "-" in s[len(ws_prefix) :] for s, _ in ws_cands
            )
            if has_ws_minus_alt:
                sign_step_idx = k0 - 1
                prefix_before_v0 = ws_prefix
            else:
                sign_step_idx = k0
                prefix_before_v0 = full_text[b0:v0] if b0 < v0 else ""
        else:
            sign_step_idx = k0
            prefix_before_v0 = full_text[b0:v0] if b0 < v0 else ""

        cands_sign = _cand_probs(sign_step_idx, prefix_req=prefix_before_v0)
        p_neg = p_nonneg_delim = p_pos_gt0 = p_lead0 = p_z_tok = 0.0
        for s_c, pr in cands_sign:
            rem = s_c[len(prefix_before_v0) :] if prefix_before_v0 else s_c
            rs = rem.strip()
            # Handle compact `":"`, spaced `": "`, and split `" "` delimiter tokens cleanly.
            if rs == "" and (
                prefix_before_v0.rstrip().endswith(":")
                or (prefix_before_v0 != "" and prefix_before_v0.strip() == "")
            ):
                p_nonneg_delim += pr
            elif rs.startswith("-"):
                p_neg += pr
            elif rs in ("0.0", "0.00"):
                p_z_tok += pr
            elif rs in ("0", "0."):
                p_lead0 += pr
            elif rs and rs[0] in "123456789":
                p_pos_gt0 += pr
            elif rs.startswith("0.") and len(rs) >= 3 and rs[2] in "123456789":
                p_pos_gt0 += pr

        dot_pos = full_text.find(".", v0, v1)
        int_tok_idx = next(
            (
                i
                for i in val_toks
                if spans[i][1] > v0
                and (dot_pos < 0 or spans[i][0] < dot_pos)
                and any(ch.isdigit() for ch in pieces[i])
            ),
            None,
        )
        dec_tok_idx = next(
            (
                i
                for i in val_toks
                if dot_pos >= 0 and spans[i][0] > dot_pos and any(ch.isdigit() for ch in pieces[i])
            ),
            None,
        )

        p_int0 = 0.5
        if int_tok_idx is not None:
            ic = _cand_probs(int_tok_idx)
            zi = sum(pr for s_c, pr in ic if s_c.strip()[:1] in "0123456789")
            if zi > 1e-9:
                p_int0 = sum(pr for s_c, pr in ic if s_c.strip().startswith("0")) / zi

        p_dec0 = 0.5
        if dec_tok_idx is not None:
            dc = _cand_probs(dec_tok_idx)
            zd = sum(pr for s_c, pr in dc if s_c.strip()[:1] in "0123456789")
            if zd > 1e-9:
                p_dec0 = sum(pr for s_c, pr in dc if s_c.strip().startswith("0")) / zd

        vf = float(v_str)
        if p_nonneg_delim > 0.0:
            z_s = p_neg + p_nonneg_delim
            q_neg = (p_neg / z_s) if z_s > 1e-9 else (1.0 if v_str.startswith("-") else 0.0)
            q_nn = 1.0 - q_neg
            if v_str.startswith("-"):
                pz_g = p_int0 * p_dec0 if v_str.startswith("-0.") else 0.0
                p_down = q_neg * (1.0 - pz_g)
                p_zero = q_neg * pz_g + q_nn * 0.5
                p_up = q_nn * 0.5
            else:
                pz_g = p_int0 * p_dec0 if v_str.startswith("0.") else 0.0
                p_up = q_nn * (1.0 - pz_g)
                p_zero = q_nn * pz_g + q_neg * 0.1
                p_down = q_neg * 0.9
        else:
            z0 = p_neg + p_pos_gt0 + p_lead0 + p_z_tok
            if z0 <= 1e-9:
                p_up = 1.0 if vf > 0 else 0.0
                p_down = 1.0 if vf < 0 else 0.0
                p_zero = 1.0 if vf == 0 else 0.0
            elif v_str.startswith("-0."):
                p_down = (p_neg * (1.0 - p_dec0)) / z0
                p_zero = (p_z_tok + p_neg * p_dec0 + p_lead0 * 0.5) / z0
                p_up = (p_pos_gt0 + p_lead0 * 0.5) / z0
            elif v_str.startswith("0."):
                p_down = p_neg / z0
                p_zero = (p_z_tok + p_lead0 * p_dec0) / z0
                p_up = (p_pos_gt0 + p_lead0 * (1.0 - p_dec0)) / z0
            else:
                p_down = p_neg / z0
                p_zero = (p_z_tok + p_lead0 * 0.5) / z0
                p_up = (p_pos_gt0 + p_lead0 * 0.5) / z0

        ent_steps: list[float] = []
        seen: set[int] = set()
        for s_idx, req in [(sign_step_idx, prefix_before_v0), (int_tok_idx, ""), (dec_tok_idx, "")]:
            if s_idx is None or s_idx in seen:
                continue
            seen.add(s_idx)
            cs = _cand_probs(s_idx, prefix_req=req)
            if cs:
                ent_steps.append(_step_entropy(cs))

        h_num = float(sum(ent_steps) / len(ent_steps)) if ent_steps else 0.0
        p_emit_dir = p_up if vf > 0 else (p_down if vf < 0 else p_zero)
        stats_out[gene] = {
            "p_up": round(max(0.0, min(1.0, p_up)), 4),
            "p_down": round(max(0.0, min(1.0, p_down)), 4),
            "p_zero": round(max(0.0, min(1.0, p_zero)), 4),
            "p_emit_dir": round(max(0.0, min(1.0, p_emit_dir)), 4),
            "h_num": round(h_num, 4),
            "h_sign": round(ent_steps[0] if ent_steps else 0.0, 4),
        }
    return stats_out


def dequantize_panel_with_logprobs(
    predictions_raw: dict[str, float],
    logprob_stats: dict[str, dict[str, float]] | None,
    *,
    max_abs_delta: float = 0.15,
    zero_step_scale: float = 0.10,
) -> tuple[dict[str, float], bool]:
    """Zero-extra-GPU quantization-boundary expected-value dequantization for single-sample panel calls."""
    if not logprob_stats:
        return dict(predictions_raw), False
    out: dict[str, float] = {}
    applied = False
    for g, raw_val in predictions_raw.items():
        if not _is_finite_number(raw_val):
            out[g] = 0.0
            continue
        gv = float(raw_val)
        st = logprob_stats.get(g)
        if not isinstance(st, dict) or abs(gv) > max_abs_delta:
            out[g] = round(gv, 4)
            continue
        raw_up = st.get("p_up", 0.0)
        raw_dn = st.get("p_down", 0.0)
        if not (_is_finite_number(raw_up) and _is_finite_number(raw_dn)):
            out[g] = round(gv, 4)
            continue
        p_up = float(raw_up)
        p_dn = float(raw_dn)
        p_net = _clamp_finite(p_up - p_dn, -1.0, 1.0, default=0.0)
        ev = zero_step_scale * p_net if abs(gv) < 1e-6 else abs(gv) * p_net
        out[g] = round(float(ev), 4)
        applied = True
    return out, applied


def lookup_biological_support(
    gene: str,
    *,
    ctx: dict[str, Any] | None = None,
    target_bin: str | None = None,
    modality: str = "CRISPR knockout",
) -> dict[str, Any]:
    """Check built-in core gene whitelist, context baseline, and HGNC-format syntax honestly."""
    raw_orig = str(gene or "").strip()
    raw_up = raw_orig.upper()
    base_up = _strip_single_pert_decorations(raw_orig)
    g_canon = canonicalize_symbol(base_up)
    raw_canon = canonicalize_symbol(raw_up)
    synthetic_flag = bool(_SYNTHETIC_GENE_RE.match(raw_up) or _SYNTHETIC_GENE_RE.match(base_up))
    ensembl_flag = bool(is_ensembl_id(raw_up) or is_ensembl_id(base_up))
    is_genetic = any(
        k in str(modality or "").lower()
        for k in ("crispr", "knock", "shrna", "sirna", "gene", "overexpr")
    )

    ctx_known = False
    if isinstance(ctx, dict):
        ranked = ctx.get("baseline_genes_ranked") or []
        bins = ctx.get("baseline_gene_bins") or {}
        candidates = (raw_up, raw_canon, base_up, g_canon)
        if any(c in bins for c in candidates) or (
            isinstance(ranked, list) and any(c in ranked for c in candidates)
        ):
            ctx_known = True

    in_core = any(c in _CORE_GENE_WHITELIST for c in (raw_up, raw_canon, base_up, g_canon))
    if synthetic_flag:
        symbol_accepted = False
        support_source = "rejected_synthetic_pattern"
    elif ensembl_flag:
        symbol_accepted = False
        support_source = "rejected_ensembl_id"
    elif is_non_gene_drug_or_compound(raw_up) or is_non_gene_drug_or_compound(base_up):
        symbol_accepted = not is_genetic
        support_source = "non_genetic_perturbation" if not is_genetic else "non_gene_stimulus_with_genetic_modality"
    elif not is_genetic:
        symbol_accepted = bool(raw_up)
        support_source = "non_genetic_perturbation"
    elif in_core:
        symbol_accepted = True
        support_source = "core_whitelist"
    elif ctx_known:
        symbol_accepted = True
        support_source = "context_baseline"
    elif _VALID_SYMBOL_SYNTAX_RE.match(base_up) or _VALID_SYMBOL_SYNTAX_RE.match(raw_up):
        symbol_accepted = True
        support_source = "syntax_plausible_unverified"
    else:
        symbol_accepted = False
        support_source = "rejected_invalid_symbol_syntax"

    eff_target_bin = target_bin or "unknown"
    if eff_target_bin == "unknown" and is_genetic and _OLFACTORY_RE.fullmatch(base_up) and not ctx_known:
        if isinstance(ctx, dict) and ctx.get("is_builtin"):
            eff_target_bin = "absent_or_unexpressed"

    return {
        "gene": raw_up,
        "canonical_symbol": g_canon,
        "in_core_whitelist": bool(in_core),
        "in_context_baseline": bool(ctx_known),
        "symbol_accepted": bool(symbol_accepted),
        "symbol_check_source": support_source,
        "target_baseline_bin": eff_target_bin,
    }


def assess_panel_confidence(
    *,
    intervention: str,
    panel: list[str],
    predictions_raw: dict[str, float],
    parsed_samples: list[dict[str, float]] | None = None,
    logprob_stats: dict[str, dict[str, float]] | None = None,
    mode: str = "singles",
    modality: str = "CRISPR knockout",
    n_shots: int = 0,
    shots_deltas: list[dict[str, float]] | None = None,
    delta_state_a: dict[str, float] | None = None,
    ctx: dict[str, Any] | None = None,
    target_bin: str | None = None,
    calibrator_path: Path | None = None,
    intervals_target: str = "panel",
) -> dict[str, Any]:
    """Compute 2-axis `predicted_activity` x `epistemic_confidence` and honest `PI80` intervals."""
    cal, is_valid_cal, cal_warning = resolve_calibrator(calibrator_path)
    n_genes = len(panel)
    if n_genes == 0:
        return {
            "predicted_activity": "inert",
            "epistemic_confidence": "insufficient_evidence",
            "confidence_score": 0.0,
            "pi80_available": False,
            "pi80_calibrated": False,
            "calibration_status": "uncalibrated_empty_panel",
            "calibrator_source": cal.get("calibrator_source", "uncalibrated_heuristic_fallback"),
            "calibrator_warning": cal_warning,
            "intervals_target": intervals_target,
            "confidence_rationale": "Empty readout panel; no prediction can be scored.",
            "gene_intervals_80": {},
            "gene_halfwidth_80": {},
            "signals": {},
        }

    def _fail_closed_invalid(reason: str) -> dict[str, Any]:
        return {
            "predicted_activity": "inert",
            "epistemic_confidence": "insufficient_evidence",
            "confidence_score": 0.0,
            "pi80_available": False,
            "pi80_calibrated": False,
            "calibration_status": "invalid_non_finite_input",
            "calibrator_source": cal.get("calibrator_source", "uncalibrated_heuristic_fallback"),
            "calibrator_warning": cal_warning,
            "intervals_target": intervals_target,
            "confidence_rationale": reason,
            "gene_intervals_80": {},
            "gene_halfwidth_80": {},
            "signals": {"non_finite_input_rejected": True},
        }

    if type(n_shots) is not int or n_shots < 0:
        return _fail_closed_invalid("Invalid non-integer or negative n_shots; failing closed.")

    raw_vals: list[float] = []
    for g in panel:
        v = predictions_raw.get(g, 0.0)
        if not _is_finite_number(v):
            return _fail_closed_invalid("Non-finite prediction value detected; failing closed.")
        raw_vals.append(float(v))
    if any(not _is_finite_number(v) for v in predictions_raw.values()):
        return _fail_closed_invalid("Non-finite prediction value detected; failing closed.")

    y_hat = np.array(raw_vals, dtype=np.float64)
    pred_rms = _safe_rms(y_hat)
    pred_max_abs = float(np.max(np.abs(y_hat)))
    if not (math.isfinite(pred_rms) and math.isfinite(pred_max_abs)):
        return _fail_closed_invalid("Non-finite prediction norm detected; failing closed.")

    act_th = cal["activity_thresholds_rms"]
    if pred_rms < float(act_th["inert"]) and pred_max_abs < 0.15:
        predicted_activity = "inert"
    elif pred_rms < float(act_th["weak"]):
        predicted_activity = "weak"
    elif pred_rms < float(act_th["moderate"]):
        predicted_activity = "moderate"
    else:
        predicted_activity = "strong"

    bio = lookup_biological_support(
        intervention, ctx=ctx, target_bin=target_bin, modality=modality
    )

    rmat_list: list[list[float]] = []
    if parsed_samples and len(parsed_samples) >= 2:
        for sp in parsed_samples:
            if isinstance(sp, dict) and all(g in sp for g in panel):
                row_sp: list[float] = []
                for g in panel:
                    if not _is_finite_number(sp[g]):
                        return _fail_closed_invalid("Non-finite rollout sample value detected; failing closed.")
                    row_sp.append(float(sp[g]))
                rmat_list.append(row_sp)
    has_rollouts = len(rmat_list) >= 2
    if has_rollouts:
        rmat = np.asarray(rmat_list, dtype=np.float64)
        r_std = np.std(rmat, axis=0, ddof=1)
        r_mean = np.mean(rmat, axis=0)
        if not (bool(np.all(np.isfinite(r_std))) and bool(np.all(np.isfinite(r_mean)))):
            return _fail_closed_invalid("Rollout dispersion overflowed to non-finite values; failing closed.")
        corrs = [
            _safe_pearson(rmat[i], rmat[j])
            for i in range(rmat.shape[0])
            for j in range(i + 1, rmat.shape[0])
        ]
        coss = [
            _safe_cosine(rmat[i], rmat[j])
            for i in range(rmat.shape[0])
            for j in range(i + 1, rmat.shape[0])
        ]
        rollout_corr_agree: float | None = float(np.mean(corrs))
        rollout_cos_agree: float | None = float(np.mean(coss))
        noise_rms: float | None = _safe_rms(r_std)
        ens_rms = _safe_rms(r_mean)
        rollout_snr: float | None = ens_rms / (noise_rms + 0.05)
        rel_r_std: float | None = noise_rms / (ens_rms + 0.08)
        if not all(
            math.isfinite(x)
            for x in (rollout_corr_agree, rollout_cos_agree, noise_rms, ens_rms, rollout_snr, rel_r_std)
        ):
            return _fail_closed_invalid("Non-finite rollout agreement metric detected; failing closed.")
    else:
        r_std = None
        rollout_corr_agree = None
        rollout_cos_agree = None
        noise_rms = None
        rollout_snr = None
        rel_r_std = None

    lp = logprob_stats or {}
    h_nums: list[float] = []
    p_dirs: list[float] = []
    for g in panel:
        if g in lp and isinstance(lp[g], dict):
            if "h_num" in lp[g]:
                if not _is_finite_number(lp[g]["h_num"]):
                    return _fail_closed_invalid("Non-finite logprob entropy detected; failing closed.")
                h_nums.append(float(lp[g]["h_num"]))
            if "p_emit_dir" in lp[g]:
                if not _is_finite_number(lp[g]["p_emit_dir"]):
                    return _fail_closed_invalid("Non-finite logprob directional probability detected; failing closed.")
                p_dirs.append(float(lp[g]["p_emit_dir"]))
    has_logprobs = len(h_nums) >= max(1, n_genes // 2) and len(p_dirs) >= max(1, n_genes // 2)
    mean_h_num = float(np.mean(h_nums)) if has_logprobs else None
    mean_p_dir = float(np.mean(p_dirs)) if has_logprobs else None
    if has_logprobs and not (math.isfinite(mean_h_num or 0.0) and math.isfinite(mean_p_dir or 0.0)):
        return _fail_closed_invalid("Logprob statistics overflowed to non-finite values; failing closed.")

    has_state_a = isinstance(delta_state_a, dict) and len(delta_state_a) > 0
    if has_state_a:
        assert delta_state_a is not None
        if any(not _is_finite_number(v) for v in delta_state_a.values()):
            return _fail_closed_invalid("Non-finite State A delta detected; failing closed.")
        y_a = np.array([float(delta_state_a.get(g, 0.0)) for g in panel], dtype=np.float64)
        state_a_rms = _safe_rms(y_a)
        if not math.isfinite(state_a_rms):
            return _fail_closed_invalid("Non-finite State A RMS detected; failing closed.")
    else:
        y_a = None
        state_a_rms = 0.0

    shot_scales: list[float] = []
    if shots_deltas and len(shots_deltas) >= 5:
        for sd in shots_deltas:
            if isinstance(sd, dict):
                sd_vals: list[float] = []
                for g in panel:
                    if g in sd:
                        if not _is_finite_number(sd[g]):
                            return _fail_closed_invalid("Non-finite shot delta detected; failing closed.")
                        sd_vals.append(float(sd[g]))
                vals = np.array(sd_vals, dtype=np.float64)
                if vals.size >= 3:
                    rms_sd = _safe_rms(vals)
                    if not math.isfinite(rms_sd):
                        return _fail_closed_invalid("Shot delta RMS overflowed to non-finite value; failing closed.")
                    shot_scales.append(rms_sd)
    pred_mad = float(np.median(np.abs(y_hat - np.median(y_hat)))) * 1.4826
    sa_mad = float(np.median(np.abs(y_a - np.median(y_a)))) * 1.4826 if y_a is not None else 0.0
    if not (math.isfinite(pred_mad) and math.isfinite(sa_mad)):
        return _fail_closed_invalid("Non-finite MAD scale detected; failing closed.")
    sc = cal["conformal"]["sigma_coeffs"]
    floor_s = float(sc["assay_scale_floor"])

    if len(shot_scales) >= 5:
        emp_shot_scale = float(np.median(shot_scales))
        assay_scale = max(floor_s, 0.65 * emp_shot_scale + 0.35 * max(pred_rms, state_a_rms))
        scale_status = "calibrated_assay_scale"
    elif has_state_a:
        assay_scale = max(floor_s, 0.55 * max(pred_rms, pred_mad) + 0.45 * max(state_a_rms, sa_mad))
        scale_status = "calibrated_state_a_scale"
    else:
        assay_scale = max(floor_s, max(pred_rms, pred_mad))
        scale_status = "uncalibrated_no_assay_scale"
    if not math.isfinite(assay_scale):
        return _fail_closed_invalid("Assay scale overflowed to non-finite value; failing closed.")

    is_cs = (mode in ("cross_state", "icba_cross_state", "icba_state_shift")) or has_state_a
    if is_cs and n_shots == 0:
        scale_status = "uncalibrated_zero_bridge_transfer"
    calibration_status = scale_status if is_valid_cal else "uncalibrated_default_fallback"

    if is_cs:
        regime = "cross_state"
    elif n_shots >= 5:
        regime = "few_shot_singles"
    else:
        regime = "zero_shot_singles"

    is_ood_ctx = bool(isinstance(ctx, dict) and ctx.get("is_builtin") is False)
    q80 = float(cal["conformal"]["q80_by_regime"][regime])
    if is_ood_ctx and n_shots < 5:
        q80 *= 1.45
    min_hw = 0.22 if (regime == "zero_shot_singles" and n_shots < 5 and not has_state_a) else 0.0
    if is_ood_ctx and n_shots < 5:
        min_hw = max(min_hw, 0.35)

    q_vals_rounded = [round(float(v), 1) for v in y_hat]
    nz_q = [v for v in q_vals_rounded if abs(v) >= 0.05]
    most_common_frac = (
        max(nz_q.count(v) for v in set(nz_q)) / float(n_genes) if (nz_q and n_genes >= 6) else 0.0
    )
    constant_collapse = bool(
        n_shots < 5 and not has_state_a and n_genes >= 6 and most_common_frac >= 0.80 and float(np.std(y_hat)) < 0.12
    )
    low_dir_certainty = bool(
        n_shots < 5 and not has_state_a and mean_p_dir is not None and mean_p_dir < 0.65
    )

    gene_intervals_80: dict[str, list[float]] = {}
    gene_halfwidth_80: dict[str, float] = {}
    for i, g in enumerate(panel):
        yh_g = float(y_hat[i])
        rstd_g = float(r_std[i]) if r_std is not None else (0.10 * assay_scale)
        h_g = float((lp.get(g) or {}).get("h_num", 0.0)) if has_logprobs else 0.0
        t_h = float(sc.get("logprob_h_scale", 0.15)) * h_g * assay_scale
        if not math.isfinite(t_h):
            return _fail_closed_invalid("Conformal interval width overflowed to non-finite value; failing closed.")
        sig_g = math.hypot(
            float(sc["assay_scale"]) * assay_scale,
            float(sc["rollout_std"]) * rstd_g,
            float(sc["abs_pred"]) * abs(yh_g),
            t_h,
        )
        raw_hw = max(min_hw, q80 * sig_g)
        if constant_collapse or low_dir_certainty:
            raw_hw = max(raw_hw, abs(yh_g) + 0.08)
        if not (math.isfinite(sig_g) and math.isfinite(raw_hw) and math.isfinite(yh_g - raw_hw) and math.isfinite(yh_g + raw_hw)):
            return _fail_closed_invalid("Conformal interval width overflowed to non-finite value; failing closed.")
        hw = round(raw_hw, 3)
        gene_halfwidth_80[g] = hw
        gene_intervals_80[g] = [round(yh_g - hw, 3), round(yh_g + hw, 3)]

    if not bio["symbol_accepted"]:
        epistemic_confidence = "insufficient_evidence"
        conf_score = 0.0
    else:
        shots_term = min(1.0, math.log1p(max(0, int(n_shots))) / math.log1p(35.0))
        sa_term = math.tanh(state_a_rms / 0.25) if has_state_a else 0.0
        if is_cs and n_shots == 0:
            sa_term *= 0.30
        pdir_term = float(mean_p_dir) if mean_p_dir is not None else 0.55

        if has_rollouts:
            mw = cal["monotone_weights"]
            corr_val = rollout_corr_agree if rollout_corr_agree is not None else 0.0
            snr_val = rollout_snr if rollout_snr is not None else 0.0
            rel_val = rel_r_std if rel_r_std is not None else 1.0
            raw_s = (
                float(mw["rollout_corr_agree"]) * max(0.0, corr_val)
                + float(mw["rollout_snr_tanh"]) * math.tanh(snr_val / 1.5)
                + float(mw["rollout_rel_precision"]) * max(0.0, 1.0 - rel_val)
                + float(mw["logprob_dir_prob"]) * pdir_term
                + float(mw["state_a_anchor"]) * sa_term
                + float(mw["shots_bonus_cap"]) * shots_term
            )
        else:
            sw = cal["single_sample_weights"]
            low_ent = max(0.0, 1.0 - float(mean_h_num) / 1.0) if mean_h_num is not None else 0.45
            raw_s = (
                float(sw["logprob_dir_prob"]) * pdir_term
                + float(sw["logprob_low_entropy"]) * low_ent
                + float(sw["state_a_anchor"]) * sa_term
                + float(sw["shots_bonus_cap"]) * shots_term
            )

        if not math.isfinite(raw_s):
            return _fail_closed_invalid("Non-finite confidence score detected; failing closed.")
        th = cal["tier_thresholds"]
        conf_score = _clamp_finite(raw_s, 0.0, 1.0, default=0.0)
        cap_at_medium = (not has_rollouts and not has_state_a and n_shots < 5) or (is_cs and n_shots == 0)
        if bio["target_baseline_bin"] == "absent_or_unexpressed":
            conf_score = min(conf_score, float(th["medium"]) - 0.05)
            epistemic_confidence = "low"
        elif (is_ood_ctx and n_shots < 5) or constant_collapse or low_dir_certainty:
            conf_score = min(conf_score, min(0.35, float(th["medium"]) - 0.01))
            epistemic_confidence = "low"
        elif conf_score >= float(th["high"]) and not cap_at_medium:
            epistemic_confidence = "high"
        elif conf_score >= float(th["medium"]):
            epistemic_confidence = "medium"
        else:
            epistemic_confidence = "low"

    reasons: list[str] = []
    if not bio["symbol_accepted"]:
        reasons.append(
            f"Target symbol '{bio['gene']}' failed symbol validation ({bio['symbol_check_source']}); "
            "prediction has insufficient biological evidence."
        )
    else:
        if has_rollouts and rollout_corr_agree is not None:
            if rollout_corr_agree >= 0.70:
                reasons.append(f"Tight multi-rollout consensus (r={rollout_corr_agree:.2f}, SNR={rollout_snr:.2f}).")
            elif rollout_corr_agree >= 0.35:
                reasons.append(f"Moderate multi-rollout agreement (r={rollout_corr_agree:.2f}).")
            else:
                reasons.append(
                    f"High rollout dispersion across samples (r={rollout_corr_agree:.2f}); treat direction cautiously."
                )
        else:
            reasons.append("Single deterministic rollout (pass num_samples=4 for empirical rollout dispersion).")

        if has_logprobs and mean_p_dir is not None and mean_h_num is not None:
            reasons.append(
                f"Numeric token directional certainty {mean_p_dir:.0%} (mean digit entropy {mean_h_num:.2f})."
            )
        if has_state_a:
            reasons.append(f"Anchored on measured State A profile (RMS={state_a_rms:.2f}).")
        if is_cs and n_shots == 0:
            reasons.append("Zero paired bridges supplied; cross-state transfer is uncalibrated and capped below high confidence.")
        if n_shots > 0:
            reasons.append(f"Calibrated in-context with {n_shots} pilot perturbations from the target assay.")
        if isinstance(ctx, dict) and ctx.get("is_builtin") is False:
            reasons.append(
                f"Target context '{ctx.get('cell_type') or ctx.get('id')}' is outside built-in reference contexts; confidence capped at low and PI80 widened until >=5 target-context shots/bridges are provided."
            )
        if constant_collapse:
            reasons.append("Detected uniform/constant zero-shot panel vector collapse; confidence downgraded to low and PI80 widened to bracket zero.")
        elif low_dir_certainty:
            reasons.append("Low numeric-token directional certainty (<65%); PI80 widened to bracket zero and confidence downgraded to low.")
        if bio["target_baseline_bin"] == "absent_or_unexpressed":
            reasons.append("Target appears unexpressed in baseline context; knockout effect may be minimal.")
        if not is_valid_cal:
            reasons.append("PI80 intervals use uncalibrated heuristic fallback scale.")

    return {
        "predicted_activity": predicted_activity,
        "epistemic_confidence": epistemic_confidence,
        "confidence_score": round(conf_score, 4),
        "pi80_available": True,
        "pi80_calibrated": bool(is_valid_cal and scale_status not in ("uncalibrated_no_assay_scale", "uncalibrated_zero_bridge_transfer")),
        "calibration_status": calibration_status,
        "calibrator_source": cal.get("calibrator_source", "uncalibrated_heuristic_fallback"),
        "calibrator_warning": cal_warning,
        "intervals_target": intervals_target,
        "conformal_regime": regime,
        "conformal_q80": round(q80, 4),
        "median_halfwidth_80": round(float(np.median(list(gene_halfwidth_80.values()))), 3),
        "confidence_rationale": " ".join(reasons),
        "gene_intervals_80": gene_intervals_80,
        "gene_halfwidth_80": gene_halfwidth_80,
        "signals": {
            "pred_rms": round(pred_rms, 4),
            "pred_max_abs": round(pred_max_abs, 4),
            "assay_scale": round(assay_scale, 4),
            "rollout_samples": len(rmat_list) if has_rollouts else 1,
            "rollout_corr_agree": round(rollout_corr_agree, 4) if rollout_corr_agree is not None else None,
            "rollout_cos_agree": round(rollout_cos_agree, 4) if rollout_cos_agree is not None else None,
            "rollout_snr": round(rollout_snr, 4) if rollout_snr is not None else None,
            "rollout_noise_rms": round(noise_rms, 4) if noise_rms is not None else None,
            "logprobs_available": has_logprobs,
            "logprob_mean_h_num": round(mean_h_num, 4) if mean_h_num is not None else None,
            "logprob_mean_p_dir": round(mean_p_dir, 4) if mean_p_dir is not None else None,
            "n_shots": int(n_shots),
            "has_state_a": has_state_a,
            "state_a_rms": round(state_a_rms, 4) if has_state_a else None,
            "biological_support": bio,
        },
    }


def assess_deg_health(
    *,
    intervention: str,
    up_consensus: list[dict[str, Any]],
    down_consensus: list[dict[str, Any]],
    raw_up_lists: list[list[str]],
    raw_down_lists: list[list[str]],
    consensus_method: str = "signed_contrastive_rrf",
    modality: str = "CRISPR knockout",
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic health & consensus summary for ranked DEG predictions (never claims PI80)."""
    bio = lookup_biological_support(intervention, ctx=ctx, modality=modality)
    up_genes = [r["gene"] for r in up_consensus]
    dn_genes = [r["gene"] for r in down_consensus]
    all_genes = up_genes + dn_genes
    n_total = len(all_genes)

    raw_up_set = {g for lst in raw_up_lists for g in lst}
    raw_dn_set = {g for lst in raw_down_lists for g in lst}
    raw_union = len(raw_up_set | raw_dn_set)
    collision_frac = float(len(raw_up_set & raw_dn_set)) / float(max(1, raw_union))

    is_ribo_pert = is_housekeeping_gene(intervention)
    hk_cnt = sum(1 for g in all_genes if is_housekeeping_gene(g))
    hk_frac = float(hk_cnt) / float(max(1, n_total))

    top_rows = up_consensus[:20] + down_consensus[:20]
    raw_cons_vals: list[float] = []
    non_finite_cons = False
    for r in top_rows:
        cv = r.get("consensus", 1.0)
        if not _is_finite_number(cv):
            non_finite_cons = True
            break
        raw_cons_vals.append(float(cv))
    mean_cons = float(np.mean(raw_cons_vals)) if raw_cons_vals else 0.0
    if non_finite_cons or not math.isfinite(mean_cons):
        return {
            "epistemic_confidence": "insufficient_evidence",
            "confidence_score": 0.0,
            "pi80_available": False,
            "pi80_calibrated": False,
            "calibration_status": "invalid_non_finite_input",
            "n_up": len(up_genes),
            "n_down": len(dn_genes),
            "valid_up_samples": len(raw_up_lists),
            "valid_down_samples": len(raw_down_lists),
            "raw_up_down_collision_frac": round(collision_frac, 4),
            "housekeeping_frac": round(hk_frac, 4),
            "top20_mean_consensus": 0.0,
            "warnings": ["Non-finite DEG consensus value detected; failing closed."],
            "biological_support": bio,
        }

    missing_up = len(raw_up_lists) == 0
    missing_dn = len(raw_down_lists) == 0
    min_dir_samples = min(len(raw_up_lists), len(raw_down_lists))

    warnings: list[str] = []
    if missing_up:
        warnings.append("All UP-direction completions were rejected or truncated; UP list is missing.")
    if missing_dn:
        warnings.append("All DOWN-direction completions were rejected or truncated; DOWN list is missing.")
    if collision_frac > 0.20:
        method = "Signed-Contrastive RRF" if consensus_method == "signed_contrastive_rrf" else "Borda rank"
        warnings.append(f"Raw up/down overlap was {collision_frac:.0%}. {method} resolved conflicting directions.")
    if not is_ribo_pert and hk_frac > 0.25:
        warnings.append(
            f"Elevated ribosomal/mitochondrial fraction ({hk_frac:.0%}); verify baseline gene list filtering."
        )

    if not bio["symbol_accepted"]:
        tier = "insufficient_evidence"
        score = 0.0
    else:
        raw_deg_score = (
            0.55 * mean_cons
            + 0.25 * (1.0 - min(1.0, collision_frac * 2.0))
            + 0.20 * (1.0 if n_total >= 5 else 0.4)
        )
        if not is_ribo_pert and hk_frac > 0.25:
            raw_deg_score -= 0.35
        if missing_up or missing_dn:
            raw_deg_score = min(raw_deg_score, 0.35)
        if not math.isfinite(raw_deg_score):
            tier = "insufficient_evidence"
            score = 0.0
        else:
            score = _clamp_finite(raw_deg_score, 0.0, 1.0, default=0.0)
            if missing_up or missing_dn or collision_frac > 0.35:
                score = min(score, 0.34)
                tier = "low"
            elif min_dir_samples < 2 and score >= 0.62:
                tier = "medium"
            elif score >= 0.62:
                tier = "high"
            elif score >= 0.36:
                tier = "medium"
            else:
                tier = "low"

    return {
        "epistemic_confidence": tier,
        "confidence_score": round(score, 4),
        "pi80_available": False,
        "pi80_calibrated": False,
        "calibration_status": "heuristic_deg_health",
        "n_up": len(up_genes),
        "n_down": len(dn_genes),
        "valid_up_samples": len(raw_up_lists),
        "valid_down_samples": len(raw_down_lists),
        "raw_up_down_collision_frac": round(collision_frac, 4),
        "housekeeping_frac": round(hk_frac, 4),
        "top20_mean_consensus": round(mean_cons, 4),
        "warnings": warnings,
        "biological_support": bio,
    }

"""Free CPU-only BYOD assay preflight diagnostics, unit auditing, and label-free shot selection.

All functions in this module are strictly deterministic, CPU-only, and never inspect
held-out ground-truth vectors when selecting shots or checking data readiness.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from .prompts import (
    COMMON_HGNC_ALIASES,
    canonicalize_symbol,
    extract_sibling_keys,
    is_ensembl_id,
    is_non_gene_stimulus,
    is_valid_gene_format,
    pathway_pct_header,
    q1,
)


def build_context_from_control_expression(
    control_expr: dict[str, float],
    *,
    lab_context: str = "Custom single-cell perturbation assay",
    cell_type: str = "",
    condition: str = "unstimulated",
    species: str = "human",
    assay: str = "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
    default_modality: str = "CRISPR knockout",
    expr_threshold: float = 0.0,
    max_ranked_genes: int = 650,
) -> dict[str, Any]:
    """Build a leak-free custom context dict directly from `{gene: mean_control_expr}`."""
    if not isinstance(control_expr, dict) or not control_expr:
        raise ValueError("`control_expr` must be a non-empty dict mapping gene symbol -> numeric control expression.")

    cleaned: list[tuple[str, float]] = []
    for raw_g, raw_v in control_expr.items():
        gu = str(raw_g).strip().upper()
        if not gu:
            continue
        if type(raw_v) is bool or not isinstance(raw_v, (int, float)):
            raise ValueError(f"`control_expr[{raw_g!r}]` must be a finite number, got {raw_v!r}.")
        fv = float(raw_v)
        if not math.isfinite(fv):
            raise ValueError(f"`control_expr[{raw_g!r}]` must be finite, got {raw_v!r}.")
        if fv > float(expr_threshold):
            cleaned.append((gu, fv))

    if not cleaned:
        raise ValueError(f"No expressed genes found with control expression > {expr_threshold}.")

    cleaned.sort(key=lambda kv: (-kv[1], kv[0]))
    full_ranked = [g for g, _ in cleaned]
    n_expr = len(full_ranked)
    gene_bins: dict[str, str] = {}
    for idx, g in enumerate(full_ranked):
        frac = idx / float(n_expr)
        if frac < 0.05:
            gene_bins[g] = "top5"
        elif frac < 0.25:
            gene_bins[g] = "high"
        elif frac < 0.60:
            gene_bins[g] = "mid"
        else:
            gene_bins[g] = "low"

    return {
        "id": "CUSTOM",
        "cell_type": cell_type.strip() or lab_context,
        "lab_context": lab_context.strip() or "Custom single-cell perturbation assay",
        "condition": condition.strip() or "unstimulated",
        "species": species.strip() or "human",
        "assay": assay,
        "default_modality": default_modality,
        "baseline_pathway_pct": pathway_pct_header(full_ranked),
        "baseline_pathway_pct_provenance": "computed_from_control_expr",
        "baseline_genes_ranked": full_ranked[: max(1, int(max_ranked_genes))],
        "baseline_gene_bins": gene_bins,
        "n_expressed_genes": n_expr,
    }


def diagnose_delta_units(
    deltas_by_target: dict[str, dict[str, float]],
    panel: list[str],
    *,
    decimals: int = 1,
    label: str = "pilot deltas",
) -> dict[str, Any]:
    """Audit numeric distribution of perturbation delta vectors to catch common unit or sign bugs."""
    all_vals: list[float] = []
    by_gene: dict[str, list[float]] = {g: [] for g in panel}
    self_deltas: list[float] = []
    non_finite_count = 0

    # Note: strip index suffix (`#idx`) when checking on-target self-deltas in diagnose_delta_units.
    for tgt, dmap in deltas_by_target.items():
        if not isinstance(dmap, dict):
            continue
        tu = str(tgt).split("#", 1)[0].strip().upper()
        upper = {str(k).strip().upper(): v for k, v in dmap.items()}
        for g in panel:
            if g in upper and upper[g] is not None:
                raw_v = upper[g]
                if type(raw_v) is bool or not isinstance(raw_v, (int, float)):
                    non_finite_count += 1
                    continue
                fv = float(raw_v)
                if not math.isfinite(fv):
                    non_finite_count += 1
                    continue
                all_vals.append(fv)
                by_gene[g].append(fv)
                if g == tu:
                    self_deltas.append(fv)

    if not all_vals:
        return {
            "ok": False,
            "suspected_unit": "no_finite_values",
            "blocking_issues": [f"No finite numeric values found across panel in {label}."],
            "warnings": [],
            "stats": {"non_finite_entries": non_finite_count},
        }

    n_total = len(all_vals)
    abs_vals = sorted(abs(v) for v in all_vals)
    sorted_vals = sorted(all_vals)
    min_v = sorted_vals[0]
    max_v = sorted_vals[-1]
    med_v = sorted_vals[n_total // 2]
    med_abs = abs_vals[n_total // 2]
    p95_abs = abs_vals[min(n_total - 1, int(0.95 * n_total))]
    p99_abs = abs_vals[min(n_total - 1, int(0.99 * n_total))]
    max_abs = abs_vals[-1]

    n_neg = sum(1 for v in all_vals if v < -1e-9)
    frac_neg = n_neg / n_total
    nz_raw = [v for v in all_vals if abs(v) > 1e-6]
    n_nz = len(nz_raw)
    frac_nz_raw = n_nz / n_total
    frac_round_zero = (
        sum(1 for v in nz_raw if q1(v, decimals=decimals) == 0.0) / n_nz if n_nz > 0 else 0.0
    )

    blocking: list[str] = []
    warnings: list[str] = []
    suspected_unit = "log1p_cp10k_delta_plausible"

    if non_finite_count > 0:
        blocking.append(
            f"Found {non_finite_count} non-finite, boolean, or non-numeric entries across {label}."
        )

    if min_v >= 0.0 and 0.70 <= med_v <= 1.30 and frac_neg < 0.01:
        suspected_unit = "linear_fold_change"
        blocking.append(
            f"Values in {label} look like linear fold-change (min={min_v:.3f}, median={med_v:.3f}, 0% negative), "
            "NOT signed log1p(CP10k) deltas (perturbed - NTC)."
        )
    elif frac_neg < 0.02 and med_v > 0.20 and n_total >= 16:
        suspected_unit = "non_negative_expression_or_counts"
        blocking.append(
            f"Only {frac_neg * 100:.1f}% of values in {label} are negative (median={med_v:.3f}). "
            "Inputs look like absolute expression, counts, or p-values rather than signed deltas (perturbed - NTC)."
        )

    if max_abs > 8.0:
        suspected_unit = "unlogged_or_extreme_scale"
        blocking.append(
            f"max(|delta|)={max_abs:.2f} > 8.0 in {label}. Verify inputs are natural-log log1p(CP10k) differences "
            "(ln(1 + 10000*c_pert/N_pert) - ln(1 + 10000*c_ntc/N_ntc)), not raw counts or CPM/TPM."
        )
    elif p99_abs > 3.5 or (max_abs > 5.5 and p95_abs > 1.8):
        if suspected_unit == "log1p_cp10k_delta_plausible":
            suspected_unit = "possible_log2fc_or_bulk_scale"
        warnings.append(
            f"Heavy magnitude tail in {label} (p95={p95_abs:.2f}, p99={p99_abs:.2f}, max={max_abs:.2f}). "
            "Check whether inputs are DESeq2/Seurat log2FC rather than natural-log log1p(CP10k) deltas."
        )

    if len(deltas_by_target) >= 8 and len(panel) >= 6:
        gene_stds = [statistics.pstdev(vs) for vs in by_gene.values() if len(vs) >= 8]
        if gene_stds:
            near_unit_std = sum(1 for s in gene_stds if 0.85 <= s <= 1.15) / len(gene_stds)
            if near_unit_std >= 0.75 and med_abs >= 0.45:
                suspected_unit = "possible_zscore"
                warnings.append(
                    f"{near_unit_std * 100:.0f}% of panel genes in {label} have per-gene std in [0.85, 1.15] "
                    f"(median |x|={med_abs:.2f}). Inputs resemble z-scores rather than log1p(CP10k) deltas."
                )

    if frac_nz_raw >= 0.25 and frac_round_zero >= 0.85:
        warnings.append(
            f"{frac_round_zero * 100:.0f}% of non-zero deltas in {label} have |delta| < 0.05 and quantize to 0.0 at 1 decimal."
        )

    if len(self_deltas) >= 5:
        med_self = statistics.median(self_deltas)
        if med_self > 0.25:
            warnings.append(
                f"Across {len(self_deltas)} perturbed genes in {label}, median on-target delta is positive ({med_self:+.2f}). "
                "Verify sign convention is (perturbed - NTC) and not flipped (NTC - perturbed)."
            )

    return {
        "ok": len(blocking) == 0,
        "suspected_unit": suspected_unit,
        "blocking_issues": blocking,
        "warnings": warnings,
        "stats": {
            "n_values": n_total,
            "non_finite_entries": non_finite_count,
            "min": round(min_v, 4),
            "median": round(med_v, 4),
            "max": round(max_v, 4),
            "p95_abs": round(p95_abs, 4),
            "p99_abs": round(p99_abs, 4),
            "frac_negative": round(frac_neg, 4),
            "frac_nonzero_raw": round(frac_nz_raw, 4),
            "frac_nonzero_quantizing_to_zero": round(frac_round_zero, 4),
        },
    }


def _safe_float_or_zero(val: Any) -> float:
    if val is None or type(val) is bool:
        return 0.0
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return 0.0
    return fv if math.isfinite(fv) else 0.0


def _cosine_vec(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    v = sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)
    return float(v) if math.isfinite(v) else 0.0


def select_informative_shots(
    *,
    query_gene: str,
    pilot_records: list[dict[str, Any]],
    panel: list[str],
    max_shots: int = 35,
    mode: str = "singles",
    query_delta_state_a: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Select up to `max_shots` label-free pilot examples (zero State-B / eval-truth leak)."""
    q_raw = str(query_gene or "").strip()
    q_norm = q_raw.upper()
    q_canon = canonicalize_symbol(q_norm)
    q_sib_keys = extract_sibling_keys(q_raw)
    panel_up = [str(g).strip().upper() for g in panel]
    k = max(0, int(max_shots))
    if k == 0 or not pilot_records:
        return {"selected": [], "method": "none", "rationales": []}

    pool: list[dict[str, Any]] = []
    seen_canon: set[str] = {q_canon}
    for rec in pilot_records:
        raw_orig = str(rec.get("intervention") or rec.get("target") or "").strip()
        raw_g = raw_orig.upper()
        if not raw_g:
            continue
        gc = canonicalize_symbol(raw_g)
        if gc in seen_canon or not q_sib_keys.isdisjoint(extract_sibling_keys(raw_orig)):
            continue
        seen_canon.add(gc)
        pool.append(rec)

    if not pool:
        return {"selected": [], "method": "empty_after_query_exclusion", "rationales": []}

    if mode == "cross_state" and query_delta_state_a is not None:
        q_up = {str(key).strip().upper(): val for key, val in query_delta_state_a.items()}
        q_vec = [_safe_float_or_zero(q_up.get(g)) for g in panel_up]
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for rec in pool:
            da_raw = rec.get("delta_state_a") or {}
            da_up = {str(key).strip().upper(): val for key, val in da_raw.items()}
            va = [_safe_float_or_zero(da_up.get(g)) for g in panel_up]
            sim = _cosine_vec(va, q_vec)
            scored.append((sim, str(rec.get("intervention") or rec.get("target") or "").strip().upper(), rec))
        scored.sort(key=lambda item: (item[0], item[1]))
        chosen = scored[-k:]
        return {
            "selected": [item[2] for item in chosen],
            "method": "state_a_cosine_ascending",
            "rationales": [
                {"intervention": item[1], "state_a_cosine": round(item[0], 4)}
                for item in chosen
            ],
        }

    vecs: list[list[float]] = []
    norms: list[float] = []
    for rec in pool:
        dmap_raw = rec.get("delta") or rec.get("delta_state_b") or {}
        dmap_up = {str(key).strip().upper(): val for key, val in dmap_raw.items()}
        v = [_safe_float_or_zero(dmap_up.get(g)) for g in panel_up]
        vecs.append(v)
        norms.append(math.sqrt(sum(x * x for x in v)))

    if len(pool) <= k:
        ordered_idx = sorted(
            range(len(pool)),
            key=lambda i: (norms[i], str(pool[i].get("intervention") or pool[i].get("target") or "").upper()),
        )
    else:
        chosen_idx: list[int] = [max(range(len(pool)), key=lambda i: norms[i])]
        max_sim = [_cosine_vec(vecs[i], vecs[chosen_idx[0]]) for i in range(len(pool))]
        chosen_set = set(chosen_idx)
        while len(chosen_idx) < k:
            best_i = -1
            best_score = -1e18
            for i in range(len(pool)):
                if i in chosen_set:
                    continue
                div_gain = max(0.0, 1.0 - max(0.0, max_sim[i]))
                sc = div_gain * (0.25 + norms[i])
                if sc > best_score:
                    best_score = sc
                    best_i = i
            if best_i < 0:
                break
            chosen_idx.append(best_i)
            chosen_set.add(best_i)
            for i in range(len(pool)):
                if i not in chosen_set:
                    s = _cosine_vec(vecs[i], vecs[best_i])
                    if s > max_sim[i]:
                        max_sim[i] = s
        ordered_idx = sorted(
            chosen_idx,
            key=lambda i: (norms[i], str(pool[i].get("intervention") or pool[i].get("target") or "").upper()),
        )

    return {
        "selected": [pool[i] for i in ordered_idx],
        "method": "pilot_diverse_active",
        "rationales": [
            {
                "intervention": str(pool[i].get("intervention") or pool[i].get("target") or "").upper(),
                "pilot_l2_norm": round(norms[i], 4),
            }
            for i in ordered_idx
        ],
    }


def run_preflight_assay(
    *,
    panel: list[str],
    pilot_records: list[dict[str, Any]] = (),
    eval_interventions: list[str] = (),
    context: dict[str, Any] | None = None,
    task: str = "singles",
    control_mean_expr: dict[str, float] | None = None,
    max_shots_9b: int = 35,
) -> dict[str, Any]:
    """Run a free CPU-only preflight audit before running GPU predictions on CellType/Vivo-9B."""
    blocking: list[str] = []
    warnings: list[str] = []

    if not isinstance(panel, list):
        raise ValueError("`panel` must be a list of gene symbol strings.")

    clean_panel: list[str] = []
    malformed_panel_symbols: list[str] = []
    ensembl_hits: list[str] = []
    alias_hints: dict[str, str] = {}
    for raw in panel:
        if not isinstance(raw, str):
            malformed_panel_symbols.append(repr(raw))
            continue
        s = raw.strip().upper()
        if not s:
            continue
        if is_ensembl_id(s):
            ensembl_hits.append(s)
        elif not is_valid_gene_format(s):
            malformed_panel_symbols.append(s)
        if s in COMMON_HGNC_ALIASES and COMMON_HGNC_ALIASES[s] != s:
            alias_hints[s] = COMMON_HGNC_ALIASES[s]
        clean_panel.append(s)
    clean_panel = sorted(set(clean_panel))

    if not clean_panel:
        blocking.append("Panel is empty; supply at least 1 uppercase gene symbol.")
    if malformed_panel_symbols:
        blocking.append(
            f"Malformed gene symbol(s) in panel ({malformed_panel_symbols[:6]}). "
            "Expected uppercase HGNC-style symbols (e.g. 'STAT1', 'HLA-DRA')."
        )
    if 0 < len(clean_panel) < 8:
        warnings.append(
            f"Panel has only {len(clean_panel)} gene(s). Correlation metrics are noisy below 8 genes; "
            "consider expanding to 16-32 pathway markers or focusing on directional accuracy and MAE."
        )
    elif len(clean_panel) > 32:
        warnings.append(
            f"Panel has {len(clean_panel)} genes; 32 is the native panel size for Vivo-9B. "
            "Use `recommended_panel_32` below or `auto_chunk=True` in `predict_panel`."
        )

    pilot_entries: list[tuple[str, dict[str, float]]] = []
    pilot_state_a_entries: list[tuple[str, dict[str, float]]] = []
    pilot_state_b_entries: list[tuple[str, dict[str, float]]] = []
    complete_unique_pilots = 0
    pilot_canon: dict[str, str] = {}
    pilot_sib_owner: dict[str, str] = {}
    pilot_n_cells: list[int] = []
    non_gene_stimuli: list[str] = []

    if isinstance(context, dict) and context.get("is_builtin") is False:
        warnings.append(
            f"Context '{context.get('cell_type') or context.get('id')}' is out-of-distribution relative to built-in "
            "reference contexts; supply >=5 own-lab pilot shots (and control_mean_expr if available) for assay calibration."
        )

    for idx, rec in enumerate(pilot_records):
        if not isinstance(rec, dict):
            blocking.append(f"pilot_records[{idx}] must be an object with 'intervention' and delta values.")
            continue
        raw_val = rec.get("intervention") if rec.get("intervention") is not None else rec.get("target")
        if not isinstance(raw_val, str) or not raw_val.strip():
            blocking.append(f"pilot_records[{idx}] is missing a valid string 'intervention'.")
            continue
        raw_orig = raw_val.strip()
        raw_t = raw_orig.upper()
        if is_ensembl_id(raw_t):
            ensembl_hits.append(raw_t)
        if is_non_gene_stimulus(raw_t) and raw_t not in non_gene_stimuli:
            non_gene_stimuli.append(raw_t)
        if raw_t in COMMON_HGNC_ALIASES and COMMON_HGNC_ALIASES[raw_t] != raw_t:
            alias_hints[raw_t] = COMMON_HGNC_ALIASES[raw_t]
        tc = canonicalize_symbol(raw_t)
        t_sibs = extract_sibling_keys(raw_orig)
        is_dup_or_sib = False
        if tc in pilot_canon:
            warnings.append(f"Duplicate/alias pilot intervention detected: {raw_t} collides with {pilot_canon[tc]}.")
            is_dup_or_sib = True
        else:
            sib_hit = next((pilot_sib_owner[sk] for sk in t_sibs if sk in pilot_sib_owner), None)
            if sib_hit is not None:
                warnings.append(f"Sibling pilot intervention detected: {raw_t} overlaps {sib_hit}.")
                is_dup_or_sib = True
        pilot_canon.setdefault(tc, raw_t)
        for sk in t_sibs:
            pilot_sib_owner.setdefault(sk, raw_t)

        if task == "cross_state":
            da = rec.get("delta_state_a")
            db = rec.get("delta_state_b")
            row_complete = True
            if not isinstance(da, dict) or not da:
                blocking.append(f"pilot_records[{idx}] ({raw_t}) is missing 'delta_state_a' for cross_state preflight.")
                row_complete = False
            else:
                pilot_state_a_entries.append((f"{raw_t}#{idx}", da))
                da_up = {str(k).strip().upper() for k, v in da.items() if v is not None}
                miss_a = [g for g in clean_panel if g not in da_up]
                if miss_a:
                    blocking.append(
                        f"pilot_records[{idx}] ({raw_t}) delta_state_a is missing {len(miss_a)} panel gene(s) (e.g. {miss_a[:5]})."
                    )
                    row_complete = False
            if not isinstance(db, dict) or not db:
                blocking.append(f"pilot_records[{idx}] ({raw_t}) is missing 'delta_state_b' for cross_state preflight.")
                row_complete = False
            else:
                pilot_state_b_entries.append((f"{raw_t}#{idx}", db))
                pilot_entries.append((f"{raw_t}#{idx}", db))
                db_up = {str(k).strip().upper() for k, v in db.items() if v is not None}
                miss_b = [g for g in clean_panel if g not in db_up]
                if miss_b:
                    blocking.append(
                        f"pilot_records[{idx}] ({raw_t}) delta_state_b is missing {len(miss_b)} panel gene(s) (e.g. {miss_b[:5]})."
                    )
                    row_complete = False
            if row_complete and not is_dup_or_sib:
                complete_unique_pilots += 1
        else:
            dmap = rec.get("delta") or rec.get("deltas") or rec.get("delta_state_b") or rec.get("delta_state_a")
            if isinstance(dmap, dict):
                pilot_entries.append((f"{raw_t}#{idx}", dmap))
                d_up = {str(k).strip().upper() for k, v in dmap.items() if v is not None}
                miss_d = [g for g in clean_panel if g not in d_up]
                if miss_d:
                    blocking.append(
                        f"pilot_records[{idx}] ({raw_t}) delta is missing {len(miss_d)} panel gene(s) (e.g. {miss_d[:5]})."
                    )
                elif not is_dup_or_sib:
                    complete_unique_pilots += 1
            else:
                blocking.append(f"pilot_records[{idx}] ({raw_t}) is missing a numeric 'delta' mapping.")

        if "n_cells" in rec and rec["n_cells"] is not None:
            nc = rec["n_cells"]
            if type(nc) is not int or nc < 1:
                blocking.append(f"pilot_records[{idx}] ({raw_t}) has invalid n_cells={nc!r}; expected positive integer.")
            else:
                pilot_n_cells.append(nc)

    pilot_map = dict(pilot_entries)
    pilot_state_a_map = dict(pilot_state_a_entries)
    pilot_state_b_map = dict(pilot_state_b_entries)

    eval_raw_entries: list[str] = []
    for raw_g in eval_interventions:
        if not isinstance(raw_g, str) or not raw_g.strip():
            blocking.append(f"eval_interventions contains invalid non-string or empty entry: {raw_g!r}.")
            continue
        eval_raw_entries.append(raw_g.strip())

    eval_clean = [g.upper() for g in eval_raw_entries]
    leakage_overlaps: list[str] = []
    for raw_g in eval_raw_entries:
        g = raw_g.upper()
        if is_ensembl_id(g):
            ensembl_hits.append(g)
        if is_non_gene_stimulus(g) and g not in non_gene_stimuli:
            non_gene_stimuli.append(g)
        if g in COMMON_HGNC_ALIASES and COMMON_HGNC_ALIASES[g] != g:
            alias_hints[g] = COMMON_HGNC_ALIASES[g]
        gc = canonicalize_symbol(g)
        if gc in pilot_canon:
            leakage_overlaps.append(f"{g} == {pilot_canon[gc]}")
        else:
            sib_hit = next((pilot_sib_owner[sk] for sk in extract_sibling_keys(raw_g) if sk in pilot_sib_owner), None)
            if sib_hit is not None:
                leakage_overlaps.append(f"{g} ~= {sib_hit}")

    # Run Ensembl blocking check AFTER scanning panel, pilot_records, and eval_interventions.
    if ensembl_hits:
        unique_ens = list(dict.fromkeys(ensembl_hits))
        blocking.append(
            f"Ensembl IDs detected ({unique_ens[:6]}). Convert to official uppercase HGNC gene symbols first."
        )
    if leakage_overlaps:
        blocking.append(
            f"Anti-leakage violation: {len(leakage_overlaps)} eval target(s) overlap pilot_records "
            f"(including aliases/siblings/guides): {leakage_overlaps[:8]}. Remove them from pilot_records first."
        )
    if alias_hints:
        warnings.append(
            f"Non-canonical HGNC aliases detected: {dict(list(alias_hints.items())[:8])}. "
            "Canonical HGNC symbols improve model accuracy."
        )

    unit_audit_state_a: dict[str, Any] | None = None
    if task == "cross_state":
        unit_audit_state_a = (
            diagnose_delta_units(pilot_state_a_map, clean_panel, label="delta_state_a")
            if pilot_state_a_map and clean_panel
            else {
                "ok": True,
                "suspected_unit": "no_state_a_deltas_supplied",
                "blocking_issues": [],
                "warnings": [],
                "stats": {},
            }
        )
        unit_audit = (
            diagnose_delta_units(pilot_state_b_map, clean_panel, label="delta_state_b")
            if pilot_state_b_map and clean_panel
            else {
                "ok": True,
                "suspected_unit": "no_state_b_deltas_supplied",
                "blocking_issues": [],
                "warnings": [],
                "stats": {},
            }
        )
        blocking.extend(unit_audit_state_a.get("blocking_issues", []))
        warnings.extend(unit_audit_state_a.get("warnings", []))
        blocking.extend(unit_audit.get("blocking_issues", []))
        warnings.extend(unit_audit.get("warnings", []))
    else:
        unit_audit = (
            diagnose_delta_units(pilot_map, clean_panel, label="pilot deltas")
            if pilot_map and clean_panel
            else {
                "ok": True,
                "suspected_unit": "no_pilot_deltas_supplied",
                "blocking_issues": [],
                "warnings": [],
                "stats": {},
            }
        )
        blocking.extend(unit_audit.get("blocking_issues", []))
        warnings.extend(unit_audit.get("warnings", []))

    dead_genes: list[str] = []
    recommended_panel_32: list[str] | None = None
    if len(pilot_map) >= 4 and clean_panel:
        gene_vars: list[tuple[float, str]] = []
        for g in clean_panel:
            vals: list[float] = []
            for dmap in pilot_map.values():
                upper = {str(k).strip().upper(): v for k, v in dmap.items()}
                if g in upper and upper[g] is not None and type(upper[g]) is not bool:
                    try:
                        fv = float(upper[g])
                        if math.isfinite(fv):
                            vals.append(fv)
                    except (TypeError, ValueError):
                        pass
            sd = statistics.pstdev(vals) if len(vals) >= 2 else 0.0
            gene_vars.append((sd, g))
            if sd < 0.03:
                dead_genes.append(g)
        if dead_genes and len(dead_genes) >= max(2, len(clean_panel) // 3):
            warnings.append(
                f"{len(dead_genes)}/{len(clean_panel)} panel genes have near-zero variance (std < 0.03) across pilots "
                f"(e.g. {dead_genes[:6]})."
            )
        if len(clean_panel) > 32:
            gene_vars.sort(key=lambda item: (-item[0], item[1]))
            recommended_panel_32 = sorted(g for _, g in gene_vars[:32])

    built_ctx: dict[str, Any] | None = None
    if control_mean_expr is not None:
        try:
            ctx_in = context or {}
            lab_name = ctx_in.get("lab_context", "Custom single-cell perturbation assay")
            built_ctx = build_context_from_control_expression(
                control_mean_expr,
                lab_context=str(lab_name),
                cell_type=str(ctx_in.get("cell_type") or ""),
                condition=str(ctx_in.get("condition", "unstimulated")),
                species=str(ctx_in.get("species", "human")),
                assay=str(ctx_in.get("assay", "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC")),
                default_modality=str(ctx_in.get("default_modality", "CRISPR knockout")),
            )
            if ctx_in.get("genotype"):
                built_ctx["genotype"] = ctx_in["genotype"]
            if ctx_in.get("id"):
                built_ctx["id"] = ctx_in["id"]
        except ValueError as exc:
            blocking.append(f"Invalid control_mean_expr: {exc}")

    low_cell_count = sum(1 for c in pilot_n_cells if c < 20)
    if pilot_n_cells and low_cell_count > 0:
        warnings.append(
            f"{low_cell_count}/{len(pilot_n_cells)} pilot perturbations have n_cells < 20 "
            f"(median={int(statistics.median(pilot_n_cells))}). Low-cell pseudobulks carry higher sampling noise."
        )

    n_pilot = complete_unique_pilots
    if n_pilot > max_shots_9b:
        warnings.append(
            f"Supplied {n_pilot} complete unique pilot records; local CellType/Vivo-9B ICBA uses up to {max_shots_9b} diverse shots per call."
        )
    rec_shots = min(n_pilot, max_shots_9b)
    if task == "cross_state":
        rec_tool = "predict_cross_state (up to 35 paired bridges, State-A similarity ordered)"
    elif n_pilot >= 1:
        rec_tool = "predict_panel (own-lab ICBA with Logprob-EV)"
    else:
        rec_tool = "predict_degs (optimal_rrf8) or predict_panel (zero-shot)"

    out: dict[str, Any] = {
        "mode": "preflight_assay",
        "task": task,
        "ready_to_run": len(blocking) == 0,
        "blocking_issues": blocking,
        "warnings": warnings,
        "unit_audit": unit_audit,
        "panel_audit": {
            "panel_size": len(clean_panel),
            "in_distribution_panel_size": 8 <= len(clean_panel) <= 32,
            "n_dead_genes_in_pilot": len(dead_genes),
            "dead_gene_examples": dead_genes[:10],
            "recommended_panel_32": recommended_panel_32,
        },
        "symbol_audit": {
            "n_pilot_records": len(pilot_records),
            "n_eval_interventions": len(eval_clean),
            "ensembl_id_hits": list(dict.fromkeys(ensembl_hits))[:10],
            "malformed_panel_symbols": malformed_panel_symbols[:10],
            "alias_hints": alias_hints,
            "non_gene_stimuli": non_gene_stimuli[:20],
            "leakage_overlaps": leakage_overlaps,
        },
        "built_custom_context": built_ctx,
        "recommended_plan": {
            "recommended_workflow": rec_tool,
            "recommended_shots": rec_shots,
            "estimated_prediction_calls": max(1, len(eval_clean)),
            "note": (
                "Preflight is 100% free and CPU-only. Fix any blocking_issues before running GPU predictions; "
                "pass built_custom_context (when generated) as your context argument."
            ),
        },
    }
    if unit_audit_state_a is not None:
        out["unit_audit_state_a"] = unit_audit_state_a
    return out

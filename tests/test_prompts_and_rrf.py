"""Unit tests for Vivo-9B prompt builders, strict parsers, housekeeping filter, and RRF consensus."""

from __future__ import annotations

import pytest

from vivo_9b_mcp.prompts import (
    GENERIC_FALLBACK_PATHWAY_PCT,
    build_compact_cross_state_messages,
    build_compact_singles_messages,
    build_cross_state_messages,
    build_deg_messages,
    build_hf_card_deg_messages,
    build_icba_singles_messages,
    build_inverse_messages,
    build_pathway_messages,
    build_predict_and_explain_messages,
    canonicalize_symbol,
    extract_sibling_keys,
    extract_think,
    filter_housekeeping_genes,
    is_ensembl_id,
    is_housekeeping_gene,
    parse_gene_list,
    parse_gene_list_strict,
    parse_hf_json_gene_list,
    parse_inverse_json,
    parse_panel_json,
    parse_pathway_json,
    parse_prediction_and_explanation,
    resolve_context,
    rrf_fuse,
    signed_contrastive_rrf,
    sort_bridges_by_state_a_similarity,
    strip_think,
)


def test_housekeeping_filter_strips_ribo_mito_but_preserves_s6_kinases() -> None:
    assert is_housekeeping_gene("RPL13")
    assert is_housekeeping_gene("RPS6")
    assert is_housekeeping_gene("RPLP0")
    assert is_housekeeping_gene("MRPL12")
    assert is_housekeeping_gene("MT-CO1")
    assert not is_housekeeping_gene("RPS6KA1")
    assert not is_housekeeping_gene("RPS6KB2")
    assert not is_housekeeping_gene("STAT1")

    filtered = filter_housekeeping_genes(
        ["MT-CO1", "RPL13", "RPS6KA1", "STAT1", "RPS18", "ISG15"],
        preserve_targets={"RPL13"},
    )
    assert filtered == ["RPL13", "RPS6KA1", "STAT1", "ISG15"]


def test_sibling_keys_catch_aliases_guides_control_pairs_and_combos() -> None:
    assert not extract_sibling_keys("PD-L1_KO").isdisjoint(extract_sibling_keys("CD274"))
    assert not extract_sibling_keys("TP53_sg1").isdisjoint(extract_sibling_keys("TP53"))
    assert not extract_sibling_keys("sgTP53").isdisjoint(extract_sibling_keys("TP53"))
    assert not extract_sibling_keys("TP53+ctrl").isdisjoint(extract_sibling_keys("TP53"))
    assert not extract_sibling_keys("TP53 + NTC").isdisjoint(extract_sibling_keys("TP53"))
    assert not extract_sibling_keys("STAT1_KO + IRF1_KD").isdisjoint(extract_sibling_keys("IRF1 + STAT1"))

    # Official HGNC symbol IFIH1 stays IFIH1; alias MDA5 maps to IFIH1.
    assert canonicalize_symbol("IFIH1") == "IFIH1"
    assert canonicalize_symbol("MDA5") == "IFIH1"
    assert is_ensembl_id("ENSG00000141510")
    assert is_ensembl_id("ENSG00000141510.18")

    # Round 2 regression: real SH/SG/SI genes and hyphen-numbered cytokines/genes are never mangled,
    # while hyphenated aliases (PD-1_sg1, IP-10+ctrl) and camelCase/delimited guides (sgTP53, SH-STAT1) match.
    for intact in ("SHH", "SGK1", "SIK1", "SHARPIN", "SHFL"):
        assert f"base:{intact}" in extract_sibling_keys(intact)
    assert extract_sibling_keys("IL-2").isdisjoint(extract_sibling_keys("IL-6"))
    assert extract_sibling_keys("NKX2-1").isdisjoint(extract_sibling_keys("NKX2-5"))
    assert not extract_sibling_keys("PD-1_sg1").isdisjoint(extract_sibling_keys("PDCD1"))
    assert not extract_sibling_keys("IP-10+ctrl").isdisjoint(extract_sibling_keys("CXCL10"))
    assert not extract_sibling_keys("SH-STAT1").isdisjoint(extract_sibling_keys("STAT1"))
    assert not extract_sibling_keys("SG_TP53").isdisjoint(extract_sibling_keys("TP53"))

    # Round 3 regression: delimited guides targeting SH/SG/SI genes preserve target symbol (no suffix collision)
    for guide, target in (
        ("SG_SHH", "SHH"),
        ("SH-SGK1", "SGK1"),
        ("SG_SIK1", "SIK1"),
        ("SG_SHARPIN", "SHARPIN"),
        ("SG_SHFL", "SHFL"),
        ("SG_SHH_KO", "SHH"),
    ):
        assert not extract_sibling_keys(guide).isdisjoint(extract_sibling_keys(target)), (guide, target)


def test_unknown_context_uses_neutral_generic_fallback_not_k562() -> None:
    ctx_k = resolve_context("K562")
    ctx_u = resolve_context("primary human fibroblasts")
    assert ctx_u["baseline_pathway_pct"] == GENERIC_FALLBACK_PATHWAY_PCT
    assert ctx_u["baseline_pathway_pct"] != ctx_k["baseline_pathway_pct"]
    assert ctx_u["baseline_pathway_pct_provenance"] == "generic_fallback"


def test_deg_and_hf_card_prompt_builders_and_parsers() -> None:
    ctx = resolve_context("K562")
    msgs = build_deg_messages(
        intervention="STAT1",
        cell_type=ctx["cell_type"],
        lab_context=ctx["lab_context"],
        condition=ctx["condition"],
        direction="down",
        baseline_genes_ranked=["RPL13", "MT-ND1", "ISG15", "RPS6KA1"],
        max_k=50,
    )
    assert len(msgs) == 3
    assert "RPL13" not in msgs[1]["content"]
    assert "MT-ND1" not in msgs[1]["content"]
    assert "ISG15 RPS6KA1" in msgs[1]["content"]

    hf_msgs = build_hf_card_deg_messages(
        intervention="STAT1",
        context=ctx,
        direction="down",
        modality="CRISPRi",
        max_k=100,
    )
    assert len(hf_msgs) == 2
    assert '"cell_line": "K562"' in hf_msgs[1]["content"]
    assert "standardized delta <-0.1" in hf_msgs[1]["content"]

    assert parse_gene_list("<think>reasoning</think>\nISG15, MX1, IFIT1") == ["ISG15", "MX1", "IFIT1"]
    assert parse_gene_list("none") == []
    assert parse_gene_list_strict("none") == []
    assert parse_gene_list_strict("No qualifying genes.") == []
    assert parse_gene_list_strict("I cannot determine the genes from this prompt.") is None
    assert parse_gene_list_strict("Sorry, I cannot predict any genes here.") is None
    assert parse_gene_list_strict("   ") is None
    assert parse_hf_json_gene_list('["ISG15", "MX1", "ISG15"]') == ["ISG15", "MX1"]
    assert parse_hf_json_gene_list('```json\n["GBP1", "CXCL10"]\n```') == ["GBP1", "CXCL10"]
    assert parse_hf_json_gene_list("not json") is None


def test_signed_contrastive_rrf_tie_drop_and_backfill() -> None:
    up_lists = [["G_TIE", "G_UP1", "G_UP2"], ["G_TIE", "G_UP1", "G_UP3"]]
    dn_lists = [["G_TIE", "G_DN1"], ["G_TIE", "G_DN1"]]
    up, dn = signed_contrastive_rrf(up_lists, dn_lists, max_k=2)

    assert [r["gene"] for r in up] == ["G_UP1", "G_UP2"]
    assert [r["gene"] for r in dn] == ["G_DN1"]
    assert up[0]["count"] == 2 and up[0]["consensus"] == 1.0


def test_rrf_fuse_matches_hf_card_ranking() -> None:
    fused = rrf_fuse([["A", "B", "C"], ["B", "A", "D"]], k=60, top_n=3)
    assert fused[:2] == ["A", "B"]
    assert len(fused) == 3


def test_predict_and_explain_prompt_and_strict_parser() -> None:
    ctx = resolve_context("M1")
    msgs = build_predict_and_explain_messages(
        intervention="STAT1",
        cell_type=ctx["cell_type"],
        lab_context=ctx["lab_context"],
        condition=ctx["condition"],
        max_k=20,
    )
    assert len(msgs) == 2
    assert "Explanation: ..." in msgs[1]["content"]

    raw = "<think>STAT1 drives ISGs.</think>\nUp: SOCS3\nDown: ISG15, CXCL10\nExplanation: Loss of STAT1 blocks IFN-gamma ISG transcription."
    parsed = parse_prediction_and_explanation(raw, max_k=20)
    assert parsed is not None
    up, dn, exp = parsed
    assert up == ["SOCS3"]
    assert dn == ["ISG15", "CXCL10"]
    assert "IFN-gamma" in exp
    assert extract_think(raw) == "STAT1 drives ISGs."
    assert strip_think("prefix thought</think>\nUp: A") == "Up: A"

    assert parse_prediction_and_explanation("Up: ISG15\nDown: ISG15\nExplanation: bad", max_k=20) is None

    # Live V4.2-9B output: structured <think> block + Up/Down without literal Explanation line + >max_k truncation
    raw_v42 = (
        "Hypothesis: STAT1 drives ISGs.\n</think>\n\n"
        "Up: none\n"
        "Down: IFI44L, STAT1, IFIT1, IFIT2, IFIT3"
    )
    parsed_v42 = parse_prediction_and_explanation(raw_v42, max_k=3)
    assert parsed_v42 is not None
    assert parsed_v42 == ([], ["IFI44L", "STAT1", "IFIT1"], "")


def test_cross_state_prompts_include_condition_and_sort_without_state_b_leak() -> None:
    ctx_a = resolve_context("THP1")
    ctx_b1 = {**resolve_context("M1"), "condition": "IFN-gamma 24h"}
    ctx_b2 = {**resolve_context("M1"), "condition": "IL-4 24h"}
    panel = ["CXCL10", "ISG15", "MX1"]
    shots = [{"intervention": "IRF1", "delta": {"CXCL10": -0.5, "ISG15": -0.8, "MX1": -0.6}}]
    m_json = build_icba_singles_messages(
        intervention="STAT1",
        lab_context=ctx_b1["lab_context"],
        condition=ctx_b1["condition"],
        baseline_pathway_pct=ctx_b1["baseline_pathway_pct"],
        panel=panel,
        shots=shots,
    )
    assert '"scenario":"icba_singles"' in m_json[0]["content"]

    m_compact = build_compact_singles_messages(
        intervention="STAT1",
        lab_context=ctx_b1["lab_context"],
        condition=ctx_b1["condition"],
        panel=panel,
        shots=shots,
    )
    assert "IRF1|-0.5,-0.8,-0.6" in m_compact[0]["content"]

    bridges = [
        {"intervention": "FAR", "delta_state_a": {"CXCL10": 1.0, "ISG15": 1.0, "MX1": 1.0}, "delta_state_b": {"CXCL10": -9.9, "ISG15": -9.9, "MX1": -9.9}},
        {"intervention": "NEAR", "delta_state_a": {"CXCL10": -1.0, "ISG15": -1.0, "MX1": -1.0}, "delta_state_b": {"CXCL10": 0.0, "ISG15": 0.0, "MX1": 0.0}},
    ]
    sorted_b = sort_bridges_by_state_a_similarity(
        bridges, {"CXCL10": -0.9, "ISG15": -0.8, "MX1": -0.7}, panel
    )
    assert [b["intervention"] for b in sorted_b] == ["FAR", "NEAR"]

    cs1 = build_cross_state_messages(
        scenario="icba_cross_state",
        intervention="STAT1",
        state_a=ctx_a,
        state_b=ctx_b1,
        panel=panel,
        delta_state_a={"CXCL10": -0.5, "ISG15": -0.6, "MX1": -0.4},
        bridges=sorted_b,
    )
    cs2 = build_cross_state_messages(
        scenario="icba_cross_state",
        intervention="STAT1",
        state_a=ctx_a,
        state_b=ctx_b2,
        panel=panel,
        delta_state_a={"CXCL10": -0.5, "ISG15": -0.6, "MX1": -0.4},
        bridges=sorted_b,
    )
    assert cs1 != cs2
    assert "IFN-gamma 24h" in cs1[0]["content"]
    assert "IL-4 24h" in cs2[0]["content"]

    cc1 = build_compact_cross_state_messages(
        scenario="icba_state_shift",
        intervention="STAT1",
        state_a=ctx_a,
        state_b=ctx_b1,
        panel=panel,
        delta_state_a={"CXCL10": -0.5, "ISG15": -0.6, "MX1": -0.4},
        bridges=bridges,
    )
    cc2 = build_compact_cross_state_messages(
        scenario="icba_state_shift",
        intervention="STAT1",
        state_a=ctx_a,
        state_b=ctx_b2,
        panel=panel,
        delta_state_a={"CXCL10": -0.5, "ISG15": -0.6, "MX1": -0.4},
        bridges=bridges,
    )
    assert cc1 != cc2

    # Round 2 regression: 'Precondition:' in lab_context must NOT suppress appending '| condition: ...'
    precond_ctx = {
        **resolve_context("M1"),
        "lab_context": "Primary myeloid assay; Precondition: resting state",
        "condition": "IFN-gamma 24h",
    }
    m_pre = build_icba_singles_messages(
        intervention="STAT1",
        lab_context=precond_ctx["lab_context"],
        condition=precond_ctx["condition"],
        baseline_pathway_pct=precond_ctx["baseline_pathway_pct"],
        panel=panel,
        shots=shots,
    )
    assert "| condition: IFN-gamma 24h" in m_pre[0]["content"]

    assert parse_panel_json('{"CXCL10": -0.8, "ISG15": -1.1, "MX1": -0.7}', panel) == {
        "CXCL10": -0.8,
        "ISG15": -1.1,
        "MX1": -0.7,
    }
    assert parse_panel_json('{"CXCL10": true, "ISG15": -1.1, "MX1": -0.7}', panel) is None
    assert parse_panel_json('{"CXCL10": NaN, "ISG15": -1.1, "MX1": -0.7}', panel) is None
    assert parse_panel_json('{"CXCL10": -0.1, "CXCL10": -0.2, "ISG15": 0.0, "MX1": 0.0}', panel) is None


def test_pathway_flat_bounds_and_inverse_level3_modality_and_shots_guard() -> None:
    ctx = resolve_context("M1")
    pw_msgs = build_pathway_messages(
        context=ctx,
        intervention="STAT1",
        query_signatures=["HALLMARK_INTERFERON_GAMMA_RESPONSE"],
        custom_signatures={"ISG_CORE": {"weights": {"ISG15": 1.0, "CXCL10": 0.8}}},
    )
    assert len(pw_msgs) == 2

    # FLAT with huge score 4.71 must be rejected; FLAT with 0.04 rounds to 0.0.
    assert (
        parse_pathway_json(
            '{"scores":{"ISG_CORE":{"dir":"FLAT","score":4.71,"drivers":[]}}}',
            ["ISG_CORE"],
        )
        is None
    )
    flat_ok = parse_pathway_json(
        '{"scores":{"ISG_CORE":{"dir":"FLAT","score":0.14,"drivers":[]}}}',
        ["ISG_CORE"],
    )
    assert flat_ok is not None and flat_ok["ISG_CORE"]["score"] == 0.1

    # Level-3 step modalities are preserved in candidate identity
    cands_l3 = [
        [{"step": 1, "perturbation": "IFNG", "modality": "cytokine"}, {"step": 2, "perturbation": "STAT1", "modality": "CRISPRi"}],
        [{"step": 1, "perturbation": "IFNG", "modality": "cytokine"}, {"step": 2, "perturbation": "STAT1", "modality": "CRISPRa"}],
    ]
    p3_ok = parse_inverse_json(
        '{"abstain":false,"plan":[{"step":1,"perturbation":"IFNG","modality":"cytokine"},{"step":2,"perturbation":"STAT1","modality":"CRISPRa"}]}',
        cands_l3,
        top_k=1,
        level=3,
    )
    assert p3_ok is not None and p3_ok["library_size"] == 2
    assert "CRISPRa" in p3_ok["ranked_perturbations"][0]

    # Unassayed modality must NOT match!
    assert (
        parse_inverse_json(
            '{"abstain":false,"plan":[{"step":1,"perturbation":"IFNG","modality":"cytokine"},{"step":2,"perturbation":"STAT1","modality":"drug"}]}',
            cands_l3,
            top_k=1,
            level=3,
        )
        is None
    )

    # Level 2 & Level 3 shorthand abstain (`{"abstain": true}`) accepted cleanly
    p2_abs = parse_inverse_json('{"abstain":true}', ["STAT1+JAK1"], top_k=1, level=2)
    assert p2_abs is not None and p2_abs["abstain"] is True and p2_abs["ranked_perturbations"] == []
    p3_abs = parse_inverse_json('{"abstain":true}', cands_l3, top_k=1, level=3)
    assert p3_abs is not None and p3_abs["abstain"] is True and p3_abs["ranked_perturbations"] == []

    # Scalar string instead of list in inverse goals raises ValueError cleanly
    with pytest.raises(ValueError, match="genes_up"):
        build_inverse_messages(context=ctx, candidates=["STAT1"], level=1, genes_up="ISG15")  # type: ignore[arg-type]

    # Non-empty shots on level 2 or 3 must raise explicitly
    with pytest.raises(ValueError, match="level=1"):
        build_inverse_messages(
            context=ctx,
            candidates=["STAT1+JAK1"],
            level=2,
            genes_down=["ISG15"],
            shots=[{"intervention": "IRF1"}],
        )

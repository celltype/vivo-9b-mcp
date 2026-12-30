"""Parity tests verifying hf_bundle/ matches vivo_9b_mcp across all contexts without writing bytecode."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from vivo_9b_mcp.prompts import (
    PUBLIC_CONTEXT_META,
    build_deg_messages,
    build_hf_card_deg_messages,
    resolve_context,
    rrf_fuse,
    signed_contrastive_rrf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_BUNDLE = REPO_ROOT / "hf_bundle"


def _load_quickstart_module():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(
            "vivo_9b_quickstart", HF_BUNDLE / "vivo_9b_quickstart.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev


def test_hf_bundle_files_exist_and_mcp_config_valid() -> None:
    for fname in ("SKILL.md", "vivo_9b_quickstart.py", "mcp_config.json", "HF_MODEL_CARD_MCP_SECTION.md"):
        assert (HF_BUNDLE / fname).is_file(), f"Missing hf_bundle/{fname}"

    cfg = json.loads((HF_BUNDLE / "mcp_config.json").read_text(encoding="utf-8"))
    srv = cfg["mcpServers"]["celltype-vivo-9b"]
    assert srv["command"] == "vivo-9b-mcp"
    assert "--transport" in srv["args"] and "stdio" in srv["args"]


def test_hf_quickstart_default_and_prompt_parity_across_all_contexts() -> None:
    qs = _load_quickstart_module()

    for ctx_id in sorted(PUBLIC_CONTEXT_META.keys()):
        ctx = resolve_context(ctx_id)
        # Default modalities MUST match across every built-in context
        assert qs.resolve_default_modality(ctx_id, "directional") == ctx["default_modality"]
        assert qs.resolve_default_modality(ctx_id, "hf_card") == "CRISPRi"

        for direction in ("up", "down"):
            m_pkg_hf = build_hf_card_deg_messages(
                intervention="STAT1", context=ctx, direction=direction, modality="CRISPRi", max_k=100
            )
            m_qs_hf = qs.build_hf_card_messages(
                intervention="STAT1", context=ctx_id, modality="CRISPRi", direction=direction, max_k=100
            )
            assert m_pkg_hf == m_qs_hf

            mod = ctx["default_modality"]
            m_pkg_dir = build_deg_messages(
                intervention="STAT1",
                cell_type=ctx["cell_type"],
                lab_context=ctx["lab_context"],
                condition=ctx["condition"],
                direction=direction,
                modality=mod,
                assay=ctx["assay"],
                max_k=95,
            )
            m_qs_dir = qs.build_deg_messages(
                intervention="STAT1",
                context=ctx_id,
                modality=mod,
                direction=direction,
                max_k=95,
            )
            assert m_pkg_dir == m_qs_dir

    # Effective temperature fallback parity
    assert qs.resolve_effective_temperature(0.0, 8) == 0.6
    assert qs.resolve_effective_temperature(0.0, 1) == 0.0

    # RRF exact match
    ups = [["SOCS3", "JUN", "TIE"], ["SOCS3", "FOS", "TIE"]]
    dns = [["ISG15", "CXCL10", "TIE"], ["ISG15", "MX1", "TIE"]]
    assert signed_contrastive_rrf(ups, dns, max_k=10) == qs.signed_contrastive_rrf(ups, dns, max_k=10)
    assert rrf_fuse(dns, k=60, top_n=10) == qs.rrf_fuse(dns, k=60, top_n=10)
    assert qs.parse_gene_list_strict("No qualifying genes.") == []
    assert qs.parse_gene_list_strict("I cannot determine any genes.") is None
    assert qs.parse_gene_list_strict("Sorry, I cannot predict any genes here.") is None

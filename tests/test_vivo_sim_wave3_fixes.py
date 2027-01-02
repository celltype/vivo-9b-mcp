"""Wave 3 Frontier Red-Team regression suite locking all P0 root-cause fixes across vivo-9b-mcp."""

from __future__ import annotations

import pytest

from vivo_9b_mcp.client import ChatChoice
from vivo_9b_mcp.confidence import assess_panel_confidence
from vivo_9b_mcp.config import Vivo9BConfig
from vivo_9b_mcp.engine import Vivo9BEngine
from vivo_9b_mcp.prompts import (
    check_inverse_preflight_abstention,
    detect_near_duplicate_state_a_bridge,
    drop_rejected_candidates_from_trace,
    extract_sibling_keys,
    filter_deg_gene_list,
    resolve_context,
)


class _FakeClient:
    def __init__(self, fn):
        self._fn = fn
        self.calls = 0

    async def complete(self, **kwargs):
        self.calls += 1
        return self._fn(self.calls, kwargs)


def test_wave3_local9b_sibling_prefix_paren_and_paralog_caps():
    q = extract_sibling_keys("STAT1")
    for variant in ("STAT1_sg1", "CRISPRi_STAT1", "STAT1 (KO)", "STAT1_gRNA2"):
        assert q & extract_sibling_keys(variant), f"Missed {variant!r}"

    raw = ["H1-2", "H2AC6", "H2AX", "H2AZ1", "H2BC11", "C1ORF1", "C1ORF2", "C1ORF3", "UBA52", "FAU", "CXCL10"]
    cleaned, _ = filter_deg_gene_list(raw, strip_housekeeping=True)
    assert "UBA52" not in cleaned and "FAU" not in cleaned
    assert len([g for g in cleaned if g.startswith(("H1-", "H2A", "H2B"))]) <= 4
    assert len([g for g in cleaned if "ORF" in g]) <= 2


@pytest.mark.asyncio
async def test_wave3_local9b_pae_default_direct_and_cot_scaffold_scrub():
    # Default enable_thinking is False (prevents 50% thinking parser crash)
    eng = Vivo9BEngine(
        Vivo9BConfig(),
        client=_FakeClient(
            lambda idx, kw: [ChatChoice(text="Up: CXCL10, GBP1\nDown: STAT1, ISG15", finish_reason="stop")]
            if idx == 1
            else [ChatChoice(text="STAT1 knockout suppresses ISG15 and downstream interferon transcription cleanly.", finish_reason="stop")]
        ),
    )
    res = await eng.predict_and_explain(intervention="STAT1", context="M1")
    assert res["enable_thinking"] is False
    assert res["explanation_source"] == "grounded_followup"
    assert "STAT1" in res["explanation"]

    # When enable_thinking=True emits broken SFT CoT scaffold with MT- genes, scrub & synthesize grounded followup
    eng_cot = Vivo9BEngine(
        Vivo9BConfig(),
        client=_FakeClient(
            lambda idx, kw: [
                ChatChoice(
                    text="Activated program: HALLMARK:interferon (IFITM1, MT-CO3); Down (>-0.08): update internal confidence (0.00)</think>\nUp: CXCL8\nDown: IFITM1, IFI6",
                    finish_reason="stop",
                )
            ]
            if idx == 1
            else [ChatChoice(text="STAT1 loss represses IFITM1 and IFI6 in M1 macrophages.", finish_reason="stop")]
        ),
    )
    res_cot = await eng_cot.predict_and_explain(intervention="STAT1", context="M1", enable_thinking=True)
    assert res_cot["explanation_source"] == "grounded_followup"
    assert "update internal confidence" not in res_cot["explanation"]
    assert "MT-CO3" not in res_cot["explanation"]


@pytest.mark.asyncio
async def test_wave3_local9b_hf_card_housekeeping_and_deltas_key_parity():
    # hf_card_rrf_up / hf_card_rrf_down must respect strip_housekeeping and dedupe UP/DOWN overlap
    eng_hf = Vivo9BEngine(
        Vivo9BConfig(),
        client=_FakeClient(
            lambda idx, kw: [ChatChoice(text='["RPL10","CXCL10","HNRNPA1","STAT1"]', finish_reason="stop")]
            if idx == 1
            else [ChatChoice(text='["RPL10","MT-CO3","HNRNPA1","MYC","ISG15"]', finish_reason="stop")]
        ),
    )
    r_hf = await eng_hf.predict_degs(
        intervention="CHAF1A", context="K562", prompt_schema="hf_card", num_samples=1, strip_housekeeping=True
    )
    assert "RPL10" not in r_hf["hf_card_rrf_up"]
    assert "RPL10" not in r_hf["hf_card_rrf_down"]
    assert "MT-CO3" not in r_hf["hf_card_rrf_down"]
    assert not (set(r_hf["hf_card_rrf_up"]) & set(r_hf["hf_card_rrf_down"]))

    # predict_panel must accept BOTH 'deltas' and 'delta'
    eng_p = Vivo9BEngine(
        Vivo9BConfig(),
        client=_FakeClient(lambda idx, kw: [ChatChoice(text='{"IL1B":-1.5,"TNF":-0.8}', finish_reason="stop")]),
    )
    r_p = await eng_p.predict_panel(
        intervention="RELA",
        panel=["IL1B", "TNF"],
        context="M1",
        shots=[{"intervention": "MYD88", "deltas": {"IL1B": -1.4, "TNF": -0.7}}],
    )
    assert r_p["n_shots_used"] == 1
    assert r_p["n_shots_dropped"] == 0


@pytest.mark.asyncio
async def test_wave3_local9b_ood_collapse_and_ungrounded_abstention():
    panel = ["ALB", "APOA1", "ATF4", "CDKN1A", "CYP3A4", "DDIT3", "GCLC", "HMOX1"]
    conf = assess_panel_confidence(
        intervention="acetaminophen",
        panel=panel,
        predictions_raw={g: -0.3 for g in panel},
        mode="singles",
        modality="Small molecule",
        n_shots=0,
        ctx=resolve_context("primary human hepatocytes"),
    )
    assert conf["epistemic_confidence"] == "low"
    for g in panel:
        lo, hi = conf["gene_intervals_80"][g]
        assert lo <= 0.0 <= hi

    # Off-lineage unexpressed library + ungrounded compound codes abstain cleanly (0 GPU calls)
    client0 = _FakeClient(lambda *a, **k: (_ for _ in ()).throw(AssertionError("Should not call GPU!")))
    eng0 = Vivo9BEngine(Vivo9BConfig(), client=client0)
    r_inv = await eng0.predict_inverse(
        context="M1", level=1, modality="CRISPR knockout",
        candidates=["OR1A1", "INS", "ALB", "MYH7"],
        genes_up=["ISG15"],
    )
    assert r_inv["abstain"] is True
    assert client0.calls == 0

    r_inv_c = await eng0.predict_inverse(
        context="THP1", level=1, modality="Small molecule",
        candidates=["CTV-998142", "DMSO"],
        genes_up=["FKBP5"],
    )
    assert r_inv_c["abstain"] is True
    assert client0.calls == 0

    r_pw_c = await eng0.predict_pathway(
        intervention="CTV-998142", context="THP1", modality="Small molecule",
        query_signatures=["HALLMARK_INFLAMMATORY_RESPONSE"],
    )
    assert r_pw_c["abstain"] is True
    assert client0.calls == 0

    assert check_inverse_preflight_abstention(
        candidates=["OR1A1", "INS"], level=1, context=resolve_context("M1"), genes_up=["ISG15"]
    ) is not None
    assert drop_rejected_candidates_from_trace(["A", "B"], "try: B verdict: reject") == (["A"], ["B"])
    assert detect_near_duplicate_state_a_bridge(
        {g: -0.5 for g in panel[:5]}, {g: -0.5 for g in panel[:5]}, panel[:5]
    ) is False  # constant vector zero variance check

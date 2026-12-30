"""Async mocked-vLLM end-to-end tests for all 9 Vivo-9B MCP tools, truncation guards, and guide."""

from __future__ import annotations

from typing import Any

import pytest

from vivo_9b_mcp.client import ChatChoice
from vivo_9b_mcp.config import Vivo9BConfig
from vivo_9b_mcp.engine import Vivo9BEngine
from vivo_9b_mcp.guide import (
    list_guide_prompts,
    list_guide_resources,
    read_guide_resource,
    render_guide_prompt,
)


class FakeVLLMClient:
    """Deterministic fake vLLM client recording all request parameters."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def complete(self, **kwargs: Any) -> list[ChatChoice]:
        self.calls.append(kwargs)
        return self.handler(kwargs)

    async def probe_health(self) -> dict[str, Any]:
        return {
            "reachable": True,
            "status": "ok",
            "served_models": ["CellType/Vivo-9B"],
            "configured_model_present": True,
        }

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_predict_degs_defaults_to_optimal_rrf8_and_strict_stop_only() -> None:
    def _handler(kw: dict[str, Any]) -> list[ChatChoice]:
        text_all = "\n".join(m["content"] for m in kw["messages"])
        if "goes up" in text_all:
            return [
                ChatChoice(text="SOCS3, JUN", finish_reason="stop"),
                ChatChoice(text="SOCS3, FOS", finish_reason="stop"),
                ChatChoice(text="Sorry, I cannot predict any genes here.", finish_reason="stop"),  # comma refusal dropped!
                ChatChoice(text="I cannot predict any genes here.", finish_reason="stop"),  # unparseable prose dropped!
                ChatChoice(text="TRUNCATED_NOISE", finish_reason="length"),
                ChatChoice(text="NULL_FINISH_NOISE", finish_reason=None),  # must also be dropped!
                ChatChoice(text="   ", finish_reason="stop"),
            ]
        return [
            ChatChoice(text="ISG15, CXCL10, MX1", finish_reason="stop"),
            ChatChoice(text="ISG15, MX1, GBP1", finish_reason="stop"),
        ]

    fake = FakeVLLMClient(_handler)
    eng = Vivo9BEngine(Vivo9BConfig(), client=fake)
    res = await eng.predict_degs(intervention="STAT1", context="PBMC", max_k=20)

    assert res["modality"] == "Cytokine stimulation"
    assert len(fake.calls) == 2
    for call in fake.calls:
        assert call["n"] == 8
        assert call["temperature"] == 0.6
        assert call["top_p"] == 0.95
        assert call["presence_penalty"] == 1.0
        assert call["enable_thinking"] is False

    assert res["recipe"]["valid_up_samples"] == 2
    assert res["recipe"]["valid_down_samples"] == 2
    assert all(r["gene"] not in ("TRUNCATED_NOISE", "NULL_FINISH_NOISE") for r in res["up_genes"])
    assert res["suggested_next_steps"][0]["example_args"]["modality"] == "Cytokine stimulation"

    # hf_card schema defaults max_k to 100 when omitted (matching HF model card)
    fake_hf = FakeVLLMClient(lambda _kw: [ChatChoice(text='["ISG15", "MX1"]', finish_reason="stop")])
    eng_hf = Vivo9BEngine(Vivo9BConfig(), client=fake_hf)
    res_hf = await eng_hf.predict_degs(intervention="STAT1", context="K562", prompt_schema="hf_card", sampling_preset="fast")
    assert res_hf["recipe"]["max_k"] == 100
    assert "at most 100" in fake_hf.calls[0]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_predict_panel_chunk_alignment_and_state_shift_interval_bracketing() -> None:
    # 70-gene panel triggers 3 chunks; return 3 samples on chunk 1, 2 samples on chunks 2-3.
    big_panel = [f"GENE{i:02d}" for i in range(70)]
    call_idx = {"n": 0}

    def _chunk_handler(kw: dict[str, Any]) -> list[ChatChoice]:
        call_idx["n"] += 1
        prompt = kw["messages"][0]["content"]
        # Extract the exact panel genes from the JSON payload
        import json

        obj = json.loads(prompt.split("\n", 1)[1])
        chunk_genes = obj["panel"]
        # Chunk 1 returns 3 rollouts where the 3rd rollout is an outlier (+1.2) that MUST be trimmed
        # BEFORE computing mean, std, and confidence because chunks 2-3 only return 2 rollouts.
        if call_idx["n"] == 1:
            return [
                ChatChoice(text=json.dumps({g: 0.0 for g in chunk_genes}), finish_reason="stop"),
                ChatChoice(text=json.dumps({g: 0.0 for g in chunk_genes}), finish_reason="stop"),
                ChatChoice(text=json.dumps({g: 1.2 for g in chunk_genes}), finish_reason="stop"),
            ]
        resp_json = json.dumps({g: 0.0 for g in chunk_genes})
        return [ChatChoice(text=resp_json, finish_reason="stop") for _ in range(2)]

    eng = Vivo9BEngine(Vivo9BConfig(), client=FakeVLLMClient(_chunk_handler))
    res = await eng.predict_panel(
        intervention="STAT1",
        context="K562",
        panel=big_panel,
        num_samples=3,
        temperature=0.3,
        auto_chunk=True,
    )
    assert res["n_chunks"] == 3
    # Aligned 2 rollouts are all 0.0 -> mean=0.0, std=0.0, zero rollout noise!
    assert res["predictions_raw"]["GENE00"] == 0.0
    assert res["sample_std"]["GENE00"] == 0.0
    assert res["confidence"]["signals"]["rollout_samples"] == 2
    assert res["confidence"]["signals"]["rollout_noise_rms"] == 0.0

    # Round 2 regression: >35 valid shots must include cap exclusions in n_shots_dropped
    many_shots = [
        {"intervention": f"TF{i:03d}", "delta": {"ISG15": -0.5, "CXCL10": -0.4, "MX1": -0.3}}
        for i in range(40)
    ]
    eng_cap = Vivo9BEngine(
        Vivo9BConfig(),
        client=FakeVLLMClient(lambda _kw: [ChatChoice(text='{"CXCL10": -0.4, "ISG15": -0.5, "MX1": -0.3}', finish_reason="stop")]),
    )
    res_cap = await eng_cap.predict_panel(
        intervention="STAT1",
        context="K562",
        panel=["ISG15", "CXCL10", "MX1"],
        shots=many_shots,
    )
    assert res_cap["n_shots_used"] == 35
    assert res_cap["n_shots_dropped"] == 5
    assert any("35-shot" in w for w in res_cap["warnings"])

    # Round 3 regression: discarded rollout logprobs MUST NOT alter retained panel predictions after alignment
    lp_panel = [f"GENE{i:02d}" for i in range(65)]
    lp_call = {"n": 0}

    def _discarded_lp_handler(kw: dict[str, Any]) -> list[ChatChoice]:
        import json as _json
        import math as _math

        lp_call["n"] += 1
        obj = _json.loads(kw["messages"][0]["content"].split("\n", 1)[1])
        ch_genes = obj["panel"]
        if lp_call["n"] == 1:
            # Rollout 0 (RETAINED): +0.1 with NO logprobs
            # Rollout 1 (DISCARDED because chunk 2 only returns 1 rollout): -0.1 with strong negative logprobs
            neg_text = _json.dumps({g: -0.1 for g in ch_genes}, separators=(",", ":"))
            neg_lp = {
                "content": [
                    {"token": f'{{"{ch_genes[0]}"', "logprob": 0.0, "top_logprobs": []},
                    {
                        "token": ":-",
                        "logprob": _math.log(0.95),
                        "top_logprobs": [
                            {"token": ":-", "logprob": _math.log(0.95)},
                            {"token": ":", "logprob": _math.log(0.05)},
                        ],
                    },
                    {"token": "0", "logprob": 0.0, "top_logprobs": []},
                    {"token": ".", "logprob": 0.0, "top_logprobs": []},
                    {"token": "1", "logprob": 0.0, "top_logprobs": []},
                ]
            }
            return [
                ChatChoice(text=_json.dumps({g: 0.1 for g in ch_genes}), finish_reason="stop", logprobs=None),
                ChatChoice(text=neg_text, finish_reason="stop", logprobs=neg_lp),
            ]
        return [ChatChoice(text=_json.dumps({g: 0.1 for g in ch_genes}), finish_reason="stop", logprobs=None)]

    eng_lp = Vivo9BEngine(Vivo9BConfig(), client=FakeVLLMClient(_discarded_lp_handler))
    res_lp = await eng_lp.predict_panel(
        intervention="STAT1",
        context="K562",
        panel=lp_panel,
        num_samples=2,
        temperature=0.3,
        use_logprob_ev=True,
        auto_chunk=True,
    )
    assert res_lp["predictions_raw"]["GENE00"] == 0.1
    assert res_lp["logprob_ev_applied"] is False

    # icba_state_shift intervals MUST bracket the returned shift predictions!
    def _shift_handler(_kw: dict[str, Any]) -> list[ChatChoice]:
        return [ChatChoice(text='{"CXCL10": -0.2, "ISG15": -0.3, "MX1": 0.1}', finish_reason="stop")]

    eng_s = Vivo9BEngine(Vivo9BConfig(), client=FakeVLLMClient(_shift_handler))
    cs = await eng_s.predict_cross_state(
        intervention="STAT1",
        state_a="THP1",
        state_b="M1",
        panel=["ISG15", "CXCL10", "MX1"],
        delta_state_a={"ISG15": -2.0, "CXCL10": -1.8, "MX1": -1.5},
        scenario="icba_state_shift",
    )
    assert cs["confidence"]["intervals_target"] == "state_shift"
    for g, pred_val in cs["predictions_raw"].items():
        lo, hi = cs["confidence"]["gene_intervals_80"][g]
        assert lo <= pred_val <= hi


@pytest.mark.asyncio
async def test_truncation_guards_on_pathway_and_inverse_and_no_stat1_invention_on_abstain() -> None:
    # Truncated <think> block containing draft JSON MUST be rejected
    eng_trunc = Vivo9BEngine(
        Vivo9BConfig(),
        client=FakeVLLMClient(
            lambda _kw: [
                ChatChoice(
                    text='<think>Maybe {"scores":{"SIG":{"dir":"UP","score":1.0,"drivers":[]}}}',
                    finish_reason="length",
                )
            ]
        ),
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        await eng_trunc.predict_pathway(
            intervention="STAT1", query_signatures=["SIG"], enable_thinking=True
        )

    # Inverse abstain MUST NOT invent STAT1 in suggested_next_steps
    eng_abs = Vivo9BEngine(
        Vivo9BConfig(),
        client=FakeVLLMClient(
            lambda _kw: [ChatChoice(text='{"abstain":true,"ranked_perturbations":[]}', finish_reason="stop")]
        ),
    )
    inv = await eng_abs.predict_inverse(
        context="K562", candidates=["TP53", "RB1"], genes_up=["MKI67"]
    )
    assert inv["abstain"] is True
    assert "STAT1" not in str(inv["suggested_next_steps"])

    # Live V4.2-9B predict_and_explain: falls back cleanly to <think> trace when Explanation: is omitted
    eng_pae = Vivo9BEngine(
        Vivo9BConfig(),
        client=FakeVLLMClient(
            lambda _kw: [
                ChatChoice(
                    text="Hypothesis: STAT1 drives IFN-gamma ISGs.\n</think>\n\nUp: none\nDown: STAT1, ISG15, MX1",
                    finish_reason="stop",
                )
            ]
        ),
    )
    pae = await eng_pae.predict_and_explain(intervention="STAT1", context="M1", max_k=2, enable_thinking=True)
    assert pae["down_genes"] == ["STAT1", "ISG15"]
    assert pae["explanation_source"] == "reasoning_trace"
    assert "IFN-gamma" in pae["explanation"]


@pytest.mark.asyncio
async def test_preflight_next_step_includes_panel_and_cross_state_routing() -> None:
    eng = Vivo9BEngine(Vivo9BConfig(), client=FakeVLLMClient(lambda _kw: []))
    pf_s = eng.preflight_assay(panel=["ISG15", "CXCL10", "MX1"], eval_interventions=["IRF1"], task="singles")
    assert pf_s["suggested_next_steps"][0]["tool"] == "predict_panel"
    assert pf_s["suggested_next_steps"][0]["example_args"]["panel"] == ["ISG15", "CXCL10", "MX1"]
    assert pf_s["suggested_next_steps"][0]["example_args"]["intervention"] == "IRF1"

    pf_cs = eng.preflight_assay(panel=["ISG15", "CXCL10", "MX1"], task="cross_state", context="PBMC")
    assert pf_cs["suggested_next_steps"][0]["tool"] == "predict_cross_state"
    assert pf_cs["suggested_next_steps"][0]["example_args"]["panel"] == ["ISG15", "CXCL10", "MX1"]
    assert pf_cs["suggested_next_steps"][0]["example_args"]["modality_b"] == "Cytokine stimulation"

    # Round 2 regression: follow-up context omits generic_fallback 0.50 percentiles when no baseline is supplied,
    # while preserving real assay metadata (`genotype`, `default_modality`) and real `baseline_genes_ranked`.
    eng_deg = Vivo9BEngine(
        Vivo9BConfig(),
        client=FakeVLLMClient(lambda _kw: [ChatChoice(text="ISG15, MX1", finish_reason="stop")]),
    )
    fallback_res = await eng_deg.predict_degs(
        intervention="STAT1",
        context={
            "cell_type": "Primary fibroblasts",
            "lab_context": "Primary fibroblasts CRISPR KO",
            "genotype": "WT",
            "default_modality": "CRISPR knockout",
        },
        sampling_preset="fast",
    )
    next_fallback_ctx = fallback_res["suggested_next_steps"][0]["example_args"]["context"]
    assert "baseline_pathway_pct" not in next_fallback_ctx
    assert next_fallback_ctx["genotype"] == "WT"
    assert next_fallback_ctx["default_modality"] == "CRISPR knockout"

    with_baseline_res = await eng_deg.predict_degs(
        intervention="STAT1",
        context={
            "cell_type": "Primary fibroblasts",
            "lab_context": "Primary fibroblasts CRISPR KO",
            "genotype": "WT",
            "default_modality": "CRISPR knockout",
            "baseline_genes_ranked": ["STAT1", "ISG15"],
        },
        sampling_preset="fast",
    )
    next_base_ctx = with_baseline_res["suggested_next_steps"][0]["example_args"]["context"]
    assert next_base_ctx["baseline_genes_ranked"] == ["STAT1", "ISG15"]
    assert "baseline_pathway_pct" in next_base_ctx


def test_guide_resources_and_prompts() -> None:
    resources = list_guide_resources()
    assert len(resources) == 3
    for r in resources:
        body = read_guide_resource(r["uri"])
        assert "CellType/Vivo-9B" in body

    prompts = list_guide_prompts()
    assert len(prompts) == 4
    for p in prompts:
        txt = render_guide_prompt(
            p["name"],
            {"research_goal": "test", "intervention": "STAT1", "cell_context": "K562", "target_goal": "down ISG15"},
        )
        assert len(txt) > 30

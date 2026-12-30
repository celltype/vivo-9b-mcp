#!/usr/bin/env python3
"""Minimal zero-dependency quickstart for open-weights CellType/Vivo-9B (`CellType/Vivo-9B`).

Model: `CellType/Vivo-9B` — 9.41B hybrid Gated DeltaNet + Full Attention
(`Qwen3_5ForConditionalGeneration`), fine-tuned derivative of `Qwen/Qwen3.5-9B`
(Copyright 2026 Alibaba Cloud, Apache License 2.0), 262,144-token native context
(packed 64k SFT / 58k RL context windows), non-agentic.

Demonstrates the verified optimal CellType/Vivo-9B DEG inference recipe against a local
OpenAI-compatible vLLM server using only Python's standard library:
  - `enable_thinking=False`
  - `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.0`
  - 8-sample Reciprocal Rank Fusion (`RRF-8`, `k=60`) + Signed-Contrastive RRF
  - Accepts only complete (`finish_reason == "stop"`), non-empty rollouts

Supports both schemas:
  - `--prompt-schema hf_card` (default): matches the `CellType/Vivo-9B` Hugging Face
    model card JSON-list prompt (`max_k=100`, `modality="CRISPRi"`) and `rrf_fuse(k=60)`.
  - `--prompt-schema directional`: matches `celltype-vivo-9b-mcp`'s 3-message
    directional prompt (`max_k=95`, context `default_modality`) and `signed_contrastive_rrf`.

License & Attribution:
  - Script license: MIT (`celltype-vivo-9b-mcp`).
  - Weights license: CellType Vivo 9B Non-Commercial Research License v1.0
    (`celltype-vivo-nc-research-1.0`; commercial licensing: legal@celltype.com).

Usage:
    # Terminal 1:
    vllm serve CellType/Vivo-9B --dtype bfloat16 --max-model-len 32768 --limit-mm-per-prompt '{"image": 0, "video": 0}' --port 8000

    # Terminal 2 (HF model card JSON-list RRF-8 schema, default):
    python3 vivo_9b_quickstart.py --intervention STAT1 --context K562

    # Terminal 2 (3-message directional DEG schema):
    python3 vivo_9b_quickstart.py --prompt-schema directional --intervention STAT1 --context K562
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_GENE_RE = re.compile(r"^[A-Z0-9][A-Z0-9._-]{0,24}$")
_RRF_TIE_TOL = 1e-12

SYSTEM_DEG = (
    "Forecast measured biological responses. Use only the supplied evidence. "
    "Return only the requested answer format."
)

_BUILTIN_CONTEXTS: dict[str, dict[str, str]] = {
    "K562": {
        "cell_type": "K562 erythroleukemia cell line",
        "lab_context": "HUMAN_K562 | K562 human erythroleukemia cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "default_modality": "CRISPR knockout",
        "hf_cell_line": "K562",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
    },
    "HEPG2": {
        "cell_type": "HepG2 hepatocellular carcinoma cell line",
        "lab_context": "HUMAN_HEPG2 | HepG2 human hepatocyte-like cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "default_modality": "CRISPRi knockdown",
        "hf_cell_line": "HepG2",
        "hf_tissue": "Liver",
        "hf_assay": "Perturb-seq",
    },
    "JURKAT": {
        "cell_type": "Jurkat T-cell leukemia line",
        "lab_context": "HUMAN_JURKAT | Jurkat human T lymphocyte cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "default_modality": "CRISPRi knockdown",
        "hf_cell_line": "Jurkat",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
    },
    "RPE1": {
        "cell_type": "RPE1 retinal pigment epithelial cell line",
        "lab_context": "HUMAN_RPE1 | hTERT-RPE1 human retinal pigment epithelial cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "default_modality": "CRISPRi knockdown",
        "hf_cell_line": "RPE1",
        "hf_tissue": "Retina",
        "hf_assay": "Perturb-seq",
    },
    "PBMC": {
        "cell_type": "Human primary PBMC",
        "lab_context": "HUMAN_PBMC | Primary human peripheral blood mononuclear cells (scRNA-seq)",
        "condition": "unstimulated",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs control",
        "default_modality": "Cytokine stimulation",
        "hf_cell_line": "PBMC",
        "hf_tissue": "Blood",
        "hf_assay": "scRNA-seq",
    },
    "THP1": {
        "cell_type": "THP-1 monocyte",
        "lab_context": "HUMAN_THP1 | THP-1 human monocyte cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "default_modality": "CRISPR knockout",
        "hf_cell_line": "THP-1",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
    },
    "M1": {
        "cell_type": "THP-1 M1 macrophage",
        "lab_context": "HUMAN_M1 | THP-1 M1-polarized macrophage (PMA + LPS + IFN-gamma)",
        "condition": "PMA + LPS + IFN-gamma",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "default_modality": "CRISPR knockout",
        "hf_cell_line": "THP-1 M1 macrophage",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
    },
}


def strip_think(text: str) -> str:
    raw = text or ""
    cleaned = _THINK_RE.sub("", raw)
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1]
    return cleaned.strip()


def parse_gene_list_strict(text: str, *, max_k: int = 95) -> list[str] | None:
    clean = strip_think(text)
    if not clean:
        return None
    low = clean.lower().strip(". ")
    if low in ("none", "n/a", "null", "[]", "no genes", "no qualifying genes"):
        return []
    toks = re.split(r"[,;\n\t]+", clean)
    non_empty = [t.strip() for t in toks if t.strip()]
    if not non_empty:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for raw_tok in non_empty:
        g = raw_tok.strip("`'\"*.").upper()
        if not g:
            return None
        if g in ("NONE", "N/A"):
            return [] if len(non_empty) == 1 else None
        if not _GENE_RE.match(g):
            return None
        if g not in seen:
            seen.add(g)
            out.append(g)
            if len(out) >= max_k:
                break
    return out if out else None


def parse_gene_list(text: str, *, max_k: int = 95) -> list[str]:
    parsed = parse_gene_list_strict(text, max_k=max_k)
    return [] if parsed is None else parsed


def parse_hf_json_gene_list(text: str, *, max_k: int = 100) -> list[str] | None:
    clean = strip_think(text)
    if not clean:
        return None
    if "```" in clean:
        for part in clean.split("```"):
            ps = part.strip()
            if ps.lower().startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("["):
                clean = ps
                break
    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        if not isinstance(item, str):
            continue
        g = item.strip().upper()
        if g and _GENE_RE.match(g) and g not in seen:
            seen.add(g)
            out.append(g)
            if len(out) >= max_k:
                break
    return out


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], *, k: int = 60, top_n: int = 100) -> list[str]:
    """Reciprocal Rank Fusion matching the `CellType/Vivo-9B` Hugging Face model card verbatim."""
    scores: dict[str, float] = defaultdict(float)
    for genes in ranked_lists:
        seen: set[str] = set()
        for rank, gene in enumerate(genes, start=1):
            g = str(gene).strip().upper()
            if g and g not in seen:
                seen.add(g)
                scores[g] += 1.0 / (k + rank)
    return [g for g, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]


def signed_contrastive_rrf(
    up_lists: Sequence[Sequence[str]],
    down_lists: Sequence[Sequence[str]],
    *,
    max_k: int = 95,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Signed-Contrastive RRF: mean(1/(60+rank_up)) - mean(1/(60+rank_down)), dropping ties <= 1e-12."""
    if type(max_k) is not int or max_k < 1:
        raise ValueError("max_k must be >= 1")

    def votes(samples: Sequence[Sequence[str]]) -> tuple[dict[str, float], dict[str, int]]:
        if not samples:
            return {}, {}
        weights: dict[str, list[float]] = defaultdict(list)
        for sample in samples:
            unique = dict.fromkeys(str(g).strip().upper() for g in sample if str(g).strip())
            for rank, gene in enumerate(unique, start=1):
                weights[gene].append(1.0 / (60 + rank))
        return (
            {g: math.fsum(ws) / len(samples) for g, ws in weights.items()},
            {g: len(ws) for g, ws in weights.items()},
        )

    up, up_counts = votes(up_lists)
    down, down_counts = votes(down_lists)

    def winners(
        support: dict[str, float],
        opposite: dict[str, float],
        counts: dict[str, int],
        n: int,
    ) -> list[dict[str, Any]]:
        if n <= 0:
            return []
        margins = {g: score - opposite.get(g, 0.0) for g, score in support.items()}
        ranked = sorted(
            (g for g in margins if margins[g] > _RRF_TIE_TOL),
            key=lambda g: (-margins[g], -counts[g], g),
        )
        return [
            {
                "gene": g,
                "rrf_score": margins[g],
                "score": margins[g],
                "consensus": round(counts[g] / n, 3),
                "count": counts[g],
            }
            for g in ranked[:max_k]
        ]

    return winners(up, down, up_counts, len(up_lists)), winners(down, up, down_counts, len(down_lists))


def resolve_default_modality(context: str, prompt_schema: str) -> str:
    if prompt_schema == "hf_card":
        return "CRISPRi"
    meta = _BUILTIN_CONTEXTS.get(context.strip().upper())
    return meta["default_modality"] if meta else "CRISPR knockout"


def resolve_effective_temperature(temperature: float, num_samples: int) -> float:
    if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
        raise ValueError("temperature must be a finite non-negative number.")
    return 0.6 if (int(num_samples) > 1 and float(temperature) <= 0.0) else float(temperature)


def build_hf_card_messages(
    *,
    intervention: str,
    context: str = "K562",
    modality: str = "CRISPRi",
    direction: str = "down",
    max_k: int = 100,
    threshold_delta: float = 0.1,
) -> list[dict[str, str]]:
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', got {direction!r}.")
    if type(max_k) is not int or not 1 <= max_k <= 150:
        raise ValueError(f"max_k must be in [1, 150], got {max_k!r}.")
    key = context.strip().upper()
    meta = _BUILTIN_CONTEXTS.get(key)
    ctx_obj = {
        "cell_line": meta["hf_cell_line"] if meta else context.strip(),
        "tissue": meta["hf_tissue"] if meta else "Human",
        "assay": meta["hf_assay"] if meta else "Perturb-seq",
    }
    pert_obj = [{"modality": modality.strip(), "target": intervention.strip()}]
    delta_expr = f">{threshold_delta:g}" if direction == "up" else f"<-{threshold_delta:g}"
    user_content = (
        f"Context: {json.dumps(ctx_obj)}\n"
        f"Perturbation: {json.dumps(pert_obj)}\n"
        "Information regime: baseline_only\n"
        "Prediction task:\n"
        f"Return a JSON list of at most {max_k} genes with standardized delta {delta_expr}, "
        f"ranked by decreasing absolute effect. Return every qualifying gene if fewer than {max_k}; "
        "do not pad. Return [] if none."
    )
    return [
        {"role": "system", "content": SYSTEM_DEG},
        {"role": "user", "content": user_content},
    ]


def build_deg_messages(
    *,
    intervention: str,
    context: str,
    modality: str,
    direction: str,
    max_k: int = 95,
    genotype: str = "WT",
    species: str = "human",
    threshold_lfc: float = 0.08,
) -> list[dict[str, str]]:
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', got {direction!r}.")
    if type(max_k) is not int or not 1 <= max_k <= 150:
        raise ValueError(f"max_k must be in [1, 150], got {max_k!r}.")

    key = context.strip().upper()
    meta = _BUILTIN_CONTEXTS.get(key)
    cell_type = meta["cell_type"] if meta else context.strip()
    lab_context = meta["lab_context"] if meta else context.strip()
    condition = meta["condition"] if meta else "unstimulated"
    assay = meta["assay"] if meta else "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC"
    pert = intervention.strip()

    ctx_lines = [
        f"Cell type: {cell_type}",
        f"Context: {lab_context}",
        f"Condition: {condition}",
        f"Genotype: {genotype}",
        f"Species: {species}",
        f"Perturbation type: {modality}",
        f"Assay: {assay}",
        "Response definition: perturbed minus control in the same context (log1p CP10k)",
        f"Perturbation: {pert}.",
        "No unlisted gene is implied unchanged.",
    ]
    ask_msg = (
        f"Return the genes whose expression goes {direction} significantly in response to this perturbation "
        f"(change >= {threshold_lfc:.2f} log1p CP10k vs matched control), strongest first, at most {max_k}. "
        f"Return every qualifying gene if fewer than {max_k}; do not pad. Write none if no gene qualifies.\n"
        "Answer format: GENE, GENE, ...\n"
        "Write none for an empty list."
    )
    return [
        {"role": "system", "content": SYSTEM_DEG},
        {"role": "user", "content": "\n".join(ctx_lines)},
        {"role": "user", "content": ask_msg},
    ]


def query_vllm_chat(
    *,
    vllm_url: str,
    served_model: str,
    messages: list[dict[str, str]],
    n: int = 8,
    temperature: float = 0.6,
    top_p: float = 0.95,
    presence_penalty: float = 1.0,
    max_tokens: int = 1024,
    enable_thinking: bool = False,
    api_key: str = "",
) -> list[str]:
    """Query local vLLM and return only complete (`finish_reason == 'stop'`), non-empty completions."""
    cleaned_url = vllm_url.strip()
    if "?" in cleaned_url or "#" in cleaned_url:
        raise ValueError("vllm_url must not contain query parameters or fragments.")
    parsed = urllib.parse.urlsplit(cleaned_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"vllm_url must be a valid http:// or https:// URL, got {vllm_url!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("vllm_url must not embed username/password credentials.")
    url = cleaned_url.rstrip("/") + "/chat/completions"
    eff_temp = resolve_effective_temperature(temperature, n)
    payload = {
        "model": served_model,
        "messages": messages,
        "n": int(n),
        "temperature": eff_temp,
        "top_p": float(top_p),
        "presence_penalty": float(presence_penalty),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: list[str] = []
    for ch in data.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        if ch.get("finish_reason") != "stop":
            continue
        txt = str((ch.get("message") or {}).get("content") or "")
        if strip_think(txt):
            out.append(txt)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run CellType/Vivo-9B with verified T=0.6, top_p=0.95, presence_penalty=1.0, RRF-8 defaults."
    )
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model", default="CellType/Vivo-9B")
    ap.add_argument("--prompt-schema", choices=("hf_card", "directional"), default="hf_card")
    ap.add_argument("--intervention", default="STAT1")
    ap.add_argument("--context", default="K562")
    ap.add_argument("--modality", default=None)
    ap.add_argument("--max-k", type=int, default=None)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--presence-penalty", type=float, default=1.0)
    args = ap.parse_args(argv)

    eff_max_k = args.max_k if args.max_k is not None else (100 if args.prompt_schema == "hf_card" else 95)
    eff_temp = resolve_effective_temperature(args.temperature, args.num_samples)
    modality = args.modality or resolve_default_modality(args.context, args.prompt_schema)

    if args.prompt_schema == "hf_card":
        up_msgs = build_hf_card_messages(
            intervention=args.intervention,
            context=args.context,
            modality=modality,
            direction="up",
            max_k=eff_max_k,
        )
        dn_msgs = build_hf_card_messages(
            intervention=args.intervention,
            context=args.context,
            modality=modality,
            direction="down",
            max_k=eff_max_k,
        )
        req_max_tokens = max(1024, 8 * int(eff_max_k))
    else:
        up_msgs = build_deg_messages(
            intervention=args.intervention,
            context=args.context,
            modality=modality,
            direction="up",
            max_k=eff_max_k,
        )
        dn_msgs = build_deg_messages(
            intervention=args.intervention,
            context=args.context,
            modality=modality,
            direction="down",
            max_k=eff_max_k,
        )
        req_max_tokens = max(256, 5 * int(eff_max_k))

    up_texts = query_vllm_chat(
        vllm_url=args.vllm_url,
        served_model=args.served_model,
        messages=up_msgs,
        n=args.num_samples,
        temperature=eff_temp,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        max_tokens=req_max_tokens,
    )
    dn_texts = query_vllm_chat(
        vllm_url=args.vllm_url,
        served_model=args.served_model,
        messages=dn_msgs,
        n=args.num_samples,
        temperature=eff_temp,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        max_tokens=req_max_tokens,
    )

    if args.prompt_schema == "hf_card":
        up_lists = [lst for t in up_texts if (lst := parse_hf_json_gene_list(t, max_k=150)) is not None]
        dn_lists = [lst for t in dn_texts if (lst := parse_hf_json_gene_list(t, max_k=150)) is not None]
    else:
        up_lists = [lst for t in up_texts if (lst := parse_gene_list_strict(t, max_k=150)) is not None]
        dn_lists = [lst for t in dn_texts if (lst := parse_gene_list_strict(t, max_k=150)) is not None]

    if not up_lists and not dn_lists:
        sys.stderr.write(
            f"Error: {args.served_model} returned no complete (finish_reason='stop') DEG completions.\n"
        )
        raise SystemExit(1)

    up_cons, dn_cons = signed_contrastive_rrf(up_lists, dn_lists, max_k=eff_max_k)
    out: dict[str, Any] = {
        "model": args.served_model,
        "prompt_schema": args.prompt_schema,
        "intervention": args.intervention,
        "context": args.context,
        "modality": modality,
        "recipe": {
            "enable_thinking": False,
            "temperature": eff_temp,
            "top_p": args.top_p,
            "presence_penalty": args.presence_penalty,
            "num_samples": args.num_samples,
            "valid_up_samples": len(up_lists),
            "valid_down_samples": len(dn_lists),
        },
        "up_genes": up_cons,
        "down_genes": dn_cons,
        "pi80_available": False,
    }
    if args.prompt_schema == "hf_card":
        out["hf_card_rrf8_up"] = rrf_fuse(up_lists, k=60, top_n=eff_max_k)
        out["hf_card_rrf8_down"] = rrf_fuse(dn_lists, k=60, top_n=eff_max_k)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

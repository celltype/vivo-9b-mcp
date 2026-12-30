"""Exact CellType/Vivo-9B prompt builders, strict parsers, housekeeping guards, and RRF consensus.

Covers all native single-call capabilities supported locally on open-weights `CellType/Vivo-9B`:
  1. `directional` & `hf_card` DEG prompts + Signed-Contrastive RRF (`k=60`) & HF `rrf_fuse`
  2. `predict_and_explain` joint UP/DOWN + mechanistic explanation prompt & parser
  3. `icba_singles` quantitative panel prediction (0-shot and 1..35-shot own-lab ICBA)
  4. `icba_cross_state` & `icba_state_shift` State-A -> State-B transfer (0..35 paired bridges)
  5. `pathway_forward` Hallmark/named and inline custom gene-signature scoring
  6. `inverse_design` Level-1 singles, Level-2 combinations (`A+B`), Level-3 sequences (`A->B`), abstention

Units contract:
  - Panel deltas are perturbed minus matched non-targeting control in `log1p(CP10k)`,
    quantized to 1 decimal place (`round(x, 1)`).
  - Top-K lists use uppercase HGNC gene symbols ordered strongest-first.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

InverseCandidate = str | list[str] | list[dict[str, Any]]

_RRF_TIE_TOL = 1e-12
COMPACT_MANY_SHOT_SCHEMA = "vivo4_many_shot_icba_v1"

# Canonical assay-invariant baseline pathway panels.
PATHWAY_PANELS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mitochondrial", re.compile(r"^(?:MT-|NDUF|COX[0-9]|ATP5)", re.I)),
    ("ribosomal", re.compile(r"^(?:RPL(?:P?[0-9])|RPS(?!6K[ABCL])[0-9]|RPSA$|MRP[SL][0-9])", re.I)),
    ("interferon", re.compile(r"^(?:IFIT|IFN|ISG|OAS|MX[12]$|IRF|GBP[1-7]$|CXCL1[01]$)", re.I)),
    ("cell_cycle", re.compile(r"^(?:CCN[ABDE]|CDK[0-9]|MCM[2-7]|MKI67$|PCNA$|E2F|MYC$|TOP2A$)", re.I)),
    ("stress", re.compile(r"^(?:HSP|DNAJ|ATF[34]$|DDIT|JUN|FOS|XBP1$|HSPA5$)", re.I)),
    ("apoptosis", re.compile(r"^(?:CASP|BCL2|BAX$|BAK1$|TP53$|BBC3$|PMAIP1$|FAS$)", re.I)),
    ("matrix", re.compile(r"^(?:COL[0-9]|MMP[0-9]|ITG[AB]|FN1$|LAM[ABC])", re.I)),
)

PATHWAY_KEYS: tuple[str, ...] = tuple(k for k, _ in PATHWAY_PANELS)

# Ribosomal / mitochondrial housekeeping filter preventing baseline prompt echo.
# Explicitly excludes ribosomal S6 kinases (RPS6KA*, RPS6KB*, RPS6KC*, RPS6KL*).
_HOUSEKEEPING_RE = re.compile(
    r"^(?:RPLP?\d+|RPS(?!6K[ABCL])\d+|RPSA$|MRP[SL]\d+|MT-)",
    re.IGNORECASE,
)

# Modality, guide, replicate, and direction suffixes stripped for sibling-perturbation exclusion.
# Note: bare numeric replicate suffixes require whitespace/underscore/colon (`_1`, `:2`), NEVER hyphen (`-1`),
# so hyphenated genes and cytokines (`IL-2`/`IL-6`, `NKX2-1`/`NKX2-5`, `PD-1`, `IP-10`) are preserved intact.
_SIBLING_SUFFIX_RE = re.compile(
    r"(?:(?:[\s_:-]+(?:"
    r"CRISPR[IA]|KO|KD|OE|ACT|ACTIVATION|INHIB(?:ITION)?|SHRNA|SIRNA|"
    r"OVEREXPR(?:ESSION)?|KNOCKOUT|KNOCKDOWN|UP|DOWN|PLUS|MINUS|POS|NEG|REV|FWD|"
    r"(?:SG|GRNA|GUIDE|SH|SI|REP|CLONE|POOL)[A-Z0-9]*"
    r"))|(?:[\s_:]+\d+))+$",
    re.IGNORECASE,
)
_SIBLING_PREFIX_DELIM_RE = re.compile(r"^(?:SG|SH|SI|GRNA)[_-](?=[A-Z0-9])", re.IGNORECASE)
_SIBLING_PREFIX_CAMEL_RE = re.compile(r"^(?:sg|sh|si|gRNA)(?=[A-Z][A-Z0-9])")
_COMBO_SPLIT_RE = re.compile(r"\s*(?:->|<-|<->|_TO_|_VS_|\+|/|;|\s+AND\s+)\s*", re.IGNORECASE)
_CONTROL_PARTNERS: frozenset[str] = frozenset(
    {
        "CTRL",
        "CONTROL",
        "NTC",
        "NON-TARGETING",
        "NONTARGETING",
        "NON_TARGETING",
        "SCRAMBLED",
        "SCR",
        "SAFE",
        "DMSO",
        "VEHICLE",
        "VEH",
        "MOCK",
        "UNTREATED",
        "EMPTY",
        "WT",
    }
)

CANONICAL_BASELINE_BINS: tuple[str, ...] = (
    "top5",
    "high",
    "mid",
    "low",
    "absent_or_unexpressed",
    "unknown",
)

_BASELINE_BIN_ALIASES: dict[str, str] = {
    "top5": "top5",
    "top_5": "top5",
    "very_high": "top5",
    "high": "high",
    "mid": "mid",
    "medium": "mid",
    "moderate": "mid",
    "low": "low",
    "absent": "absent_or_unexpressed",
    "unexpressed": "absent_or_unexpressed",
    "none": "absent_or_unexpressed",
    "zero": "absent_or_unexpressed",
    "absent_or_unexpressed": "absent_or_unexpressed",
    "unknown": "unknown",
    "": "unknown",
}

# Neutral generic fallback pathway percentiles used only when custom contexts omit baseline expression.
GENERIC_FALLBACK_PATHWAY_PCT: dict[str, float] = {
    "mitochondrial": 0.50,
    "ribosomal": 0.50,
    "interferon": 0.50,
    "cell_cycle": 0.50,
    "stress": 0.50,
    "apoptosis": 0.50,
    "matrix": 0.50,
}

# Built-in public human cellular reference contexts.
PUBLIC_CONTEXT_META: dict[str, dict[str, Any]] = {
    "K562": {
        "id": "K562",
        "cell_type": "K562 erythroleukemia cell line",
        "lab_context": "HUMAN_K562 | K562 human erythroleukemia cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "species": "human",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "hf_cell_line": "K562",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
        "default_modality": "CRISPR knockout",
        "is_builtin": True,
        "notes": "Proliferating human erythroleukemia reference context.",
    },
    "HEPG2": {
        "id": "HEPG2",
        "cell_type": "HepG2 hepatocellular carcinoma cell line",
        "lab_context": "HUMAN_HEPG2 | HepG2 human hepatocyte-like cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "species": "human",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "hf_cell_line": "HepG2",
        "hf_tissue": "Liver",
        "hf_assay": "Perturb-seq",
        "default_modality": "CRISPRi knockdown",
        "is_builtin": True,
        "notes": "Human hepatic epithelial reference context.",
    },
    "JURKAT": {
        "id": "JURKAT",
        "cell_type": "Jurkat T-cell leukemia line",
        "lab_context": "HUMAN_JURKAT | Jurkat human T lymphocyte cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "species": "human",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "hf_cell_line": "Jurkat",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
        "default_modality": "CRISPRi knockdown",
        "is_builtin": True,
        "notes": "Human lymphoid T-cell reference context.",
    },
    "RPE1": {
        "id": "RPE1",
        "cell_type": "RPE1 retinal pigment epithelial cell line",
        "lab_context": "HUMAN_RPE1 | hTERT-RPE1 human retinal pigment epithelial cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "species": "human",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "hf_cell_line": "RPE1",
        "hf_tissue": "Retina",
        "hf_assay": "Perturb-seq",
        "default_modality": "CRISPRi knockdown",
        "is_builtin": True,
        "notes": "Non-transformed human epithelial reference context.",
    },
    "PBMC": {
        "id": "PBMC",
        "cell_type": "Human primary PBMC",
        "lab_context": "HUMAN_PBMC | Primary human peripheral blood mononuclear cells (scRNA-seq)",
        "condition": "unstimulated",
        "species": "human",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs control",
        "hf_cell_line": "PBMC",
        "hf_tissue": "Blood",
        "hf_assay": "scRNA-seq",
        "default_modality": "Cytokine stimulation",
        "is_builtin": True,
        "notes": "Primary human immune reference context for cytokine and immunomodulator perturbations.",
    },
    "THP1": {
        "id": "THP1",
        "cell_type": "THP-1 monocyte",
        "lab_context": "HUMAN_THP1 | THP-1 human monocyte cell line (scRNA-seq Perturb-seq)",
        "condition": "unstimulated",
        "species": "human",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "hf_cell_line": "THP-1",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
        "default_modality": "CRISPR knockout",
        "is_builtin": True,
        "notes": "Resting human myeloid monocyte reference context.",
    },
    "M1": {
        "id": "M1",
        "cell_type": "THP-1 M1 macrophage",
        "lab_context": "HUMAN_M1 | THP-1 M1-polarized macrophage (PMA + LPS + IFN-gamma)",
        "condition": "PMA + LPS + IFN-gamma",
        "species": "human",
        "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
        "hf_cell_line": "THP-1 M1 macrophage",
        "hf_tissue": "Blood",
        "hf_assay": "Perturb-seq",
        "default_modality": "CRISPR knockout",
        "is_builtin": True,
        "notes": "Inflammatory M1-polarized macrophage reference context.",
    },
}

# Approximate reference baseline pathway percentiles for built-in human cell contexts.
DEFAULT_PATHWAY_PCT: dict[str, dict[str, float]] = {
    "K562": {
        "mitochondrial": 0.78,
        "ribosomal": 0.79,
        "interferon": 0.42,
        "cell_cycle": 0.73,
        "stress": 0.62,
        "apoptosis": 0.51,
        "matrix": 0.31,
    },
    "HEPG2": {
        "mitochondrial": 0.81,
        "ribosomal": 0.75,
        "interferon": 0.44,
        "cell_cycle": 0.67,
        "stress": 0.65,
        "apoptosis": 0.53,
        "matrix": 0.42,
    },
    "JURKAT": {
        "mitochondrial": 0.76,
        "ribosomal": 0.80,
        "interferon": 0.48,
        "cell_cycle": 0.74,
        "stress": 0.59,
        "apoptosis": 0.56,
        "matrix": 0.28,
    },
    "RPE1": {
        "mitochondrial": 0.77,
        "ribosomal": 0.74,
        "interferon": 0.46,
        "cell_cycle": 0.66,
        "stress": 0.61,
        "apoptosis": 0.52,
        "matrix": 0.58,
    },
    "PBMC": {
        "mitochondrial": 0.74,
        "ribosomal": 0.76,
        "interferon": 0.63,
        "cell_cycle": 0.42,
        "stress": 0.58,
        "apoptosis": 0.57,
        "matrix": 0.33,
    },
    "THP1": {
        "mitochondrial": 0.78,
        "ribosomal": 0.76,
        "interferon": 0.52,
        "cell_cycle": 0.69,
        "stress": 0.61,
        "apoptosis": 0.55,
        "matrix": 0.35,
    },
    "M1": {
        "mitochondrial": 0.73,
        "ribosomal": 0.65,
        "interferon": 0.81,
        "cell_cycle": 0.55,
        "stress": 0.67,
        "apoptosis": 0.59,
        "matrix": 0.46,
    },
}

EXAMPLE_PANELS: dict[str, dict[str, Any]] = {
    "interferon_isg_core": {
        "description": "Core Type I/II interferon and ISG inflammatory markers (6 genes).",
        "genes": ["ISG15", "CXCL10", "CCL8", "IDO1", "MX1", "GBP1"],
    },
    "immune_signaling_16": {
        "description": "Compact 16-gene innate immune activation, chemokine, and MHC-II readout panel.",
        "genes": [
            "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "GBP1", "CXCL10", "CCL2",
            "CCL3", "CCL4", "CCL8", "IL1B", "TNF", "CXCL8", "HLA-DRA", "CD74",
        ],
    },
    "cell_cycle_viability_8": {
        "description": "Proliferation and stress counter-screen markers for cytotoxicity triage.",
        "genes": ["MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1", "DDIT3", "HSPA5", "CDKN1A"],
    },
}

# Common non-canonical aliases -> official HGNC symbols.
COMMON_HGNC_ALIASES: dict[str, str] = {
    "TMEM173": "STING1",
    "DDX58": "RIGI",
    "MDA5": "IFIH1",
    "PDL1": "CD274",
    "PD-L1": "CD274",
    "B7H1": "CD274",
    "PD1": "PDCD1",
    "PD-1": "PDCD1",
    "IL8": "CXCL8",
    "TNFA": "TNF",
    "TNF-ALPHA": "TNF",
    "IFN-G": "IFNG",
    "A20": "TNFAIP3",
    "P65": "RELA",
    "P50": "NFKB1",
    "P53": "TP53",
    "P21": "CDKN1A",
    "IKBA": "NFKBIA",
    "IKK2": "IKBKB",
    "NEMO": "IKBKG",
    "C-MYC": "MYC",
    "CMYC": "MYC",
    "HER2": "ERBB2",
    "VEGF": "VEGFA",
    "MCP1": "CCL2",
    "IP10": "CXCL10",
    "IP-10": "CXCL10",
    "RANTES": "CCL5",
    "MIP1A": "CCL3",
    "MIP1B": "CCL4",
    "C19ORF66": "SHFL",
    "FAM26F": "CALHM6",
    "H2AFX": "H2AX",
    "HIST1H2BC": "H2BC4",
}

_THINK_CAPTURE_RE = re.compile(r"<think>(.*?)</think>", re.S)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_JSON_RE = re.compile(r"\{.*\}", re.S)
_FLAT_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)
_GENE_RE = re.compile(r"^[A-Z0-9][A-Z0-9._-]{0,24}$")
_ENSEMBL_RE = re.compile(r"^ENS[A-Z]*G\d{6,}(?:\.\d+)?$", re.IGNORECASE)

SYSTEM_DEG = (
    "Forecast measured biological responses. Use only the supplied evidence. "
    "Return only the requested answer format."
)

SYSTEM_INVERSE_DESIGN_DIRECT = (
    "You are a biological perturbation design model. Given a cellular context, a target "
    "transcriptional/pathway goal, and an assayed candidate library, select and rank the "
    "perturbations most likely to achieve the goal (while keeping flat-constrained axes unchanged), "
    "or abstain if no candidate in the library is feasible. Return ONLY the requested JSON object."
)

SYSTEM_INVERSE_DESIGN_THINK = (
    "You are a biological perturbation design model. Given a cellular context, a target "
    "transcriptional/pathway goal, and an assayed candidate library, select and rank the "
    "perturbations most likely to achieve the goal (while keeping flat-constrained axes unchanged), "
    "or abstain if no candidate in the library is feasible. Reason concisely inside <think>...</think>, "
    "then return ONLY the requested JSON object."
)

SYSTEM_INVERSE_COMBO = (
    "You are a biological perturbation design model specializing in combinatorial interventions. "
    "Given a starting cellular state, a target phenotypic/transcriptional goal, and an assayed "
    "library of perturbation combinations, rank the top combinations most likely to achieve "
    "the goal (beyond additive/single-agent baselines), or abstain if no combination in the "
    "library is feasible. Return ONLY the requested JSON object after any reasoning block."
)

SYSTEM_INVERSE_SEQUENTIAL = (
    "You are a biological perturbation design model specializing in ordered multi-step protocols. "
    "Given a starting cellular state, a target final state goal, and an assayed set of sequential "
    "interventions (step 1 priming/activation followed by step 2 perturbation), output the ordered "
    "plan most likely to reach the goal, or abstain if no measured sequence in the library is "
    "feasible. Return ONLY the requested JSON object after any reasoning block."
)

SYSTEM_PATHWAY_FORWARD = (
    "You are a biological perturbation pathway-scoring model. Given a cellular context, "
    "a perturbation, and a set of queried pathways (including optional custom gene signatures "
    "defined inline), predict each signature's direction (UP, DOWN, or FLAT), cohort-standardized "
    "activity shift (rounded to 1 decimal, clipped to [-5.0, 5.0]), and up to 3 driving genes "
    "from the signature ([] when FLAT). When a custom gene list is supplied, score strictly from "
    "the supplied genes, ignoring the label name. Return ONLY a JSON object."
)

SYSTEM_PATHWAY_FORWARD_THINK = (
    "You are a biological perturbation pathway-scoring model. Given a cellular context, a "
    "perturbation, and queried pathways or inline custom gene signatures, predict each signature's "
    "direction (UP, DOWN, or FLAT), standardized activity shift (1 decimal, clipped to [-5.0, 5.0]), "
    "and up to 3 driving genes from the signature ([] when FLAT). When an inline gene list is "
    "supplied, score strictly from the supplied genes, ignoring the label name. Reason concisely "
    "inside <think>...</think>, then return ONLY the requested JSON object."
)


def is_ensembl_id(symbol: str) -> bool:
    return bool(_ENSEMBL_RE.match(str(symbol or "").strip()))


def is_valid_gene_format(symbol: str) -> bool:
    s = str(symbol or "").strip().upper()
    return bool(s and _GENE_RE.match(s))


def canonicalize_symbol(symbol: str) -> str:
    g = str(symbol or "").strip().upper()
    return COMMON_HGNC_ALIASES.get(g, g)


def _strip_single_pert_decorations(token: str) -> str:
    raw = token.strip()
    # Apply case-sensitive camelCase prefix stripping BEFORE uppercasing so real HGNC genes
    # (SHH, SGK1, SIK1, SHARPIN, SHFL) are never mangled while `sgTP53` / `shSTAT1` strip cleanly.
    # Strip delimited guide prefixes (`SG_SHH`, `SH-SGK1`) BEFORE suffixes so target symbols
    # starting with SH/SG/SI are never stripped as guide suffixes.
    no_camel = _SIBLING_PREFIX_CAMEL_RE.sub("", raw) or raw
    up = no_camel.upper()
    no_pre = _SIBLING_PREFIX_DELIM_RE.sub("", up).strip() or up
    no_suf = _SIBLING_SUFFIX_RE.sub("", no_pre).strip() or no_pre
    return no_suf


def extract_sibling_keys(name: str) -> frozenset[str]:
    """Compute canonical sibling-exclusion keys catching aliases, modalities, guides, and control pairs."""
    raw = str(name or "").strip()
    if not raw:
        return frozenset()
    up = raw.upper()
    keys: set[str] = {f"raw:{up}"}

    stripped = _strip_single_pert_decorations(raw)
    keys.add(f"base:{stripped}")

    parts_raw = [p.strip() for p in _COMBO_SPLIT_RE.split(raw) if p.strip()]
    if len(parts_raw) >= 2:
        parts_canon: list[str] = []
        for part in parts_raw:
            p_clean = _strip_single_pert_decorations(part)
            if p_clean in _CONTROL_PARTNERS:
                continue
            parts_canon.append(canonicalize_symbol(p_clean))
        if len(parts_canon) == 1:
            keys.add(f"base:{parts_canon[0]}")
            keys.add(f"canon:{parts_canon[0]}")
        elif len(parts_canon) >= 2:
            keys.add("pair_unordered:" + "+".join(sorted(parts_canon)))
    else:
        keys.add(f"canon:{canonicalize_symbol(up)}")
        keys.add(f"canon:{canonicalize_symbol(stripped)}")

    return frozenset(keys)


def is_housekeeping_gene(symbol: str) -> bool:
    """Return True for ribosomal (`RPL*`/`RPS*`/`RPLP*`/`RPSA`/`MRPL*`/`MRPS*`) or
    mitochondrial (`MT-*`) genes, explicitly preserving ribosomal S6 kinases (`RPS6KA*`..`RPS6KL*`)."""
    return bool(_HOUSEKEEPING_RE.match(str(symbol or "").strip()))


def filter_housekeeping_genes(
    genes: list[str] | None,
    *,
    preserve_targets: set[str] | None = None,
) -> list[str]:
    keep_targets = {str(t).strip().upper() for t in (preserve_targets or set()) if str(t).strip()}
    out: list[str] = []
    seen: set[str] = set()
    for raw in genes or []:
        g = str(raw).strip().upper()
        if not g or g in seen:
            continue
        if is_housekeeping_gene(g) and g not in keep_targets:
            continue
        seen.add(g)
        out.append(g)
    return out


def _finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def q1(value: float, decimals: int = 1) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"Non-numeric value: {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    rv = round(fv, int(decimals))
    return 0.0 if rv == 0.0 else rv


def normalize_gene(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError(f"Gene symbol must be a string, got {type(symbol).__name__}.")
    g = symbol.strip().upper()
    if not g or not _GENE_RE.match(g):
        raise ValueError(
            f"Invalid gene symbol {symbol!r}. Expected uppercase HGNC-style symbol (e.g. 'STAT1', 'HLA-DRA')."
        )
    return g


def normalize_intervention(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"Intervention name must be a non-empty string, got {type(name).__name__}.")
    s = name.strip()
    if not s or len(s) > 120:
        raise ValueError(f"Invalid intervention name {name!r}.")
    return s


def normalize_panel(panel: list[str], *, min_len: int = 1, max_len: int = 128) -> list[str]:
    if not isinstance(panel, list) or len(panel) < min_len:
        raise ValueError(f"`panel` must be a list of at least {min_len} gene symbol(s).")
    if len(panel) > max_len:
        raise ValueError(f"`panel` exceeds maximum allowed length of {max_len} genes (got {len(panel)}).")
    seen: set[str] = set()
    out: list[str] = []
    for raw in panel:
        g = normalize_gene(raw)
        if g not in seen:
            seen.add(g)
            out.append(g)
    return sorted(out)


def normalize_baseline_bin(value: str | None) -> str:
    key = str(value or "").strip().lower()
    if key not in _BASELINE_BIN_ALIASES:
        raise ValueError(
            f"Unknown target_baseline_bin {value!r}. Expected one of: {', '.join(CANONICAL_BASELINE_BINS)}."
        )
    return _BASELINE_BIN_ALIASES[key]


def pathway_pct_header(ranked_genes: list[str]) -> dict[str, float]:
    n = max(1, len(ranked_genes))
    out: dict[str, float] = {}
    for pname, rx in PATHWAY_PANELS:
        pcts = [1.0 - (i / float(n)) for i, g in enumerate(ranked_genes) if rx.search(str(g))]
        out[pname] = round(float(sum(pcts) / len(pcts)), 3) if pcts else 0.0
    return out


def target_baseline_bin(ranked_genes: list[str], target: str) -> str:
    tu = target.strip().upper()
    n = max(1, len(ranked_genes))
    for i, g in enumerate(ranked_genes):
        if str(g).strip().upper() == tu:
            frac = i / n
            if frac < 0.05:
                return "top5"
            if frac < 0.25:
                return "high"
            if frac < 0.60:
                return "mid"
            return "low"
    return "absent_or_unexpressed"


def validate_pathway_pct(pct: dict[str, float]) -> dict[str, float]:
    if not isinstance(pct, dict):
        raise ValueError("baseline_pathway_pct must be a dict.")
    out: dict[str, float] = {}
    for k in PATHWAY_KEYS:
        if k not in pct:
            raise ValueError(
                f"Missing pathway key {k!r} in baseline_pathway_pct. Required keys: {list(PATHWAY_KEYS)}."
            )
        if not _finite_number(pct[k]):
            raise ValueError(f"baseline_pathway_pct[{k!r}] must be a finite number in [0.0, 1.0].")
        fv = float(pct[k])
        if fv < 0.0 or fv > 1.0:
            raise ValueError(f"baseline_pathway_pct[{k!r}] must be in [0.0, 1.0], got {pct[k]!r}.")
        out[k] = round(fv, 3)
    return out


def extract_panel_delta(
    delta: dict[str, float],
    panel: list[str],
    *,
    label: str,
    decimals: int = 1,
) -> tuple[dict[str, float], list[str]]:
    if not isinstance(delta, dict):
        raise ValueError(f"{label} must be a dict mapping gene symbol -> numeric delta.")
    upper = {str(k).strip().upper(): v for k, v in delta.items()}
    out: dict[str, float] = {}
    missing: list[str] = []
    for g in panel:
        if g not in upper or upper[g] is None:
            missing.append(g)
        else:
            out[g] = q1(upper[g], decimals=decimals)
    return out, missing


def resolve_context(context: str | dict[str, Any] | None) -> dict[str, Any]:
    """Resolve a built-in public reference context ID (e.g. 'K562', 'PBMC') or custom context dict."""
    if context is None:
        key = "K562"
        base = dict(PUBLIC_CONTEXT_META[key])
        base["baseline_pathway_pct"] = dict(DEFAULT_PATHWAY_PCT[key])
        base["baseline_pathway_pct_provenance"] = "builtin_reference"
        return base
    if isinstance(context, str):
        key = context.strip().upper()
        if key in PUBLIC_CONTEXT_META:
            base = dict(PUBLIC_CONTEXT_META[key])
            base["baseline_pathway_pct"] = dict(DEFAULT_PATHWAY_PCT[key])
            base["baseline_pathway_pct_provenance"] = "builtin_reference"
            return base
        label = context.strip() or "Custom human cell state"
        return {
            "id": key or "CUSTOM",
            "cell_type": label,
            "lab_context": label,
            "condition": "unstimulated",
            "species": "human",
            "assay": "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
            "hf_cell_line": label,
            "hf_tissue": "Human",
            "hf_assay": "Perturb-seq",
            "default_modality": "CRISPR knockout",
            "baseline_pathway_pct": dict(GENERIC_FALLBACK_PATHWAY_PCT),
            "baseline_pathway_pct_provenance": "generic_fallback",
            "is_builtin": False,
        }
    if isinstance(context, dict):
        cid = str(context.get("id") or "").strip().upper()
        if cid in PUBLIC_CONTEXT_META and "lab_context" not in context:
            merged = dict(PUBLIC_CONTEXT_META[cid])
            merged["baseline_pathway_pct"] = dict(DEFAULT_PATHWAY_PCT[cid])
            merged["baseline_pathway_pct_provenance"] = "builtin_reference"
            merged.update(context)
            if "baseline_pathway_pct" in context:
                merged["baseline_pathway_pct_provenance"] = "user_supplied"
            return merged
        out = dict(context)
        out.setdefault("id", cid or "CUSTOM")
        out.setdefault("cell_type", str(out.get("lab_context") or "Custom human cell state"))
        out.setdefault("lab_context", str(out.get("cell_type") or "Custom human cell state"))
        out.setdefault("condition", "unstimulated")
        out.setdefault("species", "human")
        out.setdefault("assay", "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC")
        out.setdefault("hf_cell_line", str(out.get("cell_type") or "Custom"))
        out.setdefault("hf_tissue", "Human")
        out.setdefault("hf_assay", "Perturb-seq")
        out.setdefault("default_modality", "CRISPR knockout")
        out.setdefault("is_builtin", False)
        if "baseline_pathway_pct" in out and out["baseline_pathway_pct"] is not None:
            out["baseline_pathway_pct_provenance"] = "user_supplied"
        else:
            ranked = out.get("baseline_genes_ranked") or []
            if ranked:
                out["baseline_pathway_pct"] = pathway_pct_header(ranked)
                out["baseline_pathway_pct_provenance"] = "computed_from_baseline_genes"
            else:
                out["baseline_pathway_pct"] = dict(GENERIC_FALLBACK_PATHWAY_PCT)
                out["baseline_pathway_pct_provenance"] = "generic_fallback"
        return out
    raise ValueError(f"Unsupported context type: {type(context).__name__}")


def _context_with_condition(ctx: dict[str, Any]) -> str:
    lab = str(ctx.get("lab_context") or ctx.get("cell_type") or "Custom human cell state").strip()
    cond = str(ctx.get("condition") or "").strip()
    if cond and not re.search(r"(?:^|\|\s*)condition\s*:", lab, re.IGNORECASE):
        return f"{lab} | condition: {cond}"
    return lab


def _deg_context_lines(
    *,
    intervention: str,
    cell_type: str,
    lab_context: str,
    condition: str,
    modality: str,
    genotype: str,
    species: str,
    assay: str,
    baseline_genes_ranked: list[str] | None,
    measured_gene_universe: list[str] | None,
    strip_housekeeping: bool,
    max_baseline_genes: int,
) -> list[str]:
    pert = normalize_intervention(intervention)
    max_bg = max(1, min(2000, int(max_baseline_genes)))

    raw_base = [str(g).strip().upper() for g in (baseline_genes_ranked or []) if str(g).strip()]
    if strip_housekeeping and raw_base:
        preserve = {pert.upper()} if is_housekeeping_gene(pert) else set()
        raw_base = filter_housekeeping_genes(raw_base, preserve_targets=preserve)
    ranked_base = " ".join(raw_base[:max_bg])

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
    ]
    if ranked_base:
        ctx_lines.append(f"Baseline variable genes ranked by control expression: {ranked_base}")
    if measured_gene_universe:
        u_clean = [str(g).strip().upper() for g in measured_gene_universe if str(g).strip()]
        if u_clean:
            if len(u_clean) > 1000:
                u_hdr = (
                    f"Assay measured gene universe (showing first 1000 of {len(u_clean)} genes; "
                    "return ONLY genes from this assay): "
                )
            else:
                u_hdr = (
                    f"Assay measured gene universe ({len(u_clean)} genes; "
                    "return ONLY genes from this assay): "
                )
            ctx_lines.append(u_hdr + " ".join(u_clean[:1000]))
    ctx_lines.append("No unlisted gene is implied unchanged.")
    return ctx_lines


def build_deg_messages(
    *,
    intervention: str,
    cell_type: str,
    lab_context: str,
    condition: str,
    direction: str,
    modality: str = "CRISPR knockout",
    genotype: str = "WT",
    species: str = "human",
    assay: str = "single-cell RNA-seq, pseudobulk",
    baseline_genes_ranked: list[str] | None = None,
    measured_gene_universe: list[str] | None = None,
    strip_housekeeping: bool = True,
    max_baseline_genes: int = 500,
    max_k: int = 95,
    threshold_lfc: float = 0.08,
) -> list[dict[str, str]]:
    """Build ribosomal-echo-safe 3-message directional DEG prompt for CellType/Vivo-9B."""
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', got {direction!r}.")
    if type(max_k) is not int or not 1 <= max_k <= 150:
        raise ValueError(f"max_k must be an integer in [1, 150], got {max_k!r}.")
    ctx_lines = _deg_context_lines(
        intervention=intervention,
        cell_type=cell_type,
        lab_context=lab_context,
        condition=condition,
        modality=modality,
        genotype=genotype,
        species=species,
        assay=assay,
        baseline_genes_ranked=baseline_genes_ranked,
        measured_gene_universe=measured_gene_universe,
        strip_housekeeping=strip_housekeeping,
        max_baseline_genes=max_baseline_genes,
    )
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


def build_hf_card_deg_messages(
    *,
    intervention: str,
    context: dict[str, Any],
    direction: str,
    modality: str = "CRISPRi",
    max_k: int = 100,
    threshold_delta: float = 0.1,
) -> list[dict[str, str]]:
    """Build JSON-list DEG prompt matching the `CellType/Vivo-9B` Hugging Face model card verbatim."""
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', got {direction!r}.")
    if type(max_k) is not int or not 1 <= max_k <= 150:
        raise ValueError(f"max_k must be an integer in [1, 150], got {max_k!r}.")
    pert = normalize_intervention(intervention)
    ctx_obj = {
        "cell_line": str(context.get("hf_cell_line") or context.get("cell_type") or "K562"),
        "tissue": str(context.get("hf_tissue") or "Human"),
        "assay": str(context.get("hf_assay") or "Perturb-seq"),
    }
    pert_obj = [{"modality": modality.strip() or "CRISPRi", "target": pert}]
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


def build_predict_and_explain_messages(
    *,
    intervention: str,
    cell_type: str,
    lab_context: str,
    condition: str,
    modality: str = "CRISPR knockout",
    genotype: str = "WT",
    species: str = "human",
    assay: str = "single-cell RNA-seq, pseudobulk",
    baseline_genes_ranked: list[str] | None = None,
    measured_gene_universe: list[str] | None = None,
    strip_housekeeping: bool = True,
    max_baseline_genes: int = 500,
    max_k: int = 40,
    threshold_lfc: float = 0.08,
) -> list[dict[str, str]]:
    """Build joint `Up: ... / Down: ... / Explanation: ...` prompt for single-call DEG + explanation."""
    if type(max_k) is not int or not 1 <= max_k <= 150:
        raise ValueError(f"max_k must be an integer in [1, 150], got {max_k!r}.")
    lines = _deg_context_lines(
        intervention=intervention,
        cell_type=cell_type,
        lab_context=lab_context,
        condition=condition,
        modality=modality,
        genotype=genotype,
        species=species,
        assay=assay,
        baseline_genes_ranked=baseline_genes_ranked,
        measured_gene_universe=measured_gene_universe,
        strip_housekeeping=strip_housekeeping,
        max_baseline_genes=max_baseline_genes,
    )
    lines.append(
        "Return the genes whose expression goes up and down significantly in response to this perturbation "
        f"(change >= {threshold_lfc:.2f} log1p CP10k vs matched control), strongest first, "
        f"at most {max_k} per direction. Do not pad. Write none for an empty list."
    )
    lines.append("Briefly explain the prediction using the supplied evidence.")
    lines.extend(["Answer format:", "Up: GENE, GENE, ...", "Down: GENE, GENE, ...", "Explanation: ..."])
    return [
        {"role": "system", "content": SYSTEM_DEG},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _fmt_q1_compact(val: float) -> str:
    q = round(float(val), 1)
    if abs(q) < 0.05:
        q = 0.0
    return f"{q:.1f}"


def build_icba_singles_messages(
    *,
    intervention: str,
    lab_context: str,
    condition: str,
    baseline_pathway_pct: dict[str, float],
    panel: list[str],
    shots: list[dict[str, Any]],
    modality: str = "CRISPR knockout",
    target_bin: str = "unknown",
    species: str = "human",
    assay: str = "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC",
) -> list[dict[str, str]]:
    """Build 1-message `icba_singles` JSON prompt (N=0..20)."""
    pert = normalize_intervention(intervention)
    n_shots = len(shots)
    ctx_full = _context_with_condition({"lab_context": lab_context, "condition": condition})
    payload = {
        "scenario": "icba_singles",
        "lab_context": ctx_full,
        "species": species,
        "assay": assay,
        "baseline_pathway_pct": validate_pathway_pct(baseline_pathway_pct),
        "n_shots": n_shots,
        "panel": list(panel),
        "shots": shots,
        "query": {
            "intervention": pert,
            "modality": modality,
            "target_baseline_bin": normalize_baseline_bin(target_bin),
        },
    }
    instr = (
        f"In-Context Biological Adaptation: use the assay-invariant baseline pathway percentiles "
        f"and the {n_shots} measured perturbation example(s) from this lab context to predict the "
        f"signed expression delta for EVERY gene in `panel` for the unseen `query` perturbation "
        f"(outputting calibrated near-zero values only if the query is truly inert in this assay). "
        f"Return ONLY a single valid JSON object mapping each panel gene symbol to a 1-decimal "
        f"signed number (e.g. -1.2 or 0.7). Do NOT copy the prompt mean or any single example."
    )
    return [{"role": "user", "content": f"{instr}\n{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"}]


def build_compact_singles_messages(
    *,
    intervention: str,
    lab_context: str,
    condition: str,
    panel: list[str],
    shots: list[dict[str, Any]],
    modality: str = "CRISPR knockout",
) -> list[dict[str, str]]:
    """Build compact pipe-delimited ICBA prompt for 21..35 own-lab shots."""
    pert = normalize_intervention(intervention)
    n_s = len(shots)
    ctx_full = _context_with_condition({"lab_context": lab_context, "condition": condition})
    lines = [
        f"Many-Shot In-Context Biological Adaptation ({COMPACT_MANY_SHOT_SCHEMA} | icba_singles): "
        f"use the {n_s} measured perturbation example(s) from this biological context to predict "
        f"the signed expression delta for the unseen query perturbation on EVERY gene in PANEL. "
        f"Return ONLY a single valid JSON object mapping each gene symbol to a 1-decimal signed number. "
        f"Do NOT emit a flat shot average or copy any single example.",
        f"CONTEXT: {ctx_full} | modality={modality}",
        f"PANEL ({len(panel)}): {','.join(panel)}",
        f"SHOTS (N={n_s}; format TARGET|v1,...):",
    ]
    if n_s == 0:
        lines.append("(none — predict zero-shot from biology)")
    else:
        for sh in shots:
            vals = ",".join(_fmt_q1_compact(sh["delta"][g]) for g in panel)
            lines.append(f"{sh['intervention']}|{vals}")
    lines.append("QUERY:")
    lines.append(pert)
    return [{"role": "user", "content": "\n".join(lines)}]


def sort_bridges_by_state_a_similarity(
    bridges: list[dict[str, Any]],
    delta_state_a: dict[str, float],
    panel: list[str],
) -> list[dict[str, Any]]:
    """Order paired bridge dicts by ascending State-A cosine similarity (zero State-B leak)."""
    if len(bridges) <= 1:
        return list(bridges)
    q = [float(delta_state_a[g]) for g in panel]
    qn = math.sqrt(sum(x * x for x in q))
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for br in bridges:
        va = [float(br["delta_state_a"][g]) for g in panel]
        vn = math.sqrt(sum(x * x for x in va))
        if qn <= 1e-12 or vn <= 1e-12:
            sim = 0.0
        else:
            sim = sum(x * y for x, y in zip(va, q, strict=True)) / (vn * qn)
            if not math.isfinite(sim):
                sim = 0.0
        scored.append((sim, str(br["intervention"]).upper(), br))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in scored]


def build_cross_state_messages(
    *,
    scenario: str,
    intervention: str,
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    panel: list[str],
    delta_state_a: dict[str, float],
    bridges: list[dict[str, Any]],
    modality_a: str = "CRISPR knockout",
    modality_b: str = "CRISPR knockout",
) -> list[dict[str, str]]:
    """Build 1-message `icba_cross_state` or `icba_state_shift` JSON prompt (N=0..20)."""
    if scenario not in ("icba_cross_state", "icba_state_shift"):
        raise ValueError(f"Unsupported scenario {scenario!r}.")
    pert = normalize_intervention(intervention)
    n_b = len(bridges)
    payload = {
        "scenario": scenario,
        "state_a": {
            "lab_context": _context_with_condition(state_a),
            "condition": str(state_a.get("condition") or "unstimulated"),
            "species": state_a.get("species", "human"),
            "assay": state_a.get("assay", "scRNA-seq log1p(CP10k)"),
            "baseline_pathway_pct": validate_pathway_pct(state_a["baseline_pathway_pct"]),
        },
        "state_b": {
            "lab_context": _context_with_condition(state_b),
            "condition": str(state_b.get("condition") or "unstimulated"),
            "species": state_b.get("species", "human"),
            "assay": state_b.get("assay", "scRNA-seq log1p(CP10k)"),
            "baseline_pathway_pct": validate_pathway_pct(state_b["baseline_pathway_pct"]),
        },
        "panel": list(panel),
        "bridges": bridges,
        "query": {
            "intervention": pert,
            "modality_a": modality_a,
            "modality_b": modality_b,
            "delta_state_a": delta_state_a,
        },
    }
    if scenario == "icba_cross_state":
        instr = (
            f"In-Context Biological Transfer (icba_cross_state): you are given {n_b} "
            "bridge perturbation(s) measured in BOTH State A and State B, plus the unseen query "
            "perturbation measured in State A. Predict the query perturbation's signed expression "
            "delta in State B for EVERY gene in `panel`. Return ONLY a single valid JSON object "
            "mapping each panel gene symbol to a 1-decimal signed number. Do NOT blindly copy State A "
            "or apply a flat bridge average."
        )
    else:
        instr = (
            f"In-Context State-Shift Prediction: using the {n_b} bridge perturbation(s) and the "
            "query measured in State A, predict the DIFFERENTIAL shift `delta_state_b - delta_state_a` "
            "for EVERY gene in `panel`. Return ONLY a single valid JSON object mapping each panel "
            "gene symbol to a 1-decimal signed number."
        )
    return [{"role": "user", "content": f"{instr}\n{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"}]


def build_compact_cross_state_messages(
    *,
    scenario: str,
    intervention: str,
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    panel: list[str],
    delta_state_a: dict[str, float],
    bridges: list[dict[str, Any]],
    modality_a: str = "CRISPR knockout",
    modality_b: str = "CRISPR knockout",
) -> list[dict[str, str]]:
    """Build compact pipe-delimited cross-state transfer prompt for 21..35 paired bridges."""
    if scenario not in ("icba_cross_state", "icba_state_shift"):
        raise ValueError(f"Unsupported scenario {scenario!r}.")
    ordered = sort_bridges_by_state_a_similarity(bridges, delta_state_a, panel)
    pert = normalize_intervention(intervention)
    n_b = len(ordered)
    if scenario == "icba_cross_state":
        header = (
            f"Many-Shot In-Context Biological Transfer ({COMPACT_MANY_SHOT_SCHEMA} | icba_cross_state): "
            f"using the {n_b} paired bridge perturbation(s) measured in BOTH State A and State B "
            f"plus the unseen query perturbation measured in State A, predict the query's signed "
            f"expression delta in State B for EVERY gene in PANEL. Return ONLY a single valid JSON "
            f"object mapping each gene symbol to a 1-decimal signed number. Do NOT copy State A or "
            f"emit a flat bridge average."
        )
        zero_line = "(none — predict zero-shot from State A and biology)"
    else:
        header = (
            f"Many-Shot In-Context State-Shift Prediction ({COMPACT_MANY_SHOT_SCHEMA} | icba_state_shift): "
            f"using the {n_b} bridge perturbation(s) measured in State A and State B, predict the "
            f"state-specific rewiring shift Δ(B) − Δ(A) for the unseen query perturbation on EVERY "
            f"gene in PANEL. Return ONLY a single valid JSON object mapping each gene symbol to a "
            f"1-decimal signed number (Δ(B) − Δ(A))."
        )
        zero_line = "(none — predict zero-shot state shift from State A and biology)"
    lines = [
        header,
        f"STATE_A: {_context_with_condition(state_a)} | modality={modality_a}",
        f"STATE_B: {_context_with_condition(state_b)} | modality={modality_b}",
        f"PANEL ({len(panel)}): {','.join(panel)}",
        f"BRIDGES (N={n_b}; format TARGET|A:v1,...|B:v1,...):",
    ]
    if n_b == 0:
        lines.append(zero_line)
    else:
        for br in ordered:
            va = ",".join(_fmt_q1_compact(br["delta_state_a"][g]) for g in panel)
            vb = ",".join(_fmt_q1_compact(br["delta_state_b"][g]) for g in panel)
            lines.append(f"{br['intervention']}|A:{va}|B:{vb}")
    qa = ",".join(_fmt_q1_compact(delta_state_a[g]) for g in panel)
    lines.append("QUERY (format TARGET|A:v1,...):")
    lines.append(f"{pert}|A:{qa}")
    return [{"role": "user", "content": "\n".join(lines)}]


def pathway_signature_names(query: list[str] | None, custom: dict[str, Any]) -> list[str]:
    if query is not None and (not isinstance(query, list) or not all(isinstance(q, str) for q in query)):
        raise ValueError("query_signatures must be a list of strings.")
    if not isinstance(custom, dict) or not all(isinstance(k, str) and k.strip() for k in custom):
        raise ValueError("custom_signatures must have non-empty string keys.")
    names = {q.strip().upper(): q.strip() for q in query or [] if q.strip()}
    names.update({name.upper(): name for name in custom})
    return list(names.values())


def _normalize_custom_signatures(custom: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if custom is None:
        return {}
    if not isinstance(custom, dict):
        raise ValueError("custom_signatures must be a dictionary.")
    normalized: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for name, spec in custom.items():
        if not isinstance(name, str) or not name or name != name.strip() or name.upper() in seen:
            raise ValueError(f"Invalid or duplicate custom signature name {name!r}.")
        seen.add(name.upper())
        fields = spec if isinstance(spec, dict) else {"genes": spec}
        result: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in ("genes", "members", "gene_list", "up", "down", "weights"):
                raise ValueError(f"Invalid field {key!r} in custom signature {name!r}.")
            if value is None:
                continue
            if key == "weights":
                if not isinstance(value, dict) or not value:
                    raise ValueError(f"Invalid weights in custom signature {name!r}.")
                weights: dict[str, float] = {}
                for gene, weight in value.items():
                    if not isinstance(gene, str) or not _finite_number(weight):
                        raise ValueError(f"Invalid weights in custom signature {name!r}.")
                    symbol = normalize_gene(gene)
                    if symbol in weights:
                        raise ValueError(f"Duplicate weight for {symbol} in custom signature {name!r}.")
                    weights[symbol] = float(weight)
                result[key] = weights
                continue
            entries = [value] if isinstance(value, str) else value
            if not isinstance(entries, (list, tuple)) or not all(isinstance(g, str) for g in entries):
                raise ValueError(f"Invalid {key} in custom signature {name!r}.")
            tokens = re.split(r"[,;\s]+", " ".join(entries))
            genes = [normalize_gene(g) for g in tokens if g]
            if not genes:
                if key in ("up", "down") and isinstance(value, (list, tuple)) and len(value) == 0:
                    continue
                raise ValueError(f"Empty {key} in custom signature {name!r}.")
            field = "genes" if key in ("members", "gene_list") else key
            result[field] = list(dict.fromkeys([*result.get(field, []), *genes]))
        if not result:
            raise ValueError(f"Empty custom signature {name!r}.")
        normalized[name] = result
    return normalized


def _signature_context(context: dict[str, Any], level: int = 1) -> dict[str, Any]:
    lab = context.get("lab_context", "Custom human perturbation assay")
    cell = context.get("cell_type", "human cells")
    assay = context.get("assay", "single-cell RNA-seq, pseudobulk log1p(CP10k) delta vs NTC")
    if level == 3:
        block: dict[str, Any] = {"lab_context": lab, "lineage": context.get("lineage", cell)}
    elif level == 2:
        block = {"lab_context": lab, "cell_type": cell, "assay": assay}
    else:
        block = {
            "lab_context": lab,
            "cell_type": cell,
            "condition": context.get("condition", "unstimulated"),
            "species": context.get("species", "human"),
            "assay": assay,
            "baseline_pathway_pct": validate_pathway_pct(
                context.get("baseline_pathway_pct") or GENERIC_FALLBACK_PATHWAY_PCT
            ),
        }
    if context.get("panel_dispersion") is not None:
        block["panel_dispersion"] = context["panel_dispersion"]
    return block


def _inverse_candidate(raw: InverseCandidate, level: int) -> tuple[tuple[Any, ...], str, InverseCandidate]:
    if level == 1:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("Expected a non-empty candidate ID.")
        return (raw.strip().upper(),), raw.strip(), raw.strip()

    separator = "+" if level == 2 else "->"
    parts = raw.split(separator) if isinstance(raw, str) else raw
    if not isinstance(parts, list) or len(parts) != 2:
        raise ValueError(f"Expected two members per level-{level} candidate.")
    names: list[str] = []
    modalities: list[str] = []
    steps: list[dict[str, Any]] = []
    for index, part in enumerate(parts, 1):
        step = part if level == 3 and isinstance(part, dict) else {"perturbation": part}
        number = step.get("step", index)
        if type(number) is not int or number != index:
            raise ValueError("Expected consecutive step numbers starting at 1.")
        name = step.get("perturbation")
        if not isinstance(name, str) or not name.strip() or separator in name:
            raise ValueError("Expected a non-empty perturbation ID in each candidate.")
        names.append(name.strip())
        if level == 3:
            step_obj: dict[str, Any] = {"step": index, "perturbation": name.strip()}
            mod = ""
            if "modality" in step:
                if not isinstance(step["modality"], str) or not step["modality"].strip():
                    raise ValueError("Expected a non-empty step modality.")
                mod = step["modality"].strip()
                step_obj["modality"] = mod
            modalities.append(mod.upper())
            steps.append(step_obj)

    name_key = tuple(name.upper() for name in names)
    if name_key[0] == name_key[1] and (level == 2 or modalities[0] == modalities[1]):
        raise ValueError("Repeated member in inverse candidate.")
    if isinstance(raw, str):
        caller_id = raw.strip()
    elif level == 3 and any(modalities):
        caller_id = separator.join(
            f"{n}[{m}]" if m else n for n, m in zip(names, (s.get("modality", "") for s in steps), strict=True)
        )
    else:
        caller_id = separator.join(names)
    if level == 2:
        return tuple(sorted(name_key)), caller_id, names
    full_key = tuple(zip(name_key, modalities, strict=True))
    return full_key, caller_id, steps


def _inverse_library(
    candidates: list[InverseCandidate],
    level: int,
) -> tuple[dict[tuple[Any, ...], str], list[InverseCandidate]]:
    if type(level) is not int or level not in (1, 2, 3):
        raise ValueError("level must be 1 (single), 2 (combination), or 3 (sequential).")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("The candidates library must be a non-empty list.")
    ids: dict[tuple[Any, ...], str] = {}
    designs: list[InverseCandidate] = []
    for candidate in candidates:
        key, caller_id, design = _inverse_candidate(candidate, level)
        if key not in ids:
            ids[key] = caller_id
            designs.append(design)
    return ids, designs


def build_inverse_messages(
    *,
    context: dict[str, Any],
    candidates: list[InverseCandidate],
    level: int = 1,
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
) -> list[dict[str, str]]:
    """Build inverse perturbation design prompt for Level-1 singles, Level-2 combos, or Level-3 sequences."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if shots is not None:
        if not isinstance(shots, list) or not all(isinstance(s, dict) for s in shots):
            raise ValueError("`shots` must be a list of shot objects (or null).")
        if shots and level != 1:
            raise ValueError("`shots` are only supported for level=1 inverse perturbation design.")
    for field_name, field_val in (
        ("pathways_up", pathways_up),
        ("pathways_down", pathways_down),
        ("pathways_flat", pathways_flat),
        ("genes_up", genes_up),
        ("genes_down", genes_down),
        ("genes_flat", genes_flat),
    ):
        if field_val is not None and (not isinstance(field_val, list) or not all(isinstance(x, str) for x in field_val)):
            raise ValueError(f"`{field_name}` must be a list of strings (or null).")
    _, designs = _inverse_library(candidates, level)
    custom = _normalize_custom_signatures(custom_signatures)
    goal = {
        "pathways_up": [str(x).strip() for x in (pathways_up or []) if str(x).strip()],
        "pathways_down": [str(x).strip() for x in (pathways_down or []) if str(x).strip()],
        "pathways_flat": [str(x).strip() for x in (pathways_flat or []) if str(x).strip()],
        "genes_up": [normalize_gene(x) for x in (genes_up or [])],
        "genes_down": [normalize_gene(x) for x in (genes_down or [])],
        "genes_flat": [normalize_gene(x) for x in (genes_flat or [])],
    }
    if not (goal["pathways_up"] or goal["pathways_down"] or goal["genes_up"] or goal["genes_down"]):
        raise ValueError(
            "Inverse goal requires at least one directional target (pathways_up/down or genes_up/down)."
        )
    k = min(top_k, len(designs))
    ctx = _signature_context(context, level)
    if level == 1:
        sys_prompt = SYSTEM_INVERSE_DESIGN_THINK if enable_thinking else SYSTEM_INVERSE_DESIGN_DIRECT
        payload: dict[str, Any] = {
            "task": "inverse_perturbation_design",
            "level": 1,
            "top_k": k,
            "context": ctx,
            "goal": goal,
            "shots": list(shots or []),
            "library": {"mode": "explicit", "size": len(designs), "candidates": designs},
        }
    elif level == 2:
        sys_prompt = SYSTEM_INVERSE_COMBO
        payload = {
            "task": "inverse_combo",
            "level": 2,
            "top_k": k,
            "context": ctx,
            "goal": goal,
            "library": {"mode": "explicit_combinations", "candidates": designs},
        }
    else:
        sys_prompt = SYSTEM_INVERSE_SEQUENTIAL
        payload = {
            "task": "inverse_sequential",
            "level": 3,
            "context": ctx,
            "goal": goal,
            "library": {
                "mode": "explicit_sequences",
                "step1_options": sorted({seq[0]["perturbation"] for seq in designs}),  # type: ignore[index]
                "step2_options": sorted({seq[1]["perturbation"] for seq in designs}),  # type: ignore[index]
                "assayed_sequences": designs,
            },
        }
    if custom:
        payload["custom_signatures"] = custom

    user_prompt = json.dumps(payload, ensure_ascii=level != 1, separators=(",", ":"), allow_nan=False)
    if level == 1:
        user_prompt = (
            "Design the perturbation ranking for the target goal below.\n"
            + user_prompt
            + '\nReturn ONLY a JSON object: {"abstain":false,"ranked_perturbations":[...]} '
            + f"(up to {k} unique IDs from library.candidates, "
            + 'or {"abstain":true,"ranked_perturbations":[]} if no candidate is feasible).'
        )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_pathway_messages(
    *,
    context: dict[str, Any],
    intervention: str,
    modality: str = "CRISPR knockout",
    query_signatures: list[str] | None = None,
    custom_signatures: dict[str, Any] | None = None,
    enable_thinking: bool = False,
) -> list[dict[str, str]]:
    """Build forward pathway & custom gene-signature scoring prompt."""
    pert = normalize_intervention(intervention)
    custom = _normalize_custom_signatures(custom_signatures)
    q_names = pathway_signature_names(query_signatures, custom)
    if not q_names:
        raise ValueError("Supply at least one named pathway in `query_signatures` or inline `custom_signatures`.")

    payload: dict[str, Any] = {
        "task": "pathway_signature_forward",
        "mode": "custom_signatures" if custom else "named_signatures",
        "context": _signature_context(context),
        "perturbation": {"intervention": pert, "modality": modality},
        "query_signatures": q_names,
    }
    if custom:
        payload["custom_signatures"] = custom
    user_prompt = (
        "Predict the directional shift (UP, DOWN, FLAT), standardized score, and up to 3 driver genes "
        "for each queried signature below.\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + ("\nAfter concise reasoning inside <think>...</think>, return: " if enable_thinking else "\nReturn ONLY: ")
        + '{"scores":{"<sig_id>":{"dir":"UP|DOWN|FLAT","score":0.0,"drivers":[]},...}}'
    )
    sys_prompt = SYSTEM_PATHWAY_FORWARD_THINK if enable_thinking else SYSTEM_PATHWAY_FORWARD
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# Strict Output Parsers
# ---------------------------------------------------------------------------


def strip_think(text: str) -> str:
    raw = text or ""
    cleaned = _THINK_RE.sub("", raw)
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1]
    return cleaned.strip()


def extract_think(text: str) -> str | None:
    raw = text or ""
    m = _THINK_CAPTURE_RE.search(raw)
    if m:
        return m.group(1).strip() or None
    if "</think>" in raw and "<think>" not in raw:
        thought = raw.rsplit("</think>", 1)[0].strip()
        return thought or None
    return None


def parse_gene_list_strict(text: str, max_k: int = 95) -> list[str] | None:
    """Strictly parse a directional DEG list: returns [] only on explicit empty markers, None on unparseable prose."""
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


def parse_gene_list(text: str, max_k: int = 95) -> list[str]:
    parsed = parse_gene_list_strict(text, max_k=max_k)
    return [] if parsed is None else parsed


def parse_hf_json_gene_list(text: str, *, max_k: int = 100) -> list[str] | None:
    """Parse a JSON gene list emitted by the Hugging Face model card schema (None on invalid JSON)."""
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


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _extract_json_obj(text: str, *, allow_nested: bool = False) -> dict[str, Any] | None:
    clean = strip_think(text)
    if not clean:
        return None
    if "```" in clean:
        for part in clean.split("```"):
            ps = part.strip()
            if ps.lower().startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("{"):
                clean = ps
                break
    try:
        obj = json.loads(
            clean,
            object_pairs_hook=_unique_json_pairs,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
        )
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    if not allow_nested:
        for m in _FLAT_JSON_RE.finditer(clean):
            try:
                obj = json.loads(
                    m.group(0),
                    object_pairs_hook=_unique_json_pairs,
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
                )
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
        return None

    decoder = json.JSONDecoder(
        object_pairs_hook=_unique_json_pairs,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    pos = 0
    while True:
        idx = clean.find("{", pos)
        if idx < 0:
            break
        try:
            obj, _ = decoder.raw_decode(clean, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            if re.match(r'\{\s*"', clean[idx:]):
                return None
        except (ValueError, RecursionError):
            return None
        pos = idx + 1
    return None


def parse_panel_json(text: str, panel: list[str]) -> dict[str, float] | None:
    obj = _extract_json_obj(text, allow_nested=False)
    if not isinstance(obj, dict):
        return None
    upper: dict[str, Any] = {}
    for k, v in obj.items():
        ku = str(k).strip().upper()
        if ku in upper:
            return None
        upper[ku] = v
    out: dict[str, float] = {}
    for g in panel:
        if g.upper() not in upper:
            return None
        v = upper[g.upper()]
        if type(v) not in (int, float):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(fv):
            return None
        out[g] = fv
    return out


def parse_inverse_json(
    text: str,
    candidates: list[InverseCandidate],
    *,
    top_k: int = 5,
    level: int = 1,
) -> dict[str, Any] | None:
    obj = _extract_json_obj(text, allow_nested=True)
    if not isinstance(obj, dict) or type(top_k) is not int or top_k < 1:
        return None
    abstain = obj.get("abstain")
    if type(abstain) is not bool or type(level) is not int or level not in (1, 2, 3):
        return None
    fields = {1: "ranked_perturbations", 2: "ranked_combinations", 3: "plan"}
    if any(field in obj for n, field in fields.items() if n != level):
        return None
    raw_list = obj.get(fields[level], [] if abstain else None)
    if not isinstance(raw_list, list):
        return None
    if (abstain and raw_list) or (not abstain and not raw_list):
        return None

    ranked: list[str] = []
    dropped: list[str] = []
    try:
        ids, _ = _inverse_library(candidates, level)
        selections = [raw_list] if level == 3 and raw_list else raw_list
        for selection in selections:
            key, item_id, _ = _inverse_candidate(selection, level)
            if key not in ids:
                if level != 1:
                    return None
                dropped.append(item_id)
            else:
                ranked.append(ids[key])
    except ValueError:
        return None
    if not abstain and not ranked:
        return None
    return {
        "abstain": abstain,
        "ranked_perturbations": list(dict.fromkeys(ranked))[:top_k],
        "out_of_library_dropped": list(dict.fromkeys(dropped)),
        "library_size": len(ids),
    }


def parse_pathway_json(
    text: str,
    query_signatures: list[str],
    custom_signatures: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]] | None:
    obj = _extract_json_obj(text, allow_nested=True)
    if not isinstance(obj, dict):
        return None
    raw_scores = obj.get("scores", obj)
    if not isinstance(raw_scores, dict):
        return None
    by_upper = {str(k).strip().upper(): v for k, v in raw_scores.items()}
    if len(by_upper) != len(raw_scores):
        return None
    custom = _normalize_custom_signatures(custom_signatures)
    members = {
        name.upper(): {gene for group in spec.values() for gene in group}
        for name, spec in custom.items()
    }
    out: dict[str, dict[str, Any]] = {}
    for sig in query_signatures:
        entry = by_upper.get(sig.upper())
        if not isinstance(entry, dict):
            return None
        direction = str(entry.get("dir", "")).strip().upper()
        score = entry.get("score")
        if direction not in ("UP", "DOWN", "FLAT") or not _finite_number(score):
            return None
        if (direction == "UP" and score < 0) or (direction == "DOWN" and score > 0):
            return None
        if direction == "FLAT" and abs(float(score)) > 1.0:
            return None
        if not -5.0 <= score <= 5.0:
            return None
        drivers = entry.get("drivers")
        if drivers is None:
            drivers = []
        elif isinstance(drivers, str):
            drivers = [g for g in re.split(r"[,;\s]+", drivers) if g]
        if not isinstance(drivers, list) or not all(isinstance(g, str) for g in drivers):
            return None
        clean = list(dict.fromkeys(g.strip().upper() for g in drivers if g.strip()))
        allowed = members.get(sig.upper())
        if any(not _GENE_RE.fullmatch(g) or (allowed is not None and g not in allowed) for g in clean):
            return None
        reported_score = round(float(score), 1)
        out[sig] = {
            "dir": direction,
            "score": 0.0 if reported_score == 0.0 else reported_score,
            "drivers": [] if direction == "FLAT" else clean[:3],
        }
    return out or None


def parse_prediction_and_explanation(
    text: str,
    max_k: int,
) -> tuple[list[str], list[str], str] | None:
    """Parse `Up: ... / Down: ...` with optional `Explanation: ...` from one completion.

    Supports both explicit `Explanation:` sections and `CellType/Vivo-9B` completions that place
    structured mechanistic reasoning inside `<think>...</think>` followed by `Up:` / `Down:`.
    Lists slightly exceeding `max_k` (e.g. `max_k + 1` genes) are cleanly truncated to `max_k`
    after strict token validation and disjointness checks.
    """
    answer = strip_think(text)
    if re.search(r"(?im)^[ \t]*(?:#+[ \t]*)?(?:\*\*)?evidence(?:\*\*)?[ \t]*:", answer):
        return None
    gap = r"\r?\n(?:[ \t]*\r?\n)*[ \t]*"
    match = re.fullmatch(
        rf"(?:Up:|\*\*Up:\*\*|\*\*Up\*\*:)([^\r\n]*){gap}"
        rf"(?:Down:|\*\*Down:\*\*|\*\*Down\*\*:)([^\r\n]*)"
        rf"(?:{gap}(?:Explanation:|\*\*Explanation:\*\*|\*\*Explanation\*\*:)(.+))?",
        answer,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    has_explicit_exp = match[3] is not None
    explanation = match[3].strip() if has_explicit_exp else ""
    if has_explicit_exp and (
        not explanation
        or re.search(r"(?im)^[ \t]*(?:\*\*)?(?:up|down|explanation)(?:\*\*)?:", explanation)
    ):
        return None
    lists: list[list[str]] = []
    for group in (match[1], match[2]):
        group = group.strip().removesuffix(".").strip()
        if group.lower() == "none":
            lists.append([])
            continue
        genes = [g.strip().upper() for g in group.split(",") if g.strip()]
        if (
            not genes
            or len(genes) != len(set(genes))
            or any(g == "NONE" or not _GENE_RE.fullmatch(g) for g in genes)
        ):
            return None
        lists.append(genes[:max_k])
    up, down = lists
    if set(up).intersection(down):
        return None
    return up, down, explanation


# ---------------------------------------------------------------------------
# Consensus & Panel Aggregation Math
# ---------------------------------------------------------------------------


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
    max_k: int = 95,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Signed-Contrastive RRF: mean(1/(60+rank_up)) - mean(1/(60+rank_down)), dropping ties <= 1e-12."""
    if type(max_k) is not int or max_k < 1:
        raise ValueError("max_k must be a positive integer.")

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


def borda_consensus(
    up_lists: Sequence[Sequence[str]],
    down_lists: Sequence[Sequence[str]],
    max_k: int = 95,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pool multi-sample ranked up/down lists via Borda rank score, breaking conflicts cleanly."""
    n_up = max(1, len(up_lists))
    n_dn = max(1, len(down_lists))
    up_pts: dict[str, float] = defaultdict(float)
    up_cnt: dict[str, int] = defaultdict(int)
    dn_pts: dict[str, float] = defaultdict(float)
    dn_cnt: dict[str, int] = defaultdict(int)

    for lst in up_lists:
        m = len(lst)
        for rank, g in enumerate(lst):
            up_pts[g] += 1.0 - (rank / float(max(1, m)))
            up_cnt[g] += 1
    for lst in down_lists:
        m = len(lst)
        for rank, g in enumerate(lst):
            dn_pts[g] += 1.0 - (rank / float(max(1, m)))
            dn_cnt[g] += 1

    up_out: list[dict[str, Any]] = []
    dn_out: list[dict[str, Any]] = []
    for g in sorted(set(up_pts) | set(dn_pts)):
        us = up_pts.get(g, 0.0) / n_up
        ds = dn_pts.get(g, 0.0) / n_dn
        if us > ds and us > 0.0:
            up_out.append({
                "gene": g,
                "borda_score": round(us, 4),
                "score": round(us, 4),
                "consensus": round(up_cnt[g] / n_up, 3),
                "count": up_cnt[g],
            })
        elif ds > us and ds > 0.0:
            dn_out.append({
                "gene": g,
                "borda_score": round(ds, 4),
                "score": round(ds, 4),
                "consensus": round(dn_cnt[g] / n_dn, 3),
                "count": dn_cnt[g],
            })

    up_out.sort(key=lambda x: (-x["borda_score"], -x["count"], x["gene"]))
    dn_out.sort(key=lambda x: (-x["borda_score"], -x["count"], x["gene"]))
    return up_out[:max_k], dn_out[:max_k]


def aggregate_panel_samples(
    samples: list[dict[str, float]],
    panel: list[str],
    decimals: int = 1,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    if not samples:
        raise ValueError("No valid parsed samples to aggregate.")
    n = float(len(samples))
    mean_raw: dict[str, float] = {}
    mean_q: dict[str, float] = {}
    std_d: dict[str, float] = {}
    for g in panel:
        vals = [s[g] for s in samples]
        mu = sum(vals) / n
        var = sum((v - mu) ** 2 for v in vals) / n
        mean_raw[g] = round(mu, 4)
        mean_q[g] = q1(mu, decimals=decimals)
        std_d[g] = round(math.sqrt(var), 4)
    return mean_q, mean_raw, std_d


def chunk_panel(panel: list[str], chunk_size: int = 32) -> list[list[str]]:
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    return [panel[i : i + chunk_size] for i in range(0, len(panel), chunk_size)]

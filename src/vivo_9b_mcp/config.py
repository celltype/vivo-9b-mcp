"""Configuration, URL validation, and canonical public metadata for CellType/Vivo-9B."""

from __future__ import annotations

import math
import os
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_VLLM_URL = "http://127.0.0.1:8000/v1"
DEFAULT_SERVED_MODEL = "CellType/Vivo-9B"
DEFAULT_TIMEOUT_S = 180.0

VLLM_SERVE_COMMAND = (
    "vllm serve CellType/Vivo-9B "
    "--dtype bfloat16 "
    "--max-model-len 32768 "
    "--limit-mm-per-prompt '{\"image\": 0, \"video\": 0}' "
    "--port 8000"
)

# Canonical public technical metadata for CellType/Vivo-9B (aligned with Hugging Face model card).
VIVO_9B_METADATA: dict[str, Any] = {
    "model_id": "vivo-9b",
    "hf_repo": "CellType/Vivo-9B",
    "display_name": "CellType Vivo-9B (Open Weights · Apache 2.0 · Non-Agentic)",
    "parameters": "9.41B",
    "architecture": "Qwen3_5ForConditionalGeneration (hybrid Gated DeltaNet + Full Attention)",
    "base_model": "Qwen/Qwen3.5-9B",
    "base_model_attribution": "Copyright 2026 Alibaba Cloud (Apache License 2.0)",
    "max_context_tokens": 262144,
    "trained_context_summary": "262,144 native context window",
    "supports_agentic": False,
    "supports_thinking": True,
    "default_thinking": False,
    "hardware_requirement": "1x 24 GB GPU in BF16 (e.g., RTX 4090 / L4 / A10G)",
    "license_id": "Apache-2.0",
    "license_name": "Apache License 2.0",
    "commercial_licensing_contact": "legal@celltype.com",
    "software_wrapper_license": "MIT",
    "commercial_upgrade_url": "https://celltype.com/vivo",
    "recommended_deg_recipe": {
        "sampling_preset": "optimal_rrf8",
        "enable_thinking": False,
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 1.0,
        "num_samples": 8,
        "consensus_method": "signed_contrastive_rrf",
        "rrf_k": 60,
    },
    "recommended_reasoning_recipe": {
        "enable_thinking": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 0.5,
        "max_tokens": 4096,
    },
    "max_icba_shots": 35,
    "max_panel_direct": 64,
    "max_panel_chunked": 128,
    "vllm_serve_command": VLLM_SERVE_COMMAND,
    "responsible_use_notice": (
        "CellType/Vivo-9B open weights are licensed under Apache License 2.0 (academic and commercial use permitted). "
        "Outputs are computational predictions requiring independent experimental validation and are not for clinical "
        "diagnosis, prognosis, or patient care; CBRN, high-consequence pathogens, toxins, and gain-of-function "
        "enhancement are strictly discouraged and unsupported."
    ),
}


def validate_vllm_url(raw_url: str) -> str:
    """Validate an OpenAI-compatible vLLM base URL (http/https only, no credentials/query/fragment)."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("vllm_url must be a non-empty http:// or https:// URL.")
    cleaned = raw_url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("vllm_url must not contain whitespace.")
    if "?" in cleaned or "#" in cleaned:
        raise ValueError("vllm_url must not contain query parameters or fragments.")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"vllm_url scheme must be http or https (got {parsed.scheme!r}).")
    if not parsed.hostname:
        raise ValueError("vllm_url must include a valid hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("vllm_url must not embed username/password credentials; use api_key instead.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in vllm_url: {exc}") from exc
    return cleaned.rstrip("/")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(frozen=True)
class Vivo9BConfig:
    """Immutable runtime configuration for a local or self-hosted CellType/Vivo-9B server."""

    vllm_url: str = DEFAULT_VLLM_URL
    served_model: str = DEFAULT_SERVED_MODEL
    api_key: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    calibrator_path: Path | None = None
    supports_logprobs: bool = True
    supports_chat_template_kwargs: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "vllm_url", validate_vllm_url(self.vllm_url))
        if not isinstance(self.served_model, str) or not self.served_model.strip():
            raise ValueError("served_model must be a non-empty string.")
        object.__setattr__(self, "served_model", self.served_model.strip())
        if type(self.timeout_s) is bool or not isinstance(self.timeout_s, (int, float)):
            raise ValueError("timeout_s must be a positive finite number.")
        ts = float(self.timeout_s)
        if not math.isfinite(ts) or ts <= 0.0:
            raise ValueError("timeout_s must be a positive finite number.")
        object.__setattr__(self, "timeout_s", ts)
        if self.calibrator_path is not None:
            object.__setattr__(self, "calibrator_path", Path(self.calibrator_path))
        if type(self.supports_logprobs) is not bool:
            raise ValueError("supports_logprobs must be a boolean.")
        if type(self.supports_chat_template_kwargs) is not bool:
            raise ValueError("supports_chat_template_kwargs must be a boolean.")

    @classmethod
    def from_env(
        cls,
        *,
        vllm_url: str | None = None,
        served_model: str | None = None,
        api_key: str | None = None,
        timeout_s: float | None = None,
        calibrator_path: str | Path | None = None,
    ) -> Vivo9BConfig:
        raw_url = vllm_url if vllm_url is not None else os.environ.get("VIVO_9B_VLLM_URL", DEFAULT_VLLM_URL)
        raw_model = (
            served_model
            if served_model is not None
            else os.environ.get("VIVO_9B_SERVED_MODEL", DEFAULT_SERVED_MODEL)
        )
        raw_key = api_key if api_key is not None else os.environ.get("VIVO_9B_API_KEY", "")
        raw_timeout = (
            timeout_s
            if timeout_s is not None
            else float(os.environ.get("VIVO_9B_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
        )
        raw_cal = calibrator_path if calibrator_path is not None else os.environ.get("VIVO_9B_CALIBRATOR_PATH", "")
        cal_p = Path(str(raw_cal).strip()) if raw_cal and str(raw_cal).strip() else None
        return cls(
            vllm_url=raw_url,
            served_model=raw_model,
            api_key=raw_key.strip(),
            timeout_s=raw_timeout,
            calibrator_path=cal_p,
            supports_logprobs=_env_flag("VIVO_9B_SUPPORTS_LOGPROBS", True),
            supports_chat_template_kwargs=_env_flag("VIVO_9B_CHAT_TEMPLATE_KWARGS", True),
        )

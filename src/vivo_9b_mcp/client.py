"""Async OpenAI-compatible vLLM HTTP client for local CellType/Vivo-9B serving."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import Vivo9BConfig

_INTERNAL_URL_RE = re.compile(r"(?:https?|wss?|file|unix)://[^\s'\"<>]+", re.IGNORECASE)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")
_IPV6_BRACKET_RE = re.compile(r"\[[0-9a-fA-F:]+\](?::\d{1,5})?")
_POSIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9._-])/(?:Users|home|var|private|tmp|etc|opt|srv|root|proc|sys|mnt|data|workspace|app|usr|lib|System|Volumes)/[^\s'\"<>:,)]*"
)
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"<>]+")


def redact_internal_text(text: str) -> str:
    """Strip internal URLs, IP addresses, and filesystem paths from externally visible error messages."""
    out = _INTERNAL_URL_RE.sub("[redacted-url]", str(text))
    out = _IPV6_BRACKET_RE.sub("[redacted-host]", out)
    out = _IPV4_RE.sub("[redacted-host]", out)
    out = _POSIX_PATH_RE.sub("[redacted-path]", out)
    out = _WIN_PATH_RE.sub("[redacted-path]", out)
    return out


class BackendError(RuntimeError):
    """Sanitized upstream vLLM backend failure."""

    def __init__(self, message: str, *, is_timeout: bool = False, status_code: int | None = None) -> None:
        super().__init__(redact_internal_text(message))
        self.is_timeout = bool(is_timeout)
        self.status_code = status_code


@dataclass(frozen=True)
class ChatChoice:
    """Single chat completion choice returned by vLLM."""

    text: str
    finish_reason: str | None = "stop"
    logprobs: dict[str, Any] | None = None
    model: str | None = None


class ChatClientProtocol(Protocol):
    async def complete(
        self,
        *,
        messages: list[dict[str, str]],
        n: int = 1,
        temperature: float = 0.0,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        max_tokens: int = 1024,
        want_logprobs: bool = False,
        top_logprobs: int = 8,
        enable_thinking: bool = False,
    ) -> list[ChatChoice]: ...

    async def probe_health(self) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


class AsyncVLLMClient:
    """Pooled async `httpx` client targeting a local OpenAI-compatible vLLM `/v1` server."""

    def __init__(self, config: Vivo9BConfig, *, http_client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    async def complete(
        self,
        *,
        messages: list[dict[str, str]],
        n: int = 1,
        temperature: float = 0.0,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        max_tokens: int = 1024,
        want_logprobs: bool = False,
        top_logprobs: int = 8,
        enable_thinking: bool = False,
    ) -> list[ChatChoice]:
        url = f"{self.config.vllm_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.config.served_model,
            "messages": messages,
            "n": int(n),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if presence_penalty is not None:
            payload["presence_penalty"] = float(presence_penalty)
        if want_logprobs and self.config.supports_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = int(top_logprobs)
        if self.config.supports_chat_template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

        try:
            resp = await self._client.post(url, json=payload, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise BackendError("Upstream vLLM inference request timed out.", is_timeout=True) from exc
        except httpx.HTTPError as exc:
            raise BackendError(
                "Could not connect to the local vLLM backend. Ensure `vllm serve CellType/Vivo-9B` is running."
            ) from exc

        if resp.status_code >= 400:
            raise BackendError(
                f"Upstream vLLM server returned HTTP {resp.status_code}.",
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise BackendError("Upstream vLLM server returned invalid JSON.") from exc

        choices_raw = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices_raw, list) or not choices_raw:
            raise BackendError("Upstream vLLM server returned no completion choices.")

        reported_model = data.get("model") if isinstance(data.get("model"), str) else None
        out: list[ChatChoice] = []
        for item in choices_raw:
            if not isinstance(item, dict):
                continue
            msg = item.get("message") if isinstance(item.get("message"), dict) else {}
            text = str(msg.get("content") or "")
            fr = item.get("finish_reason")
            lp = item.get("logprobs") if isinstance(item.get("logprobs"), dict) else None
            out.append(
                ChatChoice(
                    text=text,
                    finish_reason=str(fr) if fr is not None else None,
                    logprobs=lp,
                    model=reported_model,
                )
            )
        if not out:
            raise BackendError("Upstream vLLM server returned empty completion choices.")
        return out

    async def probe_health(self) -> dict[str, Any]:
        """Check whether the local vLLM `/v1/models` endpoint is reachable and serving the configured model."""
        url = f"{self.config.vllm_url}/models"
        try:
            resp = await self._client.get(url, headers=self._headers(), timeout=5.0)
        except httpx.TimeoutException:
            return {"reachable": False, "status": "timeout", "served_models": [], "configured_model_present": False}
        except httpx.HTTPError:
            return {"reachable": False, "status": "unreachable", "served_models": [], "configured_model_present": False}

        if resp.status_code >= 400:
            return {
                "reachable": False,
                "status": f"http_{resp.status_code}",
                "served_models": [],
                "configured_model_present": False,
            }

        try:
            data = resp.json()
        except Exception:
            return {
                "reachable": False,
                "status": "invalid_response",
                "served_models": [],
                "configured_model_present": False,
            }

        raw_models = data.get("data") if isinstance(data, dict) else None
        if not isinstance(raw_models, list):
            return {
                "reachable": False,
                "status": "invalid_response",
                "served_models": [],
                "configured_model_present": False,
            }

        models: list[str] = []
        for item in raw_models:
            if not isinstance(item, dict):
                return {
                    "reachable": False,
                    "status": "invalid_response",
                    "served_models": [],
                    "configured_model_present": False,
                }
            mid = item.get("id")
            if not isinstance(mid, str) or not mid.strip():
                return {
                    "reachable": False,
                    "status": "invalid_response",
                    "served_models": [],
                    "configured_model_present": False,
                }
            models.append(mid.strip())
        present = self.config.served_model in models
        return {
            "reachable": True,
            "status": "ok" if present else "model_missing",
            "served_models": models,
            "configured_model_present": present,
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

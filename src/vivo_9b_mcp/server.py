"""Standalone FastMCP + Starlette HTTP Playground server & CLI (`vivo-9b-mcp`).

Transports:
  - `stdio` (default for Claude Code, Cursor, Antigravity, Codex)
  - `http` / `streamable-http` (Streamable HTTP MCP directly at `/mcp` with zero 307 redirect,
    plus lightweight local Playground at `/`, JSON tool API at `/api/tool`, and `/health`)

Security model:
  - On loopback (`127.0.0.1`, `localhost`, `::1`): zero-friction local usage protected by fail-closed
    DNS-rebinding `Host` allowlisting, loopback `Origin` validation, `application/json` content-type
    enforcement on `POST /api/*`, 2 MiB streamed body limit, 30 s body read timeout, and error
    path/URL redaction.
  - On non-loopback bind addresses (e.g., `0.0.0.0`): FAIL-CLOSED unless `VIVO_9B_MCP_API_TOKEN`
    or `--api-token` is set, enforced via constant-time UTF-8 Bearer token comparison across
    `/mcp`, `/api/tool`, and `/health`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import urllib.parse
from collections.abc import Awaitable, Callable
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import StrictBool, StrictFloat, StrictInt, StrictStr
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .client import BackendError, redact_internal_text
from .config import DEFAULT_SERVED_MODEL, DEFAULT_VLLM_URL, Vivo9BConfig
from .engine import Vivo9BEngine
from .guide import (
    build_mcp_instructions,
    list_guide_prompts,
    list_guide_resources,
    read_guide_resource,
    render_guide_prompt,
)
from .playground import render_playground_html
from .prompts import InverseCandidate

DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_BODY_TIMEOUT_S = 30.0
API_TOKEN_ENV = "VIVO_9B_MCP_API_TOKEN"
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

StrictNumber = StrictInt | StrictFloat

_READONLY_LOCAL_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)
_READONLY_STOCHASTIC_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=False,
    openWorldHint=False,
)


class _PayloadTooLargeError(Exception):
    pass


class _BodyTimeoutError(Exception):
    pass


def _is_loopback_host(host: str) -> bool:
    if not isinstance(host, str):
        return False
    return host.strip().lower().strip("[]") in _LOOPBACK_HOSTS


def _is_loopback_host_header(raw_host: str) -> bool:
    cleaned = raw_host.strip()
    if (
        not cleaned
        or any(ch.isspace() for ch in cleaned)
        or "/" in cleaned
        or "@" in cleaned
        or "?" in cleaned
        or "#" in cleaned
    ):
        return False
    try:
        parsed = urllib.parse.urlsplit(f"http://{cleaned}")
        _ = parsed.port
    except ValueError:
        return False
    if parsed.username is not None or parsed.password is not None or parsed.path or parsed.query or parsed.fragment:
        return False
    return bool(parsed.hostname and parsed.hostname.lower() in _LOOPBACK_HOSTS)


def _is_loopback_origin_header(raw_origin: str) -> bool:
    cleaned = raw_origin.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False
    try:
        parsed = urllib.parse.urlsplit(cleaned)
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None or parsed.path or parsed.query or parsed.fragment:
        return False
    return bool(parsed.hostname and parsed.hostname.lower() in _LOOPBACK_HOSTS)


def _is_os_level_error(exc: BaseException) -> bool:
    if not isinstance(exc, OSError):
        return False
    if isinstance(exc, PermissionError):
        return exc.errno is not None or exc.filename is not None
    return True


def sanitize_http_error(exc: Exception) -> tuple[int, str]:
    """Map exceptions to `(http_status, redacted_message)` without exposing paths or internal URLs."""
    if isinstance(exc, _PayloadTooLargeError):
        return 413, "Request body exceeds maximum allowed size."
    if isinstance(exc, _BodyTimeoutError):
        return 408, "Request body read timed out."
    if isinstance(exc, BackendError):
        return (504 if exc.is_timeout else 502), redact_internal_text(str(exc))
    if isinstance(exc, TimeoutError):
        return 504, "Upstream vLLM inference request timed out."
    if isinstance(exc, ConnectionError):
        return 502, "Upstream vLLM backend connection failed."
    if _is_os_level_error(exc):
        return 500, "Internal server error."
    if isinstance(exc, (json.JSONDecodeError, ValueError, TypeError, KeyError)):
        return 400, redact_internal_text(str(exc))
    if isinstance(exc, RuntimeError):
        return 502, redact_internal_text(str(exc))
    return 500, "Internal server error."


def resolve_http_bearer_token(
    *,
    host: str,
    api_token: str | None = None,
) -> str | None:
    """Require Bearer token when binding to non-loopback interfaces (fail-closed)."""
    raw = api_token if api_token is not None else os.environ.get(API_TOKEN_ENV, "")
    token = raw.strip()
    if token:
        return token
    if _is_loopback_host(host):
        return None
    raise ValueError(
        f"Refusing to bind unauthenticated HTTP server to non-loopback host {host!r}. "
        f"Set {API_TOKEN_ENV} or pass --api-token (or bind to 127.0.0.1)."
    )


async def _read_bounded_json(
    request: Request,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    body_timeout_s: float = DEFAULT_BODY_TIMEOUT_S,
) -> dict[str, Any]:
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_body_bytes:
                raise _PayloadTooLargeError()
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc

    chunks: list[bytes] = []
    total = 0

    async def _collect() -> bytes:
        nonlocal total
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_body_bytes:
                raise _PayloadTooLargeError()
            chunks.append(chunk)
        return b"".join(chunks)

    try:
        raw = await asyncio.wait_for(_collect(), timeout=body_timeout_s)
    except TimeoutError as exc:
        raise _BodyTimeoutError() from exc

    if not raw:
        return {}
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("JSON request body must be an object.")
    return obj


def _build_transport_security(*, loopback_security: bool) -> Any | None:
    """Return explicit FastMCP TransportSecuritySettings for loopback vs authenticated remote binds."""
    try:
        from mcp.server.transport_security import TransportSecuritySettings
    except ImportError:
        return None
    try:
        if loopback_security:
            return TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=["127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*", "[::1]", "[::1]:*"],
                allowed_origins=[
                    "http://127.0.0.1",
                    "http://127.0.0.1:*",
                    "http://localhost",
                    "http://localhost:*",
                    "http://[::1]",
                    "http://[::1]:*",
                ],
            )
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    except TypeError:
        return None


class _SecurityASGIMiddleware:
    """Pure ASGI security middleware (zero SSE buffering, zero Starlette deprecation warnings)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        bearer_token: str | None,
        loopback_mode: bool,
    ) -> None:
        self.app = app
        self.bearer_token = bearer_token
        self.expected_auth_bytes = f"Bearer {bearer_token}".encode() if bearer_token is not None else None
        self.loopback_mode = loopback_mode

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        # Normalize `/mcp/` -> `/mcp` so both forms succeed directly without 307 redirect.
        if path == "/mcp/":
            scope = dict(scope)
            scope["path"] = "/mcp"
            path = "/mcp"

        headers_map: dict[bytes, bytes] = {}
        for k, v in scope.get("headers") or ():
            headers_map[k.lower()] = v

        # 1. Bearer auth (applies to /api/*, /mcp*, and /health when token is configured)
        if self.expected_auth_bytes is not None and (
            path.startswith("/api/") or path == "/mcp" or path.startswith("/mcp/") or path == "/health"
        ):
            raw_auth = headers_map.get(b"authorization", b"")
            if not hmac.compare_digest(raw_auth, self.expected_auth_bytes):
                resp = JSONResponse(
                    {"error": "Unauthorized: missing or invalid Bearer token."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await resp(scope, receive, send)
                return

        # 2. Fail-closed loopback DNS-rebinding & CSRF protection on all loopback binds
        if self.loopback_mode:
            raw_host = headers_map.get(b"host", b"").decode("latin-1")
            if not raw_host or not _is_loopback_host_header(raw_host):
                resp = JSONResponse({"error": "Forbidden Host header."}, status_code=403)
                await resp(scope, receive, send)
                return
            if b"origin" in headers_map:
                raw_origin = headers_map[b"origin"].decode("latin-1")
                if not _is_loopback_origin_header(raw_origin):
                    resp = JSONResponse({"error": "Forbidden cross-origin request."}, status_code=403)
                    await resp(scope, receive, send)
                    return

        async def _send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                hdrs = list(message.get("headers") or ())
                existing = {k.lower() for k, _ in hdrs}
                if b"x-content-type-options" not in existing:
                    hdrs.append((b"x-content-type-options", b"nosniff"))
                if b"x-frame-options" not in existing:
                    hdrs.append((b"x-frame-options", b"DENY"))
                message = dict(message)
                message["headers"] = hdrs
            await send(message)

        await self.app(scope, receive, _send_with_security_headers)


def create_fastmcp_server(engine: Vivo9BEngine, *, loopback_security: bool = True) -> FastMCP:
    """Create the FastMCP instance registering all 9 Vivo-9B tools, 3 guide resources, and 4 prompts."""
    kwargs: dict[str, Any] = {
        "instructions": build_mcp_instructions(),
        "streamable_http_path": "/mcp",
    }
    sec = _build_transport_security(loopback_security=loopback_security)
    if sec is not None:
        kwargs["transport_security"] = sec

    mcp = FastMCP("celltype-vivo-9b", **kwargs)

    # --- 9 Local Tools (with strict non-coercing Pydantic types & read-only ToolAnnotations) ---

    @mcp.tool(
        name="suggest_workflow",
        description=(
            "FREE CPU-only workflow advisor: turn a plain-English biological question into an ordered "
            "step-by-step CellType/Vivo-9B tool plan."
        ),
        annotations=_READONLY_LOCAL_ANNOTATIONS,
    )
    async def suggest_workflow(
        goal: StrictStr,
        has_pilot_data: StrictBool = False,
        n_pilot_perturbations: StrictInt = 0,
        has_state_a_data: StrictBool = False,
        has_candidate_library: StrictBool = False,
        wants_commercial_or_agentic: StrictBool = False,
    ) -> dict[str, Any]:
        return engine.suggest_workflow(
            goal=goal,
            has_pilot_data=has_pilot_data,
            n_pilot_perturbations=n_pilot_perturbations,
            has_state_a_data=has_state_a_data,
            has_candidate_library=has_candidate_library,
            wants_commercial_or_agentic=wants_commercial_or_agentic,
        )

    @mcp.tool(
        name="model_info",
        description=(
            "FREE CPU-only metadata lookup for local CellType/Vivo-9B: architecture (9.41B hybrid Gated "
            "DeltaNet + Full Attention, non-agentic), Apache 2.0 open-weights license, optimal RRF-8 recipe, built-in "
            "contexts, and optional live vLLM health check."
        ),
        annotations=_READONLY_LOCAL_ANNOTATIONS,
    )
    async def model_info(check_backend_health: StrictBool = True) -> dict[str, Any]:
        return await engine.model_info(check_backend_health=check_backend_health)

    @mcp.tool(
        name="preflight_assay",
        description=(
            "FREE CPU-only audit of your wet-lab assay before GPU calls: verifies log1p(CP10k) units, "
            "gene symbol syntax, Ensembl IDs, aliases, low-variance genes, sibling/eval target leakage, "
            "and optionally builds a leak-free custom context from control_mean_expr."
        ),
        annotations=_READONLY_LOCAL_ANNOTATIONS,
    )
    async def preflight_assay(
        panel: list[StrictStr],
        pilot_records: list[dict[str, Any]] | None = None,
        eval_interventions: list[StrictStr] | None = None,
        context: StrictStr | dict[str, Any] | None = None,
        task: StrictStr = "singles",
        control_mean_expr: dict[StrictStr, StrictNumber] | None = None,
    ) -> dict[str, Any]:
        return engine.preflight_assay(
            panel=panel,
            pilot_records=pilot_records,
            eval_interventions=eval_interventions,
            context=context,
            task=task,
            control_mean_expr=control_mean_expr,
        )

    @mcp.tool(
        name="predict_degs",
        description=(
            "Predict ranked UP and DOWN differentially expressed genes with local CellType/Vivo-9B. "
            "Defaults to the verified `optimal_rrf8` recipe (n=8, T=0.6, top_p=0.95, presence_penalty=1.0, "
            "enable_thinking=False, Signed-Contrastive RRF k=60). Supports `prompt_schema='directional'` "
            "or `prompt_schema='hf_card'` (Hugging Face model card JSON-list parity). Emits pi80_available=False."
        ),
        annotations=_READONLY_STOCHASTIC_ANNOTATIONS,
    )
    async def predict_degs(
        intervention: StrictStr,
        context: StrictStr | dict[str, Any] | None = "K562",
        modality: StrictStr | None = None,
        measured_gene_universe: list[StrictStr] | None = None,
        strip_housekeeping: StrictBool = True,
        max_baseline_genes: StrictInt = 500,
        max_k: StrictInt | None = None,
        sampling_preset: StrictStr = "optimal_rrf8",
        prompt_schema: StrictStr = "directional",
        num_samples: StrictInt | None = None,
        temperature: StrictNumber | None = None,
        consensus_method: StrictStr = "auto",
    ) -> dict[str, Any]:
        return await engine.predict_degs(
            intervention=intervention,
            context=context,
            modality=modality,
            measured_gene_universe=measured_gene_universe,
            strip_housekeeping=strip_housekeeping,
            max_baseline_genes=max_baseline_genes,
            max_k=max_k,
            sampling_preset=sampling_preset,
            prompt_schema=prompt_schema,
            num_samples=num_samples,
            temperature=temperature,
            consensus_method=consensus_method,
        )

    @mcp.tool(
        name="predict_and_explain",
        description=(
            "Predict ranked UP/DOWN DEGs paired with a grounded biological mechanism explanation in one call. "
            "Defaults to fast direct mode + grounded explanation (enable_thinking=False); pass enable_thinking=True "
            "to also inspect CellType/Vivo-9B's raw reasoning trace."
        ),
        annotations=_READONLY_STOCHASTIC_ANNOTATIONS,
    )
    async def predict_and_explain(
        intervention: StrictStr,
        context: StrictStr | dict[str, Any] | None = "K562",
        modality: StrictStr | None = None,
        measured_gene_universe: list[StrictStr] | None = None,
        strip_housekeeping: StrictBool = True,
        max_baseline_genes: StrictInt = 500,
        max_k: StrictInt = 40,
        temperature: StrictNumber | None = None,
        enable_thinking: StrictBool = False,
    ) -> dict[str, Any]:
        return await engine.predict_and_explain(
            intervention=intervention,
            context=context,
            modality=modality,
            measured_gene_universe=measured_gene_universe,
            strip_housekeeping=strip_housekeeping,
            max_baseline_genes=max_baseline_genes,
            max_k=max_k,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )

    @mcp.tool(
        name="predict_panel",
        description=(
            "Predict quantitative log1p(CP10k) deltas across a gene panel (up to 64 direct / 128 auto-chunked) "
            "using zero-cost Logprob-EV and optional 0-35 shot own-lab In-Context Biological Adaptation (ICBA). "
            "Reports honest `confidence.calibration_status` provenance."
        ),
        annotations=_READONLY_STOCHASTIC_ANNOTATIONS,
    )
    async def predict_panel(
        intervention: StrictStr,
        panel: list[StrictStr],
        context: StrictStr | dict[str, Any] | None = "K562",
        modality: StrictStr | None = None,
        shots: list[dict[str, Any]] | None = None,
        num_samples: StrictInt = 1,
        temperature: StrictNumber = 0.0,
        use_logprob_ev: StrictBool = True,
        auto_chunk: StrictBool = True,
    ) -> dict[str, Any]:
        return await engine.predict_panel(
            intervention=intervention,
            panel=panel,
            context=context,
            modality=modality,
            shots=shots,
            num_samples=num_samples,
            temperature=temperature,
            use_logprob_ev=use_logprob_ev,
            auto_chunk=auto_chunk,
        )

    @mcp.tool(
        name="predict_cross_state",
        description=(
            "Transfer a perturbation's measured State-A gene-panel response into State B (`icba_cross_state`) "
            "or predict differential state rewiring (`icba_state_shift`), using 0-35 paired bridges ordered by "
            "State-A similarity (zero State-B leakage) + Logprob-EV."
        ),
        annotations=_READONLY_STOCHASTIC_ANNOTATIONS,
    )
    async def predict_cross_state(
        intervention: StrictStr,
        state_a: StrictStr | dict[str, Any],
        state_b: StrictStr | dict[str, Any],
        panel: list[StrictStr],
        delta_state_a: dict[StrictStr, StrictNumber],
        bridges: list[dict[str, Any]] | None = None,
        scenario: StrictStr = "icba_cross_state",
        modality_a: StrictStr | None = None,
        modality_b: StrictStr | None = None,
        num_samples: StrictInt = 1,
        temperature: StrictNumber = 0.0,
        use_logprob_ev: StrictBool = True,
    ) -> dict[str, Any]:
        return await engine.predict_cross_state(
            intervention=intervention,
            state_a=state_a,
            state_b=state_b,
            panel=panel,
            delta_state_a=delta_state_a,
            bridges=bridges,
            scenario=scenario,
            modality_a=modality_a,
            modality_b=modality_b,
            num_samples=num_samples,
            temperature=temperature,
            use_logprob_ev=use_logprob_ev,
        )

    @mcp.tool(
        name="predict_pathway",
        description=(
            "Predict directional shifts (UP/DOWN/FLAT), standardized activity scores [-5, 5], and top 3 "
            "driver genes for named Hallmark/Reactome pathways or inline custom gene/up-down/weighted signatures."
        ),
        annotations=_READONLY_STOCHASTIC_ANNOTATIONS,
    )
    async def predict_pathway(
        intervention: StrictStr,
        context: StrictStr | dict[str, Any] | None = "K562",
        modality: StrictStr | None = None,
        query_signatures: list[StrictStr] | None = None,
        custom_signatures: dict[str, Any] | None = None,
        enable_thinking: StrictBool = True,
        temperature: StrictNumber | None = None,
    ) -> dict[str, Any]:
        return await engine.predict_pathway(
            intervention=intervention,
            context=context,
            modality=modality,
            query_signatures=query_signatures,
            custom_signatures=custom_signatures,
            enable_thinking=enable_thinking,
            temperature=temperature,
        )

    @mcp.tool(
        name="predict_inverse",
        description=(
            "Work backward from desired gene/pathway shifts (with optional flat counter-screen constraints) "
            "to rank candidate perturbations from an assayed library: level=1 singles, level=2 combinations "
            "('A+B'), or level=3 ordered sequences ('A->B'), with honest abstention when infeasible."
        ),
        annotations=_READONLY_STOCHASTIC_ANNOTATIONS,
    )
    async def predict_inverse(
        candidates: list[InverseCandidate],
        context: StrictStr | dict[str, Any] | None = "K562",
        level: StrictInt = 1,
        modality: StrictStr | None = None,
        pathways_up: list[StrictStr] | None = None,
        pathways_down: list[StrictStr] | None = None,
        pathways_flat: list[StrictStr] | None = None,
        genes_up: list[StrictStr] | None = None,
        genes_down: list[StrictStr] | None = None,
        genes_flat: list[StrictStr] | None = None,
        custom_signatures: dict[str, Any] | None = None,
        shots: list[dict[str, Any]] | None = None,
        top_k: StrictInt = 5,
        enable_thinking: StrictBool = False,
        temperature: StrictNumber | None = None,
    ) -> dict[str, Any]:
        return await engine.predict_inverse(
            candidates=candidates,
            context=context,
            level=level,
            modality=modality,
            pathways_up=pathways_up,
            pathways_down=pathways_down,
            pathways_flat=pathways_flat,
            genes_up=genes_up,
            genes_down=genes_down,
            genes_flat=genes_flat,
            custom_signatures=custom_signatures,
            shots=shots,
            top_k=top_k,
            enable_thinking=enable_thinking,
            temperature=temperature,
        )

    # --- 3 Guide Resources ---

    for res in list_guide_resources():
        uri = res["uri"]

        def _make_reader(target_uri: str) -> Callable[[], str]:
            def _reader() -> str:
                return read_guide_resource(target_uri)

            return _reader

        mcp.resource(uri, name=res["name"], description=res["description"], mime_type=res["mimeType"])(
            _make_reader(uri)
        )

    # --- 4 Clickable MCP Prompts ---

    @mcp.prompt(name="explore_vivo_9b", description=list_guide_prompts()[0]["description"])
    def prompt_explore(research_goal: str) -> str:
        return render_guide_prompt("explore_vivo_9b", {"research_goal": research_goal})

    @mcp.prompt(name="screen_perturbation_degs", description=list_guide_prompts()[1]["description"])
    def prompt_screen(intervention: str, context: str = "K562") -> str:
        return render_guide_prompt("screen_perturbation_degs", {"intervention": intervention, "context": context})

    @mcp.prompt(name="adapt_to_my_assay", description=list_guide_prompts()[2]["description"])
    def prompt_adapt(cell_context: str, n_pilot_perturbations: str = "10") -> str:
        return render_guide_prompt(
            "adapt_to_my_assay",
            {"cell_context": cell_context, "n_pilot_perturbations": n_pilot_perturbations},
        )

    @mcp.prompt(name="design_inverse_screen", description=list_guide_prompts()[3]["description"])
    def prompt_inverse(target_goal: str, context: str = "M1") -> str:
        return render_guide_prompt("design_inverse_screen", {"target_goal": target_goal, "context": context})

    return mcp


def create_http_app(
    engine: Vivo9BEngine,
    *,
    host: str = "127.0.0.1",
    api_token: str | None = None,
    enable_playground: bool = True,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    body_timeout_s: float = DEFAULT_BODY_TIMEOUT_S,
) -> Starlette:
    """Build hardened Starlette ASGI app serving `/mcp` (direct, zero 307), `/api/tool`, `/health`, and `/`."""
    bearer_token = resolve_http_bearer_token(host=host, api_token=api_token)
    loopback_mode = _is_loopback_host(host)
    mcp = create_fastmcp_server(engine, loopback_security=loopback_mode)
    mcp_asgi = mcp.streamable_http_app()

    tool_dispatch: dict[str, Callable[..., Awaitable[dict[str, Any]]]] = {
        "suggest_workflow": _async_wrap(engine.suggest_workflow),
        "model_info": engine.model_info,
        "preflight_assay": _async_wrap(engine.preflight_assay),
        "predict_degs": engine.predict_degs,
        "predict_and_explain": engine.predict_and_explain,
        "predict_panel": engine.predict_panel,
        "predict_cross_state": engine.predict_cross_state,
        "predict_pathway": engine.predict_pathway,
        "predict_inverse": engine.predict_inverse,
    }

    async def handle_playground(_request: Request) -> Response:
        if not enable_playground:
            return JSONResponse({"error": "Playground disabled."}, status_code=404)
        return HTMLResponse(
            render_playground_html(
                served_model=engine.config.served_model,
                requires_token=bearer_token is not None,
            ),
            headers={"Cache-Control": "no-store"},
        )

    async def handle_health(_request: Request) -> JSONResponse:
        info = await engine.model_info(check_backend_health=True)
        return JSONResponse(
            {
                "status": "ok",
                "served_model": engine.config.served_model,
                "backend_health": info["backend_health"],
            },
            headers={"Cache-Control": "no-store"},
        )

    async def handle_api_tool(request: Request) -> JSONResponse:
        ct = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            return JSONResponse({"error": "Content-Type must be application/json."}, status_code=415)
        try:
            body = await _read_bounded_json(
                request, max_body_bytes=max_body_bytes, body_timeout_s=body_timeout_s
            )
            tool_name = body.get("tool")
            args = body.get("arguments")
            if not isinstance(tool_name, str) or tool_name not in tool_dispatch:
                return JSONResponse(
                    {"error": f"Unknown tool {tool_name!r}. Allowed: {sorted(tool_dispatch)}."},
                    status_code=400,
                )
            if args is None:
                args = {}
            if not isinstance(args, dict):
                return JSONResponse({"error": "`arguments` must be a JSON object."}, status_code=400)
            result = await tool_dispatch[tool_name](**args)
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        except Exception as exc:
            status, msg = sanitize_http_error(exc)
            return JSONResponse({"error": msg}, status_code=status)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        async with mcp.session_manager.run():
            try:
                yield
            finally:
                await engine.aclose()

    routes = [
        Route("/", handle_playground, methods=["GET"]),
        Route("/health", handle_health, methods=["GET"]),
        Route("/api/tool", handle_api_tool, methods=["POST"]),
        Mount("/", app=mcp_asgi),
    ]
    middleware = [
        Middleware(
            _SecurityASGIMiddleware,
            bearer_token=bearer_token,
            loopback_mode=loopback_mode,
        )
    ]
    return Starlette(routes=routes, middleware=middleware, lifespan=lifespan)


def _async_wrap(fn: Callable[..., dict[str, Any]]) -> Callable[..., Awaitable[dict[str, Any]]]:
    async def _wrapped(**kwargs: Any) -> dict[str, Any]:
        return fn(**kwargs)

    return _wrapped


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="vivo-9b-mcp",
        description="Standalone public MCP server and local playground for open-weights CellType/Vivo-9B.",
    )
    ap.add_argument("--vllm-url", default=None, help=f"Local vLLM OpenAI /v1 URL (default: {DEFAULT_VLLM_URL}).")
    ap.add_argument("--served-model", default=None, help=f"Served model ID (default: {DEFAULT_SERVED_MODEL}).")
    ap.add_argument("--api-key", default=None, help="Optional API key for the upstream vLLM backend.")
    ap.add_argument("--calibrator-path", default=None, help="Optional path to a complete vivo-9b calibrator JSON.")
    ap.add_argument(
        "--transport",
        choices=("stdio", "http", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1).")
    ap.add_argument("--port", type=int, default=8080, help="HTTP bind port (default: 8080).")
    ap.add_argument(
        "--api-token",
        default=None,
        help=f"Bearer token required for non-loopback HTTP serving (or set {API_TOKEN_ENV}).",
    )
    ap.add_argument("--no-playground", action="store_true", help="Disable the HTML Playground on `/` in HTTP mode.")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    config = Vivo9BConfig.from_env(
        vllm_url=args.vllm_url,
        served_model=args.served_model,
        api_key=args.api_key,
        calibrator_path=args.calibrator_path,
    )
    engine = Vivo9BEngine(config)

    if args.transport == "stdio":
        mcp = create_fastmcp_server(engine, loopback_security=False)
        mcp.run(transport="stdio")
        return

    app = create_http_app(
        engine,
        host=args.host,
        api_token=args.api_token,
        enable_playground=not args.no_playground,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

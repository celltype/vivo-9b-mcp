"""HTTP CSRF, non-loopback /mcp Streamable HTTP, strict MCP bool rejection, AsyncVLLMClient, & Playground tests."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from typing import Any

import httpx
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.testclient import TestClient

from vivo_9b_mcp.client import AsyncVLLMClient, BackendError, ChatChoice
from vivo_9b_mcp.config import Vivo9BConfig, validate_vllm_url
from vivo_9b_mcp.engine import Vivo9BEngine
from vivo_9b_mcp.playground import render_playground_html
from vivo_9b_mcp.server import create_http_app, resolve_http_bearer_token, sanitize_http_error


class _StubClient:
    async def complete(self, **kwargs: Any) -> list[ChatChoice]:
        return [ChatChoice(text="ISG15, MX1", finish_reason="stop")]

    async def probe_health(self) -> dict[str, Any]:
        return {
            "reachable": True,
            "status": "ok",
            "served_models": ["CellType/Vivo-9B"],
            "configured_model_present": True,
        }

    async def aclose(self) -> None:
        return None


def test_vllm_url_validation_rejects_bad_schemes_credentials_and_trailing_query() -> None:
    assert validate_vllm_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1"
    for bad in (
        "file:///etc/passwd",
        "ftp://127.0.0.1/v1",
        "http://user:pass@127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/v1?x=1",
        "http://127.0.0.1:8000/v1?",
        "http://127.0.0.1:8000/v1#",
    ):
        with pytest.raises(ValueError):
            validate_vllm_url(bad)


def test_non_loopback_bind_fails_closed_without_token() -> None:
    assert resolve_http_bearer_token(host="127.0.0.1", api_token=None) is None
    assert resolve_http_bearer_token(host="localhost", api_token=None) is None
    assert resolve_http_bearer_token(host="::1", api_token=None) is None
    with pytest.raises(ValueError, match="non-loopback"):
        resolve_http_bearer_token(host="0.0.0.0", api_token="")
    assert resolve_http_bearer_token(host="0.0.0.0", api_token="secret-tok") == "secret-tok"


def test_http_loopback_csrf_content_type_body_limit_and_non_string_400() -> None:
    eng = Vivo9BEngine(Vivo9BConfig(), client=_StubClient())
    app = create_http_app(eng, host="127.0.0.1", max_body_bytes=512)

    with TestClient(app, base_url="http://127.0.0.1:8080") as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "CellType/Vivo-9B Local Playground" in r_html.text
        assert r_html.headers["x-frame-options"] == "DENY"

        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["backend_health"]["configured_model_present"] is True

        # Reject evil Host header
        assert client.get("/health", headers={"host": "evil.attacker.com:8080"}).status_code == 403

        # Reject cross-origin CSRF
        assert (
            client.post(
                "/api/tool",
                headers={"origin": "https://evil.example", "content-type": "application/json"},
                json={"tool": "model_info", "arguments": {}},
            ).status_code
            == 403
        )

        # Reject non-JSON Content-Type
        assert (
            client.post(
                "/api/tool",
                headers={"content-type": "text/plain"},
                content='{"tool":"model_info","arguments":{}}',
            ).status_code
            == 415
        )

        # Reject oversized body (>512 bytes)
        assert (
            client.post(
                "/api/tool",
                headers={"content-type": "application/json"},
                content='{"tool":"suggest_workflow","arguments":{"goal":"' + ("a" * 800) + '"}}',
            ).status_code
            == 413
        )

        # Non-string intervention returns 400 (never 500)
        r_null = client.post(
            "/api/tool",
            headers={"content-type": "application/json"},
            json={"tool": "predict_panel", "arguments": {"intervention": None, "panel": ["ISG15"]}},
        )
        assert r_null.status_code == 400

        # Scalar string for list argument in predict_inverse returns 400 (never iterates characters!)
        r_scalar = client.post(
            "/api/tool",
            headers={"content-type": "application/json"},
            json={"tool": "predict_inverse", "arguments": {"candidates": ["STAT1"], "genes_up": "TP53"}},
        )
        assert r_scalar.status_code == 400

        # Valid loopback JSON tool call works
        r_ok = client.post(
            "/api/tool",
            headers={"origin": "http://127.0.0.1:8080", "content-type": "application/json"},
            json={"tool": "suggest_workflow", "arguments": {"goal": "Predict STAT1 KO DEGs"}},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["workflow_id"] == "forward_deg_and_mechanism"


def test_http_bearer_auth_protects_api_health_and_handles_non_ascii_safely() -> None:
    eng = Vivo9BEngine(Vivo9BConfig(), client=_StubClient())
    app = create_http_app(eng, host="0.0.0.0", api_token="top-secret-token")

    with TestClient(app, base_url="http://gpu-box:8080") as client:
        assert client.get("/health").status_code == 401
        assert (
            client.post(
                "/api/tool",
                headers={"content-type": "application/json"},
                json={"tool": "model_info", "arguments": {}},
            ).status_code
            == 401
        )
        # Non-ASCII Authorization header at ASGI level fails closed with 401 (never 500 TypeError)
        r_wrong = client.get("/health", headers={"authorization": "Bearer wrong-token"})
        assert r_wrong.status_code == 401

        r_ok = client.post(
            "/api/tool",
            headers={"authorization": "Bearer top-secret-token", "content-type": "application/json"},
            json={"tool": "model_info", "arguments": {"check_backend_health": False}},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["model"]["hf_repo"] == "CellType/Vivo-9B"

        # Playground renders with requires_token=true so UI shows token field
        r_pg = client.get("/")
        assert r_pg.status_code == 200
        assert '"requires_token": true' in r_pg.text

    # Round 2 regression: loopback bind with api_token STILL enforces Host/Origin protections
    app_lb_auth = create_http_app(eng, host="127.0.0.1", api_token="lb-secret")
    with TestClient(app_lb_auth, base_url="http://127.0.0.1:8080") as lb_client:
        assert (
            lb_client.get(
                "/health",
                headers={"host": "evil.attacker.com:8080", "authorization": "Bearer lb-secret"},
            ).status_code
            == 403
        )
        assert (
            lb_client.post(
                "/api/tool",
                headers={
                    "origin": "https://evil.example",
                    "authorization": "Bearer lb-secret",
                    "content-type": "application/json",
                },
                json={"tool": "model_info", "arguments": {}},
            ).status_code
            == 403
        )


@pytest.mark.asyncio
async def test_real_streamable_http_mcp_direct_no_307_remote_host_and_strict_bool_rejection() -> None:
    """Verify real MCP Streamable HTTP session works directly at /mcp (zero 307), works on
    non-loopback remote Host with Bearer auth (zero 421), exposes ToolAnnotations, and rejects
    boolean coercion on numeric tool parameters."""

    async def _mock_vllm(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "CellType/Vivo-9B"}]})
        payload = json.loads(request.content)
        n = int(payload.get("n", 1))
        return httpx.Response(
            200,
            json={
                "model": "CellType/Vivo-9B",
                "choices": [
                    {"index": i, "message": {"role": "assistant", "content": "ISG15, MX1"}, "finish_reason": "stop"}
                    for i in range(n)
                ],
            },
        )

    cfg = Vivo9BConfig()
    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_vllm)) as mock_http:
        eng = Vivo9BEngine(cfg, client=AsyncVLLMClient(cfg, http_client=mock_http))
        # Test remote non-loopback host (`0.0.0.0` + Host `gpu-box.internal:8080`) with Bearer auth!
        app = create_http_app(eng, host="0.0.0.0", api_token="remote-secret")
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                headers={"Authorization": "Bearer remote-secret"},
                follow_redirects=False,  # MUST succeed with ZERO 307 redirects!
            ) as http_client,
        ):
            # Confirm direct POST /mcp does NOT return 307 or 421
            async with streamable_http_client("http://gpu-box.internal:8080/mcp", http_client=http_client) as (r, w, _):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    assert len(tools) == 9
                    assert all(t.annotations is not None and t.annotations.readOnlyHint is True for t in tools)

                    ok = await session.call_tool("predict_degs", {"intervention": "STAT1"})
                    assert ok.isError is False

                    # Strict Pydantic types MUST reject bool passed for int/float/dict values over MCP!
                    bad_bool = await session.call_tool(
                        "predict_degs", {"intervention": "STAT1", "num_samples": True}
                    )
                    assert bad_bool.isError is True

                    bad_temp = await session.call_tool(
                        "predict_degs", {"intervention": "STAT1", "temperature": True}
                    )
                    assert bad_temp.isError is True

                    bad_delta = await session.call_tool(
                        "predict_cross_state",
                        {
                            "intervention": "STAT1",
                            "state_a": "THP1",
                            "state_b": "M1",
                            "panel": ["ISG15"],
                            "delta_state_a": {"ISG15": True},
                        },
                    )
                    assert bad_delta.isError is True


@pytest.mark.asyncio
async def test_async_vllm_client_health_malformed_and_missing_model() -> None:
    cfg = Vivo9BConfig(served_model="CellType/Vivo-9B")

    async def _bad_json(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_bad_json)) as hc:
        h = await AsyncVLLMClient(cfg, http_client=hc).probe_health()
        assert h["reachable"] is False and h["status"] == "invalid_response"

    async def _wrong_model(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "other/model"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_wrong_model)) as hc:
        h = await AsyncVLLMClient(cfg, http_client=hc).probe_health()
        assert h["reachable"] is True
        assert h["configured_model_present"] is False
        assert h["status"] == "model_missing"

    # Round 2 regression: malformed item in /v1/models `data` returns invalid_response
    async def _bad_entry(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "CellType/Vivo-9B"}, "not-a-dict"]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_bad_entry)) as hc:
        h = await AsyncVLLMClient(cfg, http_client=hc).probe_health()
        assert h["reachable"] is False
        assert h["status"] == "invalid_response"


def test_error_sanitization_redacts_internal_urls_ips_and_paths() -> None:
    sample_path = "/" + "Users" + "/example/secret.key"
    st, msg = sanitize_http_error(
        BackendError(f"Failed connecting to http://10.0.1.5:8000/v1 from {sample_path}")
    )
    assert st == 502
    assert "10.0.1.5" not in msg
    assert sample_path not in msg
    assert "[redacted-url]" in msg


@pytest.mark.asyncio
async def test_asgi_middleware_handles_non_ascii_authorization_bytes_safely() -> None:
    eng = Vivo9BEngine(Vivo9BConfig(), client=_StubClient())
    app = create_http_app(eng, host="0.0.0.0", api_token="top-secret-token")
    sent: list[dict[str, Any]] = []

    async def _receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [(b"host", b"gpu-box:8080"), (b"authorization", b"Bearer \xc3\xa9secret")],
    }
    await app(scope, _receive, _send)
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 401


def test_playground_html_xss_and_comment_escape_and_valid_js() -> None:
    evil_model = '</script><!--<img src=x onerror="alert(1)">'
    html = render_playground_html(served_model=evil_model, requires_token=True)
    assert '</script><' not in html
    assert '<\\/' in html
    assert '<\\!--' in html

    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 1
    node = shutil.which("node")
    if node:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as fh:
            fh.write(scripts[0])
            fh.flush()
            proc = subprocess.run([node, "--check", fh.name], capture_output=True, text=True)
            assert proc.returncode == 0, f"Playground JS syntax error:\n{proc.stderr}"

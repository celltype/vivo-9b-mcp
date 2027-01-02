"""Lightweight, light-theme, XSS-safe local web Playground for CellType/Vivo-9B MCP."""

from __future__ import annotations

import json

from .config import VIVO_9B_METADATA
from .prompts import EXAMPLE_PANELS, PUBLIC_CONTEXT_META


def render_playground_html(
    *,
    served_model: str = "CellType/Vivo-9B",
    requires_token: bool = False,
) -> str:
    """Render a self-contained light-theme local HTML playground for all 9 Vivo-9B MCP tools."""
    bootstrap = {
        "served_model": served_model,
        "requires_token": bool(requires_token),
        "contexts": sorted(PUBLIC_CONTEXT_META.keys()),
        "example_panels": EXAMPLE_PANELS,
        "license_id": VIVO_9B_METADATA["license_id"],
        "commercial_url": VIVO_9B_METADATA["commercial_upgrade_url"],
    }
    bootstrap_json = (
        json.dumps(bootstrap, ensure_ascii=True)
        .replace("</", "<\\/")
        .replace("<!--", "<\\!--")
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CellType/Vivo-9B Local Playground</title>
  <style>
    :root {{
      --bg: #f8f9fb;
      --surface: #ffffff;
      --border: #e2e6ee;
      --text: #141923;
      --muted: #5a6475;
      --accent: #0f62fe;
      --accent-soft: #edf4ff;
      --ok: #0e7a4b;
      --ok-soft: #e9f7f0;
      --warn: #9a5b00;
      --warn-soft: #fff6e5;
      --err: #b42318;
      --err-soft: #fef2f2;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 16px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .brand h1 {{
      margin: 0;
      font-size: 18px;
      font-weight: 650;
      letter-spacing: -0.01em;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
    }}
    .pill.ok {{ background: var(--ok-soft); border-color: #b7e4ce; color: var(--ok); }}
    .pill.warn {{ background: var(--warn-soft); border-color: #f3d49b; color: var(--warn); }}
    .pill.err {{ background: var(--err-soft); border-color: #f4c2be; color: var(--err); }}
    .token-input {{
      font-family: var(--mono);
      font-size: 12px;
      padding: 5px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fcfdff;
      color: var(--text);
      width: 210px;
    }}
    main {{
      max-width: 1180px;
      margin: 24px auto;
      padding: 0 20px 48px;
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 20px;
    }}
    @media (max-width: 900px) {{
      main {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }}
    .tool-list {{
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .tool-btn {{
      text-align: left;
      border: 1px solid var(--border);
      background: var(--surface);
      border-radius: 8px;
      padding: 10px 12px;
      cursor: pointer;
      transition: background 120ms ease, border-color 120ms ease;
    }}
    .tool-btn:hover {{ background: #f3f6fb; }}
    .tool-btn.active {{
      background: var(--accent-soft);
      border-color: var(--accent);
    }}
    .tool-btn .tname {{
      font-family: var(--mono);
      font-size: 13px;
      font-weight: 600;
      color: var(--text);
    }}
    .tool-btn .tdesc {{
      font-size: 12px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .badge {{
      display: inline-block;
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      padding: 1px 6px;
      border-radius: 4px;
      margin-left: 6px;
      background: #eef2f6;
      color: var(--muted);
    }}
    .badge.cpu {{ background: var(--ok-soft); color: var(--ok); }}
    textarea {{
      width: 100%;
      min-height: 200px;
      font-family: var(--mono);
      font-size: 13px;
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fcfdff;
      color: var(--text);
      resize: vertical;
    }}
    .actions {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-top: 12px;
      flex-wrap: wrap;
    }}
    .run-btn {{
      background: var(--accent);
      color: #ffffff;
      border: none;
      border-radius: 8px;
      padding: 9px 18px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }}
    .run-btn:disabled {{ opacity: 0.6; cursor: wait; }}
    .sec-btn {{
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 13px;
      cursor: pointer;
    }}
    pre {{
      background: #f4f6fa;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      font-family: var(--mono);
      font-size: 12.5px;
      overflow-x: auto;
      max-height: 520px;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .meta-row {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin: 10px 0;
    }}
    .next-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      margin-top: 12px;
    }}
    .next-item {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      background: #fafbfd;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    footer {{
      max-width: 1180px;
      margin: 0 auto 32px;
      padding: 0 20px;
      font-size: 12px;
      color: var(--muted);
    }}
    a {{ color: var(--accent); text-decoration: none; }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>CellType/Vivo-9B Local Playground</h1>
      <span class="pill" id="model-pill"></span>
      <span class="pill">Open Weights · Apache 2.0 · Non-Agentic</span>
    </div>
    <div class="brand">
      <div id="token-wrap" style="display:none; align-items:center; gap:6px;">
        <input id="api-token-input" class="token-input" type="password" placeholder="Bearer API token" autocomplete="off" />
        <button class="sec-btn" id="apply-token-btn" type="button">Connect</button>
      </div>
      <span class="pill" id="health-pill">Checking vLLM…</span>
    </div>
  </header>

  <main>
    <section class="card">
      <div style="font-size: 13px; font-weight: 600; margin-bottom: 10px; color: var(--muted);">
        9 Local Vivo-9B Tools
      </div>
      <div class="tool-list" id="tool-list"></div>
    </section>

    <section class="card">
      <div style="display:flex; justify-content:space-between; align-items:baseline; gap:12px;">
        <h2 id="active-title" style="margin:0; font-size:17px;"></h2>
        <span id="active-cost" class="pill"></span>
      </div>
      <p id="active-desc" style="margin:6px 0 14px; font-size:13.5px; color:var(--muted);"></p>

      <label for="args-input" style="display:block; font-size:12px; font-weight:600; color:var(--muted); margin-bottom:6px;">
        Tool Arguments (JSON)
      </label>
      <textarea id="args-input" spellcheck="false"></textarea>

      <div class="actions">
        <button class="run-btn" id="run-btn" type="button">Run Tool</button>
        <button class="sec-btn" id="reset-btn" type="button">Reset Example</button>
        <span id="status-msg" style="font-size:13px; color:var(--muted);"></span>
      </div>

      <div class="meta-row" id="result-badges"></div>
      <pre id="output-box">Select a tool and click Run Tool to test local CellType/Vivo-9B.</pre>
      <div id="next-steps-wrap"></div>
    </section>
  </main>

  <footer>
    <strong>CellType/Vivo-9B</strong> (9.41B, fine-tuned derivative of <code>Qwen/Qwen3.5-9B</code>, Apache 2.0) —
    Open weights licensed under <code>Apache-2.0</code> (academic and commercial use permitted; not for clinical use).
    MCP wrapper licensed under MIT. For hosted frontier models (Vivo-27B / Vivo-Myllia) or managed workflows,
    see <a href="https://celltype.com/vivo" target="_blank" rel="noopener noreferrer">celltype.com/vivo</a>.
  </footer>

  <script>
    const BOOTSTRAP = {bootstrap_json};

    const TOOLS = [
      {{
        name: "suggest_workflow",
        cost: "FREE CPU",
        desc: "Describe your biological goal in plain English to get an ordered Vivo-9B tool plan.",
        example: {{ goal: "Predict what happens when I knock out STAT1 in M1 macrophages and explain the mechanism" }}
      }},
      {{
        name: "model_info",
        cost: "FREE CPU",
        desc: "Inspect Vivo-9B metadata, optimal RRF-8 defaults, license/attribution, and live vLLM health.",
        example: {{ check_backend_health: true }}
      }},
      {{
        name: "preflight_assay",
        cost: "FREE CPU",
        desc: "Audit log1p(CP10k) units, gene symbol syntax/aliases, Ensembl IDs, and target leakage before GPU calls.",
        example: {{
          panel: ["ISG15", "CXCL10", "CCL8", "IDO1", "MX1", "GBP1"],
          eval_interventions: ["STAT1", "IRF1"],
          task: "singles"
        }}
      }},
      {{
        name: "predict_degs",
        cost: "GPU · RRF-8",
        desc: "Peak-accuracy consensus UP/DOWN DEGs (defaults to optimal_rrf8: n=8, T=0.6, top_p=0.95, presence_penalty=1.0).",
        example: {{ intervention: "STAT1", context: "K562", modality: "CRISPR knockout", max_k: 40, sampling_preset: "optimal_rrf8", prompt_schema: "directional" }}
      }},
      {{
        name: "predict_and_explain",
        cost: "GPU",
        desc: "Ranked UP/DOWN DEGs paired with a concise biological explanation in a single call.",
        example: {{ intervention: "IRF1", context: "M1", max_k: 25, enable_thinking: false }}
      }},
      {{
        name: "predict_panel",
        cost: "GPU · Logprob-EV",
        desc: "Quantitative log1p(CP10k) gene-panel deltas with Logprob-EV and optional 0-35 own-lab ICBA shots.",
        example: {{ intervention: "JAK1", context: "M1", panel: ["ISG15", "CXCL10", "CCL8", "IDO1", "MX1", "GBP1"] }}
      }},
      {{
        name: "predict_cross_state",
        cost: "GPU · Cross-State",
        desc: "Transfer a measured State-A response into State B (icba_cross_state or icba_state_shift, 0-35 bridges).",
        example: {{
          intervention: "IRF1",
          state_a: "THP1",
          state_b: "M1",
          panel: ["ISG15", "CXCL10", "MX1", "GBP1"],
          delta_state_a: {{ ISG15: -0.6, CXCL10: -0.4, MX1: -0.5, GBP1: -0.3 }},
          scenario: "icba_cross_state"
        }}
      }},
      {{
        name: "predict_pathway",
        cost: "GPU · Signatures",
        desc: "Score Hallmark/named pathways or inline custom weighted/up-down gene signatures.",
        example: {{
          intervention: "STAT1",
          context: "M1",
          query_signatures: ["HALLMARK_INTERFERON_GAMMA_RESPONSE"],
          custom_signatures: {{ ISG_CORE: {{ genes: ["ISG15", "IFIT1", "MX1", "CXCL10"] }} }}
        }}
      }},
      {{
        name: "predict_inverse",
        cost: "GPU · Inverse",
        desc: "Work backward from a desired transcriptional/pathway shift (Level 1 singles, Level 2 combos, Level 3 sequences).",
        example: {{
          context: "M1",
          level: 1,
          candidates: ["STAT1", "JAK1", "IRF1", "MYD88", "TP53"],
          genes_down: ["ISG15", "CXCL10"],
          genes_flat: ["MKI67"],
          top_k: 3
        }}
      }}
    ];

    function escapeHtml(value) {{
      return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }}

    function authHeaders(extra) {{
      const h = Object.assign({{}}, extra || {{}});
      const tokEl = document.getElementById("api-token-input");
      const tok = tokEl ? tokEl.value.trim() : "";
      if (tok) {{
        h["Authorization"] = "Bearer " + tok;
      }}
      return h;
    }}

    let activeTool = TOOLS[0];

    function selectTool(name, overrideArgs) {{
      const found = TOOLS.find((t) => t.name === name) || TOOLS[0];
      activeTool = found;
      document.getElementById("active-title").textContent = found.name;
      document.getElementById("active-desc").textContent = found.desc;
      const costEl = document.getElementById("active-cost");
      costEl.textContent = found.cost;
      costEl.className = "pill " + (found.cost.includes("FREE") ? "ok" : "");
      document.getElementById("args-input").value = JSON.stringify(overrideArgs || found.example, null, 2);
      renderToolList();
    }}

    function renderToolList() {{
      const listEl = document.getElementById("tool-list");
      listEl.innerHTML = TOOLS.map((t) => {{
        const cls = t.name === activeTool.name ? "tool-btn active" : "tool-btn";
        const badgeCls = t.cost.includes("FREE") ? "badge cpu" : "badge";
        return (
          '<button type="button" class="' + cls + '" data-tool="' + escapeHtml(t.name) + '">' +
            '<div class="tname">' + escapeHtml(t.name) + '<span class="' + badgeCls + '">' + escapeHtml(t.cost) + '</span></div>' +
            '<div class="tdesc">' + escapeHtml(t.desc) + '</div>' +
          '</button>'
        );
      }}).join("");
      listEl.querySelectorAll(".tool-btn").forEach((btn) => {{
        btn.addEventListener("click", () => selectTool(btn.getAttribute("data-tool")));
      }});
    }}

    function renderBadges(data) {{
      const wrap = document.getElementById("result-badges");
      const badges = [];
      if (data && typeof data === "object") {{
        if (typeof data.latency_ms === "number") {{
          badges.push('<span class="pill">' + escapeHtml(data.latency_ms) + ' ms</span>');
        }}
        const conf = data.confidence;
        if (conf && typeof conf === "object") {{
          const st = conf.calibration_status || data.calibration_status;
          if (st === "uncalibrated_default_fallback") {{
            badges.push('<span class="pill warn">PI80: Uncalibrated Heuristic Fallback</span>');
          }} else if (st === "heuristic_deg_health") {{
            badges.push('<span class="pill">DEG Health Only (PI80 N/A)</span>');
          }} else if (st) {{
            badges.push('<span class="pill ok">Calibration: ' + escapeHtml(st) + '</span>');
          }}
          if (conf.epistemic_confidence) {{
            badges.push('<span class="pill">Confidence: ' + escapeHtml(conf.epistemic_confidence) + '</span>');
          }}
        }}
      }}
      wrap.innerHTML = badges.join("");
    }}

    function renderNextSteps(steps) {{
      const wrap = document.getElementById("next-steps-wrap");
      if (!Array.isArray(steps) || !steps.length) {{
        wrap.innerHTML = "";
        return;
      }}
      wrap.innerHTML =
        '<div style="font-size:12px; font-weight:600; color:var(--muted); margin-top:14px;">Suggested Next Steps</div>' +
        '<div class="next-list">' +
        steps.map((s, i) => (
          '<div class="next-item">' +
            '<div><strong><code>' + escapeHtml(s.tool || "") + '</code></strong><div style="font-size:12.5px; color:var(--muted);">' + escapeHtml(s.why || "") + '</div></div>' +
            '<button type="button" class="sec-btn" data-next-idx="' + i + '">Load</button>' +
          '</div>'
        )).join("") +
        '</div>';
      wrap.querySelectorAll("[data-next-idx]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          const idx = Number(btn.getAttribute("data-next-idx"));
          const step = steps[idx];
          if (step && step.tool) {{
            selectTool(step.tool, step.example_args || null);
          }}
        }});
      }});
    }}

    async function runActiveTool() {{
      const runBtn = document.getElementById("run-btn");
      const statusEl = document.getElementById("status-msg");
      const outEl = document.getElementById("output-box");
      let args;
      try {{
        args = JSON.parse(document.getElementById("args-input").value || "{{}}");
      }} catch (err) {{
        statusEl.textContent = "Invalid JSON: " + err.message;
        return;
      }}
      runBtn.disabled = true;
      statusEl.textContent = "Running " + activeTool.name + "…";
      try {{
        const resp = await fetch("/api/tool", {{
          method: "POST",
          headers: authHeaders({{ "Content-Type": "application/json" }}),
          body: JSON.stringify({{ tool: activeTool.name, arguments: args }})
        }});
        const payload = await resp.json();
        if (!resp.ok) {{
          statusEl.textContent = "HTTP " + resp.status;
          renderBadges(null);
          renderNextSteps([]);
          outEl.textContent = JSON.stringify(payload, null, 2);
        }} else {{
          statusEl.textContent = "Done";
          renderBadges(payload);
          renderNextSteps(payload.suggested_next_steps || []);
          outEl.textContent = JSON.stringify(payload, null, 2);
        }}
      }} catch (err) {{
        statusEl.textContent = "Request failed";
        outEl.textContent = String(err);
      }} finally {{
        runBtn.disabled = false;
      }}
    }}

    async function refreshHealth() {{
      const pill = document.getElementById("health-pill");
      try {{
        const resp = await fetch("/health", {{ headers: authHeaders() }});
        if (resp.status === 401) {{
          pill.textContent = "Bearer token required";
          pill.className = "pill warn";
          return;
        }}
        const data = await resp.json();
        const bh = data && data.backend_health;
        if (bh && bh.reachable && bh.configured_model_present) {{
          pill.textContent = "vLLM Connected";
          pill.className = "pill ok";
        }} else if (bh && bh.reachable && bh.configured_model_present === false) {{
          pill.textContent = "vLLM Reachable (Model Missing)";
          pill.className = "pill warn";
        }} else {{
          pill.textContent = "vLLM Offline (CPU tools ready)";
          pill.className = "pill warn";
        }}
      }} catch (_err) {{
        pill.textContent = "Health check error";
        pill.className = "pill err";
      }}
    }}

    document.getElementById("model-pill").textContent = BOOTSTRAP.served_model;
    if (BOOTSTRAP.requires_token) {{
      document.getElementById("token-wrap").style.display = "flex";
    }}
    document.getElementById("apply-token-btn").addEventListener("click", refreshHealth);
    document.getElementById("run-btn").addEventListener("click", runActiveTool);
    document.getElementById("reset-btn").addEventListener("click", () => selectTool(activeTool.name));
    selectTool("suggest_workflow");
    refreshHealth();
  </script>
</body>
</html>
"""

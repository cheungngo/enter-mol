"""EnterMol v0.2.0 (`ENTER-MOL-Λ2`) FastAPI modular-monolith entrypoint with 6-mode paper-ink Companion shell."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from entermol import RELEASE_CODENAME, __version__
from entermol.api.middleware.epistemic import EpistemicHeaderMiddleware
from entermol.api.routes.companion import router as companion_router
from entermol.api.routes.science import router as science_router
from entermol.api.routes.v2 import router as v2_router

app = FastAPI(
    title=f"EnterMol ({RELEASE_CODENAME}) — Open Molecular Intelligence Research Platform",
    version=__version__,
    description="Molecular Evidence Calculus, Scientific Hosts, Observational Fibre Identifiability, 40 Separation Rules, and 6-mode Companion API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(EpistemicHeaderMiddleware)
app.include_router(companion_router)
app.include_router(science_router)
app.include_router(v2_router)

_COMPANION_SHELL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>λ EnterMol v0.2.0 (ENTER-MOL-Λ2) — Molecular Research Companion</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    :root { --paper: #f3eee6; --raised: #faf7f2; --ink: #1c1917; --muted: #57534e; --rule: #d6cfc4; --accent: #7c2d12; }
    body { margin: 0; background: var(--paper); color: var(--ink); font-family: Georgia, "Times New Roman", serif; }
    header { background: var(--raised); border-bottom: 1px solid var(--rule); padding: 1rem 1.5rem; }
    .wrap { max-width: 1020px; margin: 0 auto; padding: 1.5rem; }
    .brand { display: flex; align-items: center; gap: 0.75rem; }
    .lambda { width: 42px; height: 42px; display: grid; place-items: center; border: 1px solid var(--rule); border-radius: 6px; background: var(--paper); color: var(--accent); font-size: 1.35rem; font-weight: bold; }
    .modes button { margin: 0 0.45rem 0.45rem 0; padding: 0.45rem 0.9rem; border: 1px solid var(--rule); border-radius: 6px; background: var(--raised); cursor: pointer; font-family: inherit; }
    .modes button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    textarea { width: 100%; min-height: 88px; margin-top: 0.75rem; padding: 0.75rem; border: 1px solid var(--rule); border-radius: 6px; background: var(--raised); font-family: inherit; font-size: 1rem; }
    .card { background: var(--raised); border: 1px solid var(--rule); border-radius: 8px; padding: 1rem 1.25rem; margin-top: 1rem; font-family: system-ui, -apple-system, sans-serif; font-size: 0.94rem; line-height: 1.55; white-space: pre-wrap; }
  </style>
</head>
<body>
  <header>
    <div class="wrap" style="padding:0">
      <div class="brand">
        <div class="lambda">λ</div>
        <div>
          <div style="font-size:1.2rem;font-weight:600">EnterMol Companion · v0.2.0 (ENTER-MOL-Λ2)</div>
          <div style="font-size:0.85rem;color:var(--muted)">8 Scientific Pillars · 40 Executable Separation Rules · Scientific Hosts · BAR_INCREMENT = 0</div>
        </div>
      </div>
    </div>
  </header>
  <main class="wrap">
    <div class="modes">
      <button id="m-grounded" class="active" onclick="setMode('grounded')">Grounded</button>
      <button id="m-develop" onclick="setMode('develop')">Develop</button>
      <button id="m-plain" onclick="setMode('plain')">Plain</button>
      <button id="m-compare" onclick="setMode('compare')">Compare</button>
      <button id="m-review" onclick="setMode('review')">Review</button>
      <button id="m-audit" onclick="setMode('audit')">Audit</button>
      <label style="margin-left:0.8rem;font-size:0.9rem"><input type="checkbox" id="inc-pre" checked /> Include preprints</label>
    </div>
    <textarea id="q">Does BioEmu-2 establish experimentally calibrated equilibrium populations?</textarea>
    <div style="margin-top:0.6rem">
      <button onclick="askNow()" style="padding:0.55rem 1.2rem;background:var(--accent);color:#fff;border:none;border-radius:6px;cursor:pointer">Evaluate Registered Evidence →</button>
    </div>
    <div id="out" class="card">Ready. Query `/api/v1/ask`, `/api/v2/companion/ask`, `/api/v2/models`, `/api/v2/problems`, `/api/v2/bridges/BRIDGE-0001`, or `/docs`.</div>
  </main>
  <script>
    let mode = 'grounded';
    const ALL_MODES = ['grounded','develop','plain','compare','review','audit'];
    function setMode(m) {
      mode = m;
      ALL_MODES.forEach(k => document.getElementById('m-'+k).classList.toggle('active', k===m));
    }
    async function askNow() {
      const res = await fetch('/api/v1/ask', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: document.getElementById('q').value, mode, include_preprints: document.getElementById('inc-pre').checked})
      });
      const data = await res.json();
      document.getElementById('out').textContent = data.answer_markdown;
    }
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def companion_root() -> str:
    return _COMPANION_SHELL_HTML

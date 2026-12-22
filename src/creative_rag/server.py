"""Zero-dependency local HTTP API & dark-mode Web UI for Creative Project RAG."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse

from .chunker import chunk_text
from .index import HybridRAGIndex
from .synthesizer import generate_blueprint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTES_DIR = PROJECT_ROOT / "knowledge" / "user_notes"

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Creative Project RAG</title>
<style>
  :root { --bg:#070a14; --card:#101626; --raised:#172036; --line:rgba(255,255,255,0.09); --text:#edf2f7; --muted:#94a3b8; --accent:#06b6d4; --accent2:#8b5cf6; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:'Segoe UI',system-ui,sans-serif; padding:24px 18px 60px; line-height:1.55; }
  .wrap { max-width:980px; margin:0 auto; display:flex; flex-direction:column; gap:18px; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; border-bottom:1px solid var(--line); padding-bottom:14px; }
  h1 { font-size:22px; font-weight:600; }
  .pill { font-size:12px; color:#06b6d4; background:rgba(6,182,212,0.12); border:1px solid rgba(6,182,212,0.35); padding:4px 10px; border-radius:999px; font-family:Consolas,monospace; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; display:flex; flex-direction:column; gap:12px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; }
  input, textarea, select { background:#090d1a; color:var(--text); border:1px solid var(--line); border-radius:10px; padding:10px 12px; font-size:14px; font-family:inherit; outline:none; }
  input:focus, textarea:focus { border-color:var(--accent); }
  .grow { flex:1; min-width:220px; }
  button { background:var(--accent); color:#04131a; border:none; border-radius:10px; padding:10px 16px; font-weight:600; cursor:pointer; font-size:13.5px; }
  button.alt { background:var(--accent2); color:#fff; }
  button.ghost { background:var(--raised); color:var(--text); border:1px solid var(--line); }
  pre { background:#080b16; border:1px solid var(--line); border-radius:10px; padding:14px; white-space:pre-wrap; font-size:13px; color:#e2e8f0; }
  .hit { background:var(--raised); border:1px solid var(--line); border-radius:10px; padding:12px; }
  .meta { font-size:12px; color:var(--muted); font-family:Consolas,monospace; margin-bottom:4px; }
  .dom { color:#38bdf8; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Creative Project RAG</h1>
      <div style="color:var(--muted);font-size:13px;">Hybrid BM25 + TF-IDF + RRF + MMR Cross-Domain Ideation Engine</div>
    </div>
    <span class="pill" id="stats-pill">Loading index...</span>
  </header>

  <section class="card">
    <h2 style="font-size:16px;">Search &amp; Cross-Domain Ideation</h2>
    <div class="row">
      <input id="query" class="grow" placeholder="e.g. chemistry AI interactive simulator, quantum biology tool, audio synth..." />
      <button onclick="doSearch()">Hybrid Search</button>
      <button class="alt" onclick="doIdeate()">Generate Project Blueprint</button>
    </div>
    <div id="output" style="display:flex;flex-direction:column;gap:10px;"></div>
  </section>

  <section class="card">
    <h2 style="font-size:16px;">Add New Idea Note to Live Index</h2>
    <div class="row">
      <input id="note-title" class="grow" placeholder="Idea title" />
      <input id="note-domain" placeholder="Domain (e.g. robotics, chem, web)" style="width:220px;" />
    </div>
    <textarea id="note-body" rows="3" placeholder="Paste inspiration, constraints, dataset notes, or cool mechanics..."></textarea>
    <div class="row">
      <button class="ghost" onclick="addNote()">Save &amp; Index Note</button>
      <span id="note-status" style="font-size:13px;color:var(--muted);align-self:center;"></span>
    </div>
  </section>
</div>

<script>
async function loadStats() {
  const r = await fetch('/api/stats');
  const s = await r.json();
  document.getElementById('stats-pill').textContent = `${s.total_chunks} chunks · ${s.total_domains} domains · ${s.vocab_size} terms`;
}
async function doSearch() {
  const q = document.getElementById('query').value.trim();
  if (!q) return;
  const r = await fetch('/api/search', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({query:q, top_k:6, cross_domain:true}) });
  const hits = await r.json();
  const out = document.getElementById('output');
  out.innerHTML = hits.map((h, i) => `
    <div class="hit">
      <div class="meta">[${i+1}] <span class="dom">${h.domain}</span> · ${h.title} · RRF ${h.score} · ${h.source_path}:L${h.start_line}-${h.end_line}</div>
      <div style="font-size:13px;color:#dbe4f0;">${h.text.replace(/</g,'&lt;').slice(0, 420)}</div>
    </div>`).join('');
}
async function doIdeate() {
  const theme = document.getElementById('query').value.trim();
  if (!theme) return;
  const out = document.getElementById('output');
  out.innerHTML = '<div class="meta">Synthesizing cross-domain blueprint...</div>';
  const r = await fetch('/api/ideate', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({theme, top_k:5}) });
  const data = await r.json();
  out.innerHTML = `<pre>${data.blueprint_md.replace(/</g,'&lt;')}</pre>`;
}
async function addNote() {
  const title = document.getElementById('note-title').value.trim();
  const domain = document.getElementById('note-domain').value.trim() || 'user_notes';
  const body = document.getElementById('note-body').value.trim();
  if (!title || !body) return;
  const r = await fetch('/api/add', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({title, domain, body}) });
  const data = await r.json();
  document.getElementById('note-status').textContent = `Indexed +${data.added_chunks} chunk(s).`;
  document.getElementById('note-title').value = '';
  document.getElementById('note-body').value = '';
  loadStats();
}
loadStats();
</script>
</body>
</html>
"""


def make_handler(index: HybridRAGIndex, index_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: object) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, object]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/api/stats":
                self._send_json(200, index.stats())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            data = self._read_json()
            if path == "/api/search":
                q = str(data.get("query", ""))
                top_k = int(data.get("top_k", 6))
                cross = bool(data.get("cross_domain", True))
                self._send_json(200, index.search(q, top_k=top_k, prefer_cross_domain=cross))
            elif path == "/api/ideate":
                theme = str(data.get("theme", ""))
                top_k = int(data.get("top_k", 5))
                self._send_json(200, generate_blueprint(index, theme, top_k=top_k))
            elif path == "/api/add":
                title = str(data.get("title", "Untitled")).strip()
                domain = str(data.get("domain", "user_notes")).strip() or "user_notes"
                body = str(data.get("body", "")).strip()
                if not body:
                    self._send_json(400, {"error": "body is required"})
                    return
                NOTES_DIR.mkdir(parents=True, exist_ok=True)
                slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in title.lower())[:48] or "note"
                note_path = NOTES_DIR / f"{slug}.md"
                note_path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
                new_chunks = chunk_text(body, str(note_path.resolve()), domain=domain, title=title)
                index.add_chunks(new_chunks)
                index.save(index_path)
                self._send_json(200, {"added_chunks": len(new_chunks), "path": str(note_path)})
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def run_server(index_path: Path, host: str = "127.0.0.1", port: int = 8787) -> None:
    index = HybridRAGIndex.load(index_path) if index_path.exists() else HybridRAGIndex()
    server = ThreadingHTTPServer((host, port), make_handler(index, index_path))
    print(f"Creative Project RAG running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

#!/usr/bin/env python3
"""Tiny read-only HTTP viewer for the live V10 LeafGreen runner.

Serves the frame PNG + a view.json written by run_v10.py (plus the tail of the
runner log) as one auto-refreshing page.  Bind on 0.0.0.0 so the tailnet can
reach it (e.g. http://<rig-tailscale-ip>:8790/).

Usage (on rig):
    python3 tools/v10_viewer.py --state-dir state_v10 --port 8790
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>LeafGreen v10 live</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#0e1218;color:#dbe4ef;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
header{display:flex;gap:16px;align-items:baseline;padding:10px 16px;background:#151b24;border-bottom:1px solid #24303f}
h1{margin:0;font-size:16px;font-weight:600;color:#9fd3ff}
.pill{padding:2px 9px;border-radius:9px;font-weight:600;font-size:12px;background:#22303f}
.pill.running{background:#173a2b;color:#8ef0b8}.pill.stalled{background:#4a2230;color:#ff9db0}
.pill.done{background:#1c3350;color:#9fd3ff}.pill.idle{background:#33343f;color:#c9cbd6}
.wrap{display:grid;grid-template-columns:minmax(320px,440px) minmax(420px,1fr);gap:14px;padding:14px 16px}
.card{background:#151b24;border:1px solid #24303f;border-radius:10px;padding:10px 12px}
#frame{width:100%;image-rendering:pixelated;border-radius:6px;background:#000}
.kvs{display:grid;grid-template-columns:120px 1fr;gap:3px 10px}
.k{color:#7f8ea3}.v{font-weight:600}
.row{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:6px}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:#a9bad0;word-break:break-word}
#recent{list-style:none;margin:6px 0 0;padding:0;max-height:230px;overflow:auto;font-family:ui-monospace,Consolas,monospace;font-size:12px}
#recent li{padding:2px 0;border-bottom:1px dashed #1e2836;color:#b8c6d8}
#recent .s{color:#7f8ea3}.stalled{color:#ff9db0}.done{color:#8ef0b8}
.party{display:flex;gap:12px;flex-wrap:wrap}
.party div{background:#101722;border:1px solid #202b3a;border-radius:8px;padding:5px 9px;min-width:118px}
.party b{color:#cfe3ff}.hp{color:#8ef0b8}.hp.low{color:#ffb36b}.hp.fnt{color:#ff9db0}
</style></head><body>
<header><h1>LeafGreen bot &mdash; v10 live</h1>
<span id="status" class="pill">…</span><span class="mono" id="updated"></span><span class="mono" id="step"></span></header>
<div class="wrap">
<div>
  <div class="card"><img id="frame" alt="game frame"></div>
  <div class="card" style="margin-top:12px"><div class="k">Party</div><div class="party" id="party"></div></div>
</div>
<div>
  <div class="card">
    <div class="row"><div><span class="k">Place</span> <span class="v" id="place">…</span></div>
      <div><span class="k">UI</span> <span class="v" id="ui">…</span></div>
      <div><span class="k">Money</span> <span class="v" id="money">…</span></div>
      <div><span class="k">Badges</span> <span class="v" id="badges">…</span></div></div>
    <div class="kvs"><div class="k">Task</div><div class="v mono" id="task">…</div>
      <div class="k">Last action</div><div class="mono" id="detail">…</div>
      <div class="k">Dialogue</div><div class="mono" id="dlg">…</div></div>
  </div>
  <div class="card" style="margin-top:12px"><div class="k">Commander &mdash; local model thinking</div>
    <div class="kvs"><div class="k">Order</div><div class="v mono" id="cmd_order">&hellip;</div>
      <div class="k">Why</div><div class="mono" id="cmd_why">&hellip;</div>
      <div class="k">Team</div><div class="mono" id="cmd_team">&hellip;</div>
      <div class="k">Loss review</div><div class="mono" id="cmd_loss">&hellip;</div>
      <div class="k">Meta</div><div class="mono" id="cmd_meta">&hellip;</div></div></div>
  <div class="card" style="margin-top:12px"><div class="k">Recent runner log</div><ul id="recent"></ul></div>
</div></div>
<script>
const $ = id => document.getElementById(id);
let lastTs = 0;
function set(id, t){ $(id).textContent = t; }
async function poll(){
  try {
    const ts = Date.now();
    const r = await fetch('/state.json?t=' + ts, {cache:'no-store'});
    const s = await r.json();
    if (s.error) { set('detail', s.error); return; }
    const st = (s.status || '?');
    $('status').className = 'pill ' + st;
    set('status', st.toUpperCase());
    set('updated', 'updated ' + (s.ts || ''));
    set('step', 'step ' + (s.step ?? '?'));
    set('place', (s.map || '?') + ' (' + (s.x ?? '?') + ',' + (s.y ?? '?') + ')');
    set('ui', (s.ui || '') + (s.in_battle ? ' · battle' : ''));
    set('money', '$' + (s.money ?? 0));
    set('badges', (s.badges && s.badges.length) ? s.badges.join(', ') : 'none');
    set('task', s.task || '—');
    set('detail', s.detail || '');
    set('dlg', s.dialogue || '');
    const c = s.commander || {};
    set('cmd_order', c.order ? ((c.held ? 'HOLD ' : '') + c.order) : (c.chosen_label || '-'));
    set('cmd_why', c.why || '-');
    set('cmd_team', c.team || '-');
    set('cmd_loss', c.loss_review || '-');
    set('cmd_meta', [c.model ? c.model + ' ' + (c.latency_ms || 0) + 'ms' : '', c.step ? 'step ' + c.step : '',
      c.goal_focus ? 'focus ' + c.goal_focus : '', c.held ? 'HELD' : '', c.error ? 'err: ' + c.error : '',
      (c.patch_errors && c.patch_errors.length) ? 'patch rejected: ' + c.patch_errors.join('; ') : ''
    ].filter(Boolean).join(' \u00b7 ') || '-');
    const p = $('party'); p.innerHTML = '';
    for (const m of (s.party || [])) {
      const d = document.createElement('div');
      const cls = m.hp <= 0 ? 'hp fnt' : (m.hp / Math.max(1, m.max_hp) < 0.35 ? 'hp low' : 'hp');
      d.innerHTML = '<b>' + m.species + '</b> L' + m.level + '<br><span class="' + cls + '">' +
        (m.hp <= 0 ? 'FNT' : 'HP ' + m.hp + '/' + m.max_hp) + '</span>';
      p.appendChild(d);
    }
    const ul = $('recent'); ul.innerHTML = '';
    for (const row of (s.recent || []).slice().reverse()) {
      const li = document.createElement('li');
      const sc = document.createElement('span'); sc.className = 's'; sc.textContent = '[' + row.step + '] ';
      const stt = document.createElement('span'); stt.className = row.status; stt.textContent = row.status + ': ';
      li.appendChild(sc); li.appendChild(stt); li.appendChild(document.createTextNode(row.detail || ''));
      ul.appendChild(li);
    }
    if (s.ts) {
      const im = new Image();
      im.onload = () => { $('frame').src = im.src; };
      im.src = '/frame.png?t=' + encodeURIComponent(s.ts) + '&n=' + ts;
    }
  } catch (e) { set('detail', 'viewer fetch error: ' + e); }
}
poll(); setInterval(poll, 1000);
</script></body></html>"""


def make_handler(state_dir: Path, log_path: Optional[Path]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, ctype: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
                return
            if path == "/state.json":
                try:
                    data = json.loads((state_dir / "view.json").read_text())
                    body = json.dumps(data).encode()
                except Exception as exc:
                    body = json.dumps({"error": f"view.json unavailable: {type(exc).__name__}"}).encode()
                self._send(200, "application/json", body)
                return
            if path == "/frame.png":
                fp = state_dir / "frame.png"
                if fp.exists():
                    self._send(200, "image/png", fp.read_bytes())
                else:
                    self._send(404, "text/plain", b"no frame yet")
                return
            if path == "/log":
                lp = log_path or (state_dir / "v10.log")
                if lp.exists():
                    with lp.open("rb") as f:
                        f.seek(max(0, lp.stat().st_size - 60000))
                        self._send(200, "text/plain; charset=utf-8", f.read())
                else:
                    self._send(404, "text/plain", b"no log")
                return
            self._send(404, "text/plain", b"not found")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", type=Path, default=Path("state_v10"))
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--bind", default="0.0.0.0")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.bind, args.port), make_handler(args.state_dir, args.log))
    print(f"[v10-viewer] http://{args.bind}:{args.port}/ state_dir={args.state_dir}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

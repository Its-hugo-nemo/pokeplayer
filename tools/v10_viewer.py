#!/usr/bin/env python3
"""Read-only web monitors for the live V10 LeafGreen runner, in the v8 monitor style.

Two pages matching the old v8 pair:
  * display monitor (--port, default 8790): status bar, live game frame, party
    cards with sprites, model-thinking chat feed, current-map minimap
    (the v8 :8780 kiosk-stream look).
  * inspection monitor (--inspect-port, default 8791): Observer & Field Notebook
    with live game/party, map, goals & commander reasoning, macro task attempts,
    history/thought timeline, plan lessons, world atlas, raw JSON/log tabs
    (the v8 :8770 observer look).

Reads state files written by run_v10.py (view.json, frame.png, v10_plan.json,
v10_ledger.json, v10.log).  Read-only: no input injection, no takeover.

Usage (on rig):
    python3 tools/v10_viewer.py --state-dir state_v10 --port 8790 --inspect-port 8791
"""
from __future__ import annotations

import argparse
import html as _html
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPRITE_URL = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/{}.png"


def esc(s: Any) -> str:
    return _html.escape(str(s if s is not None else ""), quote=True)


DISPLAY_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>LeafGreen AI</title>
<style>

  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { margin:0; height:100%; background:#0b0d10; color:#d6dee6;
               font-family: "DejaVu Sans Mono", ui-monospace, monospace; overflow:hidden; }
  #wrap { display:flex; flex-direction:column; height:100%; }
  #status { padding:10px 18px; background:#12151a; border-bottom:2px solid #21262d;
            font-size:15px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  #status b { color:#e6edf3; }
  .bdg-wrap { display:inline-flex; align-items:center; gap:5px; }
  .bdg { padding:1px 7px; border-radius:10px; font-size:12px; font-weight:600; }
  .bdg.on { background:#3a2f0b; color:#f2cc60; border:1px solid #d29922; }
  .bdg.none { color:#6e7681; }
  #body { flex:1; display:flex; min-height:0; }
  #left { flex:1; display:flex; flex-direction:column; min-width:0; min-height:0; }
  #stage { flex:1 1 auto; display:flex; align-items:center; justify-content:center;
           background:#000; min-width:0; min-height:0; outline:none; cursor:pointer; border:2px solid transparent; }
  body.tk-on #stage { border-color:#238636; }
  body.tk-on #chat { overflow-y:hidden; }
  body.kiosk #tkbar, body.kiosk #ctrlpad { display:none !important; }
  #frame { width:100%; height:100%; object-fit:contain; image-rendering: pixelated; }
  #side { width:34%; min-width:460px; display:flex; flex-direction:column;
          border-left:2px solid #21262d; background:#0b0d10; }
  #chat { flex:0 0 42%; min-height:80px; overflow-y:auto; padding:10px 12px; font-size:13px; line-height:1.45; }
  .line { margin:0 0 8px 0; padding-bottom:7px; word-wrap:break-word;
          border-bottom:1px solid #161b22; }
  .line .hdr { font-size:12px; letter-spacing:.02em; margin-bottom:4px; opacity:.95; }
  .line .ts { color:#6e7681; font-variant-numeric:tabular-nums; }
  .line .who { font-weight:600; }
  .line .model { color:#7d8590; font-size:11px; padding:1px 5px; border:1px solid #30363d;
                 border-radius:4px; margin-left:4px; }
  .line .dur { color:#3fb950; font-size:11px; margin-left:4px; font-variant-numeric:tabular-nums; }
  .line .tok { color:#79c0ff; font-size:11px; margin-left:4px; font-variant-numeric:tabular-nums; }
  .line .trunc { background:#da3633; color:#fff; font-size:10px; font-weight:700; padding:1px 5px; border-radius:4px; margin-left:4px; }
  .line .body { font-size:13px; color:#c9d1d9; }
  .ts { color:#4d5560; }
  .who { font-weight:bold; }
  .msg { color:#c9d1d9; }
  #foot { padding:6px 14px; border-top:1px solid #21262d; color:#4d5560; font-size:12px; }
  #party { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); grid-template-rows:repeat(3, auto);
           gap:6px; padding:6px 0; background:#0f1216; border-top:2px solid #21262d; flex:0 0 auto;
           width:60%; max-width:100%; margin:0 auto; }
  .card { display:flex; gap:8px; align-items:center; background:#12151a;
          border:1px solid #21262d; border-radius:7px; padding:4px 7px; min-width:0; min-height:48px; }
  .card.empty { opacity:.35; }
  .card img { width:40px; height:40px; image-rendering:pixelated; flex:0 0 auto; }
  .card .ph { width:40px; height:40px; border-radius:6px; background:#1b2029;
              display:flex; align-items:center; justify-content:center;
              color:#57606a; font-size:9px; flex:0 0 auto; overflow:hidden; }
  .card .meta { min-width:0; flex:1; }
  .card .nm { font-weight:bold; color:#e6edf3; font-size:12px; white-space:nowrap;
              overflow:hidden; text-overflow:ellipsis; line-height:1.25; }
  .card .lv { color:#79c0ff; font-size:10px; line-height:1.25; }
  .bar { height:5px; background:#21262d; border-radius:4px; overflow:hidden; margin-top:3px; }
  .bar > i { display:block; height:100%; }
  .card .moves { color:#8b949e; font-size:9px; margin-top:2px; white-space:nowrap;
                 overflow:hidden; text-overflow:ellipsis; }
  #map { flex:1 1 auto; min-height:0; border-top:2px solid #21262d; background:#090e18;
         display:flex; align-items:center; justify-content:center; padding:6px; overflow:hidden; }
  #map img { width:100%; height:100%; object-fit:contain; image-rendering:pixelated; display:block; }
  ::-webkit-scrollbar { width:10px; }
  ::-webkit-scrollbar-thumb { background:#21262d; border-radius:5px; }
  #tkbar { position:fixed; top:6px; right:14px; z-index:50; display:flex; gap:8px;
           align-items:center; background:#12151a; border:1px solid #21262d;
           border-radius:6px; padding:4px 10px; font-size:13px; color:#c9d1d9; }
  .switch { position:relative; display:inline-block; width:44px; height:22px; }
  .switch input { opacity:0; width:0; height:0; }
  .slider { position:absolute; inset:0; background:#21262d; border-radius:22px;
            transition:background .15s; cursor:pointer; }
  .slider:before { content:""; position:absolute; height:16px; width:16px; left:3px; top:3px;
                   background:#8b949e; border-radius:50%; transition:transform .15s, background .15s; }
  .switch input:checked + .slider { background:#238636; }
  .switch input:checked + .slider:before { transform:translateX(22px); background:#e6edf3; }
  #tkbar.on { border-color:#238636; }
  #tklabel { font-weight:600; color:#8b949e; }
  #tkbar.on #tklabel { color:#3fb950; }
  #ctrlpad { display:none; padding:10px 14px; border-top:1px solid #21262d; background:#0f1216;
             gap:14px; align-items:center; justify-content:space-between; }
  #ctrlpad.on { display:flex; }
  .dpad { display:grid; grid-template-columns:repeat(3,34px); grid-template-rows:repeat(3,30px); gap:3px; }
  .dpad button, .abtn { background:#1b2029; color:#e6edf3; border:1px solid #30363d; border-radius:6px;
                         font-family:inherit; font-size:12px; font-weight:600; cursor:pointer; user-select:none; }
  .dpad button:active, .abtn:active { background:#238636; border-color:#3fb950; }
  .abbtns { display:flex; flex-direction:column; gap:6px; align-items:flex-end; }
  .abrow { display:flex; gap:8px; }
  .abtn { padding:6px 12px; }
  .keyhint { color:#7d8590; font-size:11px; }

  #stage { cursor: default; }
</style></head>
<body><div id="wrap">
  <div id="status"><b>connecting</b></div>
  <div id="body">
    <div id="left">
      <div id="stage"><img id="frame" alt="game" src="/frame.png"></div>
      <div id="party"></div>
    </div>
    <div id="side">
      <div id="chat"></div>
      <div id="map"><img id="minimap" alt="Current map" src="/minimap.svg"></div>
    </div>
  </div>
</div>
<script>
if (new URLSearchParams(location.search).get('kiosk') === '1') document.body.classList.add('kiosk');
let lastChatId = -1;
const chat = document.getElementById('chat');
const statusEl = document.getElementById('status');
const frameEl = document.getElementById('frame');
const partyEl = document.getElementById('party');
const stageEl = document.getElementById('stage');

function fitPartyWidth(){
  const r = stageEl.getBoundingClientRect();
  const w = Math.min(r.width, r.height * 1.5);
  partyEl.style.width = Math.max(0, Math.floor(w)) + 'px';
}
window.addEventListener('resize', fitPartyWidth);
fitPartyWidth();
requestAnimationFrame(fitPartyWidth);

function hpColor(p){ return p>50 ? '#3fb950' : (p>20 ? '#d29922' : '#f85149'); }
function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
let lastParty = '';

function renderParty(list){
  const sig = JSON.stringify(list);
  if (sig === lastParty) return;
  lastParty = sig;
  partyEl.innerHTML = '';
  for (let i = 0; i < 6; i++){
    const p = list[i];
    const card = document.createElement('div');
    card.className = 'card' + (p ? '' : ' empty');
    if (!p){
      card.innerHTML = '<div class="ph">—</div><div class="meta"><div class="nm">[ empty slot ]</div></div>';
    } else {
      const img = p.sprite
        ? '<img src="/sprite/' + p.species_id + '.png" alt="">'
        : '<div class="ph">' + esc(String(p.species).slice(0,8)) + '</div>';
      const bar = '<div class="bar"><i style="width:' + p.pct + '%;background:' + hpColor(p.pct) + '"></i></div>';
      card.innerHTML = img +
        '<div class="meta"><div class="nm">' + esc(p.name) + '</div>' +
        '<div class="lv">Lv.' + p.level + '   ' + p.hp + '/' + p.max_hp + '</div>' + bar +
        '<div class="moves">' + esc(p.moves || '') + '</div></div>';
    }
    partyEl.appendChild(card);
  }
  fitPartyWidth();
}

async function tickState() {
  try {
    const r = await fetch('/state.json?t=' + Date.now(), {cache:'no-store'});
    const d = await r.json();
    statusEl.innerHTML = d.status;
    renderParty(d.party || []);
    const chatList = d.chat || [];
    const maxId = chatList.length ? (chatList[chatList.length - 1].id ?? 0) : -1;
    if (maxId >= 0 && maxId < lastChatId) lastChatId = -1;
    const fresh = chatList.filter(c => (c.id ?? 0) > lastChatId);
    if (fresh.length) {
      for (const c of fresh) {
        const div = document.createElement('div');
        div.className = 'line';
        const head = '<span class="ts">' + c.t + '</span> ' +
          '<span class="who" style="color:' + c.color + '">' + c.who + '</span>' +
          (c.model ? '<span class="model">' + c.model + '</span>' : '') +
          (c.ms ? '<span class="dur">' + (c.ms / 1000).toFixed(1) + 's</span>' : '') +
          (c.tok ? '<span class="tok">' + c.tok + '</span>' : '') +
          (c.trunc ? '<span class="trunc">TRUNC</span>' : '');
        div.innerHTML = '<div class="hdr">' + head + '</div>' +
          '<div class="body">' + c.msg + '</div>';
        chat.appendChild(div);
        if ((c.id ?? 0) > lastChatId) lastChatId = c.id ?? 0;
      }
      while (chat.children.length > 200) chat.removeChild(chat.firstChild);
      chat.scrollTop = chat.scrollHeight;
    }
  } catch (e) {}
}
setInterval(tickState, 700);
tickState();
(function pumpFrame() {
  const im = new Image();
  im.onload = () => { frameEl.src = im.src; setTimeout(pumpFrame, 30); };
  im.onerror = () => setTimeout(pumpFrame, 300);
  im.src = '/frame.png?t=' + Date.now();
})();
const minimapEl = document.getElementById('minimap');
if (minimapEl) setInterval(() => { minimapEl.src = '/minimap.svg?t=' + Date.now(); }, 2500);
</script></body></html>"""
INSPECT_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeafGreen AI v10 — Observer, Field Notebook &amp; History</title>
<style>

  :root {
    --bg: #0b101b; --panel: #111827; --panel2: #0f172a; --border: #243045;
    --text: #e2e8f0; --muted: #94a3b8; --dim: #64748b;
    --accent: #38bdf8; --purple: #c084fc; --ok: #4ade80; --warn: #fbbf24; --err: #f87171; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header {
    position: sticky; top: 0; z-index: 20;
    background: rgba(11, 16, 27, 0.94); backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border); padding: 12px 18px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { margin: 0; font-size: 17px; color: var(--accent); letter-spacing: 0.01em; }
  .ro-pill {
    font-size: 11px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
    padding: 2px 8px; border-radius: 999px; background: #1e293b; color: #93c5fd; border: 1px solid #334155;
  }
  .status-bar { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--muted); }
  .stat-chip {
    background: var(--panel); border: 1px solid var(--border); border-radius: 6px;
    padding: 4px 9px; font-variant-numeric: tabular-nums; color: var(--text);
  }
  .stat-chip b { color: var(--accent); }
  .stat-chip.warn { border-color: #b45309; color: var(--warn); }
  .stat-chip.err { border-color: #b91c1c; color: var(--err); }
  .bdg { padding: 1px 7px; border-radius: 10px; font-size: 11px; font-weight: 700; }
  .bdg.on { background: #3a2f0b; color: #f2cc60; border: 1px solid #d29922; }
  .bdg.none { color: var(--dim); }

  .wrap { max-width: 1600px; margin: 0 auto; padding: 14px; display: flex; flex-direction: column; gap: 14px; }
  .top-grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1120px) { .top-grid { grid-template-columns: 1fr; } }
  .pair-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 900px) { .pair-grid { grid-template-columns: 1fr; } }
  .col { display: flex; flex-direction: column; gap: 14px; min-width: 0; }

  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; min-width: 0; }
  .card-hdr { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
  .card h2 { margin: 0; font-size: 14px; font-weight: 700; color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }
  .meta-pill { font-size: 11px; color: var(--muted); background: var(--panel2); border: 1px solid var(--border); border-radius: 999px; padding: 2px 9px; }

  .screen-wrap {
    background: #000; border-radius: 8px; padding: 6px; border: 1px solid #1f2937;
    display: flex; flex-direction: column; align-items: center;
  }
  #liveScreen { width: 100%; max-width: 480px; image-rendering: pixelated; border-radius: 4px; display: block; }
  .dlg-strip {
    width: 100%; margin-top: 8px; padding: 6px 10px; border-radius: 6px;
    background: var(--panel2); border: 1px solid var(--border); font-size: 12px; color: var(--muted);
    font-family: ui-monospace, monospace; min-height: 28px;
  }
  .dlg-strip b { color: var(--text); }

  .party-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
  @media (max-width: 640px) { .party-grid { grid-template-columns: 1fr; } }
  .pm-card {
    display: flex; gap: 9px; align-items: center; background: var(--panel2);
    border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px; min-width: 0;
  }
  .pm-card.empty { opacity: 0.4; justify-content: center; font-size: 12px; color: var(--dim); min-height: 62px; }
  .pm-card img { width: 52px; height: 52px; image-rendering: pixelated; flex: 0 0 auto; }
  .pm-meta { min-width: 0; flex: 1; }
  .pm-top { display: flex; justify-content: space-between; gap: 6px; font-size: 13px; font-weight: 700; }
  .pm-sub { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .pm-bar { height: 6px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 4px; }
  .pm-bar i { display: block; height: 100%; }
  .pm-moves { font-size: 11px; color: var(--dim); margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .goal-stack { display: flex; flex-direction: column; gap: 8px; }
  .goal-box {
    background: var(--panel2); border: 1px solid var(--border); border-left: 3px solid var(--accent);
    border-radius: 8px; padding: 10px 12px;
  }
  .goal-box.prep { border-left-color: var(--warn); }
  .goal-box.nav { border-left-color: var(--cyan); }
  .goal-lvl { font-size: 11px; font-weight: 700; color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }
  .goal-box.prep .goal-lvl { color: var(--warn); }
  .goal-obj { font-size: 14px; font-weight: 600; margin-top: 3px; color: var(--text); }
  .goal-meta { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .chk-list { margin: 8px 0 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 4px; }
  .chk-item { font-size: 12px; padding: 4px 8px; border-radius: 5px; background: #0b1220; border: 1px solid #1e293b; }
  .chk-item.done { color: #86efac; border-color: #166534; }
  .chk-item.next { color: #fde68a; border-color: #92400e; }
  .reasoning-box {
    margin-top: 10px; padding: 9px 11px; border-radius: 7px; background: var(--panel2);
    border: 1px solid var(--border); font-size: 12.5px; line-height: 1.5; color: #cbd5e1;
  }
  .reasoning-box .lbl { font-size: 11px; font-weight: 700; color: var(--purple); text-transform: uppercase; margin-bottom: 3px; }

  .sub-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
  @media (max-width: 720px) { .sub-grid { grid-template-columns: 1fr; } }
  .mini-box {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-size: 12px;
  }
  .mini-box h3 { margin: 0 0 6px; font-size: 12px; color: var(--cyan); text-transform: uppercase; letter-spacing: 0.04em; }
  .kv { margin: 3px 0; color: var(--muted); line-height: 1.4; }
  .kv b { color: var(--text); }

  .notes-list { display: flex; flex-direction: column; gap: 8px; }
  .note-card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px;
    display: flex; flex-direction: column; gap: 4px;
  }
  .note-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .note-left { display: flex; align-items: center; gap: 6px; }
  .note-id { font-family: ui-monospace, monospace; font-size: 11px; color: var(--dim); background: #0b1220; padding: 1px 6px; border-radius: 4px; border: 1px solid #1e293b; }
  .cat-pill { font-size: 10.5px; font-weight: 700; text-transform: uppercase; padding: 1px 7px; border-radius: 999px; }
  .cat-discovery { background: #083344; color: #67e8f9; border: 1px solid #0e7490; }
  .cat-clue { background: #3b0764; color: #e9d5ff; border: 1px solid #7e22ce; }
  .cat-todo { background: #422006; color: #fde68a; border: 1px solid #b45309; }
  .cat-reminder { background: #1e3a8a; color: #bfdbfe; border: 1px solid #2563eb; }
  .cat-obstacle { background: #450a0a; color: #fecaca; border: 1px solid #dc2626; }
  .cat-team { background: #052e16; color: #bbf7d0; border: 1px solid #16a34a; }
  .note-loc { font-size: 11px; color: var(--dim); }
  .note-ts { font-variant-numeric: tabular-nums; color: var(--muted); white-space: nowrap; }
  .note-txt { font-size: 13.5px; color: var(--text); line-height: 1.4; }
  .clues-box { margin-top: 12px; border-top: 1px solid var(--border); padding-top: 10px; }
  .clues-box h3 { margin: 0 0 6px; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .clue-row { font-size: 12px; color: #cbd5e1; padding: 4px 8px; background: var(--panel2); border-radius: 6px; margin-bottom: 5px; border: 1px solid #1e293b; }
  .clue-row span { color: var(--cyan); font-weight: 600; margin-right: 6px; }

  .atlas-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 8px; }
  .map-card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; font-size: 12px;
  }
  .map-card.cur { border-color: var(--ok); box-shadow: 0 0 0 1px rgba(74, 222, 128, 0.25); }
  .map-hdr { display: flex; justify-content: space-between; gap: 6px; align-items: center; }
  .map-name { font-weight: 700; color: var(--text); word-break: break-word; }
  .map-card.cur .map-name { color: #86efac; }
  .exp-tag { font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px; white-space: nowrap; }
  .exp-done { background: #052e16; color: #86efac; border: 1px solid #166534; }
  .exp-open { background: #422006; color: #fde68a; border: 1px solid #b45309; }
  .exp-bar { height: 5px; background: #1e293b; border-radius: 4px; overflow: hidden; margin: 6px 0 4px; }
  .exp-bar i { display: block; height: 100%; background: var(--accent); }
  .map-sub { font-size: 11px; color: var(--muted); line-height: 1.4; }

  .trainer-list { display: flex; flex-direction: column; gap: 8px; }
  .tr-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px; }
  .tr-hdr { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-weight: 700; }
  .tr-win { color: var(--ok); }
  .tr-loss { color: var(--err); }

  .hist-toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
  .fbtn {
    background: var(--panel2); color: var(--muted); border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .fbtn.active { background: var(--accent); color: #0b101b; border-color: var(--accent); }
  .search-inp {
    flex: 1; min-width: 200px; background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 13px;
  }
  .hist-box {
    background: #080d17; border: 1px solid var(--border); border-radius: 8px;
    max-height: 520px; overflow-y: auto; padding: 8px 12px;
    font-family: "DejaVu Sans Mono", ui-monospace, monospace; font-size: 12.5px; line-height: 1.5;
  }
  .hrow { padding: 8px 0; border-bottom: 1px solid #162033; }
  .hrow:last-child { border-bottom: 0; }
  .hrow-hdr { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 11.5px; margin-bottom: 3px; }
  .hts { color: var(--dim); font-variant-numeric: tabular-nums; }
  .hstep { color: #93c5fd; font-weight: 600; }
  .hmap { color: #64748b; }
  .hwho { font-weight: 700; }
  .hmodel { color: var(--dim); font-size: 10.5px; padding: 0 5px; border: 1px solid #243045; border-radius: 4px; }
  .hdur { color: var(--ok); font-size: 11px; }
  .htok { color: var(--accent); font-size: 11px; }
  .htrunc { background: #dc2626; color: #fff; font-size: 10px; font-weight: 700; padding: 0 5px; border-radius: 4px; }
  .hsum { color: var(--text); font-weight: 600; word-break: break-word; }
  .hdet { color: #94a3b8; margin-top: 2px; word-break: break-word; }

  .tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
  .tbtn {
    background: var(--panel2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .tbtn.active { background: var(--accent); color: #0b101b; border-color: var(--accent); }
  pre {
    background: #080d17; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; font-size: 12px; overflow: auto; max-height: 400px; margin: 0;
    white-space: pre-wrap; word-break: break-word; color: #cbd5e1;
  }
  .empty-msg { font-size: 12.5px; color: var(--dim); font-style: italic; padding: 6px 2px; }
  .mm-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
  .mm-tabs { display: flex; gap: 6px; }
  .mm-stage {
    position: relative; background: #090e18; border: 1px solid var(--border); border-radius: 8px;
    padding: 6px; display: flex; justify-content: center; align-items: center; overflow: hidden;
  }
  #minimapImg { width: 100%; max-width: 440px; height: auto; image-rendering: pixelated; border-radius: 4px; display: block; cursor: crosshair; }
  #mmTip {
    position: absolute; bottom: 8px; left: 8px; right: 8px; pointer-events: none;
    background: rgba(11, 16, 27, 0.9); border: 1px solid var(--border); border-radius: 6px;
    padding: 4px 8px; font-size: 11.5px; color: var(--text); text-align: center;
    opacity: 0; transition: opacity 0.12s;
  }
  #mmTip.on { opacity: 1; }
  .mm-legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; font-size: 11px; color: var(--muted); }
  .mm-leg { display: inline-flex; align-items: center; gap: 5px; }
  .mm-sw { width: 10px; height: 10px; border-radius: 2px; display: inline-block; border: 1px solid rgba(255,255,255,0.18); }

</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Pokemon LeafGreen AI <span id="verTitle">v10</span> — Observer &amp; Field Notebook</h1>
    <span class="ro-pill">Read-Only Inspector</span>
    <span class="ro-pill" id="verPill">v10</span>
  </div>
  <div class="status-bar" id="statusBar">
    <span class="stat-chip">Connecting...</span>
  </div>
</header>

<div class="wrap">
  <div class="top-grid">
    <!-- Left Column: Live Game & Party -->
    <div class="col">
      <div class="card">
        <div class="card-hdr">
          <h2>Live Game &amp; Party</h2>
          <span class="meta-pill" id="screenMeta">screen: --</span>
        </div>
        <div class="screen-wrap">
          <img id="liveScreen" src="/api/screen.png" alt="Live GBA Screen">
          <div class="dlg-strip" id="dialogueStrip">No active dialogue box.</div>
        </div>
        <div class="party-grid" id="partyGrid"></div>
      </div>
    </div>

    <!-- Right Column: Map & Exploration Atlas -->
    <div class="col">
      <div class="card">
        <div class="card-hdr">
          <h2>Kanto Exploration Minimap</h2>
          <span class="meta-pill" id="mmMeta">0 / 425 maps</span>
        </div>
        <div class="mm-toolbar">
          <div class="mm-tabs">
            <button class="tbtn active" id="mmBtnCur" onclick="setMinimapMode('current', this)">Current Map</button>
            <button class="tbtn" id="mmBtnAtlas" onclick="setMinimapMode('atlas', this)">World Atlas</button>
          </div>
          <span class="meta-pill" id="mmSubMeta">--</span>
        </div>
        <div class="mm-stage">
          <img id="minimapImg" src="/api/minimap.svg?mode=current" alt="Map">
          <div id="mmTip"></div>
        </div>
        <div class="mm-legend">
          <span class="mm-leg"><i class="mm-sw" style="background:#243140"></i>Walkable floor</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#0b0d10"></i>Wall</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#16a34a"></i>Tall grass</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#c084fc"></i>Warps</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#f85149"></i>Bot</span>
        </div>
      </div>
    </div>
  </div>

  <!-- Side-by-Side: Active Goals & Strategy and Task Attempts -->
  <div class="pair-grid">
    <div class="card">
      <div class="card-hdr">
        <h2>Active Goals &amp; Strategy</h2>
        <span class="meta-pill" id="goalMeta">--</span>
      </div>
      <div class="goal-stack" id="goalStack"></div>
      <div class="reasoning-box" id="reasoningBox"></div>
      <div class="sub-grid">
        <div class="mini-box" id="battlePlanBox"></div>
        <div class="mini-box" id="rosterPlanBox"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <h2>Task Attempts &amp; Macro Tracker</h2>
        <span class="meta-pill" id="trainerMeta">0 tasks</span>
      </div>
      <div class="trainer-list" id="trainerList"></div>
    </div>
  </div>

  <!-- Full-Width Bot History -->
  <div class="card">
    <div class="card-hdr">
      <h2>Bot History &amp; Thought Timeline</h2>
      <span class="meta-pill" id="histCount">0 events</span>
    </div>
    <div class="hist-toolbar">
      <button class="fbtn active" onclick="setRoleFilter('all', this)">All</button>
      <button class="fbtn" onclick="setRoleFilter('commander', this)">Commander</button>
      <button class="fbtn" onclick="setRoleFilter('executor', this)">Executor</button>
      <button class="fbtn" onclick="setRoleFilter('battle', this)">Battle</button>
      <button class="fbtn" onclick="setRoleFilter('memory', this)">Notes / Memory</button>
      <button class="fbtn" onclick="setRoleFilter('recovery', this)">Recovery</button>
      <button class="fbtn" onclick="setRoleFilter('error', this)">Errors</button>
      <input class="search-inp" id="histSearch" type="search" placeholder="Filter history by text, map, task, or note..." oninput="renderHistory()">
      <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:5px;cursor:pointer;">
        <input type="checkbox" id="newestFirst" checked onchange="renderHistory()"> Newest first
      </label>
    </div>
    <div class="hist-box" id="histBox">Waiting for bot history...</div>
  </div>

  <!-- Side-by-Side: Field Notebook and World Atlas -->
  <div class="pair-grid">
    <div class="card">
      <div class="card-hdr">
        <h2>Field Notebook</h2>
        <span class="meta-pill" id="notesCap">0 / 8 lessons</span>
      </div>
      <div class="notes-list" id="notesList"></div>
      <div class="clues-box">
        <h3>Recent Runner Log</h3>
        <div id="cluesList"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <h2>Fog-of-War World Atlas</h2>
        <span class="meta-pill" id="atlasMeta">0 maps</span>
      </div>
      <div class="atlas-grid" id="atlasGrid"></div>
    </div>
  </div>

  <!-- Tabbed Raw JSON + Log Inspector -->
  <div class="card">
    <div class="card-hdr">
      <h2>Raw State &amp; JSON Inspector</h2>
      <span class="meta-pill">Read-Only</span>
    </div>
    <div class="tabs">
      <button class="tbtn active" onclick="showTab('view', this)">Live view.json</button>
      <button class="tbtn" onclick="showTab('plan', this)">Plan &amp; Memory</button>
      <button class="tbtn" onclick="showTab('ledger', this)">Ledger</button>
      <button class="tbtn" onclick="showTab('log', this)">Runner Log</button>
      <button class="tbtn" onclick="showTab('state', this)">Inspection Payload</button>
    </div>
    <pre id="jsonView">Loading...</pre>
  </div>
</div>

<script>
let stateData = null;
let roleFilter = 'all';
let currentTab = 'view';
let minimapMode = 'current';
let lastMinimapTick = 0;
let speciesNames = {};

function setMinimapMode(mode, btn) {
  minimapMode = mode;
  document.querySelectorAll('.mm-tabs .tbtn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  refreshMinimap(true);
}
function refreshMinimap(force) {
  const now = Date.now();
  if (!force && now - lastMinimapTick < 1400) return;
  lastMinimapTick = now;
  const img = document.getElementById('minimapImg');
  if (img) img.src = '/api/minimap.svg?mode=' + minimapMode + '&t=' + now;
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}
function fmtTs(epoch) {
  const n = Number(epoch);
  if (!n) return '';
  const d = new Date(n * 1000);
  if (isNaN(d.getTime())) return '';
  const p = v => String(v).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
function hpColor(p) { return p > 50 ? '#4ade80' : (p > 20 ? '#fbbf24' : '#f87171'); }
function setRoleFilter(f, btn) {
  roleFilter = f;
  document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderHistory();
}
function showTab(tab, btn) {
  currentTab = tab;
  document.querySelectorAll('.tabs .tbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderTab();
}
async function renderTab() {
  const view = document.getElementById('jsonView');
  try {
    if (currentTab === 'state') { view.textContent = JSON.stringify(stateData, null, 1); return; }
    const f = {view: 'view.json', plan: 'v10_plan.json', ledger: 'v10_ledger.json', log: 'v10.log'}[currentTab] || 'view.json';
    const r = await fetch('/api/raw?file=' + encodeURIComponent(f) + '&t=' + Date.now(), {cache: 'no-store'});
    const txt = await r.text();
    if (!r.ok) { view.textContent = 'unavailable: ' + txt; return; }
    try { view.textContent = JSON.stringify(JSON.parse(txt), null, 1); } catch (e) { view.textContent = txt; }
  } catch (e) { view.textContent = 'unavailable: ' + e; }
}

function renderStatus() {
  const v = stateData || {};
  const c = v.commander || {};
  const badges = v.badges || [];
  const pills = badges.length
    ? badges.map(b => `<span class="bdg on">${esc(b)}</span>`).join(' ')
    : '<span class="bdg none">None</span>';
  const at = v.atlas || {};
  const dex = v.dex || {};
  const llmStr = c.model
    ? `${esc(c.model)} · ${Number(c.latency_ms || 0)}ms${c.goal_focus ? ' · goal ' + esc(c.goal_focus) : ''}`
    : 'local model';
  document.getElementById('statusBar').innerHTML = `
    <span class="stat-chip">Version <b>v10</b></span>
    <span class="stat-chip"><b>${esc(v.map || 'Boot')}</b> (${v.x ?? 0},${v.y ?? 0})</span>
    <span class="stat-chip">Step <b>#${v.step || 0}</b></span>
    <span class="stat-chip">$${Number(v.money || 0).toLocaleString()}</span>
    <span class="stat-chip">Badges (${badges.length}/8): ${pills}</span>
    <span class="stat-chip">Maps: <b>${(at.visited_maps || []).length}</b>/${at.total_maps || 425}</span>
    <span class="stat-chip">Dex: <b>${dex.owned || 0}</b>/${dex.obtainable || 0}</span>
    <span class="stat-chip">${llmStr}</span>
  `;
  document.getElementById('screenMeta').textContent =
    `${v.ui || 'BOOT'}${v.in_battle ? ' (BATTLE)' : ''} · step #${v.step || 0}`;
  const dlg = v.dialogue || '';
  document.getElementById('dialogueStrip').innerHTML = dlg
    ? `<b>Dialogue:</b> ${esc(dlg)}`
    : 'No active dialogue box.';
}

function renderParty() {
  const party = stateData?.party_detail || stateData?.party || [];
  const el = document.getElementById('partyGrid');
  let html = '';
  for (let i = 0; i < 6; i++) {
    const p = party[i];
    if (!p) {
      html += `<div class="pm-card empty">[ empty slot ${i + 1} ]</div>`;
    } else {
      const pct = Math.max(0, Math.min(100, Number(p.hp_pct ?? (p.max_hp ? Math.round(100 * p.hp / p.max_hp) : 0))));
      const nk = String(p.nickname || '').trim();
      const nm = nk && nk !== p.species ? `${nk}(${p.species})` : p.species;
      const st = p.status && p.status !== 'OK' ? ` [${p.status}]` : '';
      const img = p.species_id ? `<img src="/sprite/${p.species_id}.png" alt="">` : '';
      const moves = (p.moves || []).filter(x => x && x !== '-').join(' · ');
      html += `
        <div class="pm-card">
          ${img}
          <div class="pm-meta">
            <div class="pm-top"><span>${esc(nm)}</span><span style="color:var(--accent)">Lv.${p.level}</span></div>
            <div class="pm-sub">${p.hp}/${p.max_hp} HP${esc(st)}</div>
            <div class="pm-bar"><i style="width:${pct}%;background:${hpColor(pct)}"></i></div>
            <div class="pm-moves" title="${esc(moves)}">${esc(moves || '--')}</div>
          </div>
        </div>
      `;
    }
  }
  el.innerHTML = html;
}

function renderGoalsAndStrategy() {
  const v = stateData || {};
  const plan = v.plan || {};
  const c = v.commander || {};
  const goals = v.goals || {};
  const gids = Object.keys(goals);
  const gsEl = document.getElementById('goalStack');
  document.getElementById('goalMeta').textContent = `${gids.length} goals · active goal ${plan.goal_focus || '--'}`;
  let html = '';
  if (plan.goal_focus) {
    html += `<div class="goal-box prep">
      <div class="goal-lvl">ACTIVE GOAL · plan v${plan.plan_version || 0}</div>
      <div class="goal-obj">${esc(plan.goal_focus)}</div>
      <div class="goal-meta">updated step #${plan.updated_step || 0}${plan.goal_focus_age_seconds != null ? ` · active ${Math.floor((plan.goal_focus_age_seconds || 0) / 60)}m / ${Math.round((plan.goal_focus_max_seconds || 1800) / 60)}m${plan.goal_rotation_due ? " · rotating now" : ""}` : ""}</div></div>`;
  }
  for (const gid of gids) {
    const g = goals[gid] || {};
    const rem = g.remaining || [];
    html += `<div class="goal-box ${g.done ? 'prep' : ''}">
      <div class="goal-lvl">${esc(gid)} · ${g.done ? 'DONE' : 'in progress'}</div>
      <div class="goal-obj">${esc(g.progress || (g.done ? 'complete' : ''))}</div>
      ${rem.length ? `<ul class="chk-list">${rem.map(it => `<li class="chk-item"><b>[TODO]</b> ${esc(it)}</li>`).join('')}</ul>` : ''}
    </div>`;
  }
  if (!html) html = '<div class="empty-msg">Waiting for goals...</div>';
  gsEl.innerHTML = html;

  const rEl = document.getElementById('reasoningBox');
  rEl.innerHTML = `
    <div class="lbl">Commander Reasoning &amp; Team Assessment (local model)</div>
    <div><b>Order:</b> ${esc(c.order || c.chosen_label || '--')}${c.held ? ' <span style="color:#fbbf24">[HELD]</span>' : ''}</div>
    <div style="margin-top:6px"><b>Why:</b> ${esc(c.why || '--')}</div>
    <div style="margin-top:6px;color:#fde68a"><b>Team:</b> ${esc(c.team || '--')}</div>
    ${c.loss_review ? `<div style="margin-top:6px;color:#fca5a5"><b>Loss review:</b> ${esc(c.loss_review)}</div>` : ''}
    ${c.error ? `<div style="margin-top:6px;color:#fca5a5"><b>Error:</b> ${esc(c.error)}</div>` : ''}
    <div style="margin-top:6px;color:var(--muted);font-size:11.5px">${esc(c.model || '')} ${c.latency_ms ? '· ' + c.latency_ms + 'ms' : ''} · step #${c.step || 0} · ctx rev ${c.context_version ?? '--'} · patch ${c.patch_applied ? 'applied' : 'none'}${c.patch_errors && c.patch_errors.length ? ' · rejected: ' + esc(c.patch_errors.join('; ')) : ''}</div>
  `;

  const bpEl = document.getElementById('battlePlanBox');
  const b = v.battle || {};
  if (!b || !(b.enemies && b.enemies.length)) {
    bpEl.innerHTML = `<h3>Battle</h3><div class="empty-msg">Not in battle.</div>
      <div class="kv"><b>Task:</b> ${esc(v.task || '--')}</div>
      <div class="kv"><b>Last action:</b> ${esc(v.detail || '--')}</div>`;
  } else {
    bpEl.innerHTML = `<h3>Battle (${esc(b.type || 'BATTLE')})</h3>` +
      (b.enemies || []).map(e => `<div class="kv"><b>${esc(e.species)}</b> Lv.${e.level} · HP ${e.hp_pct}%</div>`).join('') +
      (b.own || []).map(o => `<div class="kv">Slot ${o.slot}: ${esc(o.species)} ${o.hp}/${o.max_hp}</div>`).join('');
  }

  const tp = plan.team_plan || {};
  const rpEl = document.getElementById('rosterPlanBox');
  if (!tp.summary && !(tp.targets || []).length) {
    rpEl.innerHTML = '<h3>Roster Plan</h3><div class="empty-msg">No team plan yet.</div>';
  } else {
    const tg = (tp.targets || []).map(t => `${speciesNames[t.species_id] || ('#' + t.species_id)}${t.role ? ' (' + t.role + ')' : ''}`).join(', ');
    rpEl.innerHTML = `<h3>Roster Plan</h3>
      <div class="kv"><b>Lead:</b> Slot ${tp.lead_slot ?? 0}</div>
      <div class="kv"><b>Summary:</b> ${esc(tp.summary || '--')}</div>
      <div class="kv"><b>Targets:</b> ${esc(tg || 'None yet')}</div>`;
  }
}

function renderFieldNotebook() {
  const plan = stateData?.plan || {};
  const lessons = plan.lessons || [];
  document.getElementById('notesCap').textContent = `${lessons.length} / 8 lessons`;
  const el = document.getElementById('notesList');
  if (!lessons.length) {
    el.innerHTML = '<div class="empty-msg">No lessons yet — the commander writes lessons with evidence when it learns something.</div>';
  } else {
    el.innerHTML = lessons.slice().reverse().map(n => {
      const bind = n.bind_kind ? ` · bind ${esc(n.bind_kind)}=${esc(n.bind_value)}` : '';
      return `
        <div class="note-card">
          <div class="note-top">
            <div class="note-left">
              <span class="note-id">#${n.id}</span>
              <span class="cat-pill cat-team">lesson</span>
            </div>
            <span class="note-loc"><span class="note-ts">evidence #${n.evidence_step}</span>${bind}${n.expires_step ? ` · expires #${n.expires_step}` : ''}</span>
          </div>
          <div class="note-txt">${esc(n.text)}</div>
        </div>
      `;
    }).join('');
  }
  const clues = (stateData?.log_tail || []).slice(-26).reverse();
  const cEl = document.getElementById('cluesList');
  if (!clues.length) {
    cEl.innerHTML = '<div class="empty-msg">No runner log yet.</div>';
  } else {
    cEl.innerHTML = clues.map(c => `<div class="clue-row"><span>log</span>${esc(c)}</div>`).join('');
  }
}

function renderAtlas() {
  const v = stateData || {};
  const curMap = v.map || '';
  const visited = ((v.atlas || {}).visited_maps || []);
  const total = ((v.atlas || {}).total_maps || 425);
  document.getElementById('atlasMeta').textContent = `${visited.length} / ${total} maps visited`;
  const el = document.getElementById('atlasGrid');
  if (!visited.length) {
    el.innerHTML = '<div class="empty-msg">No overworld maps discovered yet.</div>';
    return;
  }
  const ordered = visited.slice().sort((a, b) => (b === curMap ? 1 : 0) - (a === curMap ? 1 : 0));
  el.innerHTML = ordered.map(m => {
    const isCur = m === curMap;
    return `
      <div class="map-card ${isCur ? 'cur' : ''}">
        <div class="map-hdr"><span class="map-name">${esc(m)}</span><span class="exp-tag exp-done">${isCur ? 'CURRENT' : 'VISITED'}</span></div>
        <div class="map-sub">${isCur ? `(${v.x ?? 0},${v.y ?? 0}) · step #${v.step || 0}` : 'visited'}</div>
      </div>
    `;
  }).join('');
}

function renderTrainers() {
  const macro = (stateData?.plan || {}).macro || {};
  const entries = Object.entries(macro);
  const gated = entries.filter(([k, m]) => m && (m.retry_after_step || 0) > (stateData?.step || 0)).length;
  document.getElementById('trainerMeta').textContent = `${entries.length} tracked · ${gated} gated`;
  const el = document.getElementById('trainerList');
  if (!entries.length) {
    el.innerHTML = '<div class="empty-msg">No task attempts tracked yet.</div>';
    return;
  }
  el.innerHTML = entries.slice().sort((a, b) => (b[1].last_step || 0) - (a[1].last_step || 0)).slice(0, 10).map(([key, m]) => {
    const outcome = String(m.outcome || (m.no_progress ? 'no progress' : 'running'));
    const ocls = /fail|stuck|repeat|loop|error/i.test(outcome) ? 'tr-loss' : (outcome === 'ok' ? 'tr-win' : '');
    const retry = (m.retry_after_step || 0) > (stateData?.step || 0) ? ` · gated until #${m.retry_after_step}` : '';
    return `
      <div class="tr-card">
        <div class="tr-hdr">
          <span>${esc(key)}</span>
          <span class="${ocls}">${esc(outcome)} · #${m.attempts || 0}</span>
        </div>
        <div class="kv">no-progress ${m.no_progress || 0} · last step #${m.last_step || 0}${retry}</div>
        ${m.reason ? `<div class="kv">${esc(String(m.reason).slice(0, 140))}</div>` : ''}
      </div>
    `;
  }).join('');
}

function historyRows() {
  const raw = (stateData?.history || []).slice();
  const colors = {commander: '#d2a8ff', executor: '#79c0ff', battle: '#f0883e', memory: '#3fb950', recovery: '#fbbf24', error: '#f85149'};
  return raw.map(r => {
    const ev = String(r.event || 'event');
    let role = 'memory';
    if (ev === 'commander_decision') role = 'commander';
    else if (ev.startsWith('battle')) role = 'battle';
    else if (ev === 'task_start' || ev === 'task_end') role = 'executor';
    else if (/paused|escape|stall|rearm|loop/.test(ev)) role = 'recovery';
    else if (r.ok === false) role = 'error';
    const summary = ev === 'commander_decision'
      ? ('chose ' + (r.order || '') + (r.held ? ' [HELD]' : '') + (r.why ? ' — ' + r.why : ''))
      : (ev + (r.task ? ' · ' + r.task : ''));
    const detail = [r.detail, r.reason, r.outcome, r.ok === false ? 'FAILED' : ''].filter(Boolean).join(' ');
    return {t: r.ts ? fmtTs(r.ts).slice(11) : '', step: r.step || 0, map: r.map || '', who: role,
            color: colors[role] || '#8b949e', model: '', ms: null, tok: '', trunc: false,
            summary, detail, role};
  });
}

function matchesFilter(row, query) {
  if (roleFilter !== 'all') {
    const r = (row.role || '').toLowerCase();
    if (r !== roleFilter) return false;
  }
  if (query) {
    const hay = `${row.map || ''} ${row.who || ''} ${row.summary || ''} ${row.detail || ''}`.toLowerCase();
    if (!hay.includes(query)) return false;
  }
  return true;
}

function renderHistory() {
  const all = historyRows();
  const q = (document.getElementById('histSearch')?.value || '').trim().toLowerCase();
  const newest = document.getElementById('newestFirst')?.checked ?? true;
  const filtered = all.filter(r => matchesFilter(r, q));
  document.getElementById('histCount').textContent = `Showing ${filtered.length} of ${all.length} events`;
  const box = document.getElementById('histBox');
  if (!filtered.length) {
    box.innerHTML = '<div class="empty-msg">No matching history events.</div>';
    return;
  }
  const rows = newest ? filtered.slice().reverse() : filtered;
  box.innerHTML = rows.map(c => `
    <div class="hrow">
      <div class="hrow-hdr">
        ${c.t ? `<span class="hts">${esc(c.t)}</span>` : ''}
        ${c.step ? `<span class="hstep">#${c.step}</span>` : ''}
        ${c.map ? `<span class="hmap">[${esc(c.map)}]</span>` : ''}
        <span class="hwho" style="color:${esc(c.color)}">${esc(c.who)}</span>
      </div>
      <div class="hsum">${esc(c.summary)}</div>
      ${c.detail ? `<div class="hdet">${esc(c.detail)}</div>` : ''}
    </div>
  `).join('');
}

async function fetchState() {
  try {
    const r = await fetch('/api/state?t=' + Date.now(), {cache: 'no-store'});
    const d = await r.json();
    stateData = d.view || {};
    stateData.log_tail = d.log_tail || [];
    speciesNames = d.species_names || {};
    renderStatus();
    renderParty();
    renderGoalsAndStrategy();
    renderFieldNotebook();
    renderAtlas();
    renderTrainers();
    renderHistory();
    document.getElementById('mmMeta').textContent =
      `${((stateData.atlas || {}).visited_maps || []).length} / ${(stateData.atlas || {}).total_maps || 425} maps visited`;
    document.getElementById('mmSubMeta').textContent =
      `${stateData.map || '--'} (${stateData.x ?? 0},${stateData.y ?? 0})`;
    refreshMinimap(false);
  } catch (e) { console.error(e); }
}
fetchState();
setInterval(fetchState, 1200);
setInterval(() => { if (currentTab === 'view' || currentTab === 'log') renderTab(); }, 3000);
(function pumpScreen() {
  const im = new Image();
  im.onload = () => {
    const el = document.getElementById('liveScreen');
    if (el) el.src = im.src;
    setTimeout(pumpScreen, 80);
  };
  im.onerror = () => setTimeout(pumpScreen, 500);
  im.src = '/api/screen.png?t=' + Date.now();
})();
</script>
</body></html>"""


class ViewerCore:
    """Reads the state files written by run_v10.py; serves both monitor payloads."""

    def __init__(self, state_dir: Path, log_path: Optional[Path] = None,
                 sprite_dirs: Optional[List[Path]] = None) -> None:
        self.state_dir = Path(state_dir)
        self.log_path = Path(log_path) if log_path else self.state_dir / "v10.log"
        dirs = sprite_dirs or [
            self.state_dir / "sprites",
            Path("/home/freegeek/pokemon-leafgreen-ai-v8/assets/sprites"),
            Path.home() / "pokemon-leafgreen-ai-v8" / "assets" / "sprites",
        ]
        self.sprite_dirs = [Path(d) for d in dirs]
        self.world = None
        try:
            from src.v10.world import World
            self.world = World.load()
        except Exception:
            self.world = None
        self._lock = threading.Lock()
        self._mm_cache: Dict[str, Any] = {}
        self._species_names: Dict[int, str] = {}
        if self.world is not None:
            try:
                for k, v in dict(getattr(self.world, "species_constants", {}) or {}).items():
                    nm = str(k)
                    if nm.startswith("SPECIES_"):
                        nm = nm[8:]
                    self._species_names[int(v)] = nm
            except Exception:
                pass

    # ---- files -----------------------------------------------------------
    def read_view(self) -> Dict[str, Any]:
        try:
            return json.loads((self.state_dir / "view.json").read_text())
        except Exception:
            return {}

    def read_raw(self, name: str, max_bytes: int = 250000) -> str:
        allowed = {"view.json", "v10_plan.json", "v10_ledger.json", "v10.log", "v10_memory.json"}
        if name not in allowed:
            return "not allowed"
        p = self.state_dir / name
        try:
            with p.open("rb") as f:
                size = p.stat().st_size
                if size > max_bytes:
                    f.seek(size - max_bytes)
                return f.read().decode("utf-8", "replace")
        except Exception:
            return f"unavailable: {name} not found"

    def log_tail(self, lines: int = 120) -> List[str]:
        txt = self.read_raw("v10.log", max_bytes=180000)
        return txt.splitlines()[-lines:] if txt else []

    # ---- display monitor (/state.json) -----------------------------------
    def display_state(self) -> Dict[str, Any]:
        v = self.read_view()
        c = v.get("commander") or {}
        culprit = ""
        try:
            b = v.get("battle") or {}
            btype = str(b.get("type") or "BATTLE")
        except Exception:
            btype = "BATTLE"
        bits: List[str] = []
        bits.append(f"<b>{esc(v.get('map') or 'Boot')}</b> ({int(v.get('x', 0) or 0)},{int(v.get('y', 0) or 0)})")
        bits.append(f"${int(v.get('money', 0) or 0):,}")
        earned = list(v.get("badges") or [])
        bdgs = (" ".join(f'<span class="bdg on">{esc(b)}</span>' for b in earned)
                if earned else '<span class="bdg none">None</span>')
        bits.append(f'<span class="bdg-wrap">Badges ({len(earned)}/8): {bdgs}</span>')
        if v.get("in_battle"):
            bits.append(f"<b>BATTLE {esc(btype)}</b>")
        else:
            ui = str(v.get("ui") or "")
            bits.append("overworld" if ui == "OVERWORLD" else esc(ui.lower() or "intro"))
        bits.append(f"step {int(v.get('step', 0) or 0)}")
        if c.get("model"):
            bits.append(esc(c.get("model")))
        if c.get("goal_focus"):
            bits.append(f"goal {esc(c.get('goal_focus'))}")
        party_out: List[Dict[str, Any]] = []
        pdet = v.get("party_detail")
        if not pdet:
            pdet = [{"species": p.get("species", "?"), "level": p.get("level", 0), "hp": p.get("hp", 0),
                     "max_hp": p.get("max_hp", 1)} for p in (v.get("party") or [])]
        for p in pdet:
            mx = int(p.get("max_hp", 1) or 1)
            hp = int(p.get("hp", 0) or 0)
            pct = int(p.get("hp_pct")) if p.get("hp_pct") is not None else int(100 * hp / max(1, mx))
            species = str(p.get("species") or "?")
            nick = str(p.get("nickname") or "").strip()
            name = f"{nick}({species})" if nick and nick != species else species
            party_out.append({
                "name": name,
                "species": species,
                "species_id": int(p.get("species_id", 0) or 0),
                "level": int(p.get("level", 1) or 1),
                "hp": hp, "max_hp": mx, "pct": max(0, min(100, pct)),
                "moves": " ".join(m for m in (p.get("moves") or []) if m and m != "-"),
                "sprite": bool(p.get("species_id")),
            })
        chat_out: List[Dict[str, Any]] = []
        hist = list(v.get("commander_history") or [])
        for idx, h in enumerate(hist[-48:]):
            hstep = int(h.get("step", 0) or 0)
            cid = hstep * 100 + idx
            ts = float(h.get("ts") or 0)
            order = str(h.get("order") or "")
            why = str(h.get("why") or "")
            team = str(h.get("team") or "")
            loss = str(h.get("loss_review") or "")
            err = str(h.get("error") or "")
            held = bool(h.get("held"))
            if order:
                msg = ("HELD " if held else "chose ") + order
                if why:
                    msg += " — why: " + why
                if team:
                    msg += " | team: " + team
                if loss:
                    msg += " | loss review: " + loss
                if err:
                    msg += " | err: " + err
                if h.get("patch_errors"):
                    msg += " | patch rejected: " + "; ".join(str(x) for x in list(h.get("patch_errors"))[:2])
                who, color = "Commander", "#d2a8ff"
            else:
                msg = "waiting for decision: " + (err or "no proposal")
                who, color = "Commander", "#fbbf24"
            chat_out.append({
                "id": cid,
                "t": time.strftime("%M:%S", time.localtime(ts)) if ts else "--:--",
                "who": who, "color": color,
                "msg": esc(msg),
                "model": esc(h.get("model") or ""),
                "ms": int(h.get("latency_ms") or 0) or None,
                "tok": (f"plan v{int(h.get('plan_version') or 0)}" if h.get("plan_version") else ""),
                "trunc": False,
            })
        return {
            "boot_id": "",
            "status": "   |   ".join(bits),
            "objective": str(c.get("why") or ""),
            "chat": chat_out,
            "party": party_out,
            "takeover": False,
            "monitor": "",
        }

    # ---- inspection monitor (/api/state) ---------------------------------
    def inspect_state(self) -> Dict[str, Any]:
        v = self.read_view()
        plan = self.read_raw("v10_plan.json")
        try:
            plan_obj = json.loads(plan)
        except Exception:
            plan_obj = {}
        return {
            "view": v,
            "log_tail": self.log_tail(160),
            "species_names": {str(k): vv for k, vv in self._species_names.items()},
            "raw_sizes": {
                "view.json": self._size("view.json"),
                "v10_plan.json": self._size("v10_plan.json"),
                "v10_ledger.json": self._size("v10_ledger.json"),
                "v10.log": self._size("v10.log"),
            },
            "plan_version_file": int(plan_obj.get("plan_version", 0) or 0),
        }

    def _size(self, name: str) -> int:
        try:
            return int((self.state_dir / name).stat().st_size)
        except Exception:
            return 0

    # ---- svg minimap -----------------------------------------------------
    def minimap_svg(self, mode: str = "current") -> bytes:
        v = self.read_view()
        key = (mode, v.get("map"), v.get("x"), v.get("y"), int(v.get("step", 0) or 0) // 40,
               tuple((v.get("atlas") or {}).get("visited_maps") or []))
        with self._lock:
            hit = self._mm_cache.get(key)
        if hit is not None:
            return hit
        if mode == "atlas":
            svg = self._svg_atlas(v)
        else:
            svg = self._svg_current(v)
        data = svg.encode("utf-8")
        with self._lock:
            if len(self._mm_cache) > 32:
                self._mm_cache.clear()
            self._mm_cache[key] = data
        return data

    def _svg_current(self, v: Dict[str, Any]) -> str:
        name = str(v.get("map") or "")
        md = self.world.maps.get(name) if self.world is not None else None
        px, py = int(v.get("x", 0) or 0), int(v.get("y", 0) or 0)
        if md is None:
            return ('<svg xmlns="http://www.w3.org/2000/svg" width="480" height="240" viewBox="0 0 480 240">'
                    '<rect width="480" height="240" fill="#0b0d10"/>'
                    '<text x="16" y="40" fill="#d6dee6" font-family="monospace" font-size="14">no map data</text></svg>')
        W, H = int(md.width), int(md.height)
        coll = md.collision
        grass = set()
        try:
            gt = getattr(md, "grass_tiles", None)
            if gt:
                grass = {(int(a), int(b)) for a, b in gt}
        except Exception:
            grass = set()
        if not grass:
            try:
                tg = getattr(md, "tall_grass", None) or []
                for yy, row in enumerate(tg):
                    for xx, ch in enumerate(str(row)):
                        if ch == "1":
                            grass.add((xx, yy))
            except Exception:
                pass
        warps = set()
        try:
            for w in (getattr(md, "warps", []) or []):
                wx = int(getattr(w, "x", w.get("x") if isinstance(w, dict) else 0) or 0)
                wy = int(getattr(w, "y", w.get("y") if isinstance(w, dict) else 0) or 0)
                warps.add((wx, wy))
        except Exception:
            warps = set()
        scale = max(6, min(14, int(620 / max(1, max(W, H)))))
        pad = 6
        top = 20
        wpx, hpx = W * scale + pad * 2, H * scale + pad * 2 + top
        out: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{wpx}" height="{hpx}" viewBox="0 0 {wpx} {hpx}">',
            f'<rect width="{wpx}" height="{hpx}" fill="#0b0d10"/>',
            f'<text x="{pad}" y="14" fill="#d6dee6" font-family="monospace" font-size="12">{esc(name)} ({px},{py})</text>',
        ]
        for y in range(H):
            row = coll[y] if y < len(coll) else ""
            for x in range(W):
                wall = not (x < len(row) and row[x] == "0")
                fill = "#0b0d10" if wall else "#243140"
                if (x, y) in grass:
                    fill = "#16a34a"
                if (x, y) in warps:
                    fill = "#c084fc"
                if wall and (x, y) not in warps and (x, y) not in grass:
                    continue
                out.append(f'<rect x="{pad + x * scale}" y="{top + pad + y * scale}" width="{scale}" height="{scale}" fill="{fill}"/>')
        # player marker
        out.append(f'<rect x="{pad + px * scale - 1}" y="{top + pad + py * scale - 1}" width="{scale + 2}" height="{scale + 2}" '
                   f'fill="#f85149" stroke="#ffffff" stroke-width="1"/>')
        out.append("</svg>")
        return "".join(out)

    def _svg_atlas(self, v: Dict[str, Any]) -> str:
        at = v.get("atlas") or {}
        visited = list(at.get("visited_maps") or [])
        total = int(at.get("total_maps") or 425)
        tb = int(at.get("trainers_beaten") or 0)
        tm = int(at.get("major_trainers") or 15)
        dex = v.get("dex") or {}
        cur = str(v.get("map") or "")
        lines: List[str] = [
            f"WORLD ATLAS   visited {len(visited)} / {total} maps",
            f"major trainers beaten {tb} / {tm}   |   species owned {dex.get('owned', 0)} / {dex.get('obtainable', 0)}",
            "",
        ]
        names = sorted(visited, key=lambda m: (m != cur, m))
        row: List[str] = []
        for i, m in enumerate(names):
            tag = m + (" *" if m == cur else "")
            row.append(tag)
            if len(row) == 2 or i == len(names) - 1:
                lines.append("  ".join(f"{x:<28}" for x in row))
                row = []
        if not names:
            lines.append("no maps visited yet")
        hpx = max(180, 40 + 18 * len(lines))
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="620" height="{hpx}" viewBox="0 0 620 {hpx}">',
               f'<rect width="620" height="{hpx}" fill="#0b0d10"/>']
        for i, ln in enumerate(lines):
            fill = "#86efac" if i == 0 else ("#a9bad0" if i > 1 else "#fbbf24")
            out.append(f'<text x="12" y="{26 + i * 18}" fill="{fill}" font-family="monospace" font-size="12" xml:space="preserve">{esc(ln)}</text>')
        out.append("</svg>")
        return "".join(out)

    # ---- sprites ---------------------------------------------------------
    def sprite_bytes(self, sid: int) -> bytes:
        if not sid:
            return b""
        for d in self.sprite_dirs:
            p = d / f"{int(sid)}.png"
            try:
                if p.exists():
                    return p.read_bytes()
            except Exception:
                pass
        try:
            req = urllib.request.Request(SPRITE_URL.format(int(sid)), headers={"User-Agent": "leafgreen-ai"})
            with urllib.request.urlopen(req, timeout=8) as r:
                data = r.read()
            try:
                cache_dir = self.state_dir / "sprites"
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{int(sid)}.png").write_bytes(data)
            except Exception:
                pass
            return data
        except Exception:
            return b""


def make_handler(core: ViewerCore, page: str, kind: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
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

        def _json(self, obj: Any, code: int = 200):
            self._send(code, "application/json", json.dumps(obj).encode("utf-8"))

        def do_GET(self):
            u = urlparse(self.path)
            path = u.path
            qs = parse_qs(u.query)

            def q(name: str, default: str = "") -> str:
                v = qs.get(name) or []
                return v[0] if v else default

            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))
                return
            if path in ("/state.json", "/api/state"):
                if kind == "display":
                    self._json(core.display_state())
                else:
                    self._json(core.inspect_state())
                return
            if path in ("/frame.png", "/api/screen.png"):
                fp = core.state_dir / "frame.png"
                if fp.exists():
                    self._send(200, "image/png", fp.read_bytes())
                else:
                    self._send(404, "text/plain", b"no frame yet")
                return
            if path in ("/minimap.svg", "/api/minimap.svg"):
                self._send(200, "image/svg+xml; charset=utf-8", core.minimap_svg(q("mode", "current")))
                return
            if path.startswith("/sprite/") or path.startswith("/api/sprite/"):
                tail = path.rsplit("/", 1)[-1].replace(".png", "")
                try:
                    sid = int(tail)
                except Exception:
                    self._send(404, "text/plain", b"bad sprite id")
                    return
                data = core.sprite_bytes(sid)
                if data:
                    self._send(200, "image/png", data)
                else:
                    self._send(404, "text/plain", b"no sprite")
                return
            if path == "/api/raw":
                txt = core.read_raw(q("file", "view.json"))
                self._send(200, "text/plain; charset=utf-8", txt.encode("utf-8"))
                return
            if path == "/log":
                txt = core.read_raw("v10.log")
                self._send(200, "text/plain; charset=utf-8", txt.encode("utf-8"))
                return
            self._send(404, "text/plain", b"not found")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", type=Path, default=Path("state_v10"))
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--port", type=int, default=8790, help="display monitor port (v8 :8780 style)")
    ap.add_argument("--inspect-port", type=int, default=8791, help="inspection monitor port (v8 :8770 style)")
    ap.add_argument("--bind", default="0.0.0.0")
    args = ap.parse_args()
    core = ViewerCore(args.state_dir, args.log)
    display = ThreadingHTTPServer((args.bind, args.port), make_handler(core, DISPLAY_PAGE, "display"))
    print(f"[v10-viewer] display  http://{args.bind}:{args.port}/   state_dir={args.state_dir}", flush=True)
    inspect = None
    if args.inspect_port and args.inspect_port != args.port:
        inspect = ThreadingHTTPServer((args.bind, args.inspect_port), make_handler(core, INSPECT_PAGE, "inspect"))
        print(f"[v10-viewer] inspect  http://{args.bind}:{args.inspect_port}/", flush=True)
        threading.Thread(target=inspect.serve_forever, daemon=True).start()
    else:
        print("[v10-viewer] WARNING: --inspect-port equals --port; inspection monitor not started", flush=True)
    try:
        display.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

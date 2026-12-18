"""Original v1 Stream/Kiosk (:8780) and Flowchart/Control (:8770) Web GUIs wired onto v2 backend.

Preserves the exact v1 visual layout, CSS, sprites, badge chips, chat stream formatting,
takeover pad, monitor switcher, and Flowchart & JSON Inspector UI, while serving live data
from the v2 AgentEngine (GoalStack, RosterPlan, BattlePlan, WorldAtlas, CampaignMemory).
"""

from __future__ import annotations

import datetime
import io
import json
import os
import re
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

from .engine_v3 import AgentEngineV3 as AgentEngine, ChatLogEntry
from .config import APP_VERSION, ROOT_DIR
from .emulator import GBA_H, GBA_W, KEY_BITS
from .goal_stack import GoalItem

SPRITE_DIR = ROOT_DIR / "assets" / "sprites"
SPRITE_URL = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/{}.png"

ROLE_DISPLAY: Dict[str, Tuple[str, str, str]] = {
    "strategist": ("Strategist", "#c792ea", "PLAN"),
    "battle_tactician": ("Battle Plan", "#c792ea", "PLAN"),
    "battle_plan": ("Battle Plan", "#79c0ff", "ROUTE"),
    "executor": ("Executor", "#7ee787", "ACT"),
    "battle_exec": ("Executor", "#7ee787", "ACT"),
    "recovery": ("Guard", "#ffab70", "GUARD"),
    "goals": ("Route", "#79c0ff", "ROUTE"),
    "memory": ("Memory", "#56d4dd", "VIS"),
    "operator": ("Operator", "#ffd866", "HINT"),
    "system": ("System", "#8b949e", "SYS"),
    "error": ("Error", "#ff7b72", "ERR"),
}


_STREAM_THINKING_ROLES = ("strategist", "recovery", "battle_tactician", "executor")


def stream_thought_text(c: Any) -> str:
    """Thinking text for the :8780 chat feed, or '' when the entry is not model thinking.

    Only planner / recovery / battle-plan / LLM-executor reasoning is shown.  Presses,
    door crossings, notes, guards, errors and other events are filtered out.
    """
    role = getattr(c, "role", "")
    if role not in _STREAM_THINKING_ROLES:
        return ""
    thought = (getattr(c, "detail", "") or "").strip()
    if role in ("strategist", "recovery") and not thought:
        thought = (getattr(c, "summary", "") or "").strip()
    return thought


def _esc_html(s: Any) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def sprite_bytes(species_id: int) -> bytes:
    """Party sprite cached on disk under assets/sprites/<id>.png."""
    if not species_id:
        return b""
    p = SPRITE_DIR / f"{int(species_id)}.png"
    if p.exists():
        try:
            return p.read_bytes()
        except OSError:
            return b""
    try:
        req = urllib.request.Request(
            SPRITE_URL.format(int(species_id)), headers={"User-Agent": "leafgreen-ai"}
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            data = r.read()
        SPRITE_DIR.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return data
    except (urllib.error.URLError, OSError, TimeoutError):
        return b""


def list_monitors() -> List[Dict[str, Any]]:
    """Connected xrandr outputs for the monitor switcher."""
    try:
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        res = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, timeout=5, env=env)
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[1] != "connected":
            continue
        geo = next((p for p in parts if re.match(r"^\d+x\d+\+\d+\+\d+$", p)), "")
        if not geo:
            continue
        x, y = geo.split("+")[1:3]
        out.append({
            "name": parts[0],
            "primary": "primary" in parts,
            "geometry": geo,
            "size": geo.split("+")[0],
            "x": int(x),
            "y": int(y),
        })
    return out


# Exact original v1 :8780 Kiosk Stream HTML/CSS/JS
STREAM_PAGE = """<!doctype html>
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
</style></head>
<body><div id="wrap">
  <div id="status"><b>connecting</b></div>
  <div id="body">
    <div id="left">
      <div id="stage" tabindex="0" title="Click to focus / toggle manual control"><img id="frame" alt="game" src="/frame.png"></div>
      <div id="party"></div>
    </div>
    <div id="side">
      <div id="chat"></div>
      <div id="map"><img id="minimap" alt="Kanto map" src="/minimap.png"></div>
      <div id="ctrlpad">
        <div class="dpad">
          <div></div><button data-k="UP">▲</button><div></div>
          <button data-k="LEFT">◀</button><div></div><button data-k="RIGHT">▶</button>
          <div></div><button data-k="DOWN">▼</button><div></div>
        </div>
        <div class="abbtns">
          <div class="abrow">
            <button class="abtn" data-k="B">B (X)</button>
            <button class="abtn" data-k="A">A (Z)</button>
          </div>
          <div class="abrow">
            <button class="abtn" data-k="SELECT">SELECT</button>
            <button class="abtn" data-k="START">START</button>
          </div>
          <div class="keyhint">WASD/Arrows · Z=A · X=B · Enter=Start</div>
        </div>
      </div>
    </div>
  </div>
</div>
<div id="tkbar">
  <select id="mon" title="kiosk monitor"></select>
  <span id="tklabel">Takeover</span>
  <label class="switch" title="manual keyboard & button takeover">
    <input type="checkbox" id="tk">
    <span class="slider"></span>
  </label>
</div>
<script>
if (new URLSearchParams(location.search).get('kiosk') === '1') document.body.classList.add('kiosk');
let lastChat = 0, lastChatId = -1, lastBootId = '', lastParty = '';
const chat = document.getElementById('chat');
const statusEl = document.getElementById('status');
const frameEl = document.getElementById('frame');
const partyEl = document.getElementById('party');
const stageEl = document.getElementById('stage');

function fitPartyWidth(){
  const r = stageEl.getBoundingClientRect();
  // #frame uses object-fit:contain; match the drawn GBA screen (240x160) width.
  const w = Math.min(r.width, r.height * 1.5);
  partyEl.style.width = Math.max(0, Math.floor(w)) + 'px';
}
window.addEventListener('resize', fitPartyWidth);
fitPartyWidth();
requestAnimationFrame(fitPartyWidth);

function hpColor(p){ return p>50 ? '#3fb950' : (p>20 ? '#d29922' : '#f85149'); }

function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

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

const tk = document.getElementById('tk');
const tkbar = document.getElementById('tkbar');
const monSel = document.getElementById('mon');
let monLoaded = false;

async function loadMonitors(){
  try {
    const r = await fetch('/monitors', {cache:'no-store'});
    const list = await r.json();
    if (monLoaded || !list.length) return;
    monSel.innerHTML = '';
    for (const m of list){
      const o = document.createElement('option');
      o.value = m.name;
      o.textContent = m.name + ' ' + m.size + (m.primary ? ' *' : '');
      monSel.appendChild(o);
    }
    monLoaded = true;
  } catch(e){}
}
monSel.addEventListener('change', () => postJSON('/monitor', {name: monSel.value}));
loadMonitors();

const ctrlpad = document.getElementById('ctrlpad');
const tklabel = document.getElementById('tklabel');
function paintTk(){
  tkbar.classList.toggle('on', tk.checked);
  ctrlpad.classList.toggle('on', tk.checked);
  document.body.classList.toggle('tk-on', tk.checked);
  tklabel.textContent = tk.checked ? 'Takeover ON' : 'Takeover';
  if (tk.checked) stageEl.focus();
}
stageEl.addEventListener('click', () => {
  if (!tk.checked) {
    tk.checked = true;
    tkLockUntil = Date.now() + 2500;
    paintTk();
    postJSON('/takeover', {on: true});
  } else {
    stageEl.focus();
  }
});
for (const btn of document.querySelectorAll('#ctrlpad button[data-k]')){
  const k = btn.dataset.k;
  const down = e => { e.preventDefault(); if (tk.checked) postJSON('/key', {key:k, down:true}); };
  const up = e => { e.preventDefault(); if (tk.checked) postJSON('/key', {key:k, down:false}); };
  btn.addEventListener('pointerdown', down);
  btn.addEventListener('pointerup', up);
  btn.addEventListener('pointerleave', up);
  btn.addEventListener('pointercancel', up);
}
async function postJSON(url, obj){
  try { await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(obj)}); } catch(e){}
}
let tkLockUntil = 0;
tk.addEventListener('change', () => {
  tkLockUntil = Date.now() + 2500;
  tk.blur();
  paintTk();
  postJSON('/takeover', {on: tk.checked});
});
monSel.addEventListener('change', () => monSel.blur());

const KEYMAP = {w:'UP',W:'UP',ArrowUp:'UP', s:'DOWN',S:'DOWN',ArrowDown:'DOWN',
                a:'LEFT',A:'LEFT',ArrowLeft:'LEFT', d:'RIGHT',D:'RIGHT',ArrowRight:'RIGHT',
                z:'A',Z:'A', x:'B',X:'B', Enter:'START', Shift:'SELECT'};

window.addEventListener('keydown', e => {
  if (!tk.checked) return;
  const k = KEYMAP[e.key];
  if (k || e.key === ' ') {
    e.preventDefault();
    e.stopPropagation();
  }
  if (!k || e.repeat) return;
  postJSON('/key', {key:k, down:true});
}, {capture: true});
window.addEventListener('keyup', e => {
  if (!tk.checked) return;
  const k = KEYMAP[e.key];
  if (k || e.key === ' ') {
    e.preventDefault();
    e.stopPropagation();
  }
  if (!k) return;
  postJSON('/key', {key:k, down:false});
}, {capture: true});
window.addEventListener('blur', () => {
  if (!tk.checked) return;
  for (const k of new Set(Object.values(KEYMAP))) postJSON('/key', {key:k, down:false});
});
paintTk();

async function tickState() {
  try {
    const r = await fetch('/state.json', {cache:'no-store'});
    const d = await r.json();
    statusEl.innerHTML = d.status;
    renderParty(d.party || []);
    if (Date.now() > tkLockUntil && !!d.takeover !== tk.checked) { tk.checked = !!d.takeover; paintTk(); }
    if (d.monitor && monSel.value !== d.monitor) { monSel.value = d.monitor; }
    const chatList = d.chat || [];
    const maxId = chatList.length ? (chatList[chatList.length - 1].id ?? 0) : -1;
    if ((d.boot_id && lastBootId && d.boot_id !== lastBootId) || (maxId >= 0 && maxId < lastChatId)) {
      lastChatId = -1;
    }
    if (d.boot_id) lastBootId = d.boot_id;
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
// Preload each frame, then swap it in. On a slow link (tailnet/tunnel) a
// fixed-interval src swap cancels the in-flight request and the frame freezes.
(function pumpFrame() {
  const im = new Image();
  im.onload = () => { frameEl.src = im.src; setTimeout(pumpFrame, 30); };
  im.onerror = () => setTimeout(pumpFrame, 300);
  im.src = '/frame.png?t=' + Date.now();
})();
const minimapEl = document.getElementById('minimap');
if (minimapEl) setInterval(() => { minimapEl.src = '/minimap.png?t=' + Date.now(); }, 3000);
</script></body></html>
"""


# Purpose-built Read-Only Observer, Field Notebook & History GUI on :8770 (zero model instructions/nudges)
CONTROL_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeafGreen AI __APP_VERSION__ — Observer, Field Notebook &amp; History</title>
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
    <h1>Pokemon LeafGreen AI <span id="verTitle">__APP_VERSION__</span> — Observer &amp; Field Notebook</h1>
    <span class="ro-pill">Read-Only Inspector</span>
    <span class="ro-pill" id="verPill">__APP_VERSION__</span>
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

    <!-- Right Column: Kanto Exploration Minimap -->
    <div class="col">
      <div class="card">
        <div class="card-hdr">
          <h2>Kanto Exploration Minimap</h2>
          <span class="meta-pill" id="mmMeta">0.0% explored</span>
        </div>
        <div class="mm-toolbar">
          <div class="mm-tabs">
            <button class="tbtn active" id="mmBtnKanto" onclick="setMinimapMode('kanto', this)">Kanto World</button>
            <button class="tbtn" id="mmBtnCur" onclick="setMinimapMode('current', this)">Current Map</button>
          </div>
          <span class="meta-pill" id="mmSubMeta">0 / 37 areas</span>
        </div>
        <div class="mm-stage">
          <img id="minimapImg" src="/api/minimap.png?mode=kanto" alt="Kanto Exploration Minimap">
          <div id="mmTip"></div>
        </div>
        <div class="mm-legend">
          <span class="mm-leg"><i class="mm-sw" style="background:#2d384a"></i>Unexplored (fog)</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#34d399"></i>Mapped</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#86efac"></i>Walked trail</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#16a34a"></i>Tall grass</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#38bdf8"></i>Water</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#c084fc"></i>Doors/Warps</span>
          <span class="mm-leg"><i class="mm-sw" style="background:#f85149"></i>Bot</span>
        </div>
      </div>
    </div>
  </div>

  <!-- Side-by-Side: Active Goals & Strategy and Trainer Intel -->
  <div class="pair-grid">
    <div class="card">
      <div class="card-hdr">
        <h2>Active Goals &amp; Strategy</h2>
        <span class="meta-pill" id="goalMeta">GoalStack</span>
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
        <h2>Remembered Trainer Intel &amp; Reports</h2>
        <span class="meta-pill" id="trainerMeta">0 trainers</span>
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
      <button class="fbtn" onclick="setRoleFilter('strategist', this)">Strategist</button>
      <button class="fbtn" onclick="setRoleFilter('executor', this)">Executor</button>
      <button class="fbtn" onclick="setRoleFilter('battle', this)">Battle</button>
      <button class="fbtn" onclick="setRoleFilter('memory', this)">Notes / Memory</button>
      <button class="fbtn" onclick="setRoleFilter('recovery', this)">Recovery</button>
      <button class="fbtn" onclick="setRoleFilter('error', this)">Errors</button>
      <input class="search-inp" id="histSearch" type="search" placeholder="Filter history by text, map, tool, or note..." oninput="renderHistory()">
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
        <span class="meta-pill" id="notesCap">0 / 12 notes</span>
      </div>
      <div class="notes-list" id="notesList"></div>
      <div class="clues-box">
        <h3>Recent Overworld Dialogue Clues</h3>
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

  <!-- Collapsible / Tabbed Raw JSON Inspector -->
  <div class="card">
    <div class="card-hdr">
      <h2>Raw State &amp; JSON Inspector</h2>
      <span class="meta-pill">Read-Only</span>
    </div>
    <div class="tabs">
      <button class="tbtn active" onclick="showTab('steps', this)">Recent Steps</button>
      <button class="tbtn" onclick="showTab('notebook', this)">Field Notebook</button>
      <button class="tbtn" onclick="showTab('goals', this)">GoalStack &amp; BattlePlan</button>
      <button class="tbtn" onclick="showTab('atlas', this)">World Atlas</button>
      <button class="tbtn" onclick="showTab('memory', this)">Trainer Memory</button>
      <button class="tbtn" onclick="showTab('snapshot', this)">Live Snapshot</button>
      <button class="tbtn" onclick="showTab('errors', this)">Errors</button>
    </div>
    <pre id="jsonView">Loading...</pre>
  </div>
</div>

<script>
let stateData = null;
let roleFilter = 'all';
let currentTab = 'steps';
let minimapMode = 'kanto';
let lastMinimapTick = 0;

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
  if (img) img.src = `/api/minimap.png?mode=${minimapMode}&t=${now}`;
}

function renderMinimapMeta() {
  const mm = stateData?.minimap;
  if (!mm) return;
  document.getElementById('mmMeta').textContent =
    `${mm.kanto_pct}% Kanto explored (${Number(mm.kanto_seen_tiles || 0).toLocaleString()} / ${Number(mm.kanto_total_tiles || 0).toLocaleString()} tiles)`;
  document.getElementById('mmSubMeta').textContent =
    `${mm.kanto_maps_visited || 0} / ${mm.kanto_maps_total || 0} Kanto areas`;
  refreshMinimap(false);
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
  document.querySelectorAll('.tbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderTab();
}

function renderStatus() {
  const snap = stateData?.snapshot || {};
  const m = stateData?.llm_metrics || {};
  const last = m.last;
  const s = stateData?.settings || {};
  const badges = snap.badges || [];
  const pills = badges.length
    ? badges.map(b => `<span class="bdg on">${esc(b)}</span>`).join(' ')
    : '<span class="bdg none">None</span>';
  const stall = Number(stateData?.stall_count || 0);
  const tr = Number(m.truncations_recent || 0);
  const llmStr = last
    ? `${esc(s.planner_model || '')} · p=${last.prompt_tokens}/${last.num_ctx} · ${last.ms}ms · ${last.tps || 0} tps`
    : `${esc(s.planner_model || 'gemma4:12b')}`;

  document.getElementById('statusBar').innerHTML = `
    <span class="stat-chip">Version <b>${esc(s.version || '__APP_VERSION__')}</b></span>
    <span class="stat-chip"><b>${esc(snap.map_name || 'Boot')}</b> (${(snap.pos || [0,0]).join(',')})</span>
    <span class="stat-chip">Step <b>#${snap.step || 0}</b></span>
    <span class="stat-chip">$${Number(snap.money || 0).toLocaleString()}</span>
    <span class="stat-chip">Badges (${badges.length}/8): ${pills}</span>
    <span class="stat-chip">Maps: <b>${snap.atlas_maps_discovered || 0}</b></span>
    ${stall > 0 ? `<span class="stat-chip warn">Stall: ${stall}</span>` : ''}
    <span class="stat-chip ${tr > 0 ? 'err' : ''}">${llmStr} · trunc ${tr}</span>
  `;
  document.getElementById('screenMeta').textContent =
    `${snap.ui_screen || 'BOOT'}${snap.in_battle ? ' (BATTLE)' : ''}${snap.paused ? ' · PAUSED' : ''}`;
  const dlg = stateData?.dialogue || '';
  document.getElementById('dialogueStrip').innerHTML = dlg
    ? `<b>Dialogue:</b> ${esc(dlg)}`
    : 'No active dialogue box.';
}

function renderParty() {
  const party = stateData?.snapshot?.party || [];
  const el = document.getElementById('partyGrid');
  let html = '';
  for (let i = 0; i < 6; i++) {
    const p = party[i];
    if (!p) {
      html += `<div class="pm-card empty">[ empty slot ${i + 1} ]</div>`;
    } else {
      const pct = Math.max(0, Math.min(100, Number(p.hp_pct ?? 0)));
      const nm = p.nickname && p.nickname !== p.species ? `${p.nickname}(${p.species})` : p.species;
      const st = p.status && p.status !== 'OK' ? ` [${p.status}]` : '';
      const img = p.species_id ? `<img src="/sprite/${p.species_id}.png" alt="">` : '';
      const moves = (p.moves || []).join(' · ');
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
  const plan = stateData?.plan || {};
  const stack = plan.goal_stack?.stack || [];
  const gsEl = document.getElementById('goalStack');
  document.getElementById('goalMeta').textContent = `${stack.length} active level${stack.length === 1 ? '' : 's'}`;

  if (!stack.length) {
    gsEl.innerHTML = '<div class="empty-msg">Waiting for Strategist to form initial goal...</div>';
  } else {
    gsEl.innerHTML = stack.map(g => {
      const cls = g.level === 'L1_PREP' ? 'prep' : (g.level === 'L2_NAV' ? 'nav' : '');
      const cl = g.checklist || [];
      let foundNext = false;
      const clHtml = cl.length ? `<ul class="chk-list">${cl.map(it => {
        const done = !!it.done;
        const isNext = !done && !foundNext;
        if (isNext) foundNext = true;
        const icls = done ? 'done' : (isNext ? 'next' : '');
        const tag = done ? '[DONE]' : (isNext ? '[NEXT]' : '[TODO]');
        return `<li class="chk-item ${icls}"><b>${tag}</b> ${esc(it.task)}</li>`;
      }).join('')}</ul>` : '';
      return `
        <div class="goal-box ${cls}">
          <div class="goal-lvl">${esc(g.level)} · ${esc(g.kind || 'goal')}</div>
          <div class="goal-obj">${esc(g.objective)}</div>
          <div class="goal-meta">${g.target_map ? `Target map: <b>${esc(g.target_map)}</b> · ` : ''}Step #${g.created_step || 0}</div>
          ${clHtml}
        </div>
      `;
    }).join('');
  }

  const rEl = document.getElementById('reasoningBox');
  const reason = plan.reasoning || '';
  const adv = plan.tactical_advice || '';
  rEl.innerHTML = `
    <div class="lbl">Strategist Reasoning &amp; Tactical Advice</div>
    <div>${esc(reason || 'No analysis recorded yet.')}</div>
    ${adv ? `<div style="margin-top:6px;color:#fde68a;"><b>Advice:</b> ${esc(adv)}</div>` : ''}
  `;

  const bp = plan.battle_plan;
  const bpEl = document.getElementById('battlePlanBox');
  if (!bp) {
    bpEl.innerHTML = '<h3>Battle Plan</h3><div class="empty-msg">Not currently in a planned battle.</div>';
  } else {
    bpEl.innerHTML = `
      <h3>Battle Plan (rev #${bp.revision || 1})</h3>
      <div class="kv"><b>Goal:</b> ${esc(bp.goal)}</div>
      <div class="kv"><b>Assessment:</b> ${esc(bp.enemy_assessment || '--')}</div>
      <div class="kv"><b>Directive:</b> ${esc(bp.turn_directive || '--')}</div>
      <div class="kv"><b>Thought:</b> ${esc(bp.thought_summary || '--')}</div>
    `;
  }

  const rp = stateData?.milestones?.roster_plan;
  const rpEl = document.getElementById('rosterPlanBox');
  const hasParty = (stateData?.snapshot?.party || []).length > 0;
  if (!rp || !hasParty) {
    rpEl.innerHTML = '<h3>Roster Plan</h3><div class="empty-msg">No party Pokemon yet — exploring organically.</div>';
  } else {
    const rec = (rp.recruitment_targets || []).join(', ');
    rpEl.innerHTML = `
      <h3>Roster Plan</h3>
      <div class="kv"><b>Lead:</b> Slot ${rp.preferred_lead_slot || 1} (${esc(rp.preferred_lead_mode || 'combat')}) — ${esc(rp.lead_reason || '')}</div>
      <div class="kv"><b>Targets:</b> ${esc(rec || 'None yet')}</div>
      <div class="kv"><b>PC Plan:</b> ${esc(rp.pc_plan || '--')}</div>
      <div class="kv"><b>Moves/TMs:</b> ${esc(rp.move_tm_roadmap || '--')}</div>
    `;
  }
}

function renderFieldNotebook() {
  const notes = stateData?.journal?.field_notes || [];
  const cap = stateData?.journal?.field_notes_max || 12;
  document.getElementById('notesCap').textContent = `${notes.length} / ${cap} notes`;
  const el = document.getElementById('notesList');
  if (!notes.length) {
    el.innerHTML = '<div class="empty-msg">Notebook is empty — the bot writes notes as it discovers clues, landmarks, and goals.</div>';
  } else {
    el.innerHTML = notes.map(n => {
      const cat = (n.category || 'discovery').toLowerCase();
      return `
        <div class="note-card">
          <div class="note-top">
            <div class="note-left">
              <span class="note-id">${esc(n.id)}</span>
              <span class="cat-pill cat-${esc(cat)}">${esc(cat)}</span>
              ${n.pinned ? '<span title="Pinned" style="color:#fbbf24;font-size:12px;">★</span>' : ''}
            </div>
            <span class="note-loc"><span class="note-ts">${esc(fmtTs(n.updated_at))}</span>${n.location ? ` · ${esc(n.location)}` : ''}${n.step ? ` · step #${n.step}` : ''}</span>
          </div>
          <div class="note-txt">${esc(n.text)}</div>
        </div>
      `;
    }).join('');
  }

  const clues = stateData?.journal?.recent_dialogues || [];
  const cEl = document.getElementById('cluesList');
  if (!clues.length) {
    cEl.innerHTML = '<div class="empty-msg">No NPC or sign dialogue recorded yet.</div>';
  } else {
    cEl.innerHTML = clues.slice().reverse().map(c => {
      const pstr = Array.isArray(c.pos) ? ` (${c.pos[0]},${c.pos[1]})` : '';
      return `<div class="clue-row"><span>${esc(c.map)}${esc(pstr)}</span>“${esc(c.text)}”</div>`;
    }).join('');
  }
}

function renderAtlas() {
  const curMap = stateData?.snapshot?.map_name || '';
  const maps = stateData?.world_maps || [];
  document.getElementById('atlasMeta').textContent = `${maps.length} discovered map${maps.length === 1 ? '' : 's'}`;
  const el = document.getElementById('atlasGrid');
  if (!maps.length) {
    el.innerHTML = '<div class="empty-msg">No overworld maps discovered yet.</div>';
    return;
  }
  const ordered = maps.slice().sort((a, b) => (b.map_name === curMap ? 1 : 0) - (a.map_name === curMap ? 1 : 0));
  el.innerHTML = ordered.map(m => {
    const st = m.exploration || {};
    const seen = Number(st.seen_tiles || 0);
    const total = Math.max(1, Number(st.total_tiles || seen || 1));
    const pct = Math.min(100, Math.round((seen / total) * 100));
    const isCur = m.map_name === curMap;
    const tag = st.fully_explored
      ? '<span class="exp-tag exp-done">EXPLORED</span>'
      : `<span class="exp-tag exp-open">${st.unseen_frontiers || 0}F · ${st.unvisited_warps || 0}W</span>`;
    const links = (m.links || []).slice(0, 5).join(', ');
    const signs = (m.read_signs || []).slice(0, 2).join(' | ');
    return `
      <div class="map-card ${isCur ? 'cur' : ''}">
        <div class="map-hdr"><span class="map-name">${esc(m.map_name)}</span>${tag}</div>
        <div class="exp-bar"><i style="width:${pct}%"></i></div>
        <div class="map-sub">${seen}/${total} tiles (${pct}%)</div>
        <div class="map-sub">→ ${esc(links || 'exploring')}</div>
        ${signs ? `<div class="map-sub" style="color:#67e8f9;margin-top:3px;">Signs: ${esc(signs)}</div>` : ''}
      </div>
    `;
  }).join('');
}

function renderTrainers() {
  const trs = Object.values(stateData?.journal?.trainers || {});
  const reps = stateData?.journal?.after_action_reports || [];
  document.getElementById('trainerMeta').textContent = `${trs.length} remembered · ${reps.length} reports`;
  const el = document.getElementById('trainerList');
  if (!trs.length) {
    el.innerHTML = '<div class="empty-msg">No Trainer battles observed yet. Observed enemy species, levels, moves, abilities, and rematch outcomes appear here.</div>';
    return;
  }
  el.innerHTML = trs.slice(-6).reverse().map(t => {
    const mons = (t.observed_party || []).map(p =>
      `${p.species} L${p.level}${(p.moves_observed || p.seen_moves)?.length ? ` [${(p.moves_observed || p.seen_moves).join('/')}]` : ''}`
    ).join(' · ');
    const ocls = t.last_outcome === 'WIN' ? 'tr-win' : (t.last_outcome === 'LOSS' ? 'tr-loss' : '');
    return `
      <div class="tr-card">
        <div class="tr-hdr">
          <span>${esc(t.trainer_name || t.trainer_key)} (${esc(t.map_name)})</span>
          <span class="${ocls}">${esc(t.last_outcome)} · #${t.attempts}</span>
        </div>
        <div class="kv">Seen (${(t.observed_party || []).length}/${t.total_balls_seen || '?'}): ${esc(mons || '--')}</div>
        ${t.trainer_items_used?.length ? `<div class="kv">Items used: ${esc(t.trainer_items_used.join(', '))}</div>` : ''}
      </div>
    `;
  }).join('');
}

function matchesFilter(row, query) {
  if (roleFilter !== 'all') {
    const r = (row.role || '').toLowerCase();
    if (roleFilter === 'battle') {
      if (!r.includes('battle')) return false;
    } else if (roleFilter === 'memory') {
      if (r !== 'memory' && r !== 'goals') return false;
    } else if (r !== roleFilter) {
      return false;
    }
  }
  if (query) {
    const hay = `${row.map || ''} ${row.who || ''} ${row.summary || ''} ${row.detail || ''}`.toLowerCase();
    if (!hay.includes(query)) return false;
  }
  return true;
}

function renderHistory() {
  const all = stateData?.history || [];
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
        <span class="hts">${esc(c.t)}</span>
        ${c.step ? `<span class="hstep">#${c.step}</span>` : ''}
        ${c.map ? `<span class="hmap">[${esc(c.map)}]</span>` : ''}
        <span class="hwho" style="color:${esc(c.color)}">${esc(c.who)}</span>
        ${c.model ? `<span class="hmodel">${esc(c.model)}</span>` : ''}
        ${c.ms ? `<span class="hdur">${(c.ms / 1000).toFixed(1)}s</span>` : ''}
        ${c.tok ? `<span class="htok">${esc(c.tok)}</span>` : ''}
        ${c.trunc ? '<span class="htrunc">TRUNC</span>' : ''}
      </div>
      <div class="hsum">${esc(c.summary)}</div>
      ${c.detail ? `<div class="hdet">${esc(c.detail)}</div>` : ''}
    </div>
  `).join('');
}

function renderTab() {
  if (!stateData) return;
  const view = document.getElementById('jsonView');
  if (currentTab === 'steps') {
    view.textContent = (stateData.recent_logs || []).slice().reverse().map(
      l => `#${l.step} [${l.map} ${JSON.stringify(l.pos)}] ${l.action?.tool}: ${l.summary}`
    ).join('\n') || 'Waiting for steps...';
  } else if (currentTab === 'notebook') {
    view.textContent = JSON.stringify({
      field_notes: stateData.journal?.field_notes || [],
      recent_dialogues: stateData.journal?.recent_dialogues || [],
    }, null, 2);
  } else if (currentTab === 'goals') {
    view.textContent = JSON.stringify(stateData.plan || {}, null, 2);
  } else if (currentTab === 'atlas') {
    view.textContent = JSON.stringify(stateData.world_memory || {}, null, 2);
  } else if (currentTab === 'memory') {
    view.textContent = JSON.stringify(stateData.journal || {}, null, 2);
  } else if (currentTab === 'snapshot') {
    view.textContent = JSON.stringify(stateData.snapshot || {}, null, 2);
  } else if (currentTab === 'errors') {
    view.textContent = (stateData.errors || []).join('\n') || 'No logged errors.';
  }
}

async function fetchState() {
  try {
    const res = await fetch('/api/state', {cache: 'no-store'});
    if (!res.ok) return;
    stateData = await res.json();
    renderStatus();
    renderParty();
    renderGoalsAndStrategy();
    renderMinimapMeta();
    renderFieldNotebook();
    renderAtlas();
    renderTrainers();
    renderHistory();
    renderTab();
  } catch (e) {}
}

const mmImgEl = document.getElementById('minimapImg');
const mmTipEl = document.getElementById('mmTip');
if (mmImgEl && mmTipEl) {
  mmImgEl.addEventListener('mousemove', e => {
    const mm = stateData?.minimap;
    if (minimapMode !== 'kanto' || !mm || !mm.width || !mm.height) {
      mmTipEl.classList.remove('on');
      return;
    }
    const r = mmImgEl.getBoundingClientRect();
    const gx = Math.floor(((e.clientX - r.left) / Math.max(1, r.width)) * mm.width);
    const gy = Math.floor(((e.clientY - r.top) / Math.max(1, r.height)) * mm.height);
    const hit = (mm.maps || []).find(m => gx >= m.x && gx < m.x + m.w && gy >= m.y && gy < m.y + m.h);
    if (hit) {
      const pct = hit.total > 0 ? Math.round((hit.seen / hit.total) * 100) : 0;
      mmTipEl.textContent = hit.seen > 0
        ? `${hit.name} — ${hit.seen}/${hit.total} tiles mapped (${pct}%)`
        : `${hit.name} — Unexplored (0%)`;
      mmTipEl.classList.add('on');
    } else {
      mmTipEl.classList.remove('on');
    }
  });
  mmImgEl.addEventListener('mouseleave', () => mmTipEl.classList.remove('on'));
}

const liveScreenEl = document.getElementById('liveScreen');
if (liveScreenEl) {
  // Preload-then-swap: slow links otherwise cancel every in-flight frame load.
  (function pumpScreen() {
    const im = new Image();
    im.onload = () => { liveScreenEl.src = im.src; setTimeout(pumpScreen, 30); };
    im.onerror = () => setTimeout(pumpScreen, 300);
    im.src = '/api/screen.png?t=' + Date.now();
  })();
}
fetchState();
setInterval(fetchState, 1500);
</script>
</body>
</html>
"""


# Resolve the app version placeholder in the static page shell.
CONTROL_PAGE = CONTROL_PAGE.replace("__APP_VERSION__", APP_VERSION)


class FrameCache:
    """Encodes 240x160 RGBA frames to PNG at ~15 FPS decoupled from the 60 FPS 1x core ticker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        img = Image.new("RGB", (GBA_W, GBA_H), (0, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        self._png: bytes = buf.getvalue()

    def update_from_rgba(self, raw_rgba: bytes) -> None:
        if len(raw_rgba) != GBA_W * GBA_H * 4:
            return
        img = Image.frombytes("RGBA", (GBA_W, GBA_H), raw_rgba).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        with self._lock:
            self._png = buf.getvalue()

    def get_png(self) -> bytes:
        with self._lock:
            return self._png


class KantoMinimapRenderer:
    """Strictly read-only visual Kanto exploration minimap renderer for the :8770 Observer page.

    NEVER modifies AgentEngine/WorldAtlas and NEVER exposes ROM geometry to the LLM agent.
    Stitches all connected Kanto outdoor maps directly from ROM MapConnections into a greyed-out
    fog-of-war silhouette and overlays ONLY tiles actually explored in WorldAtlas.
    """

    BG_VOID = (9, 14, 24)
    FOG_WALL = (26, 33, 46)
    FOG_WALK = (45, 56, 74)
    FOG_BORDER = (58, 72, 94)

    COL_WALK = (52, 211, 153)
    COL_VISITED = (134, 239, 172)
    COL_GRASS = (22, 163, 74)
    COL_WATER = (56, 189, 248)
    COL_WALL = (118, 138, 166)
    COL_LEDGE = (251, 191, 36)
    COL_WARP = (192, 132, 252)
    COL_SIGN = (34, 211, 238)
    COL_OBJ = (250, 204, 21)

    def __init__(self, engine: AgentEngine) -> None:
        self.engine = engine
        self._lock = threading.Lock()
        self.width: int = 0
        self.height: int = 0
        self.kanto_maps: Dict[str, Dict[str, Any]] = {}  # map_id -> {name, x, y, w, h, total}
        self.alias_to_rect: Dict[str, Tuple[int, int, int, int]] = {}  # e.g. 3:10 SaffronCity -> 3:11 rect
        self._base_img: Optional[Image.Image] = None
        self._last_outdoor_kanto_mid: str = "3:0"
        self._build_kanto_base()

    def _build_kanto_base(self) -> None:
        rom_ref = getattr(self.engine, "rom_ref", None)
        rom = getattr(rom_ref, "rom", b"") if rom_ref is not None else b""
        sym = getattr(rom_ref, "symbols", None) if rom_ref is not None else None
        if not rom or sym is None:
            return
        try:
            mg_ptr = sym.addr("gMapGroups")
        except Exception:
            return
        if not (0x08000000 <= mg_ptr < 0x09000000):
            return

        def read_header(g: int, n: int) -> Optional[Tuple[str, int, int, int, List[Tuple[int, int, int, int]]]]:
            mg_off = (mg_ptr - 0x08000000) + g * 4
            if mg_off + 4 > len(rom):
                return None
            gp = struct.unpack_from("<I", rom, mg_off)[0]
            if not (0x08000000 <= gp < 0x09000000):
                return None
            hp_off = (gp - 0x08000000) + n * 4
            if hp_off + 4 > len(rom):
                return None
            hp = struct.unpack_from("<I", rom, hp_off)[0]
            if not (0x08000000 <= hp < 0x09000000):
                return None
            hoff = hp - 0x08000000
            if hoff + 16 > len(rom):
                return None
            layout_ptr, _ev, _sc, conns_ptr = struct.unpack_from("<IIII", rom, hoff)
            if not (0x08000000 <= layout_ptr < 0x09000000):
                return None
            loff = layout_ptr - 0x08000000
            if loff + 16 > len(rom):
                return None
            w, h, _border_ptr, map_tiles_ptr = struct.unpack_from("<IIII", rom, loff)
            if not (1 <= w <= 200 and 1 <= h <= 200):
                return None
            conns: List[Tuple[int, int, int, int]] = []
            if 0x08000000 <= conns_ptr < 0x09000000:
                coff = conns_ptr - 0x08000000
                if coff + 8 <= len(rom):
                    cnt, list_ptr = struct.unpack_from("<II", rom, coff)
                    if 0 < cnt <= 16 and 0x08000000 <= list_ptr < 0x09000000:
                        cl_off = list_ptr - 0x08000000
                        for i in range(cnt):
                            if cl_off + (i + 1) * 12 <= len(rom):
                                cdir, offset, dg, dn = struct.unpack_from("<IiBB", rom, cl_off + i * 12)
                                conns.append((cdir, offset, dg, dn))
            name = rom_ref.exact_map_name(g, n, 0)
            return name, w, h, map_tiles_ptr, conns

        # BFS stitch all connected outdoor Kanto maps starting at PalletTown (3, 0)
        pos: Dict[Tuple[int, int], Tuple[int, int]] = {(3, 0): (0, 0)}
        headers: Dict[Tuple[int, int], Tuple[str, int, int, int]] = {}
        q: deque[Tuple[int, int]] = deque([(3, 0)])
        while q:
            g, n = q.popleft()
            hd = read_header(g, n)
            if hd is None:
                continue
            name, w, h, tiles_ptr, conns = hd
            headers[(g, n)] = (name, w, h, tiles_ptr)
            x, y = pos[(g, n)]
            for cdir, off, dg, dn in conns:
                if dg != 3 or (dg, dn) in pos:
                    continue
                dhd = read_header(dg, dn)
                if dhd is None:
                    continue
                _, dw, dh, _, _ = dhd
                if cdir == 1:
                    nx, ny = x + off, y + h
                elif cdir == 2:
                    nx, ny = x + off, y - dh
                elif cdir == 3:
                    nx, ny = x - dw, y + off
                elif cdir == 4:
                    nx, ny = x + w, y + off
                else:
                    continue
                pos[(dg, dn)] = (nx, ny)
                q.append((dg, dn))

        if not headers:
            return

        pad = 6
        min_x = min(x for x, _ in pos.values())
        min_y = min(y for _, y in pos.values())
        max_x = max(pos[k][0] + headers[k][1] for k in headers)
        max_y = max(pos[k][1] + headers[k][2] for k in headers)
        self.width = (max_x - min_x) + pad * 2
        self.height = (max_y - min_y) + pad * 2

        img = Image.new("RGB", (self.width, self.height), self.BG_VOID)
        px = img.load()
        draw = ImageDraw.Draw(img)

        for (g, n), (name, w, h, tiles_ptr) in headers.items():
            ox = pos[(g, n)][0] - min_x + pad
            oy = pos[(g, n)][1] - min_y + pad
            mid = f"{g}:{n}"
            display_name = "SaffronCity" if mid == "3:11" else name
            self.kanto_maps[mid] = {
                "id": mid,
                "name": display_name,
                "x": ox,
                "y": oy,
                "w": w,
                "h": h,
                "total": w * h,
            }
            # Render subtle greyed-out terrain silhouette from static ROM collision bits
            t_off = tiles_ptr - 0x08000000 if (0x08000000 <= tiles_ptr < 0x09000000) else -1
            has_tiles = t_off >= 0 and t_off + w * h * 2 <= len(rom)
            for ty in range(h):
                for tx in range(w):
                    col = self.FOG_WALL
                    if has_tiles:
                        raw_t = struct.unpack_from("<H", rom, t_off + (ty * w + tx) * 2)[0]
                        if ((raw_t >> 10) & 0x03) == 0:
                            col = self.FOG_WALK
                    px[ox + tx, oy + ty] = col
            draw.rectangle([ox, oy, ox + w - 1, oy + h - 1], outline=self.FOG_BORDER)

        # Map actual walkable SaffronCity (3:10) onto the SaffronCity_Connection (3:11) slot
        if "3:11" in self.kanto_maps:
            sf = self.kanto_maps["3:11"]
            self.alias_to_rect["3:10"] = (sf["x"], sf["y"], sf["w"], sf["h"])

        self._base_img = img

    def _tile_color(self, trec: Any) -> Tuple[int, int, int]:
        if trec.is_warp:
            return self.COL_WARP
        if trec.is_water:
            return self.COL_WATER
        if trec.ledge_dir:
            return self.COL_LEDGE
        if trec.is_tall_grass:
            return self.COL_GRASS
        if trec.visited:
            return self.COL_VISITED
        if trec.walkable:
            return self.COL_WALK
        return self.COL_WALL

    def _resolve_parent_kanto_mid(self, map_name: str, cur_mid: str) -> str:
        if cur_mid in self.kanto_maps:
            return cur_mid
        if cur_mid == "3:10" and "3:11" in self.kanto_maps:
            return "3:11"
        low = (map_name or "").lower()
        if "viridianforest" in low:
            return "3:20"  # Route2
        if "mtmoon" in low:
            return "3:22"  # Route4
        if "rocktunnel" in low or "powerplant" in low:
            return "3:28"  # Route10
        if "diglettscave" in low:
            return "3:29"  # Route11
        if "pokemontower" in low:
            return "3:4"   # LavenderTown
        if "silphco" in low or "saffron" in low:
            return "3:11"  # SaffronCity
        if "ssanne" in low:
            return "3:5"   # VermilionCity
        if "safarizone" in low:
            return "3:7"   # FuchsiaCity
        if "seafoam" in low:
            return "3:38"  # Route20
        if "victoryroad" in low:
            return "3:42"  # Route23
        if "pokemonleague" in low or "indigoplateau" in low:
            return "3:9"   # IndigoPlateau
        prefix = low.split("_", 1)[0]
        if prefix:
            for mid, info in self.kanto_maps.items():
                if info["name"].lower() == prefix:
                    return mid
        return self._last_outdoor_kanto_mid

    def build_meta(self) -> Dict[str, Any]:
        atlas_maps = self.engine.atlas.maps
        total_tiles = 0
        seen_tiles = 0
        visited_areas = 0
        maps_meta: List[Dict[str, Any]] = []
        for mid, info in self.kanto_maps.items():
            total_tiles += info["total"]
            ma = atlas_maps.get("3:10") if (mid == "3:11" and "3:10" in atlas_maps) else atlas_maps.get(mid)
            seen = min(info["total"], len(ma.tiles)) if ma is not None else 0
            seen_tiles += seen
            if seen > 0:
                visited_areas += 1
            maps_meta.append({
                "id": mid,
                "name": info["name"],
                "x": info["x"],
                "y": info["y"],
                "w": info["w"],
                "h": info["h"],
                "seen": seen,
                "total": info["total"],
            })
        pct = round((seen_tiles / total_tiles) * 100.0, 1) if total_tiles > 0 else 0.0
        return {
            "width": self.width,
            "height": self.height,
            "kanto_seen_tiles": seen_tiles,
            "kanto_total_tiles": total_tiles,
            "kanto_pct": pct,
            "kanto_maps_visited": visited_areas,
            "kanto_maps_total": len(self.kanto_maps),
            "maps": maps_meta,
        }

    def render_png(self, mode: str = "kanto") -> bytes:
        with self._lock:
            if mode == "current" or self._base_img is None:
                return self._render_current_map_png()
            return self._render_kanto_world_png()

    def _render_kanto_world_png(self) -> bytes:
        assert self._base_img is not None
        img = self._base_img.copy()
        px = img.load()
        draw = ImageDraw.Draw(img)

        # Stamp ONLY tiles actually observed in WorldAtlas onto the greyed-out Kanto silhouette
        for mid, ma in list(self.engine.atlas.maps.items()):
            rect = self.alias_to_rect.get(mid)
            if rect is None and mid in self.kanto_maps:
                info = self.kanto_maps[mid]
                rect = (info["x"], info["y"], info["w"], info["h"])
            if rect is None:
                continue
            ox, oy, mw, mh = rect
            for tk, trec in list(ma.tiles.items()):
                try:
                    sx, sy = tk.split(",")
                    tx, ty = int(sx), int(sy)
                except ValueError:
                    continue
                if 0 <= tx < mw and 0 <= ty < mh:
                    gx, gy = ox + tx, oy + ty
                    if 0 <= gx < self.width and 0 <= gy < self.height:
                        px[gx, gy] = self._tile_color(trec)

        # Draw live bot location marker (red dot outdoors, cyan ring on parent area indoors)
        st = self.engine._last_state
        if st is not None and st.in_game:
            cur_mid = f"{st.map_group}:{st.map_num}"
            rect = self.alias_to_rect.get(cur_mid)
            if rect is None and cur_mid in self.kanto_maps:
                info = self.kanto_maps[cur_mid]
                rect = (info["x"], info["y"], info["w"], info["h"])
            if rect is not None:
                self._last_outdoor_kanto_mid = "3:11" if cur_mid == "3:10" else cur_mid
                ox, oy, mw, mh = rect
                cx = max(2, min(self.width - 3, ox + max(0, min(mw - 1, st.x))))
                cy = max(2, min(self.height - 3, oy + max(0, min(mh - 1, st.y))))
                draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline=(255, 255, 255), width=2)
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(248, 81, 73))
            else:
                pmid = self._resolve_parent_kanto_mid(st.map_name, cur_mid)
                pinfo = self.kanto_maps.get(pmid)
                if pinfo is not None:
                    cx = pinfo["x"] + pinfo["w"] // 2
                    cy = pinfo["y"] + pinfo["h"] // 2
                    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=(34, 211, 238), width=2)
                    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(248, 81, 73))

        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    def _render_current_map_png(self) -> bytes:
        st = self.engine._last_state
        cur_mid = f"{st.map_group}:{st.map_num}" if (st is not None and st.in_game) else ""
        ma = self.engine.atlas.maps.get(cur_mid) if cur_mid else None
        if ma is None and self.engine.atlas.maps:
            ma = next(reversed(self.engine.atlas.maps.values()))
        if ma is None:
            img = Image.new("RGB", (240, 180), self.BG_VOID)
            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=1)
            return buf.getvalue()

        xs = [int(k.split(",")[0]) for k in ma.tiles] or [0]
        ys = [int(k.split(",")[1]) for k in ma.tiles] or [0]
        mw = max(ma.map_w, max(xs) + 1, 1)
        mh = max(ma.map_h, max(ys) + 1, 1)
        scale = max(3, min(14, 360 // max(mw, mh)))
        pad = 10
        img = Image.new("RGB", (mw * scale + pad * 2, mh * scale + pad * 2), self.BG_VOID)
        draw = ImageDraw.Draw(img)

        # Greyed-out unseen bounds of the current map
        draw.rectangle([pad, pad, pad + mw * scale - 1, pad + mh * scale - 1], fill=self.FOG_WALL, outline=self.FOG_BORDER)

        for tk, trec in list(ma.tiles.items()):
            try:
                sx, sy = tk.split(",")
                tx, ty = int(sx), int(sy)
            except ValueError:
                continue
            if 0 <= tx < mw and 0 <= ty < mh:
                x0, y0 = pad + tx * scale, pad + ty * scale
                draw.rectangle([x0, y0, x0 + scale - 1, y0 + scale - 1], fill=self._tile_color(trec))

        for sk in list(ma.signs.keys()):
            try:
                sx, sy = sk.split(",")
                tx, ty = int(sx), int(sy)
            except ValueError:
                continue
            if 0 <= tx < mw and 0 <= ty < mh:
                x0, y0 = pad + tx * scale, pad + ty * scale
                draw.rectangle([x0 + 1, y0 + 1, x0 + scale - 2, y0 + scale - 2], fill=self.COL_SIGN)

        if st is not None and f"{st.map_group}:{st.map_num}" == ma.map_id:
            for obj in st.visible_objects:
                if 0 <= obj.x < mw and 0 <= obj.y < mh:
                    x0, y0 = pad + obj.x * scale, pad + obj.y * scale
                    draw.rectangle([x0 + 1, y0 + 1, x0 + scale - 2, y0 + scale - 2], fill=self.COL_OBJ)
            if 0 <= st.x < mw and 0 <= st.y < mh:
                x0, y0 = pad + st.x * scale, pad + st.y * scale
                draw.rectangle([x0, y0, x0 + scale - 1, y0 + scale - 1], fill=(248, 81, 73), outline=(255, 255, 255))

        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()


class WebBridge:
    """Bridges v2 AgentEngine state into exact v1 :8780 stream and :8770 control formats."""

    def __init__(self, engine: AgentEngine, stream_port: int) -> None:
        self.engine = engine
        self.stream_port = stream_port
        self.minimap = KantoMinimapRenderer(engine)
        self.boot_id = str(int(time.time() * 1000))
        self._lock = threading.Lock()
        self.takeover: bool = False
        self._held: set[str] = set()
        self.monitor: str = ""
        try:
            mons = list_monitors()
            cur = next((m for m in mons if m["primary"]), mons[0] if mons else None)
            if cur:
                self.monitor = cur["name"]
        except Exception:
            pass

    def set_takeover(self, on: bool) -> None:
        with self._lock:
            self.takeover = bool(on)
        if self.takeover:
            self.engine.paused = True
            self.engine.log_chat("system", "Takeover ON — agent paused")
        else:
            with self._lock:
                self._held.clear()
            if hasattr(self.engine.bus, "set_manual_keys"):
                try:
                    self.engine.bus.set_manual_keys(0)
                except Exception:
                    pass
            self.engine.paused = False
            self.engine.log_chat("system", "Takeover OFF — agent resumed")

    def key_event(self, key: str, down: bool) -> None:
        with self._lock:
            if not self.takeover:
                return
            k = str(key).upper()
            if k not in KEY_BITS:
                return
            if down:
                self._held.add(k)
            else:
                self._held.discard(k)
            mask = 0
            for held in self._held:
                mask |= KEY_BITS[held]
        if hasattr(self.engine.bus, "set_manual_keys"):
            try:
                self.engine.bus.set_manual_keys(mask)
            except Exception:
                pass

    def move_kiosk(self, name: str) -> None:
        mons = list_monitors()
        target = next((m for m in mons if m["name"] == name), None)
        if target is None:
            self.engine.log_chat("error", f"Monitor {name!r} not found")
            return
        with self._lock:
            self.monitor = name
        try:
            self.engine.config.state_dir.mkdir(parents=True, exist_ok=True)
            (self.engine.config.state_dir / "kiosk_monitor.txt").write_text(
                f"{name} {target['x']} {target['y']}\n", encoding="utf-8"
            )
        except OSError:
            pass
        self.engine.log_chat("system", f"Monitor -> {name} {target['size']} at ({target['x']},{target['y']})")
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        env.setdefault("XAUTHORITY", str(Path.home() / ".Xauthority"))
        w, h = str(target.get("size", "1360x768")).split("x")[:2]
        tx, ty = int(target["x"]), int(target["y"])
        try:
            chk = subprocess.run(["wmctrl", "-l"], env=env, capture_output=True, text=True, timeout=3)
            if "LeafGreen" in chk.stdout:
                subprocess.run(["wmctrl", "-r", "LeafGreen", "-b", "remove,fullscreen,maximized_vert,maximized_horz"], env=env, timeout=3)
                time.sleep(0.2)
                subprocess.run(["wmctrl", "-r", "LeafGreen", "-e", f"0,{tx},{ty},{w},{h}"], env=env, timeout=3)
                time.sleep(0.2)
                subprocess.run(["wmctrl", "-r", "LeafGreen", "-b", "add,fullscreen"], env=env, timeout=3)
        except Exception:
            pass

    def build_stream_state_json(self) -> Dict[str, Any]:
        """Exact /state.json schema expected by v1 :8780 PAGE."""
        live = self.engine.get_live_state()
        bits: List[str] = []
        mname = live.get("map_name") or "Title / Intro"
        pos = live.get("pos") or [0, 0]
        bits.append(f"<b>{_esc_html(mname)}</b> ({pos[0]},{pos[1]})")
        money = int(live.get("money") or 0)
        bits.append(f"${money:,}")
        earned = list(live.get("badges") or [])
        bdgs = (
            " ".join(f'<span class="bdg on">{_esc_html(b)}</span>' for b in earned)
            if earned
            else '<span class="bdg none">None</span>'
        )
        bits.append(f'<span class="bdg-wrap">Badges ({len(earned)}/8): {bdgs}</span>')
        if live.get("in_battle"):
            st_obj = self.engine._last_state
            btype = st_obj.battle.battle_type if (st_obj and st_obj.battle) else "BATTLE"
            bits.append(f"<b>BATTLE {_esc_html(btype)}</b>")
        else:
            bits.append("overworld" if live.get("in_game") else _esc_html(live.get("ui_screen", "intro").lower()))
        bits.append(f"step {live.get('step', 0)}")
        if self.engine._stall_count > 0:
            bits.append(f"stall {self.engine._stall_count}")
        bits.append(_esc_html(self.engine.config.primary_model))

        party_out: List[Dict[str, Any]] = []
        for p in live.get("party") or []:
            _nn = str(p.get("nickname") or "").strip()
            _sp = p.get("species", "")
            party_out.append({
                "name": f"{_nn}({_sp})" if _nn and _nn != _sp else _sp,
                "species": p.get("species", ""),
                "species_id": int(p.get("species_id") or 0),
                "level": int(p.get("level") or 1),
                "hp": int(p.get("hp") or 0),
                "max_hp": int(p.get("max_hp") or 1),
                "pct": int(p.get("hp_pct") or 0),
                "moves": " ".join(p.get("moves") or []),
                "sprite": bool(p.get("species_id")),
            })

        # :8780 chat shows ONLY model thinking (planner / executor / battle-plan analysis),
        # not every action or event (presses, crossings, notes, guards, errors).
        chat_out: List[Dict[str, Any]] = []
        with self.engine._lock:
            entries = list(self.engine._chat_log)
        for c in entries:
            thought = stream_thought_text(c)
            if not thought:
                continue
            who, color, _tag = ROLE_DISPLAY.get(c.role, (c.role.title(), "#8b949e", "SYS"))
            msg = thought
            tok = f"p={c.prompt_tokens}/{c.num_ctx}" if c.prompt_tokens > 0 else ""
            chat_out.append({
                "id": c.id,
                "t": time.strftime("%M:%S", time.localtime(c.ts)),
                "who": who,
                "color": color,
                "msg": _esc_html(msg),
                "model": _esc_html(c.model),
                "ms": c.latency_ms or None,
                "tok": _esc_html(tok),
                "trunc": bool(c.truncated),
            })

        active_goal = self.engine.goals.active
        with self._lock:
            tk_on = self.takeover
            mon = self.monitor
        return {
            "boot_id": self.boot_id,
            "status": "   |   ".join(bits),
            "objective": active_goal.objective if active_goal else "--",
            "chat": chat_out,
            "party": party_out,
            "takeover": tk_on,
            "monitor": mon,
        }

    def build_control_api_state(self) -> Dict[str, Any]:
        """Rich read-only /api/state schema for the :8770 Observer, Field Notebook & History GUI."""
        live = self.engine.get_live_state()
        active_goal = self.engine.goals.active
        l0 = next((g for g in self.engine.goals.stack if g.level == "L0_CAMPAIGN"), active_goal)
        plan_view = {
            "milestone_id": active_goal.level if active_goal else "L0_CAMPAIGN",
            "objective": active_goal.objective if active_goal else "",
            "checklist": list(l0.checklist) if l0 else [],
            "tactical_advice": self.engine.goals.tactical_advice,
            "reasoning": self.engine.goals.last_analysis,
            "goal_stack": live.get("goal_stack"),
            "battle_plan": live.get("battle_plan"),
        }

        raw_hist = self.engine.get_history(400)
        history_out: List[Dict[str, Any]] = []
        for h in raw_hist:
            role = str(h.get("role") or "system")
            who, color, tag = ROLE_DISPLAY.get(role, (role.title(), "#8b949e", "SYS"))
            pt = int(h.get("prompt_tokens") or 0)
            nctx = int(h.get("num_ctx") or self.engine.config.ollama_num_ctx)
            tok = f"p={pt}/{nctx}" if pt > 0 else ""
            ts_val = float(h.get("ts") or 0.0)
            history_out.append({
                "id": h.get("id"),
                "t": datetime.datetime.fromtimestamp(ts_val).strftime("%H:%M:%S") if ts_val else "",
                "step": int(h.get("step") or 0),
                "map": str(h.get("map") or ""),
                "role": role,
                "who": who,
                "color": color,
                "tag": tag,
                "summary": str(h.get("summary") or ""),
                "detail": str(h.get("detail") or ""),
                "model": str(h.get("model") or ""),
                "ms": int(h.get("latency_ms") or 0) or None,
                "tps": float(h.get("tokens_per_sec") or 0.0),
                "tok": tok,
                "trunc": bool(h.get("truncated")),
            })

        with self.engine._lock:
            recent_logs = list(self.engine._recent_step_logs)
            errors = list(self.engine._recent_errors)
            cur_dlg = self.engine._last_state.dialogue if self.engine._last_state else ""
            stall_count = self.engine._stall_count

        world_maps: List[Dict[str, Any]] = []
        for mid, ma in self.engine.atlas.maps.items():
            exp = self.engine.atlas.map_exploration_status(mid)
            links_set: List[str] = []
            for br in ma.borders.values():
                lbl = br.dest_map_name or f"{br.direction} (unvisited)"
                if lbl not in links_set:
                    links_set.append(lbl)
            for wr in ma.warps.values():
                lbl = wr.dest_map_name or f"door({wr.x},{wr.y})"
                if lbl not in links_set:
                    links_set.append(lbl)
            read_signs = [txt for txt in ma.signs.values() if txt]
            world_maps.append({
                "map_id": mid,
                "map_name": ma.map_name,
                "is_indoors": ma.is_indoors,
                "exploration": exp,
                "links": links_set,
                "read_signs": read_signs,
            })

        # Summarize recent llm_metrics.jsonl
        metrics_last = None
        truncs = 0
        mpath = self.engine.config.llm_metrics_path
        if mpath.exists():
            try:
                lines = mpath.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                for ln in lines:
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    if row.get("truncated"):
                        truncs += 1
                    metrics_last = row
            except Exception:
                pass
        if metrics_last is not None and "num_ctx" not in metrics_last:
            metrics_last["num_ctx"] = self.engine.config.ollama_num_ctx

        dag_eval = (
            self.engine.dag.evaluate(self.engine._last_state, self.engine.atlas)
            if self.engine._last_state is not None
            else {}
        )

        return {
            "read_only": True,
            "dialogue": cur_dlg,
            "stall_count": stall_count,
            "minimap": self.minimap.build_meta(),
            "plan": plan_view,
            "world_maps": world_maps,
            "world_memory": {"maps": {k: v.to_dict() for k, v in self.engine.atlas.maps.items()}},
            "milestones": {"dag": dag_eval, "roster_plan": live.get("roster_plan")},
            "settings": {
                "version": APP_VERSION,
                "ollama_host": self.engine.config.ollama_host,
                "planner_model": (
                    self.engine.config.planner_model
                    if str(self.engine.config.planner_api).lower() == "openai"
                    else self.engine.config.primary_model
                ),
                "tactician_model": self.engine.config.primary_model,
                "executor_model": self.engine.config.executor_model,
            },
            "history": history_out,
            "journal": {
                "field_notes": self.engine.memory.notebook.to_list(),
                "field_notes_max": self.engine.memory.notebook.MAX_NOTES,
                "recent_dialogues": self.engine.memory.recent_dialogues,
                "trainers": {k: v.to_dict() for k, v in self.engine.memory.trainers.items()},
                "after_action_reports": self.engine.memory.after_action_reports,
                "recent_events": self.engine.memory.recent_events,
                "active_failures": self.engine.memory.active_failures(self.engine.step_count),
            },
            "snapshot": live,
            "llm_metrics": {"last": metrics_last, "truncations_recent": truncs},
            "recent_logs": recent_logs,
            "errors": errors,
        }


def start_web_servers(
    engine: AgentEngine,
    frame_cache: FrameCache,
    stream_port: int = 8780,
    ui_port: int = 8770,
) -> Tuple[ThreadingHTTPServer, ThreadingHTTPServer]:
    """Start exact v1-look Kiosk Stream (:8780) and Flowchart/Control (:8770) servers on v2 backend."""
    bridge = WebBridge(engine, stream_port)
    mm_cache: Dict[str, Any] = {"ts": 0.0, "png": b""}
    mm_lock = threading.Lock()

    class ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    class StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", STREAM_PAGE.encode("utf-8"))
            elif path == "/frame.png":
                self._send(200, "image/png", frame_cache.get_png())
            elif path == "/state.json":
                self._send(200, "application/json", json.dumps(bridge.build_stream_state_json()).encode("utf-8"))
            elif path == "/api/state":
                self._send(200, "application/json", json.dumps(engine.get_live_state()).encode("utf-8"))
            elif path == "/api/atlas":
                self._send(200, "application/json", json.dumps({"maps": {k: v.to_dict() for k, v in engine.atlas.maps.items()}}).encode("utf-8"))
            elif path == "/api/memory":
                self._send(200, "application/json", json.dumps({
                    "trainers": {k: v.to_dict() for k, v in engine.memory.trainers.items()},
                    "after_action_reports": engine.memory.after_action_reports,
                }).encode("utf-8"))
            elif path == "/minimap.png":
                now_t = time.time()
                with mm_lock:
                    if (now_t - mm_cache["ts"]) > 2.0 or not mm_cache["png"]:
                        try:
                            mm_cache["png"] = bridge.minimap.render_png(mode="kanto")
                            mm_cache["ts"] = now_t
                        except Exception:
                            pass
                    png = mm_cache["png"]
                if png:
                    self._send(200, "image/png", png)
                else:
                    self._send(503, "text/plain", b"map not ready")
            elif path == "/monitors":
                self._send(200, "application/json", json.dumps(list_monitors()).encode("utf-8"))
            elif path.startswith("/sprite/"):
                try:
                    sid = int(path.rsplit("/", 1)[-1].split(".")[0])
                except ValueError:
                    self._send(404, "text/plain", b"bad sprite id")
                    return
                data = sprite_bytes(sid)
                self._send(200 if data else 204, "image/png", data)
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(length, 500_000)) if length else b"{}"
            try:
                payload = json.loads(raw or b"{}")
            except Exception:
                payload = {}
            if path == "/takeover":
                on = bool(payload.get("on"))
                bridge.set_takeover(on)
                self._send(200, "application/json", json.dumps({"takeover": on}).encode("utf-8"))
            elif path == "/key":
                bridge.key_event(str(payload.get("key", "")), bool(payload.get("down")))
                self._send(200, "application/json", b'{"ok":true}')
            elif path == "/monitor":
                name = str(payload.get("name", ""))
                bridge.move_kiosk(name)
                self._send(200, "application/json", json.dumps({"monitor": name}).encode("utf-8"))
            else:
                self._send(404, "text/plain", b"not found")

    class ControlHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = CONTROL_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/state":
                self._send_json(200, bridge.build_control_api_state())
            elif path == "/api/raw":
                # Read-only diagnostic: live callback2 / battler controller funcs / menu cursors.
                try:
                    import struct as _st
                    dec = engine.decoder
                    sym = dec.symbols
                    raw = dec.bus.read_multi([
                        (sym.addr("gMain") + 0x04, 8),
                        (sym.addr("gBattlerControllerFuncs"), 16),
                        (sym.addr("gActionSelectionCursor"), 4),
                        (sym.addr("gMoveSelectionCursor"), 4),
                        (sym.addr("gPartyMenu"), 12),
                        (sym.addr("gMain") + 0x439, 1),
                    ])
                    names_by_addr: Dict[int, List[str]] = {}
                    for nm in list(getattr(sym, "_addrs", {}).keys()):
                        for a in sym.addrs(nm):
                            names_by_addr.setdefault(a, []).append(nm)
                    cb2 = _st.unpack("<I", raw[0][:4])[0] & ~1
                    ctrls = [_st.unpack_from("<I", raw[1], i * 4)[0] & ~1 for i in range(4)]
                    in_battle_flag = bool(raw[5][0] & 0x02)
                    if not in_battle_flag:
                        raw_ui = "OVERWORLD"
                    elif cb2 in sym.party_menu_cb2s():
                        raw_ui = "PARTY_MENU"
                    elif cb2 in sym.bag_menu_cb2s():
                        raw_ui = "BAG_MENU"
                    elif cb2 == sym.addr("BattleMainCB2") and ctrls[0] in sym.addrs("HandleInputChooseAction"):
                        raw_ui = "BATTLE_ACTION"
                    elif cb2 == sym.addr("BattleMainCB2") and ctrls[0] in sym.addrs("HandleInputChooseMove"):
                        raw_ui = "BATTLE_MOVE"
                    elif cb2 == sym.addr("BattleMainCB2") and ctrls[0] in sym.addrs("HandleInputChooseTarget"):
                        raw_ui = "BATTLE_TARGET"
                    else:
                        raw_ui = "BATTLE_TEXT"
                    self._send_json(200, {
                        "raw_ui": raw_ui,
                        "cb2": cb2,
                        "cb2_names": names_by_addr.get(cb2, []),
                        "controllers": ctrls,
                        "controller_names": [names_by_addr.get(c, []) for c in ctrls],
                        "action_cursor": list(raw[2]),
                        "move_cursor": list(raw[3]),
                        "party_menu": raw[4].hex(),
                        "in_battle_flag": raw[5][0],
                        "expected": {
                            "BattleMainCB2": sym.addr("BattleMainCB2"),
                            "HandleInputChooseAction": sorted(sym.addrs("HandleInputChooseAction")),
                            "party_menu_cb2s": sorted(sym.party_menu_cb2s()),
                        },
                    })
                except Exception as exc:  # pragma: no cover - diagnostic only
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            elif path == "/api/history":
                self._send_json(200, {"history": engine.get_history(600)})
            elif path == "/api/notebook":
                self._send_json(200, {
                    "notes": engine.memory.notebook.to_list(),
                    "max_notes": engine.memory.notebook.MAX_NOTES,
                    "recent_dialogues": engine.memory.recent_dialogues,
                })
            elif path == "/api/atlas":
                self._send_json(200, {"maps": {k: v.to_dict() for k, v in engine.atlas.maps.items()}})
            elif path == "/api/memory":
                self._send_json(200, {
                    "field_notes": engine.memory.notebook.to_list(),
                    "recent_dialogues": engine.memory.recent_dialogues,
                    "trainers": {k: v.to_dict() for k, v in engine.memory.trainers.items()},
                    "after_action_reports": engine.memory.after_action_reports,
                })
            elif path == "/api/screen.png":
                png = frame_cache.get_png()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
            elif path == "/api/minimap.png":
                qs = parse_qs(urlparse(self.path).query)
                mode = (qs.get("mode") or ["kanto"])[0]
                png = bridge.minimap.render_png(mode=mode)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
            elif path.startswith("/sprite/"):
                try:
                    sid = int(path.rsplit("/", 1)[-1].split(".")[0])
                except ValueError:
                    self._send_json(404, {"error": "bad sprite id"})
                    return
                data = sprite_bytes(sid)
                self.send_response(200 if data else 204)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            # Port 8770 is strictly read-only: no nudges, plan edits, or instructions allowed!
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(min(length, 100_000))
            self._send_json(403, {"error": "Observer UI on port 8770 is strictly read-only."})

    srv_stream = ReusableHTTPServer(("0.0.0.0", stream_port), StreamHandler)
    srv_ui = ReusableHTTPServer(("0.0.0.0", ui_port), ControlHandler)
    threading.Thread(target=srv_stream.serve_forever, daemon=True, name="v2-http-stream").start()
    threading.Thread(target=srv_ui.serve_forever, daemon=True, name="v2-http-ui").start()
    return srv_stream, srv_ui

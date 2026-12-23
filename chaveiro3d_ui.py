#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interface visual local para o chaveiro3d.py.
Criado por Leonardo Vieira.


"""
import base64
import contextlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chaveiro3d

HOST = "127.0.0.1"
PORT = 8765
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Chaveiros3D")
os.makedirs(OUTPUT_DIR, exist_ok=True)
GEN_LOCK = threading.Lock()


def open_in_os(path, reveal=False):
    system = platform.system()
    if system == "Darwin":
        cmd = ["open", "-R", path] if reveal else ["open", path]
        subprocess.Popen(cmd)
    elif system == "Windows":
        if reveal:
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        else:
            os.startfile(path)
    else:
        target = os.path.dirname(path) if reveal else path
        subprocess.Popen(["xdg-open", target])


def safe_filename(name):
    base = os.path.splitext(os.path.basename(name))[0]
    base = re.sub(r"[^a-zA-Z0-9_\-]+", "_", base).strip("_")
    return base or "logo"


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Chaveiro 3D — Criado por Leonardo Vieira</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #0b1220;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #00ae42;
    --accent-hover: #00c84c;
    --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.4;
  }
  header {
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    background: var(--panel-2);
  }
  .header-title {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  header h1 { margin: 0; font-size: 18px; display: flex; align-items: center; gap: 10px; }
  .author-tag {
    font-size: 12px;
    color: var(--muted);
  }
  .author-tag strong {
    color: #e2e8f0;
    font-weight: 600;
  }
  .badge {
    background: rgba(0, 174, 66, 0.15);
    color: #4ade80;
    border: 1px solid rgba(0, 174, 66, 0.4);
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
  }
  .layout {
    flex: 1;
    width: 100%;
    display: grid;
    grid-template-columns: 440px 1fr;
    gap: 20px;
    padding: 20px 24px;
    max-width: 1440px;
    margin: 0 auto;
  }
  @media (max-width: 960px) {
    .layout { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 16px;
  }
  .card h2 {
    margin: 0 0 12px 0;
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }
  .dropzone {
    border: 2px dashed var(--border);
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    cursor: pointer;
    transition: border-color .2s, background .2s;
    background: var(--panel-2);
  }
  .dropzone.dragover {
    border-color: var(--accent);
    background: rgba(0, 174, 66, 0.08);
  }
  .dropzone input { display: none; }
  .dropzone p { margin: 6px 0 0; font-size: 13px; color: var(--muted); }
  .logo-preview-wrap {
    margin-top: 12px;
    display: none;
    text-align: center;
  }
  .logo-preview-wrap img {
    max-width: 100%;
    max-height: 180px;
    border-radius: 6px;
    background: repeating-conic-gradient(#334155 0% 25%, #1e293b 0% 50%) 50% / 16px 16px;
    cursor: crosshair;
  }
  .coord-hint {
    font-size: 12px;
    color: var(--muted);
    margin-top: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  .row-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-bottom: 12px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  input[type="number"], input[type="text"], select, textarea {
    width: 100%;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
    outline: none;
  }
  input:focus, select:focus, textarea:focus { border-color: var(--accent); }
  textarea { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; resize: vertical; }
  .ams-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .ams-slot {
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
  }
  .ams-slot.disabled { opacity: 0.45; }
  .ams-slot input[type="color"] {
    width: 32px;
    height: 32px;
    border: none;
    background: none;
    cursor: pointer;
    padding: 0;
  }
  .ams-slot input[type="text"] {
    padding: 5px 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    text-transform: uppercase;
  }
  .ams-label { font-size: 11px; color: var(--muted); font-weight: 600; min-width: 38px; }
  .range-wrap { display: flex; align-items: center; gap: 10px; }
  .range-wrap input[type="range"] { flex: 1; accent-color: var(--accent); }
  .range-wrap input[type="number"] { width: 76px; }
  details {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 16px;
  }
  details summary {
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    user-select: none;
  }
  details[open] summary { margin-bottom: 12px; color: var(--text); }
  .btn {
    width: 100%;
    padding: 12px 16px;
    border: none;
    border-radius: 10px;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
    background: var(--accent);
    color: #fff;
    transition: background .15s, opacity .15s;
  }
  .btn:hover { background: var(--accent-hover); }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-secondary {
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 13px;
    padding: 9px 14px;
    width: auto;
  }
  .btn-secondary:hover { border-color: var(--accent); background: #162033; }
  .preview-box {
    background: #d0d0d0;
    border-radius: 10px;
    min-height: 360px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .preview-box img { max-width: 100%; max-height: 520px; display: block; }
  .preview-empty { color: #475569; font-size: 14px; text-align: center; padding: 30px; }
  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
  }
  .log-box {
    margin-top: 14px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    white-space: pre-wrap;
    color: #cbd5e1;
    max-height: 220px;
    overflow-y: auto;
  }
  .log-box.error { border-color: var(--danger); color: #fca5a5; }
  .spinner {
    display: none;
    width: 18px; height: 18px;
    border: 2px solid rgba(255,255,255,0.3);
    border-top-color: #fff;
    border-radius: 50%;
    animation: spin .7s linear infinite;
    vertical-align: middle;
    margin-right: 8px;
  }
  footer {
    border-top: 1px solid var(--border);
    background: var(--panel-2);
    padding: 12px 24px;
    text-align: center;
    font-size: 12px;
    color: var(--muted);
  }
  footer strong { color: #e2e8f0; }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<header>
  <div class="header-title">
    <h1>🔑 Gerador de Chaveiros 3D <span class="badge">Bambu Lab P1S • 0.16mm</span></h1>
    <div class="author-tag">Criado por <strong>Leonardo Vieira</strong></div>
  </div>
  <span style="font-size:12px;color:var(--muted);">Pasta de saída: <code>~/Chaveiros3D</code></span>
</header>

<div class="layout">
  <!-- COLUNA ESQUERDA: CONTROLES -->
  <div>
    <div class="card">
      <h2>1. Logo (PNG, JPG ou PDF)</h2>
      <div class="dropzone" id="dropzone">
        <input type="file" id="fileInput" accept=".png,.jpg,.jpeg,.webp,.pdf">
        <strong id="fileLabel">Clique ou arraste a logo aqui</strong>
        <p>Formatos aceitos: PNG, JPG, PDF</p>
      </div>
      <div class="logo-preview-wrap" id="logoPreviewWrap">
        <img id="logoPreviewImg" alt="Logo selecionada">
        <div class="coord-hint" id="coordHint">Passe o mouse na logo para ver coordenadas (X, Y)</div>
      </div>
    </div>

    <div class="card">
      <h2>2. Cores dos Filamentos (ordem do AMS)</h2>
      <div class="ams-grid" id="amsGrid"></div>
    </div>

    <div class="card">
      <h2>3. Tamanho, Modo e Furo</h2>
      <div style="margin-bottom: 12px;">
        <label for="widthNum">Largura da logo (mm)</label>
        <div class="range-wrap">
          <input type="range" id="widthRange" min="35" max="150" step="1" value="80">
          <input type="number" id="widthNum" min="20" max="220" step="1" value="80">
        </div>
      </div>

      <div class="row">
        <div>
          <label for="modeSelect">Modo</label>
          <select id="modeSelect">
            <option value="simple">Simples (base + relevo)</option>
            <option value="plate">Placa (borda + placa + relevo)</option>
          </select>
        </div>
        <div id="plateWrap" style="display:none;">
          <label for="plateSlot">Cor da placa (AMS)</label>
          <select id="plateSlot">
            <option value="1">Slot 1</option>
            <option value="2">Slot 2</option>
            <option value="3">Slot 3</option>
            <option value="4">Slot 4</option>
          </select>
        </div>
      </div>

      <div class="row">
        <div>
          <label for="baseSlot">Cor da base / borda</label>
          <select id="baseSlot">
            <option value="auto">Automático (mais escura)</option>
            <option value="1">Slot 1</option>
            <option value="2">Slot 2</option>
            <option value="3">Slot 3</option>
            <option value="4">Slot 4</option>
          </select>
        </div>
        <div>
          <label for="bgMode">Fundo da imagem</label>
          <select id="bgMode">
            <option value="auto">Automático</option>
            <option value="alpha">Transparente (alpha)</option>
            <option value="white">Branco</option>
            <option value="black">Preto</option>
          </select>
        </div>
      </div>

      <div class="row">
        <div>
          <label for="holePos">Furo da argola</label>
          <select id="holePos">
            <option value="top-left">Superior esquerdo</option>
            <option value="top-right">Superior direito</option>
            <option value="left">Esquerda</option>
            <option value="right">Direita</option>
            <option value="top">Topo</option>
            <option value="bottom">Base</option>
            <option value="none">Sem furo</option>
          </select>
        </div>
        <div>
          <label for="holeD">Diâmetro do furo (mm)</label>
          <input type="number" id="holeD" value="4.2" step="0.1" min="2" max="10">
        </div>
      </div>
    </div>

    <details>
      <summary>⚙️ Ajustes avançados (relevo, detalhes, ícones, texto)</summary>
      <div class="row-3">
        <div><label>Base (mm)</label><input type="number" id="baseThickness" value="1.32" step="0.16"></div>
        <div><label>Relevo (mm)</label><input type="number" id="relief" value="0.8" step="0.16"></div>
        <div><label>Margem (mm)</label><input type="number" id="margin" value="1.6" step="0.2"></div>
      </div>
      <div class="row-3">
        <div><label>Borda placa</label><input type="number" id="rim" value="2.0" step="0.2"></div>
        <div><label>Suavizar</label><input type="number" id="smooth" value="3.0" step="0.5"></div>
        <div><label>Arredondar</label><input type="number" id="round" value="2.0" step="0.5"></div>
      </div>
      <div class="row-3">
        <div><label>Detalhe mín.</label><input type="number" id="minFeature" value="0.4" step="0.05"></div>
        <div><label>Área mín.</label><input type="number" id="minArea" value="0.6" step="0.05"></div>
        <div><label>Nível preto</label><input type="number" id="blackLevel" value="22" step="1"></div>
      </div>
      <div class="row">
        <div><label>Cortar filete borda (mm)</label><input type="number" id="trimEdge" value="0.0" step="0.2"></div>
        <div><label>Nome de saída (opcional)</label><input type="text" id="outName" placeholder="ex: meu_chaveiro"></div>
      </div>
      <div style="margin-bottom:8px;">
        <label>Apagar regiões (--erase, 1 por linha: x0,y0,x1,y1[,slot])</label>
        <textarea id="eraseLines" rows="2" placeholder="0.33,0.77,0.80,0.97,2"></textarea>
      </div>
      <div style="margin-bottom:8px;">
        <label>Ícones limpos (--icon, 1 por linha: whatsapp|instagram:X,Y,DIAM[,slot])</label>
        <textarea id="iconLines" rows="2" placeholder="whatsapp:0.05,0.873,3.9"></textarea>
      </div>
      <div>
        <label>Textos limpos (--text, 1 por linha: TEXTO|X,Y,ALTURA[,slot])</label>
        <textarea id="textLines" rows="2" placeholder="(88) 99999-9999|0.59,0.865,3.4"></textarea>
      </div>
    </details>

    <button class="btn" id="genBtn">
      <span class="spinner" id="spinner"></span>
      <span id="genBtnText">Gerar Chaveiro (.3mf)</span>
    </button>
  </div>

  <!-- COLUNA DIREITA: PRÉVIA E LOG -->
  <div>
    <div class="card">
      <h2>Prévia do Chaveiro</h2>
      <div class="preview-box" id="previewBox">
        <div class="preview-empty">Selecione uma logo e clique em <strong>Gerar Chaveiro (.3mf)</strong> para visualizar a prévia aqui.</div>
      </div>
      <div class="actions" id="resultActions" style="display:none;">
        <button class="btn btn-secondary" id="openStudioBtn">🖨️ Abrir no Bambu Studio</button>
        <button class="btn btn-secondary" id="revealBtn">📁 Mostrar na pasta</button>
        <a class="btn btn-secondary" id="downloadLink" style="text-decoration:none;" download>⬇️ Baixar .3mf</a>
      </div>
      <div class="log-box" id="logBox" style="display:none;"></div>
    </div>
  </div>
</div>

<footer>
  Criado por <strong>Leonardo Vieira</strong> • Gerador de Chaveiros 3D para Bambu Lab P1S
</footer>

<script>
const defaultSlots = [
  { enabled: true,  color: "#FFFFFF" },
  { enabled: true,  color: "#161616" },
  { enabled: true,  color: "#F47B20" },
  { enabled: false, color: "#E8231C" }
];

const amsGrid = document.getElementById("amsGrid");
defaultSlots.forEach((slot, idx) => {
  const div = document.createElement("div");
  div.className = "ams-slot" + (slot.enabled ? "" : " disabled");
  div.innerHTML = `
    <input type="checkbox" id="amsEn${idx}" ${slot.enabled ? "checked" : ""}>
    <span class="ams-label">AMS ${idx + 1}</span>
    <input type="color" id="amsCol${idx}" value="${slot.color}">
    <input type="text" id="amsHex${idx}" value="${slot.color}" maxlength="7">
  `;
  amsGrid.appendChild(div);

  const chk = div.querySelector(`#amsEn${idx}`);
  const col = div.querySelector(`#amsCol${idx}`);
  const hex = div.querySelector(`#amsHex${idx}`);

  chk.addEventListener("change", () => div.classList.toggle("disabled", !chk.checked));
  col.addEventListener("input", () => { hex.value = col.value.toUpperCase(); chk.checked = true; div.classList.remove("disabled"); });
  hex.addEventListener("input", () => {
    if (/^#[0-9A-Fa-f]{6}$/.test(hex.value)) {
      col.value = hex.value;
      chk.checked = true;
      div.classList.remove("disabled");
    }
  });
});

const widthRange = document.getElementById("widthRange");
const widthNum = document.getElementById("widthNum");
widthRange.addEventListener("input", () => widthNum.value = widthRange.value);
widthNum.addEventListener("input", () => widthRange.value = widthNum.value);

document.getElementById("modeSelect").addEventListener("change", (e) => {
  document.getElementById("plateWrap").style.display = e.target.value === "plate" ? "block" : "none";
});

let selectedFile = null;
let selectedDataUrl = null;
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const fileLabel = document.getElementById("fileLabel");
const logoPreviewWrap = document.getElementById("logoPreviewWrap");
const logoPreviewImg = document.getElementById("logoPreviewImg");
const coordHint = document.getElementById("coordHint");

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  selectedFile = file;
  fileLabel.textContent = "Arquivo: " + file.name;
  const reader = new FileReader();
  reader.onload = (e) => {
    selectedDataUrl = e.target.result;
    if (file.type.startsWith("image/")) {
      logoPreviewImg.src = selectedDataUrl;
      logoPreviewWrap.style.display = "block";
    } else {
      logoPreviewWrap.style.display = "none";
    }
  };
  reader.readAsDataURL(file);
}

logoPreviewImg.addEventListener("mousemove", (e) => {
  const rect = logoPreviewImg.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width).toFixed(3);
  const y = ((e.clientY - rect.top) / rect.height).toFixed(3);
  coordHint.textContent = `Coordenada: X=${x}, Y=${y}`;
});

let lastOutputFile = null;
const genBtn = document.getElementById("genBtn");
const spinner = document.getElementById("spinner");
const genBtnText = document.getElementById("genBtnText");
const previewBox = document.getElementById("previewBox");
const logBox = document.getElementById("logBox");
const resultActions = document.getElementById("resultActions");

genBtn.addEventListener("click", async () => {
  if (!selectedFile || !selectedDataUrl) {
    alert("Selecione uma logo (PNG, JPG ou PDF) primeiro.");
    return;
  }

  const colors = [];
  for (let i = 0; i < 4; i++) {
    if (document.getElementById(`amsEn${i}`).checked) {
      colors.push(document.getElementById(`amsHex${i}`).value.trim());
    }
  }
  if (colors.length < 2) {
    alert("Ative pelo menos 2 cores de filamento no AMS.");
    return;
  }

  const payload = {
    filename: selectedFile.name,
    file_b64: selectedDataUrl.split(",")[1],
    colors,
    width: parseFloat(widthNum.value),
    mode: document.getElementById("modeSelect").value,
    plate: document.getElementById("plateSlot").value,
    base: document.getElementById("baseSlot").value,
    bg: document.getElementById("bgMode").value,
    hole: document.getElementById("holePos").value,
    hole_d: parseFloat(document.getElementById("holeD").value),
    base_thickness: parseFloat(document.getElementById("baseThickness").value),
    relief: parseFloat(document.getElementById("relief").value),
    margin: parseFloat(document.getElementById("margin").value),
    rim: parseFloat(document.getElementById("rim").value),
    smooth: parseFloat(document.getElementById("smooth").value),
    round: parseFloat(document.getElementById("round").value),
    min_feature: parseFloat(document.getElementById("minFeature").value),
    min_area: parseFloat(document.getElementById("minArea").value),
    black_level: parseFloat(document.getElementById("blackLevel").value),
    trim_edge: parseFloat(document.getElementById("trimEdge").value),
    out_name: document.getElementById("outName").value.trim(),
    erase: document.getElementById("eraseLines").value.split("\n").map(s => s.trim()).filter(Boolean),
    icon: document.getElementById("iconLines").value.split("\n").map(s => s.trim()).filter(Boolean),
    text: document.getElementById("textLines").value.split("\n").map(s => s.trim()).filter(Boolean)
  };

  genBtn.disabled = true;
  spinner.style.display = "inline-block";
  genBtnText.textContent = "Processando geometria 3D...";
  logBox.style.display = "none";
  logBox.classList.remove("error");

  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();

    if (!data.ok) {
      logBox.textContent = data.error || "Erro ao gerar o chaveiro.";
      logBox.classList.add("error");
      logBox.style.display = "block";
      resultActions.style.display = "none";
    } else {
      previewBox.innerHTML = `<img src="data:image/png;base64,${data.preview_b64}" alt="Prévia do chaveiro">`;
      logBox.textContent = data.log;
      logBox.style.display = "block";
      lastOutputFile = data.output_file;
      document.getElementById("downloadLink").href = `/download?file=${encodeURIComponent(lastOutputFile)}`;
      document.getElementById("downloadLink").download = lastOutputFile;
      resultActions.style.display = "flex";
    }
  } catch (err) {
    logBox.textContent = "Erro de comunicação com o servidor local: " + err.message;
    logBox.classList.add("error");
    logBox.style.display = "block";
  } finally {
    genBtn.disabled = false;
    spinner.style.display = "none";
    genBtnText.textContent = "Gerar Chaveiro (.3mf)";
  }
});

document.getElementById("openStudioBtn").addEventListener("click", () => {
  if (lastOutputFile) fetch("/open", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ file: lastOutputFile, reveal: false }) });
});
document.getElementById("revealBtn").addEventListener("click", () => {
  if (lastOutputFile) fetch("/open", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ file: lastOutputFile, reveal: true }) });
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/download":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = os.path.basename(qs.get("file", [""])[0])
            fpath = os.path.join(OUTPUT_DIR, fname)
            if not fname or not os.path.isfile(fpath):
                self.send_error(404, "Arquivo nao encontrado")
                return
            with open(fpath, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))

        if self.path == "/open":
            fname = os.path.basename(data.get("file", ""))
            fpath = os.path.join(OUTPUT_DIR, fname)
            if os.path.isfile(fpath):
                open_in_os(fpath, reveal=bool(data.get("reveal")))
                self.send_json({"ok": True})
            else:
                self.send_json({"ok": False, "error": "Arquivo nao encontrado"}, 404)
            return

        if self.path == "/generate":
            tmp_dir = tempfile.mkdtemp(prefix="chaveiro_ui_")
            orig_name = data.get("filename", "logo.png")
            ext = os.path.splitext(orig_name)[1].lower() or ".png"
            tmp_logo = os.path.join(tmp_dir, "input" + ext)
            with open(tmp_logo, "wb") as f:
                f.write(base64.b64decode(data["file_b64"]))

            out_base = safe_filename(data.get("out_name") or orig_name)
            out_file = f"{out_base}_chaveiro.3mf"
            out_path = os.path.join(OUTPUT_DIR, out_file)

            args = [
                "chaveiro3d.py", tmp_logo,
                "-o", out_path,
                "--width", str(data["width"]),
                "--colors", ",".join(data["colors"]),
                "--bg", str(data["bg"]),
                "--hole", str(data["hole"]),
                "--hole-d", str(data["hole_d"]),
                "--base-thickness", str(data["base_thickness"]),
                "--relief", str(data["relief"]),
                "--margin", str(data["margin"]),
                "--rim", str(data["rim"]),
                "--smooth", str(data["smooth"]),
                "--round", str(data["round"]),
                "--min-feature", str(data["min_feature"]),
                "--min-area", str(data["min_area"]),
                "--black-level", str(data["black_level"]),
                "--trim-edge", str(data["trim_edge"]),
            ]

            if data.get("base") and data["base"] != "auto":
                args += ["--base", str(data["base"])]
            if data.get("mode") == "plate":
                args += ["--plate", str(data["plate"])]
            for item in data.get("erase", []):
                args += ["--erase", item]
            for item in data.get("icon", []):
                args += ["--icon", item]
            for item in data.get("text", []):
                args += ["--text", item]

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with GEN_LOCK:
                old_argv = sys.argv
                sys.argv = args
                try:
                    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                        chaveiro3d.main()
                except SystemExit as e:
                    if e.code not in (None, 0):
                        err = (buf_err.getvalue() or buf_out.getvalue() or str(e)).strip()
                        self.send_json({"ok": False, "error": err})
                        return
                except Exception as e:
                    self.send_json({"ok": False, "error": str(e)})
                    return
                finally:
                    sys.argv = old_argv

            prev_path = os.path.splitext(out_path)[0] + "_previa.png"
            prev_b64 = ""
            if os.path.isfile(prev_path):
                with open(prev_path, "rb") as f:
                    prev_b64 = base64.b64encode(f.read()).decode("ascii")

            self.send_json({
                "ok": True,
                "output_file": out_file,
                "preview_b64": prev_b64,
                "log": buf_out.getvalue().strip()
            })
            return

        self.send_error(404)


if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    print("==============================================")
    print("  Gerador de Chaveiros 3D — Bambu Lab P1S")
    print("  Criado por Leonardo Vieira")
    print(f"  Acesse: {url}  (Ctrl+C para encerrar)")
    print(f"  Arquivos salvos em: {OUTPUT_DIR}")
    print("==============================================")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrado.")
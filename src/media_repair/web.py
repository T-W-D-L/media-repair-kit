from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from media_repair.ffmpeg_utils import (
    check_deepfilternet_available,
    check_nvenc_available,
    find_binary,
)
from media_repair.pipeline import diagnose_path, repair_single_file
from media_repair.schemas import HwAccelMode, RepairPreset, VideoCompressMode

WEB_WORKSPACE = Path.cwd() / "web_workspace"
UPLOAD_DIR = WEB_WORKSPACE / "uploads"
REPAIRED_DIR = WEB_WORKSPACE / "repaired"

app = FastAPI(title="media-repair-kit Web UI", version="0.1.0")

# In-memory index for current session files (id -> Path)
_FILES: dict[str, Path] = {}

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>media-repair-kit 地端影音診斷與修復工具</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --card2: #0b1220;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container { max-width: 1040px; margin: 0 auto; padding: 28px 20px 60px; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 1.5rem; font-weight: 700; }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 12px;
      padding: 36px 20px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.2s, background 0.2s;
      background: var(--card2);
    }
    .dropzone.dragover { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }
    .dropzone input { display: none; }
    .btn {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.95rem;
      transition: background 0.15s;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .btn:hover { background: var(--accent-hover); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-secondary { background: #334155; color: var(--text); }
    .btn-secondary:hover { background: #475569; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 12px; }
    .metric { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    .metric .label { font-size: 0.8rem; color: var(--muted); }
    .metric .val { font-size: 1.15rem; font-weight: 600; margin-top: 2px; }
    .badge {
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 700;
      text-transform: uppercase;
    }
    .sev-ok { background: rgba(34, 197, 94, 0.18); color: var(--ok); }
    .sev-info { background: rgba(56, 189, 248, 0.18); color: var(--accent); }
    .sev-warning { background: rgba(245, 158, 11, 0.18); color: var(--warn); }
    .sev-critical { background: rgba(239, 68, 68, 0.18); color: var(--err); }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: end; margin-top: 12px; }
    label.field { display: flex; flex-direction: column; gap: 6px; font-size: 0.85rem; color: var(--muted); }
    select, input[type="file"] {
      background: var(--card2); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 9px 12px; font-size: 0.92rem;
    }
    .players { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-top: 16px; }
    .player-box { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    video, audio { width: 100%; margin-top: 8px; border-radius: 8px; }
    .hidden { display: none; }
    .status-msg { margin-top: 12px; font-size: 0.92rem; color: var(--accent); }
  </style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>media-repair-kit 地端影音診斷與修復</h1>
      <div class="subtitle">所有檔案皆在本機處理，絕不對外上傳，以「保留原本聲音」與「無損結構修復」為核心</div>
    </div>
  </header>

  <div class="card">
    <div id="dropzone" class="dropzone">
      <input type="file" id="fileInput" accept="video/*,audio/*,.mp4,.mov,.mkv,.avi,.wmv,.ts,.flv,.wav,.mp3,.m4a,.flac,.ogg" />
      <div style="font-size: 1.1rem; font-weight: 600; margin-bottom: 6px;">拖曳影音檔案到這裡，或點擊選擇檔案</div>
      <div style="color: var(--muted); font-size: 0.88rem;">支援 MP4 / MOV / MKV / AVI / WMV / TS / WAV / MP3 / M4A 等格式</div>
    </div>
    <div id="uploadStatus" class="status-msg hidden"></div>
  </div>

  <div id="diagnosisCard" class="card hidden">
    <h2 style="margin-top:0; font-size:1.15rem;">1. 四層檔案診斷報告</h2>
    <div class="grid" id="metricsGrid"></div>
    <table>
      <thead>
        <tr><th>嚴重度</th><th>代碼</th><th>診斷說明</th><th>建議處置</th></tr>
      </thead>
      <tbody id="findingsBody"></tbody>
    </table>
  </div>

  <div id="repairCard" class="card hidden">
    <h2 style="margin-top:0; font-size:1.15rem;">2. 選擇修復模式並執行</h2>
    <div class="controls">
      <label class="field">
        修復策略 (Preset)
        <select id="presetSelect">
          <option value="auto">auto（依診斷自動選擇最佳原聲方案）</option>
          <option value="voice-clean">voice-clean（免AI精修：人聲頻段聚焦 + 句間底噪抑制）</option>
          <option value="denoise-ai">denoise-ai（RNNoise 神經網路除噪，適合人聲外雜音）</option>
          <option value="gentle">gentle（原聲保真：去低頻風聲 + 拉升人聲 + -16 LUFS）</option>
          <option value="channel-fix">channel-fix（僅無損修復單邊無聲 / 反相抵銷）</option>
          <option value="denoise-light">denoise-light（中度背景雜訊溫和降噪）</option>
          <option value="remux">remux（僅無損重封裝 + faststart）</option>
          <option value="transcode">transcode（容錯轉碼為標準 H.264/AAC MP4）</option>
          <option value="untrunc">untrunc（救回缺 moov 截斷檔，需參考檔）</option>
        </select>
      </label>
      <label class="field">
        影片壓縮 (維持原畫質/原聲)
        <select id="compressSelect">
          <option value="none">不壓縮（原畫質直通 -c:v copy）</option>
          <option value="hevc">H.265 / HEVC（推薦：省 40%~65% 體積，高相容）</option>
          <option value="av1">AV1（RTX 5060 硬體加速：極致省 55%~75% 體積）</option>
          <option value="h264">H.264（最高相容：LINE / 舊裝置皆可播）</option>
        </select>
      </label>
      <label class="field" id="attenWrapper" style="display:none;">
        AI 降噪強度 (<span id="attenVal">18</span> dB)
        <input type="range" id="attenRange" min="6" max="30" value="18" />
      </label>
      <label class="field">
        硬體加速
        <select id="hwaccelSelect">
          <option value="auto">auto（自動偵測 NVENC）</option>
          <option value="cpu">cpu（CPU 編碼）</option>
          <option value="nvenc">nvenc（NVIDIA GPU）</option>
        </select>
      </label>
      <label class="field" id="refFileWrapper">
        參考正常檔 (僅 untrunc 需要)
        <input type="file" id="refFileInput" accept=".mp4,.mov,.m4v" />
      </label>
      <button id="repairBtn" class="btn">開始修復</button>
    </div>
    <div id="capBadge" style="margin-top:10px; font-size:0.84rem; color:var(--muted);"></div>
    <div id="repairStatus" class="status-msg hidden"></div>
  </div>

  <div id="resultCard" class="card hidden">
    <h2 style="margin-top:0; font-size:1.15rem;">3. 修復前後對比與試聽下載</h2>
    <div class="grid" id="verifyGrid"></div>
    <div class="players" id="playersBox"></div>
    <div style="margin-top: 16px;">
      <a id="downloadLink" class="btn" href="#" download>下載修復後檔案</a>
    </div>
  </div>
</div>

<script>
  let currentFileId = null;
  let currentHasVideo = false;

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const uploadStatus = document.getElementById("uploadStatus");
  const diagnosisCard = document.getElementById("diagnosisCard");
  const repairCard = document.getElementById("repairCard");
  const resultCard = document.getElementById("resultCard");
  const repairBtn = document.getElementById("repairBtn");
  const repairStatus = document.getElementById("repairStatus");

  const presetSelect = document.getElementById("presetSelect");
  const attenWrapper = document.getElementById("attenWrapper");
  const attenRange = document.getElementById("attenRange");
  const attenVal = document.getElementById("attenVal");

  presetSelect.addEventListener("change", () => {
    attenWrapper.style.display = presetSelect.value === "denoise-ai" ? "flex" : "none";
  });
  attenRange.addEventListener("input", () => {
    attenVal.textContent = attenRange.value;
  });

  fetch("/api/capabilities").then(r => r.json()).then(cap => {
    const df = cap.deepfilternet_available ? "RNNoise AI 降噪: 已就緒" : "RNNoise AI 降噪: 未就緒";
    const nv = cap.nvenc_available ? "RTX NVENC 硬體壓縮: 已就緒" : "NVENC: CPU 模式";
    document.getElementById("capBadge").textContent = `系統能力：${df} ｜ ${nv}`;
  }).catch(() => {});

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleUpload(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) handleUpload(fileInput.files[0]);
  });

  async function handleUpload(file) {
    uploadStatus.classList.remove("hidden");
    uploadStatus.textContent = `正在上傳並解析「${file.name}」...`;
    diagnosisCard.classList.add("hidden");
    repairCard.classList.add("hidden");
    resultCard.classList.add("hidden");

    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/inspect", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "解析失敗");
      currentFileId = data.file_id;
      renderDiagnosis(data.report, file.name);
      uploadStatus.textContent = `已完成解析：${file.name}`;
    } catch (err) {
      uploadStatus.textContent = `錯誤：${err.message}`;
    }
  }

  function renderDiagnosis(rep, filename) {
    const c = rep.container;
    const fmt = rep.format_info;
    const d = rep.decode_scan;
    const a = rep.audio_metrics;
    currentHasVideo = (fmt.video_streams || []).length > 0;

    const metrics = [
      ["容器 / Magic", `${c.detected_magic} (${c.extension})`],
      ["時長", fmt.duration ? `${fmt.duration.toFixed(2)} 秒` : "N/A"],
      ["解碼錯誤數", `${d.error_count} (壞幀 ${d.corrupt_count})`],
      ["整合響度 (LUFS)", a.integrated_lufs != null ? `${a.integrated_lufs.toFixed(1)} LUFS` : "N/A"],
      ["峰值 (True Peak)", a.true_peak_dbtp != null ? `${a.true_peak_dbtp.toFixed(1)} dBTP` : "N/A"],
      ["聲道/相位異常", a.dead_channel ? `單邊無聲 (${a.dead_channel})` : (a.phase_cancelled ? "左右反相抵銷" : "正常")],
    ];
    document.getElementById("metricsGrid").innerHTML = metrics.map(
      ([k, v]) => `<div class="metric"><div class="label">${k}</div><div class="val">${v}</div></div>`
    ).join("");

    document.getElementById("findingsBody").innerHTML = rep.findings.map(f => `
      <tr>
        <td><span class="badge sev-${f.severity}">${f.severity}</span></td>
        <td><code>${f.code}</code></td>
        <td>${f.message}</td>
        <td>${f.recommendation}</td>
      </tr>
    `).join("");

    diagnosisCard.classList.remove("hidden");
    repairCard.classList.remove("hidden");
  }

  repairBtn.addEventListener("click", async () => {
    if (!currentFileId) return;
    repairBtn.disabled = true;
    repairStatus.classList.remove("hidden");
    repairStatus.textContent = "正在修復與增強音訊，請稍候...";
    resultCard.classList.add("hidden");

    const fd = new FormData();
    fd.append("file_id", currentFileId);
    fd.append("preset", document.getElementById("presetSelect").value);
    fd.append("compress", document.getElementById("compressSelect").value);
    fd.append("atten_lim", document.getElementById("attenRange").value);
    fd.append("hwaccel", document.getElementById("hwaccelSelect").value);
    const refInput = document.getElementById("refFileInput");
    if (refInput.files.length) {
      fd.append("ref_file", refInput.files[0]);
    }

    try {
      const res = await fetch("/api/repair", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "修復失敗");
      renderResult(data);
      repairStatus.textContent = "修復與自動驗證完成！";
    } catch (err) {
      repairStatus.textContent = `修復失敗：${err.message}`;
    } finally {
      repairBtn.disabled = false;
    }
  });

  function fmtSize(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function renderResult(data) {
    const v = data.entry.verification;
    const sizeText = v && v.before_size_bytes
      ? `${fmtSize(v.before_size_bytes)} → ${fmtSize(v.after_size_bytes)} (${v.size_reduction_pct >= 0 ? '-' : '+'}${Math.abs(v.size_reduction_pct).toFixed(1)}%)`
      : "N/A";
    const cards = [
      ["套用策略", `${data.entry.container_action_used || "-"} / ${data.entry.preset_used}`],
      ["檔案大小變化", sizeText],
      ["解碼錯誤變化", v ? `${v.before_errors} → ${v.after_errors}` : "N/A"],
      ["響度變化 (LUFS)", v && v.before_lufs != null ? `${v.before_lufs.toFixed(1)} → ${v.after_lufs?.toFixed(1)} LUFS` : "N/A"],
      ["驗證結果", v ? (v.passed ? "PASS (通過)" : "需人工確認") : "完成"],
    ];
    document.getElementById("verifyGrid").innerHTML = cards.map(
      ([k, val]) => `<div class="metric"><div class="label">${k}</div><div class="val">${val}</div></div>`
    ).join("");

    const tag = currentHasVideo ? "video" : "audio";
    document.getElementById("playersBox").innerHTML = `
      <div class="player-box">
        <div style="font-weight:600;">修復前（原始檔）</div>
        <${tag} controls src="/api/media/${data.before_id}"></${tag}>
      </div>
      <div class="player-box">
        <div style="font-weight:600;">修復後（可試聽對比）</div>
        <${tag} controls src="/api/media/${data.after_id}"></${tag}>
      </div>
    `;
    const dl = document.getElementById("downloadLink");
    dl.href = `/api/media/${data.after_id}?download=1`;
    resultCard.classList.remove("hidden");
  }
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


@app.get("/api/capabilities")
def api_capabilities() -> dict:
    ffmpeg_bin = find_binary("ffmpeg")
    return {
        "deepfilternet_available": check_deepfilternet_available(),
        "nvenc_available": check_nvenc_available(ffmpeg_bin) if ffmpeg_bin else False,
    }


@app.post("/api/inspect")
async def api_inspect(file: UploadFile = File(...)) -> dict:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex[:12]
    safe_name = Path(file.filename or "upload.bin").name
    dest = UPLOAD_DIR / f"{file_id}_{safe_name}"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    _FILES[file_id] = dest
    try:
        report = diagnose_path(dest)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"file_id": file_id, "filename": safe_name, "report": report.model_dump(mode="json")}


@app.post("/api/repair")
async def api_repair(
    file_id: str = Form(...),
    preset: RepairPreset = Form(RepairPreset.AUTO),
    compress: VideoCompressMode = Form(VideoCompressMode.NONE),
    atten_lim: float = Form(18.0),
    hwaccel: HwAccelMode = Form(HwAccelMode.AUTO),
    ref_file: Optional[UploadFile] = File(None),
) -> dict:
    src = _FILES.get(file_id)
    if not src or not src.exists():
        raise HTTPException(status_code=404, detail="找不到原始上傳檔案，請重新上傳。")

    ref_path: Optional[Path] = None
    if ref_file is not None and ref_file.filename:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        ref_path = UPLOAD_DIR / f"ref_{uuid.uuid4().hex[:8]}_{Path(ref_file.filename).name}"
        with ref_path.open("wb") as out:
            shutil.copyfileobj(ref_file.file, out)

    REPAIRED_DIR.mkdir(parents=True, exist_ok=True)
    try:
        entry = repair_single_file(
            src,
            out_dir=REPAIRED_DIR,
            preset=preset,
            ref_file=ref_path,
            hwaccel=hwaccel,
            atten_lim_db=atten_lim,
            compress=compress,
            verify=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    after_id = uuid.uuid4().hex[:12]
    _FILES[after_id] = Path(entry.output_path)
    return {
        "before_id": file_id,
        "after_id": after_id,
        "entry": entry.model_dump(mode="json"),
    }


@app.get("/api/media/{media_id}")
def api_media(media_id: str, download: int = 0) -> FileResponse:
    path = _FILES.get(media_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="找不到檔案")
    if download:
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")
    return FileResponse(path)

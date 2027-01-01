# media-repair-kit

本機端影音檔案診斷解析、損壞容器修復與「原聲保真」聲音加強 CLI 工具套件（Python + FFmpeg）。

## 核心特色

1. **四層檔案診斷解析 (`inspect`)**
   - **Layer 1**：二進位 Magic Bytes 與 MP4/MOV Atom (`ftyp` / `moov` / `mdat`) 結構掃描
   - **Layer 2**：`ffprobe` 串流、編碼、VFR 與 A/V Start Time 偏移分析
   - **Layer 3**：`ffmpeg` 全檔解碼完整性掃描與錯誤分類
   - **Layer 4**：聲學量測（EBU R128 `LUFS` / `LRA` / `True Peak`、噪底、削波、單邊靜音、左右聲道反相抵銷檢測）
2. **分級容器修復 (`remux` / `transcode` / `untrunc`)**
   - 優先無損重封裝 (`-c copy -movflags +faststart`)，必要時才進行容錯轉碼，或呼叫 `untrunc` 救援缺少 `moov` atom 的截斷錄影。
3. **原聲保真型聲音加強 (`channel-fix` / `gentle` / `denoise-light` / `denoise-ai`)**
   - 不使用會重新合成人聲、改變音色的生成式 AI；優先解決單邊無聲、反相抵銷與響度不足，並透過兩階段 `loudnorm` 與溫和降噪讓原本的聲音清楚可聽。
4. **非破壞性與批次續傳**
   - 絕不覆寫原檔，支援資料夾批次處理與 `manifest.jsonl` 斷點續傳，並自動輸出修復前後對比驗證報告。

## 快速開始

```powershell
# 1. 檢查環境依賴 (ffmpeg, ffprobe, GPU, untrunc, AI 套件)
uv run mediarepair doctor

# 2. 診斷單一影音檔或整個資料夾
uv run mediarepair inspect "path/to/video.mp4"

# 3. 執行自動修復（預設保留原畫質與原本聲音）
uv run mediarepair repair "path/to/video.mp4" --out ./repaired --preset auto

# 4. 比對修復前後差異
uv run mediarepair verify "path/to/video.mp4" "./repaired/video_repaired.mp4"
```

## 執行測試

```powershell
uv run pytest -v
```

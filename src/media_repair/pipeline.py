from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Optional

from media_repair.advisor import build_diagnosis_report
from media_repair.audio_enhance import enhance_audio
from media_repair.container_repair import (
    build_video_compress_args,
    remux_container,
    repair_with_untrunc,
    transcode_tolerant,
)
from media_repair.ffmpeg_utils import find_binary, run_cmd
from media_repair.probe import inspect_file
from media_repair.schemas import (
    DiagnosisReport,
    HwAccelMode,
    ManifestEntry,
    RepairPreset,
    VerificationResult,
    VideoCompressMode,
)

SUPPORTED_MEDIA_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".wmv",
    ".flv",
    ".ts",
    ".m4v",
    ".3gp",
    ".wav",
    ".mp3",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
}


def collect_media_files(target: Path) -> list[Path]:
    """Collect a single file or all supported media files in a directory."""
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTS
        )
    raise FileNotFoundError(f"找不到檔案或資料夾: {target}")


def diagnose_path(file_path: Path, skip_decode_scan: bool = False) -> DiagnosisReport:
    c_res, f_res, d_res, a_res = inspect_file(file_path, skip_decode_scan=skip_decode_scan)
    return build_diagnosis_report(str(file_path), c_res, f_res, d_res, a_res)


def verify_pair(before_path: Path, after_path: Path) -> VerificationResult:
    """Compare decode errors and acoustic metrics between before and after files."""
    before_rep = diagnose_path(before_path)
    after_rep = diagnose_path(after_path)

    b_size = before_path.stat().st_size
    a_size = after_path.stat().st_size
    size_red: Optional[float] = None
    if b_size > 0:
        size_red = round((1.0 - (a_size / b_size)) * 100.0, 2)

    b_err = before_rep.decode_scan.error_count
    a_err = after_rep.decode_scan.error_count
    b_lufs = before_rep.audio_metrics.integrated_lufs
    a_lufs = after_rep.audio_metrics.integrated_lufs
    b_tp = before_rep.audio_metrics.true_peak_dbtp
    a_tp = after_rep.audio_metrics.true_peak_dbtp
    b_nf = before_rep.audio_metrics.noise_floor_db
    a_nf = after_rep.audio_metrics.noise_floor_db
    b_dur = before_rep.format_info.duration
    a_dur = after_rep.format_info.duration

    notes: list[str] = []
    passed = True

    if a_err > 0 and a_err >= b_err and b_err > 0:
        passed = False
        notes.append(f"解碼錯誤未完全消除 (before={b_err}, after={a_err})")
    if a_tp is not None and a_tp > -0.5:
        notes.append(f"注意 True Peak 偏高 ({a_tp:.2f} dBTP)")
    if after_rep.container.is_empty:
        passed = False
        notes.append("輸出檔案為空")

    return VerificationResult(
        before_path=str(before_path),
        after_path=str(after_path),
        before_errors=b_err,
        after_errors=a_err,
        before_size_bytes=b_size,
        after_size_bytes=a_size,
        size_reduction_pct=size_red,
        before_lufs=b_lufs,
        after_lufs=a_lufs,
        before_true_peak_dbtp=b_tp,
        after_true_peak_dbtp=a_tp,
        before_noise_floor_db=b_nf,
        after_noise_floor_db=a_nf,
        before_duration=b_dur,
        after_duration=a_dur,
        passed=passed,
        notes=notes,
    )


def _load_completed_manifest(manifest_path: Path) -> dict[str, ManifestEntry]:
    completed: dict[str, ManifestEntry] = {}
    if not manifest_path.exists():
        return completed
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = ManifestEntry.model_validate_json(line)
            if entry.status == "completed":
                completed[entry.source_path] = entry
        except Exception:
            continue
    return completed


def _append_manifest(manifest_path: Path, entry: ManifestEntry) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")


def _resolve_output_path(input_path: Path, out_dir: Path, has_video: bool) -> Path:
    ext = input_path.suffix.lower()
    if has_video:
        target_ext = ".mp4"
    elif ext in {".wav", ".flac", ".m4a"}:
        target_ext = ext
    else:
        target_ext = ".m4a"
    return out_dir / f"{input_path.stem}_repaired{target_ext}"


def repair_single_file(
    input_path: Path,
    out_dir: Path,
    preset: RepairPreset = RepairPreset.AUTO,
    ref_file: Optional[Path] = None,
    hwaccel: HwAccelMode = HwAccelMode.AUTO,
    atten_lim_db: float = 18.0,
    compress: VideoCompressMode = VideoCompressMode.NONE,
    verify: bool = True,
) -> ManifestEntry:
    """Inspect, repair, and verify a single media file non-destructively."""
    ffmpeg_bin = find_binary("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("找不到 ffmpeg，請確認已安裝並加入 PATH。")

    if input_path.resolve().parent == out_dir.resolve():
        raise ValueError("輸出目錄不可與原檔目錄完全相同（若檔名衝突會導致誤覆寫），請指定獨立輸出資料夾。")

    stat = input_path.stat()
    report = diagnose_path(input_path)
    plan = report.recommended_plan
    has_video = len(report.format_info.video_streams) > 0
    has_audio = len(report.format_info.audio_streams) > 0

    output_path = _resolve_output_path(input_path, out_dir, has_video=has_video)

    # Determine container action & audio preset
    container_action: Optional[str] = None
    audio_preset: Optional[RepairPreset] = None

    if preset == RepairPreset.AUTO:
        container_action = plan.container_action
        audio_preset = plan.audio_preset
    elif preset in {RepairPreset.REMUX, RepairPreset.TRANSCODE, RepairPreset.UNTRUNC}:
        container_action = preset.value
    else:
        container_action = plan.container_action
        audio_preset = preset

    if report.container.is_empty:
        raise RuntimeError("來源檔案為 0 bytes，無法修復。")

    with tempfile.TemporaryDirectory(prefix="mediarepair_stage_") as stage_dir:
        stage_path = Path(stage_dir)
        current_input = input_path

        # Stage 1: Container repair if needed
        if container_action == "untrunc":
            staged_container = stage_path / f"{input_path.stem}_untrunc.mp4"
            repair_with_untrunc(current_input, staged_container, ref_file, ffmpeg_bin)
            current_input = staged_container
            # Re-diagnose after untrunc so audio metrics are populated
            report = diagnose_path(current_input)
            plan = report.recommended_plan
            has_video = len(report.format_info.video_streams) > 0
            has_audio = len(report.format_info.audio_streams) > 0
            if preset == RepairPreset.AUTO and audio_preset is None:
                audio_preset = plan.audio_preset
        elif container_action == "transcode":
            if audio_preset is None:
                transcode_tolerant(current_input, output_path, ffmpeg_bin, hwaccel=hwaccel)
            else:
                staged_container = stage_path / f"{input_path.stem}_transcoded.mp4"
                transcode_tolerant(current_input, staged_container, ffmpeg_bin, hwaccel=hwaccel)
                current_input = staged_container
        elif container_action == "remux":
            if audio_preset is None:
                remux_container(current_input, output_path, ffmpeg_bin)
            else:
                staged_container = stage_path / f"{input_path.stem}_remuxed{output_path.suffix}"
                remux_container(current_input, staged_container, ffmpeg_bin)
                current_input = staged_container

        # Stage 2: Audio enhancement if needed (or fallback compress / lossless copy)
        if audio_preset is not None and has_audio:
            enhance_audio(
                current_input,
                output_path,
                ffmpeg_bin=ffmpeg_bin,
                preset=audio_preset,
                plan=plan,
                has_video=has_video,
                atten_lim_db=atten_lim_db,
                compress=compress,
                hwaccel=hwaccel,
            )
        elif has_video and compress != VideoCompressMode.NONE:
            v_args = build_video_compress_args(compress, ffmpeg_bin, hwaccel=hwaccel)
            run_cmd(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(current_input),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a?",
                    *v_args,
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ],
                timeout=3600,
                check=True,
            )
        elif container_action is None:
            # File was healthy; do a clean lossless copy to output_path
            remux_container(current_input, output_path, ffmpeg_bin)
        elif current_input != input_path and not output_path.exists():
            # untrunc finished without audio preset
            remux_container(current_input, output_path, ffmpeg_bin)

    verification = verify_pair(input_path, output_path) if verify else None
    return ManifestEntry(
        source_path=str(input_path),
        source_size_bytes=stat.st_size,
        source_mtime=stat.st_mtime,
        output_path=str(output_path),
        preset_used=(audio_preset.value if audio_preset else (container_action or "copy")),
        container_action_used=container_action,
        status="completed",
        verification=verification,
    )


def repair_batch(
    target: Path,
    out_dir: Path,
    preset: RepairPreset = RepairPreset.AUTO,
    ref_file: Optional[Path] = None,
    hwaccel: HwAccelMode = HwAccelMode.AUTO,
    atten_lim_db: float = 18.0,
    compress: VideoCompressMode = VideoCompressMode.NONE,
    resume: bool = True,
) -> list[ManifestEntry]:
    """Process a single file or directory with append-only manifest resumability."""
    files = collect_media_files(target)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    completed = _load_completed_manifest(manifest_path) if resume else {}
    results: list[ManifestEntry] = []

    for f in files:
        key = str(f)
        stat = f.stat()
        prev = completed.get(key)
        if (
            prev
            and prev.source_size_bytes == stat.st_size
            and abs(prev.source_mtime - stat.st_mtime) < 1e-3
            and Path(prev.output_path).exists()
        ):
            results.append(prev.model_copy(update={"status": "skipped"}))
            continue

        try:
            entry = repair_single_file(
                f,
                out_dir=out_dir,
                preset=preset,
                ref_file=ref_file,
                hwaccel=hwaccel,
                atten_lim_db=atten_lim_db,
                compress=compress,
                verify=True,
            )
            _append_manifest(manifest_path, entry)
            results.append(entry)
        except Exception as exc:
            err_entry = ManifestEntry(
                source_path=key,
                source_size_bytes=stat.st_size,
                source_mtime=stat.st_mtime,
                output_path="",
                preset_used=preset.value,
                status="failed",
                error=str(exc),
            )
            _append_manifest(manifest_path, err_entry)
            results.append(err_entry)

    return results

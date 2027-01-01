from __future__ import annotations

from pathlib import Path
from typing import Optional

from media_repair.ffmpeg_utils import check_nvenc_available, find_binary, run_cmd
from media_repair.schemas import HwAccelMode, VideoCompressMode


def build_video_compress_args(
    mode: VideoCompressMode,
    ffmpeg_bin: str,
    hwaccel: HwAccelMode = HwAccelMode.AUTO,
) -> list[str]:
    """Return FFmpeg video encoder arguments for smart compression or lossless copy."""
    if mode == VideoCompressMode.NONE:
        return ["-c:v", "copy"]

    use_nvenc = False
    if hwaccel == HwAccelMode.NVENC:
        use_nvenc = check_nvenc_available(ffmpeg_bin)
    elif hwaccel == HwAccelMode.AUTO:
        use_nvenc = check_nvenc_available(ffmpeg_bin)

    if mode == VideoCompressMode.HEVC:
        if use_nvenc:
            return ["-c:v", "hevc_nvenc", "-cq", "23", "-preset", "p5", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"]
        return ["-c:v", "libx265", "-crf", "23", "-preset", "medium", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"]

    if mode == VideoCompressMode.AV1:
        if use_nvenc:
            return ["-c:v", "av1_nvenc", "-cq", "32", "-preset", "p5", "-pix_fmt", "yuv420p"]
        return ["-c:v", "libsvtav1", "-crf", "32", "-preset", "6", "-pix_fmt", "yuv420p"]

    # VideoCompressMode.H264
    if use_nvenc:
        return ["-c:v", "h264_nvenc", "-cq", "22", "-preset", "p5", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-crf", "21", "-preset", "medium", "-pix_fmt", "yuv420p"]


def remux_container(input_path: Path, output_path: Path, ffmpeg_bin: str) -> None:
    """Level 1: Lossless remux with timestamp regeneration and MP4 faststart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg_bin,
        "-y",
        "-fflags",
        "+genpts+igndts",
        "-i",
        str(input_path),
        "-map",
        "0:v?",
        "-map",
        "0:a?",
        "-c",
        "copy",
    ]
    if output_path.suffix.lower() in {".mp4", ".mov", ".m4a", ".m4v"}:
        args.extend(["-movflags", "+faststart"])
    args.append(str(output_path))
    run_cmd(args, timeout=1800, check=True)


def transcode_tolerant(
    input_path: Path,
    output_path: Path,
    ffmpeg_bin: str,
    hwaccel: HwAccelMode = HwAccelMode.AUTO,
) -> None:
    """Level 2: Error-tolerant transcode to standard H.264/AAC MP4 (or AAC/WAV)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    use_nvenc = False
    if hwaccel == HwAccelMode.NVENC:
        use_nvenc = check_nvenc_available(ffmpeg_bin)
    elif hwaccel == HwAccelMode.AUTO:
        use_nvenc = check_nvenc_available(ffmpeg_bin)

    args = [
        ffmpeg_bin,
        "-y",
        "-err_detect",
        "ignore_err",
        "-fflags",
        "+genpts+discardcorrupt",
        "-i",
        str(input_path),
        "-map",
        "0:v?",
        "-map",
        "0:a?",
    ]

    if use_nvenc:
        args.extend(["-c:v", "h264_nvenc", "-cq", "19", "-preset", "p4", "-pix_fmt", "yuv420p"])
    else:
        args.extend(["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"])

    args.extend(["-fps_mode", "cfr", "-c:a", "aac", "-b:a", "192k"])
    if output_path.suffix.lower() in {".mp4", ".mov", ".m4a", ".m4v"}:
        args.extend(["-movflags", "+faststart"])
    args.append(str(output_path))
    run_cmd(args, timeout=3600, check=True)


def repair_with_untrunc(
    input_path: Path,
    output_path: Path,
    ref_file: Optional[Path],
    ffmpeg_bin: str,
) -> None:
    """Level 3: Recover truncated MP4/MOV missing moov atom via untrunc + faststart remux."""
    untrunc_bin = find_binary("untrunc")
    if not untrunc_bin:
        raise RuntimeError(
            "找不到 untrunc 執行檔。請先安裝 untrunc 並加入 PATH，才能修復缺少 moov atom 的截斷檔案。"
        )
    if not ref_file or not ref_file.exists():
        raise ValueError(
            "使用 untrunc 修復缺少 moov 的檔案時，必須透過 --ref-file 提供同裝置拍攝的正常參考檔。"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # untrunc writes <input>_fixed.<ext> next to input or in cwd; run and move safely
    run_cmd([untrunc_bin, str(ref_file), str(input_path)], timeout=1800, check=True)

    candidate = input_path.with_name(f"{input_path.stem}_fixed{input_path.suffix}")
    if not candidate.exists():
        # Some untrunc builds name it <filename>_fixed.mp4
        alt = Path(f"{input_path}_fixed{input_path.suffix}")
        if alt.exists():
            candidate = alt
        else:
            raise RuntimeError(f"untrunc 執行完成但找不到輸出檔: {candidate}")

    try:
        remux_container(candidate, output_path, ffmpeg_bin)
    finally:
        if candidate.exists():
            candidate.unlink(missing_ok=True)

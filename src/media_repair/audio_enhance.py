from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Optional

from media_repair.container_repair import build_video_compress_args
from media_repair.ffmpeg_utils import get_rnnoise_model_path, run_cmd
from media_repair.schemas import HwAccelMode, RepairPlan, RepairPreset, VideoCompressMode


def _build_channel_fix_filter(plan: RepairPlan) -> Optional[str]:
    """Return FFmpeg filter string to fix dead channel or phase cancellation losslessly."""
    if plan.dead_channel == "right":
        return "pan=stereo|c0=c0|c1=c0"
    if plan.dead_channel == "left":
        return "pan=stereo|c0=c1|c1=c1"
    if plan.phase_cancelled:
        # Invert right channel polarity to restore in-phase original voice
        return "pan=stereo|c0=c0|c1=-1*c1"
    return None


def _build_pre_filters(
    preset: RepairPreset,
    plan: RepairPlan,
) -> list[str]:
    """Build original-voice-preserving FFmpeg pre-normalization filter chain."""
    filters: list[str] = []

    ch_fix = _build_channel_fix_filter(plan)
    if ch_fix:
        filters.append(ch_fix)

    if preset == RepairPreset.CHANNEL_FIX:
        return filters

    # Remove sub-90Hz rumble / wind / 60Hz hum harmonics without touching voice fundamentals
    if preset == RepairPreset.VOICE_CLEAN:
        filters.append("highpass=f=90")
        filters.append("lowpass=f=12000")
    else:
        filters.append("highpass=f=80")

    if plan.needs_declip:
        filters.append("adeclip")

    if preset == RepairPreset.GENTLE:
        if plan.needs_denoise:
            filters.append("afftdn=nr=10:nf=-25:tn=1")
        filters.append("speechnorm=e=6.25:r=0.0001:l=1")
    elif preset == RepairPreset.DENOISE_LIGHT:
        filters.append("afftdn=nr=16:nf=-25:tn=1")
        filters.append("speechnorm=e=8.0:r=0.00015:l=1")
    if preset == RepairPreset.VOICE_CLEAN:
        # Adaptive FFT denoise + speechnorm, followed by gentle post-norm gate for pauses
        filters.append("afftdn=nr=18:nf=-28:tn=1")
        filters.append("speechnorm=e=6.25:r=0.0001:l=1")
        filters.append("agate=threshold=-48dB:ratio=2.0:attack=15:release=200")
    elif preset == RepairPreset.DENOISE_AI:
        model_path = get_rnnoise_model_path()
        if not model_path:
            raise RuntimeError("找不到 RNNoise 模型檔 (models/sh.rnnn)。")
        # Escape Windows drive colon for FFmpeg filtergraph: C:/... -> C\:/...
        escaped = str(model_path).replace("\\", "/").replace(":", "\\:")
        filters.append("lowpass=f=12000")
        filters.append(f"arnndn=m='{escaped}':mix=0.9")
        filters.append("speechnorm=e=6.25:r=0.0001:l=1")

    return filters


def _measure_loudnorm_pass1(
    input_path: Path,
    ffmpeg_bin: str,
    pre_chain: str,
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> dict[str, str]:
    """Pass 1 of two-pass EBU R128 loudnorm measurement."""
    ln_filter = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"
    full_af = f"{pre_chain},{ln_filter}" if pre_chain else ln_filter
    proc = run_cmd(
        [ffmpeg_bin, "-hide_banner", "-i", str(input_path), "-vn", "-af", full_af, "-f", "null", "-"],
        timeout=600,
        check=True,
    )
    match = re.search(r"\{[\s\S]*?\"input_i\"[\s\S]*?\}", proc.stderr)
    if not match:
        raise RuntimeError("無法解析 loudnorm Pass 1 量測 JSON 輸出。")
    return json.loads(match.group(0))


def _run_deepfilternet_wav(in_wav: Path, out_wav: Path, atten_lim_db: float = 15.0) -> None:
    """Apply non-generative spectral filtering via DeepFilterNet3 while preserving original voice."""
    if not check_deepfilternet_available():
        raise RuntimeError(
            "未安裝 deepfilternet 選配套件。請執行 `uv sync --extra ai` 安裝後再使用 denoise-ai。"
        )
    from df.enhance import enhance, init_df, load_audio, save_audio  # type: ignore[import-not-found]

    model, df_state, _ = init_df()
    audio, _ = load_audio(str(in_wav), sr=df_state.sr())
    enhanced = enhance(model, df_state, audio, atten_lim_db=atten_lim_db)
    save_audio(str(out_wav), enhanced, df_state.sr())


def enhance_audio(
    input_path: Path,
    output_path: Path,
    ffmpeg_bin: str,
    preset: RepairPreset,
    plan: RepairPlan,
    has_video: bool,
    atten_lim_db: float = 18.0,
    compress: VideoCompressMode = VideoCompressMode.NONE,
    hwaccel: HwAccelMode = HwAccelMode.AUTO,
) -> None:
    """Enhance audio with original-voice preservation and optional smart video compression."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_i = -16.0
    target_tp = -1.5
    target_lra = 11.0

    with tempfile.TemporaryDirectory(prefix="mediarepair_") as tmpdir:
        _ = tmpdir
        working_audio_source = input_path
        pre_filters = _build_pre_filters(preset, plan)

        # Allow denoise-ai mix tuning from atten_lim_db (6..30 dB -> mix 0.60..1.00)
        if preset == RepairPreset.DENOISE_AI:
            mix_val = max(0.55, min(1.0, round(0.5 + (atten_lim_db / 60.0), 2)))
            pre_filters = [
                re.sub(r"mix=[\d.]+", f"mix={mix_val}", f) if f.startswith("arnndn=") else f
                for f in pre_filters
            ]

        pre_chain = ",".join(pre_filters)

        if preset == RepairPreset.CHANNEL_FIX:
            final_af = pre_chain or "anull"
        else:
            stats = _measure_loudnorm_pass1(
                working_audio_source,
                ffmpeg_bin,
                pre_chain,
                target_i=target_i,
                target_tp=target_tp,
                target_lra=target_lra,
            )
            ln_pass2 = (
                f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true:print_format=summary"
            )
            final_af = f"{pre_chain},{ln_pass2}" if pre_chain else ln_pass2

        # Assemble final mux command
        ext = output_path.suffix.lower()
        audio_codec_args = (
            ["-c:a", "pcm_s16le"]
            if ext == ".wav"
            else ["-c:a", "flac"]
            if ext == ".flac"
            else ["-c:a", "aac", "-b:a", "192k"]
        )

        video_codec_args = build_video_compress_args(compress, ffmpeg_bin, hwaccel=hwaccel)

        if has_video and working_audio_source == input_path:
            args = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(input_path),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                *video_codec_args,
                "-af",
                final_af,
                *audio_codec_args,
            ]
        elif has_video:
            # Video from original input, enhanced audio from working_audio_source
            args = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(input_path),
                "-i",
                str(working_audio_source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                *video_codec_args,
                "-af",
                final_af,
                *audio_codec_args,
            ]
        else:
            args = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(working_audio_source),
                "-vn",
                "-af",
                final_af,
                *audio_codec_args,
            ]

        if ext in {".mp4", ".mov", ".m4a", ".m4v"}:
            args.extend(["-movflags", "+faststart"])
        args.append(str(output_path))

        run_cmd(args, timeout=1800, check=True)

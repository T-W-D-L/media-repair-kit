from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Optional

from media_repair.ffmpeg_utils import find_binary, run_cmd
from media_repair.schemas import (
    AtomInfo,
    AudioMetrics,
    AudioStreamInfo,
    ContainerProbeResult,
    DecodeScanResult,
    FormatProbeResult,
    VideoStreamInfo,
)

ISOBMFF_EXTS = {".mp4", ".mov", ".m4a", ".m4v", ".3gp", ".3g2"}


def detect_magic_format(header: bytes) -> str:
    """Identify container format from initial file bytes."""
    if len(header) < 4:
        return "unknown"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        return "isobmff"
    if header.startswith(b"RIFF") and len(header) >= 12:
        sub = header[8:12]
        if sub == b"WAVE":
            return "wav"
        if sub == b"AVI ":
            return "avi"
        return "riff"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska"
    if header.startswith(b"OggS"):
        return "ogg"
    if header.startswith(b"fLaC"):
        return "flac"
    if header.startswith(b"ID3") or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        # Could be MP3 or ADTS/AAC; check sync byte for MPEG-TS too
        if header[0] == 0x47:
            return "mpegts"
        return "mp3_or_aac"
    if header[0] == 0x47 and (len(header) < 189 or header[188] == 0x47):
        return "mpegts"
    if header.startswith(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11"):
        return "asf_wmv"
    if header.startswith(b"FLV\x01"):
        return "flv"
    return "unknown"


def scan_isobmff_atoms(file_path: Path, max_atoms: int = 200) -> list[AtomInfo]:
    """Scan top-level ISO BMFF boxes (ftyp, moov, mdat, free, etc.)."""
    atoms: list[AtomInfo] = []
    file_size = file_path.stat().st_size
    offset = 0
    with file_path.open("rb") as f:
        while offset + 8 <= file_size and len(atoms) < max_atoms:
            f.seek(offset)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            size32, raw_type = struct.unpack(">I4s", hdr)
            try:
                box_type = raw_type.decode("ascii", errors="replace")
            except Exception:
                break

            if not box_type.isprintable():
                break

            if size32 == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    break
                size = struct.unpack(">Q", ext)[0]
            elif size32 == 0:
                size = file_size - offset
            else:
                size = size32

            if size < 8:
                break

            atoms.append(AtomInfo(box_type=box_type, offset=offset, size=size))
            offset += size
    return atoms


def count_trailing_zeros(file_path: Path, sample_bytes: int = 4096) -> int:
    """Check if the tail of the file consists of null bytes (sign of pre-allocated truncated recording)."""
    size = file_path.stat().st_size
    if size == 0:
        return 0
    read_len = min(size, sample_bytes)
    with file_path.open("rb") as f:
        f.seek(size - read_len)
        tail = f.read(read_len)
    stripped = tail.rstrip(b"\x00")
    return len(tail) - len(stripped)


def probe_container_layer1(file_path: Path) -> ContainerProbeResult:
    """Layer 1: Pure Python binary header & ISO BMFF atom structure inspection."""
    size = file_path.stat().st_size
    ext = file_path.suffix.lower()
    if size == 0:
        return ContainerProbeResult(
            file_path=str(file_path),
            file_size_bytes=0,
            extension=ext,
            detected_magic="empty",
            is_empty=True,
        )

    with file_path.open("rb") as f:
        header = f.read(512)

    magic = detect_magic_format(header)
    mismatch = False
    if magic == "mpegts" and ext in {".mp4", ".mov", ".mkv", ".avi"}:
        mismatch = True
    elif magic == "matroska" and ext in {".mp4", ".mov", ".avi"}:
        mismatch = True
    elif magic == "avi" and ext in {".mp4", ".mov", ".mkv"}:
        mismatch = True
    elif magic == "isobmff" and ext in {".avi", ".mkv", ".ts", ".wmv"}:
        mismatch = True

    is_iso = magic == "isobmff" or (ext in ISOBMFF_EXTS and magic == "unknown")
    atoms: list[AtomInfo] = []
    has_ftyp = False
    has_moov = False
    has_mdat = False
    moov_before_mdat: Optional[bool] = None

    if magic == "isobmff":
        atoms = scan_isobmff_atoms(file_path)
        types = [a.box_type for a in atoms]
        has_ftyp = "ftyp" in types
        has_moov = "moov" in types
        has_mdat = "mdat" in types
        if has_moov and has_mdat:
            moov_idx = types.index("moov")
            mdat_idx = types.index("mdat")
            moov_before_mdat = moov_idx < mdat_idx

    trailing_zeros = count_trailing_zeros(file_path)

    return ContainerProbeResult(
        file_path=str(file_path),
        file_size_bytes=size,
        extension=ext,
        detected_magic=magic,
        extension_mismatch=mismatch,
        is_empty=False,
        is_isobmff=is_iso,
        atoms=atoms,
        has_ftyp=has_ftyp,
        has_moov=has_moov,
        has_mdat=has_mdat,
        moov_before_mdat=moov_before_mdat,
        trailing_zero_bytes=trailing_zeros,
    )


def _parse_rate(rate_str: Optional[str]) -> Optional[float]:
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0 else None
        except ValueError:
            return None
    try:
        return float(rate_str)
    except ValueError:
        return None


def _safe_float(val: object) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None


def _safe_int(val: object) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None


def probe_format_layer2(file_path: Path, ffprobe_bin: str) -> FormatProbeResult:
    """Layer 2: ffprobe stream & metadata parsing."""
    proc = run_cmd(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(file_path),
        ],
        timeout=60,
    )
    if proc.returncode != 0 and not proc.stdout.strip():
        return FormatProbeResult(probe_error=proc.stderr.strip() or "ffprobe failed")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return FormatProbeResult(probe_error=proc.stderr.strip() or "Invalid ffprobe JSON")

    fmt = data.get("format", {})
    streams = data.get("streams", [])
    v_streams: list[VideoStreamInfo] = []
    a_streams: list[AudioStreamInfo] = []

    for s in streams:
        ctype = s.get("codec_type")
        if ctype == "video":
            r_fps = _parse_rate(s.get("r_frame_rate"))
            avg_fps = _parse_rate(s.get("avg_frame_rate"))
            is_vfr = False
            if r_fps and avg_fps and abs(r_fps - avg_fps) > 1.5:
                is_vfr = True
            v_streams.append(
                VideoStreamInfo(
                    index=int(s.get("index", 0)),
                    codec_name=s.get("codec_name"),
                    profile=s.get("profile"),
                    pix_fmt=s.get("pix_fmt"),
                    width=_safe_int(s.get("width")),
                    height=_safe_int(s.get("height")),
                    r_frame_rate=s.get("r_frame_rate"),
                    avg_frame_rate=s.get("avg_frame_rate"),
                    is_vfr=is_vfr,
                    start_time=_safe_float(s.get("start_time")),
                    duration=_safe_float(s.get("duration")),
                    bit_rate=_safe_int(s.get("bit_rate")),
                )
            )
        elif ctype == "audio":
            a_streams.append(
                AudioStreamInfo(
                    index=int(s.get("index", 0)),
                    codec_name=s.get("codec_name"),
                    sample_rate=_safe_int(s.get("sample_rate")),
                    channels=_safe_int(s.get("channels")),
                    channel_layout=s.get("channel_layout"),
                    start_time=_safe_float(s.get("start_time")),
                    duration=_safe_float(s.get("duration")),
                    bit_rate=_safe_int(s.get("bit_rate")),
                )
            )

    av_offset: Optional[float] = None
    if v_streams and a_streams:
        vs = v_streams[0].start_time
        as_ = a_streams[0].start_time
        if vs is not None and as_ is not None:
            av_offset = round(abs(vs - as_), 4)

    return FormatProbeResult(
        format_name=fmt.get("format_name"),
        duration=_safe_float(fmt.get("duration")),
        bit_rate=_safe_int(fmt.get("bit_rate")),
        video_streams=v_streams,
        audio_streams=a_streams,
        av_start_offset_sec=av_offset,
        probe_error=proc.stderr.strip() or None,
    )


def scan_decode_layer3(file_path: Path, ffmpeg_bin: str) -> DecodeScanResult:
    """Layer 3: Full-file FFmpeg decode integrity scan."""
    proc = run_cmd(
        [ffmpeg_bin, "-v", "error", "-i", str(file_path), "-f", "null", "-"],
        timeout=300,
    )
    lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    corrupt = 0
    ts_issues = 0
    invalid = 0
    missing_moov = False

    for ln in lines:
        low = ln.lower()
        if "moov atom not found" in low:
            missing_moov = True
        if "corrupt" in low or "concealing" in low or "error while decoding" in low:
            corrupt += 1
        elif "dts" in low or "pts" in low or "non-monoton" in low or "timestamp" in low:
            ts_issues += 1
        elif "invalid data" in low or "header missing" in low:
            invalid += 1

    return DecodeScanResult(
        scanned=True,
        error_count=len(lines),
        corrupt_count=corrupt,
        timestamp_issue_count=ts_issues,
        invalid_data_count=invalid,
        missing_moov=missing_moov,
        sample_errors=lines[:10],
    )


def _extract_last_float(pattern: str, text: str) -> Optional[float]:
    matches = re.findall(pattern, text)
    if not matches:
        return None
    val = matches[-1]
    if val in ("-inf", "inf", "nan"):
        return -99.0 if val == "-inf" else None
    try:
        return float(val)
    except ValueError:
        return None


def probe_audio_layer4(
    file_path: Path,
    ffmpeg_bin: str,
    channels: Optional[int],
    duration: Optional[float],
) -> AudioMetrics:
    """Layer 4: Acoustic & original-voice health diagnostics."""
    # 1. Combined ebur128 + volumedetect + silencedetect
    af_chain = "ebur128=peak=true,volumedetect,silencedetect=n=-45dB:d=0.5"
    proc = run_cmd(
        [ffmpeg_bin, "-hide_banner", "-i", str(file_path), "-vn", "-af", af_chain, "-f", "null", "-"],
        timeout=300,
    )
    stderr = proc.stderr

    lufs = _extract_last_float(r"I:\s*([-\d.]+)\s*LUFS", stderr)
    lra = _extract_last_float(r"LRA:\s*([-\d.]+)\s*LU", stderr)
    tp = _extract_last_float(r"Peak:\s*([-\d.]+)\s*dBFS", stderr)
    max_vol = _extract_last_float(r"max_volume:\s*([-\d.]+)\s*dB", stderr)
    mean_vol = _extract_last_float(r"mean_volume:\s*([-\d.]+)\s*dB", stderr)

    silence_durs = [float(x) for x in re.findall(r"silence_duration:\s*([\d.]+)", stderr)]
    silence_ratio: Optional[float] = None
    if duration and duration > 0:
        silence_ratio = min(1.0, round(sum(silence_durs) / duration, 3))

    # 2. astats for DC offset, noise floor / RMS & clipping
    astats_proc = run_cmd(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-i",
            str(file_path),
            "-vn",
            "-af",
            "astats=metadata=0:reset=0",
            "-f",
            "null",
            "-",
        ],
        timeout=300,
    )
    astats_out = astats_proc.stderr
    dc_offset = _extract_last_float(r"DC offset:\s*([-\d.]+)", astats_out)
    noise_floor = _extract_last_float(r"Noise floor dB:\s*(-inf|[-\d.]+)", astats_out)

    clip_matches = re.findall(r"Peak count:\s*(\d+)", astats_out)
    # Check if peak level hits ~0 dBFS alongside high crest/clipping
    raw_peaks = re.findall(r"Peak level dB:\s*(-inf|[-\d.]+)", astats_out)
    peak_levels = [-99.0 if x == "-inf" else float(x) for x in raw_peaks]
    clipping_count = 0
    if peak_levels and max(peak_levels) >= -0.05:
        flat_vals = [float(x) for x in re.findall(r"Flat factor:\s*([\d.]+)", astats_out)]
        if any(v > 0.0 for v in flat_vals):
            clipping_count = max(1, int(sum(flat_vals)))
        elif max_vol is not None and max_vol >= -0.05:
            clipping_count = max(1, int(clip_matches[-1]) if clip_matches else 1)

    # 3. Stereo channel balance & phase cancellation check (only if 2 channels)
    left_rms: Optional[float] = None
    right_rms: Optional[float] = None
    dead_channel: Optional[str] = None
    phase_cancelled = False
    phase_sum_diff_db: Optional[float] = None

    if channels == 2:
        ch_rms = re.findall(r"RMS level dB:\s*(-inf|[-\d.]+)", astats_out)
        if len(ch_rms) >= 2:
            left_rms = -99.0 if ch_rms[0] == "-inf" else float(ch_rms[0])
            right_rms = -99.0 if ch_rms[1] == "-inf" else float(ch_rms[1])
            if left_rms > -55.0 and right_rms < -75.0 and (left_rms - right_rms) > 25.0:
                dead_channel = "right"
            elif right_rms > -55.0 and left_rms < -75.0 and (right_rms - left_rms) > 25.0:
                dead_channel = "left"

        # Compare L+R vs L-R energy to detect inverted polarity phase cancellation
        if dead_channel is None:
            sum_proc = run_cmd(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-i",
                    str(file_path),
                    "-vn",
                    "-af",
                    "pan=mono|c0=0.5*c0+0.5*c1,volumedetect",
                    "-f",
                    "null",
                    "-",
                ],
                timeout=120,
            )
            diff_proc = run_cmd(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-i",
                    str(file_path),
                    "-vn",
                    "-af",
                    "pan=mono|c0=0.5*c0-0.5*c1,volumedetect",
                    "-f",
                    "null",
                    "-",
                ],
                timeout=120,
            )
            sum_mean = _extract_last_float(r"mean_volume:\s*([-\d.]+)\s*dB", sum_proc.stderr)
            diff_mean = _extract_last_float(r"mean_volume:\s*([-\d.]+)\s*dB", diff_proc.stderr)
            if sum_mean is not None and diff_mean is not None:
                phase_sum_diff_db = round(diff_mean - sum_mean, 2)
                # If (L - R) is > 8 dB louder than (L + R), channels are out of phase!
                if phase_sum_diff_db > 8.0:
                    phase_cancelled = True

    return AudioMetrics(
        analyzed=True,
        integrated_lufs=lufs,
        loudness_range_lu=lra,
        true_peak_dbtp=tp,
        max_volume_db=max_vol,
        mean_volume_db=mean_vol,
        noise_floor_db=noise_floor,
        dc_offset=dc_offset,
        clipping_count=clipping_count,
        silence_ratio=silence_ratio,
        left_rms_db=left_rms,
        right_rms_db=right_rms,
        dead_channel=dead_channel,
        phase_cancelled=phase_cancelled,
        phase_sum_diff_db=phase_sum_diff_db,
    )


def inspect_file(file_path: Path, skip_decode_scan: bool = False) -> tuple[
    ContainerProbeResult, FormatProbeResult, DecodeScanResult, AudioMetrics
]:
    """Run all 4 diagnostic layers on a media file."""
    ffmpeg_bin = find_binary("ffmpeg")
    ffprobe_bin = find_binary("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError("ffmpeg and ffprobe are required on PATH.")

    c_res = probe_container_layer1(file_path)
    if c_res.is_empty:
        return (
            c_res,
            FormatProbeResult(probe_error="File is empty (0 bytes)"),
            DecodeScanResult(scanned=False),
            AudioMetrics(analyzed=False),
        )

    f_res = probe_format_layer2(file_path, ffprobe_bin)
    d_res = (
        DecodeScanResult(scanned=False)
        if skip_decode_scan
        else scan_decode_layer3(file_path, ffmpeg_bin)
    )

    if f_res.audio_streams and not d_res.missing_moov:
        ch = f_res.audio_streams[0].channels
        a_res = probe_audio_layer4(file_path, ffmpeg_bin, ch, f_res.duration)
    else:
        a_res = AudioMetrics(analyzed=False)

    return c_res, f_res, d_res, a_res

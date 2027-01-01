from __future__ import annotations

from pathlib import Path

import pytest

from media_repair.ffmpeg_utils import find_binary, run_cmd


@pytest.fixture(scope="session")
def ffmpeg_bin() -> str:
    bin_path = find_binary("ffmpeg")
    assert bin_path is not None, "ffmpeg must be installed to run tests"
    return bin_path


@pytest.fixture(scope="session")
def golden_media(tmp_path_factory: pytest.TempPathFactory, ffmpeg_bin: str) -> dict[str, Path]:
    """Generate deterministic defective media fixtures using FFmpeg."""
    root = tmp_path_factory.mktemp("golden_fixtures")
    files: dict[str, Path] = {}

    # 1. Quiet speech-like video (-40 LUFS)
    quiet_mp4 = root / "quiet_speech.mp4"
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3,volume=-38dB",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(quiet_mp4),
        ],
        check=True,
    )
    files["quiet_mp4"] = quiet_mp4

    # 2. Phase-cancelled stereo audio (L = sin, R = -sin)
    phase_wav = root / "phase_cancelled.wav"
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:duration=3",
            "-af",
            "pan=stereo|c0=c0|c1=-1*c0",
            "-c:a",
            "pcm_s16le",
            str(phase_wav),
        ],
        check=True,
    )
    files["phase_wav"] = phase_wav

    # 3. Dead right channel stereo audio (L = sin, R = silence)
    dead_right_wav = root / "dead_right_channel.wav"
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:duration=3",
            "-af",
            "pan=stereo|c0=c0|c1=0*c0",
            "-c:a",
            "pcm_s16le",
            str(dead_right_wav),
        ],
        check=True,
    )
    files["dead_right_wav"] = dead_right_wav

    # 4. Clipped audio (+8dB overdrive into 16-bit PCM)
    clipped_wav = root / "clipped_audio.wav"
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2,volume=24dB",
            "-c:a",
            "pcm_s16le",
            str(clipped_wav),
        ],
        check=True,
    )
    files["clipped_wav"] = clipped_wav

    # 5. Misnamed MPEG-TS saved with .mp4 extension
    misnamed_ts = root / "misnamed_ts.mp4"
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2,volume=-16dB",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-f",
            "mpegts",
            str(misnamed_ts),
        ],
        check=True,
    )
    files["misnamed_ts"] = misnamed_ts

    # 6. Truncated MP4 missing moov atom (write moov at end, then slice off tail)
    base_tail_moov = root / "base_tail_moov.mp4"
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x240:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(base_tail_moov),
        ],
        check=True,
    )
    raw_bytes = base_tail_moov.read_bytes()
    moov_pos = raw_bytes.rfind(b"moov")
    assert moov_pos > 4
    truncated_mp4 = root / "truncated_no_moov.mp4"
    truncated_mp4.write_bytes(raw_bytes[: moov_pos - 4])
    files["truncated_mp4"] = truncated_mp4

    return files

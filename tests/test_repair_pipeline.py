from __future__ import annotations

from pathlib import Path

from media_repair.pipeline import diagnose_path, repair_batch, repair_single_file
from media_repair.schemas import RepairPreset, VideoCompressMode


def test_repair_quiet_mp4_preserves_video_and_boosts_lufs(
    golden_media: dict[str, Path], tmp_path: Path
) -> None:
    out_dir = tmp_path / "out_quiet"
    entry = repair_single_file(golden_media["quiet_mp4"], out_dir, preset=RepairPreset.AUTO)
    assert entry.status == "completed"
    assert entry.verification is not None
    assert entry.verification.passed is True
    assert entry.verification.after_lufs is not None
    assert -18.0 <= entry.verification.after_lufs <= -14.0
    assert entry.verification.after_true_peak_dbtp is not None
    assert entry.verification.after_true_peak_dbtp <= -1.0


def test_repair_phase_cancelled_wav(golden_media: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "out_phase"
    entry = repair_single_file(golden_media["phase_wav"], out_dir, preset=RepairPreset.AUTO)
    assert entry.status == "completed"
    after_rep = diagnose_path(Path(entry.output_path))
    assert after_rep.audio_metrics.phase_cancelled is False


def test_repair_dead_right_channel_wav(golden_media: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "out_dead"
    entry = repair_single_file(golden_media["dead_right_wav"], out_dir, preset=RepairPreset.AUTO)
    assert entry.status == "completed"
    after_rep = diagnose_path(Path(entry.output_path))
    assert after_rep.audio_metrics.dead_channel is None


def test_repair_misnamed_ts_to_faststart_mp4(
    golden_media: dict[str, Path], tmp_path: Path
) -> None:
    out_dir = tmp_path / "out_ts"
    entry = repair_single_file(golden_media["misnamed_ts"], out_dir, preset=RepairPreset.AUTO)
    assert entry.status == "completed"
    after_rep = diagnose_path(Path(entry.output_path))
    assert after_rep.container.detected_magic == "isobmff"
    assert after_rep.container.moov_before_mdat is True
    assert after_rep.decode_scan.error_count == 0


def test_batch_resume_idempotency(golden_media: dict[str, Path], tmp_path: Path) -> None:
    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    sample = in_dir / "sample.mp4"
    sample.write_bytes(golden_media["quiet_mp4"].read_bytes())

    out_dir = tmp_path / "batch_out"
    first_run = repair_batch(in_dir, out_dir, preset=RepairPreset.AUTO)
    assert len(first_run) == 1
    assert first_run[0].status == "completed"

    second_run = repair_batch(in_dir, out_dir, preset=RepairPreset.AUTO)
    assert len(second_run) == 1
    assert second_run[0].status == "skipped"


def test_repair_voice_clean_and_hevc_compress(
    golden_media: dict[str, Path], tmp_path: Path
) -> None:
    out_dir = tmp_path / "out_vc_hevc"
    entry = repair_single_file(
        golden_media["quiet_mp4"],
        out_dir,
        preset=RepairPreset.VOICE_CLEAN,
        compress=VideoCompressMode.HEVC,
    )
    assert entry.status == "completed"
    assert entry.verification is not None
    assert entry.verification.passed is True
    after_rep = diagnose_path(Path(entry.output_path))
    assert after_rep.format_info.video_streams[0].codec_name == "hevc"


def test_repair_denoise_ai_rnnoise(
    golden_media: dict[str, Path], tmp_path: Path
) -> None:
    out_dir = tmp_path / "out_ai"
    entry = repair_single_file(
        golden_media["quiet_mp4"],
        out_dir,
        preset=RepairPreset.DENOISE_AI,
    )
    assert entry.status == "completed"
    assert entry.verification is not None
    assert entry.verification.passed is True

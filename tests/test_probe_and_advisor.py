from __future__ import annotations

from pathlib import Path

from media_repair.pipeline import diagnose_path
from media_repair.schemas import RepairPreset


def test_detect_quiet_speech(golden_media: dict[str, Path]) -> None:
    rep = diagnose_path(golden_media["quiet_mp4"])
    codes = {f.code for f in rep.findings}
    assert "TOO_QUIET" in codes
    assert rep.audio_metrics.integrated_lufs is not None
    assert rep.audio_metrics.integrated_lufs < -28.0
    assert rep.recommended_plan.audio_preset == RepairPreset.GENTLE


def test_detect_phase_cancellation(golden_media: dict[str, Path]) -> None:
    rep = diagnose_path(golden_media["phase_wav"])
    codes = {f.code for f in rep.findings}
    assert "PHASE_CANCELLATION" in codes
    assert rep.audio_metrics.phase_cancelled is True
    assert rep.recommended_plan.needs_channel_fix is True


def test_detect_dead_right_channel(golden_media: dict[str, Path]) -> None:
    rep = diagnose_path(golden_media["dead_right_wav"])
    codes = {f.code for f in rep.findings}
    assert "DEAD_CHANNEL" in codes
    assert rep.audio_metrics.dead_channel == "right"
    assert rep.recommended_plan.needs_channel_fix is True


def test_detect_clipping(golden_media: dict[str, Path]) -> None:
    rep = diagnose_path(golden_media["clipped_wav"])
    codes = {f.code for f in rep.findings}
    assert "AUDIO_CLIPPING" in codes
    assert rep.recommended_plan.needs_declip is True


def test_detect_misnamed_ts(golden_media: dict[str, Path]) -> None:
    rep = diagnose_path(golden_media["misnamed_ts"])
    codes = {f.code for f in rep.findings}
    assert "EXTENSION_MISMATCH" in codes
    assert rep.container.detected_magic == "mpegts"
    assert rep.recommended_plan.container_action == "remux"


def test_detect_truncated_missing_moov(golden_media: dict[str, Path]) -> None:
    rep = diagnose_path(golden_media["truncated_mp4"])
    codes = {f.code for f in rep.findings}
    assert "MISSING_MOOV" in codes
    assert rep.recommended_plan.container_action == "untrunc"

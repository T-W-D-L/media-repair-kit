from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Severity(str, Enum):
    OK = "ok"
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class RepairPreset(str, Enum):
    AUTO = "auto"
    REMUX = "remux"
    TRANSCODE = "transcode"
    UNTRUNC = "untrunc"
    CHANNEL_FIX = "channel-fix"
    GENTLE = "gentle"
    VOICE_CLEAN = "voice-clean"
    DENOISE_LIGHT = "denoise-light"
    DENOISE_AI = "denoise-ai"


class VideoCompressMode(str, Enum):
    NONE = "none"
    HEVC = "hevc"
    AV1 = "av1"
    H264 = "h264"


class HwAccelMode(str, Enum):
    AUTO = "auto"
    CPU = "cpu"
    NVENC = "nvenc"


class AtomInfo(BaseModel):
    box_type: str
    offset: int
    size: int


class ContainerProbeResult(BaseModel):
    file_path: str
    file_size_bytes: int
    extension: str
    detected_magic: str
    extension_mismatch: bool = False
    is_empty: bool = False
    is_isobmff: bool = False
    atoms: list[AtomInfo] = Field(default_factory=list)
    has_ftyp: bool = False
    has_moov: bool = False
    has_mdat: bool = False
    moov_before_mdat: Optional[bool] = None
    trailing_zero_bytes: int = 0


class VideoStreamInfo(BaseModel):
    index: int
    codec_name: Optional[str] = None
    profile: Optional[str] = None
    pix_fmt: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    r_frame_rate: Optional[str] = None
    avg_frame_rate: Optional[str] = None
    is_vfr: bool = False
    start_time: Optional[float] = None
    duration: Optional[float] = None
    bit_rate: Optional[int] = None


class AudioStreamInfo(BaseModel):
    index: int
    codec_name: Optional[str] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    channel_layout: Optional[str] = None
    start_time: Optional[float] = None
    duration: Optional[float] = None
    bit_rate: Optional[int] = None


class FormatProbeResult(BaseModel):
    format_name: Optional[str] = None
    duration: Optional[float] = None
    bit_rate: Optional[int] = None
    video_streams: list[VideoStreamInfo] = Field(default_factory=list)
    audio_streams: list[AudioStreamInfo] = Field(default_factory=list)
    av_start_offset_sec: Optional[float] = None
    probe_error: Optional[str] = None


class DecodeScanResult(BaseModel):
    scanned: bool = False
    error_count: int = 0
    corrupt_count: int = 0
    timestamp_issue_count: int = 0
    invalid_data_count: int = 0
    missing_moov: bool = False
    sample_errors: list[str] = Field(default_factory=list)


class AudioMetrics(BaseModel):
    analyzed: bool = False
    integrated_lufs: Optional[float] = None
    loudness_range_lu: Optional[float] = None
    true_peak_dbtp: Optional[float] = None
    max_volume_db: Optional[float] = None
    mean_volume_db: Optional[float] = None
    noise_floor_db: Optional[float] = None
    dc_offset: Optional[float] = None
    clipping_count: int = 0
    silence_ratio: Optional[float] = None
    left_rms_db: Optional[float] = None
    right_rms_db: Optional[float] = None
    dead_channel: Optional[str] = None  # "left", "right", or None
    phase_cancelled: bool = False
    phase_sum_diff_db: Optional[float] = None


class Finding(BaseModel):
    code: str
    severity: Severity
    message: str
    recommendation: str


class RepairPlan(BaseModel):
    container_action: Optional[str] = None  # "remux", "transcode", "untrunc", None
    audio_preset: Optional[RepairPreset] = None
    needs_channel_fix: bool = False
    dead_channel: Optional[str] = None
    phase_cancelled: bool = False
    needs_declip: bool = False
    needs_denoise: bool = False
    reason_summary: list[str] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    file_path: str
    analyzed_at: datetime = Field(default_factory=datetime.now)
    container: ContainerProbeResult
    format_info: FormatProbeResult
    decode_scan: DecodeScanResult
    audio_metrics: AudioMetrics
    findings: list[Finding] = Field(default_factory=list)
    recommended_plan: RepairPlan


class VerificationResult(BaseModel):
    before_path: str
    after_path: str
    before_errors: int
    after_errors: int
    before_size_bytes: int = 0
    after_size_bytes: int = 0
    size_reduction_pct: Optional[float] = None
    before_lufs: Optional[float] = None
    after_lufs: Optional[float] = None
    before_true_peak_dbtp: Optional[float] = None
    after_true_peak_dbtp: Optional[float] = None
    before_noise_floor_db: Optional[float] = None
    after_noise_floor_db: Optional[float] = None
    before_duration: Optional[float] = None
    after_duration: Optional[float] = None
    passed: bool
    notes: list[str] = Field(default_factory=list)


class ManifestEntry(BaseModel):
    source_path: str
    source_size_bytes: int
    source_mtime: float
    output_path: str
    preset_used: str
    container_action_used: Optional[str] = None
    status: str  # "completed", "failed", "skipped"
    verification: Optional[VerificationResult] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)

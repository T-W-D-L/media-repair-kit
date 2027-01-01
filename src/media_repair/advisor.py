from __future__ import annotations

from media_repair.schemas import (
    AudioMetrics,
    ContainerProbeResult,
    DecodeScanResult,
    DiagnosisReport,
    Finding,
    FormatProbeResult,
    RepairPlan,
    RepairPreset,
    Severity,
)

LEGACY_VIDEO_CODECS = {"wmv1", "wmv2", "wmv3", "msmpeg4v3", "mpeg4", "rv40", "vp6f"}
LEGACY_AUDIO_CODECS = {"wmav1", "wmav2", "amr_nb", "amr_wb", "adpcm_ima_wav"}


def build_diagnosis_report(
    file_path: str,
    container: ContainerProbeResult,
    fmt: FormatProbeResult,
    decode: DecodeScanResult,
    audio: AudioMetrics,
) -> DiagnosisReport:
    """Deterministic Tier-0 rule engine that diagnoses issues and prescribes repairs."""
    findings: list[Finding] = []
    container_action: str | None = None
    audio_preset: RepairPreset | None = None
    reasons: list[str] = []

    # --- Layer 1 & 3: Container & structural checks ---
    if container.is_empty:
        findings.append(
            Finding(
                code="EMPTY_FILE",
                severity=Severity.CRITICAL,
                message="檔案大小為 0 bytes，無任何可修復資料。",
                recommendation="無法修復，請確認來源檔案是否完整。",
            )
        )
        return DiagnosisReport(
            file_path=file_path,
            container=container,
            format_info=fmt,
            decode_scan=decode,
            audio_metrics=audio,
            findings=findings,
            recommended_plan=RepairPlan(reason_summary=["檔案為空，無法處理"]),
        )

    missing_moov = decode.missing_moov or (
        container.is_isobmff and container.has_mdat and not container.has_moov
    )
    if missing_moov:
        container_action = "untrunc"
        reasons.append("偵測到 mdat 媒體資料但缺少 moov 索引表（錄影中斷截斷）")
        findings.append(
            Finding(
                code="MISSING_MOOV",
                severity=Severity.CRITICAL,
                message="MP4/MOV 缺少 moov atom，播放器無法讀取時間軸或解碼。",
                recommendation="使用 untrunc 搭配同裝置錄製的正常參考檔 (--ref-file) 重建結構。",
            )
        )

    if container.extension_mismatch and container_action is None:
        container_action = "remux"
        reasons.append(
            f"副檔名 ({container.extension}) 與實際容器 ({container.detected_magic}) 不符"
        )
        findings.append(
            Finding(
                code="EXTENSION_MISMATCH",
                severity=Severity.WARNING,
                message=f"實際封裝為 {container.detected_magic}，但副檔名為 {container.extension}。",
                recommendation="執行無損重封裝 (remux) 修正容器格式。",
            )
        )

    if container.moov_before_mdat is False and container_action is None:
        container_action = "remux"
        reasons.append("moov atom 位於檔尾，無法即時串流或快速拖曳時間軸")
        findings.append(
            Finding(
                code="MOOV_AT_END",
                severity=Severity.INFO,
                message="moov atom 位於 mdat 之後。",
                recommendation="執行無損 remux 並加上 +faststart 將索引移至檔頭。",
            )
        )

    # --- Layer 2: Format, codec & sync checks ---
    if fmt.av_start_offset_sec is not None and fmt.av_start_offset_sec > 0.25:
        if container_action is None:
            container_action = "remux"
        reasons.append(f"音訊與視訊起始時間差達 {fmt.av_start_offset_sec}s（可能影音不同步）")
        findings.append(
            Finding(
                code="AV_SYNC_OFFSET",
                severity=Severity.WARNING,
                message=f"影音起始 PTS 偏移 {fmt.av_start_offset_sec} 秒。",
                recommendation="重封裝或轉碼重建時間戳。",
            )
        )

    has_legacy_codec = any(
        (v.codec_name or "").lower() in LEGACY_VIDEO_CODECS for v in fmt.video_streams
    ) or any((a.codec_name or "").lower() in LEGACY_AUDIO_CODECS for a in fmt.audio_streams)
    has_vfr = any(v.is_vfr for v in fmt.video_streams)

    if has_legacy_codec and container_action != "untrunc":
        container_action = "transcode"
        reasons.append("偵測到老舊或不相容編碼格式，建議轉碼為標準 H.264/AAC")
        findings.append(
            Finding(
                code="LEGACY_CODEC",
                severity=Severity.WARNING,
                message="包含老舊編碼 (如 WMV/MPEG4/AMR)，現代裝置可能無法播放。",
                recommendation="執行相容轉碼 (transcode) 為標準 MP4 (H.264 + AAC)。",
            )
        )

    if decode.corrupt_count > 0 or decode.invalid_data_count > 0:
        if container_action != "untrunc":
            container_action = "transcode"
        reasons.append(
            f"解碼掃描發現 {decode.corrupt_count} 個壞幀與 {decode.invalid_data_count} 筆無效資料"
        )
        findings.append(
            Finding(
                code="CORRUPT_FRAMES",
                severity=Severity.CRITICAL,
                message=f"全檔掃描發現解碼錯誤 (總計 {decode.error_count} 筆)。",
                recommendation="使用容錯模式重編碼 (transcode) 丟棄損壞封包並重建時間軸。",
            )
        )
    elif decode.timestamp_issue_count > 0 and container_action is None:
        container_action = "remux"
        reasons.append(f"偵測到 {decode.timestamp_issue_count} 筆時間戳異常 (PTS/DTS)")
        findings.append(
            Finding(
                code="TIMESTAMP_ISSUES",
                severity=Severity.WARNING,
                message="串流時間戳不連續或非單調遞增，可能導致無法快轉。",
                recommendation="無損 remux 並重新生成 PTS (+genpts)。",
            )
        )

    if has_vfr and container_action is None:
        findings.append(
            Finding(
                code="VFR_DETECTED",
                severity=Severity.INFO,
                message="視訊為變動幀率 (VFR)，若剪輯或播放不同步可轉為 CFR。",
                recommendation="如有不同步現象，可使用 transcode 模式轉為固定幀率。",
            )
        )

    # --- Layer 4: Original-voice health & acoustic checks ---
    needs_channel_fix = False
    needs_declip = False
    needs_denoise = False

    if not fmt.audio_streams and not missing_moov:
        findings.append(
            Finding(
                code="NO_AUDIO_STREAM",
                severity=Severity.INFO,
                message="此檔案不含音訊軌。",
                recommendation="僅進行容器檢查與修復，無需音訊增強。",
            )
        )
    elif audio.analyzed:
        if audio.dead_channel:
            needs_channel_fix = True
            audio_preset = RepairPreset.CHANNEL_FIX
            reasons.append(f"{audio.dead_channel} 聲道幾乎無聲（單邊麥克風異常）")
            findings.append(
                Finding(
                    code="DEAD_CHANNEL",
                    severity=Severity.WARNING,
                    message=f"偵測到 {audio.dead_channel} 聲道靜音（左右音量落差極大）。",
                    recommendation="抽取正常聲道重建音軌，可 100% 零失真恢復原聲。",
                )
            )

        if audio.phase_cancelled:
            needs_channel_fix = True
            audio_preset = RepairPreset.CHANNEL_FIX
            reasons.append(
                f"左右聲道反相抵銷 (L-R 比 L+R 大 {audio.phase_sum_diff_db} dB)"
            )
            findings.append(
                Finding(
                    code="PHASE_CANCELLATION",
                    severity=Severity.CRITICAL,
                    message="左右聲道極性相反，混音播放時人聲會互相抵銷變小或空洞。",
                    recommendation="反轉單側聲道相位即可無損救回原本人聲。",
                )
            )

        if audio.clipping_count > 0:
            needs_declip = True
            reasons.append("偵測到峰值削波爆音 (Clipping)")
            findings.append(
                Finding(
                    code="AUDIO_CLIPPING",
                    severity=Severity.WARNING,
                    message="音訊達到 0 dBFS 上限並有削波失真。",
                    recommendation="修復時自動套用 adeclip 減輕爆音破音。",
                )
            )

        if audio.integrated_lufs is not None and audio.integrated_lufs < -24.0:
            if audio_preset is None or audio_preset == RepairPreset.CHANNEL_FIX:
                audio_preset = RepairPreset.GENTLE
            reasons.append(f"整體音量過小 ({audio.integrated_lufs:.1f} LUFS)")
            findings.append(
                Finding(
                    code="TOO_QUIET",
                    severity=Severity.WARNING,
                    message=f"整合響度僅 {audio.integrated_lufs:.1f} LUFS（標準人聲建議 -16 LUFS）。",
                    recommendation="使用原聲保真增強 (gentle) 拉升人聲並標準化至 -16 LUFS。",
                )
            )

        if audio.loudness_range_lu is not None and audio.loudness_range_lu > 16.0:
            if audio_preset is None:
                audio_preset = RepairPreset.GENTLE
            reasons.append(f"音量動態落差過大 (LRA={audio.loudness_range_lu:.1f} LU)")
            findings.append(
                Finding(
                    code="HIGH_DYNAMIC_RANGE",
                    severity=Severity.INFO,
                    message="說話忽大忽小，小聲片段難以聽清。",
                    recommendation="使用 speechnorm 溫和平衡人聲動態，保留自然語氣。",
                )
            )

        if (
            audio.noise_floor_db is not None
            and audio.mean_volume_db is not None
            and (audio.mean_volume_db - audio.noise_floor_db) < 18.0
            and audio.noise_floor_db > -55.0
        ):
            needs_denoise = True
            if audio_preset is None or audio_preset == RepairPreset.GENTLE:
                audio_preset = RepairPreset.DENOISE_LIGHT
            reasons.append(f"背景噪底偏高 ({audio.noise_floor_db:.1f} dB)")
            findings.append(
                Finding(
                    code="HIGH_NOISE_FLOOR",
                    severity=Severity.WARNING,
                    message=f"背景雜訊底噪偏高 ({audio.noise_floor_db:.1f} dB)，影響人聲清晰度。",
                    recommendation="建議先用 denoise-light（溫和降噪），若仍不清楚再試 denoise-ai。",
                )
            )

    if not findings:
        findings.append(
            Finding(
                code="HEALTHY",
                severity=Severity.OK,
                message="檔案結構與音訊指標皆正常，未發現明顯損壞。",
                recommendation="無需修復。",
            )
        )

    plan = RepairPlan(
        container_action=container_action,
        audio_preset=audio_preset,
        needs_channel_fix=needs_channel_fix,
        dead_channel=audio.dead_channel,
        phase_cancelled=audio.phase_cancelled,
        needs_declip=needs_declip,
        needs_denoise=needs_denoise,
        reason_summary=reasons,
    )

    return DiagnosisReport(
        file_path=file_path,
        container=container,
        format_info=fmt,
        decode_scan=decode,
        audio_metrics=audio,
        findings=findings,
        recommended_plan=plan,
    )

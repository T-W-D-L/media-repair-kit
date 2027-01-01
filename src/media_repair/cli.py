from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from media_repair.ffmpeg_utils import (
    check_deepfilternet_available,
    check_nvenc_available,
    find_binary,
)
from media_repair.pipeline import (
    collect_media_files,
    diagnose_path,
    repair_batch,
    verify_pair,
)
from media_repair.schemas import HwAccelMode, RepairPreset, Severity, VideoCompressMode

app = typer.Typer(
    name="mediarepair",
    help="影音檔案診斷解析、格式修復與原聲保真增強工具套件。",
    no_args_is_help=True,
)
console = Console()


@app.command()
def doctor() -> None:
    """檢查本機依賴工具、硬體編碼 (NVENC) 與選配 AI 降噪套件狀態。"""
    ffmpeg_bin = find_binary("ffmpeg")
    ffprobe_bin = find_binary("ffprobe")
    untrunc_bin = find_binary("untrunc")
    nvenc_ok = check_nvenc_available(ffmpeg_bin) if ffmpeg_bin else False
    df_ok = check_deepfilternet_available()

    table = Table(title="media-repair-kit 環境診斷", show_lines=True)
    table.add_column("元件", style="cyan", no_wrap=True)
    table.add_column("狀態", style="bold")
    table.add_column("說明 / 路徑")

    table.add_row(
        "ffmpeg",
        "[green]OK[/green]" if ffmpeg_bin else "[red]MISSING[/red]",
        ffmpeg_bin or "請安裝 FFmpeg 並加入 PATH",
    )
    table.add_row(
        "ffprobe",
        "[green]OK[/green]" if ffprobe_bin else "[red]MISSING[/red]",
        ffprobe_bin or "請安裝 FFprobe 並加入 PATH",
    )
    table.add_row(
        "NVENC (GPU 加速)",
        "[green]AVAILABLE[/green]" if nvenc_ok else "[yellow]CPU FALLBACK[/yellow]",
        "可使用 h264_nvenc 硬體加速" if nvenc_ok else "將使用 libx264 CPU 編碼",
    )
    table.add_row(
        "untrunc (選配)",
        "[green]OK[/green]" if untrunc_bin else "[dim]NOT INSTALLED[/dim]",
        untrunc_bin or "僅在救援缺少 moov atom 的截斷 MP4/MOV 時需要",
    )
    table.add_row(
        "RNNoise AI 降噪 (arnndn)",
        "[green]OK[/green]" if df_ok else "[dim]NOT INSTALLED[/dim]",
        "已就緒 (denoise-ai)" if df_ok else "缺少 models/sh.rnnn 模型檔",
    )
    console.print(table)


@app.command()
def inspect(
    target: Path = typer.Argument(..., exists=True, help="要解析的影音檔或資料夾"),
    json_out: Optional[Path] = typer.Option(None, "--json-out", help="將診斷結果匯出為 JSON"),
    skip_decode_scan: bool = typer.Option(False, "--fast", help="跳過全檔解碼掃描以加速檢查"),
) -> None:
    """執行四層檔案資訊解析並輸出診斷報告與修復處方。"""
    files = collect_media_files(target)
    reports = []
    for f in files:
        rep = diagnose_path(f, skip_decode_scan=skip_decode_scan)
        reports.append(rep)

        c = rep.container
        fmt = rep.format_info
        a = rep.audio_metrics
        d = rep.decode_scan

        summary = (
            f"[bold]檔案：[/bold]{f.name} ({c.file_size_bytes:,} bytes)\n"
            f"[bold]容器：[/bold]magic={c.detected_magic} | ext={c.extension} | "
            f"moov={c.has_moov} | mdat={c.has_mdat} | faststart={c.moov_before_mdat}\n"
            f"[bold]時長 / 解碼錯誤：[/bold]{fmt.duration or 'N/A'}s | errors={d.error_count} "
            f"(corrupt={d.corrupt_count}, ts={d.timestamp_issue_count})\n"
            f"[bold]音訊指標：[/bold]LUFS={a.integrated_lufs} | LRA={a.loudness_range_lu} | "
            f"Peak={a.true_peak_dbtp} dBTP | NoiseFloor={a.noise_floor_db} dB | "
            f"DeadCh={a.dead_channel} | PhaseCancel={a.phase_cancelled}"
        )
        console.print(Panel(summary, title=f"診斷報告: {f.name}", border_style="blue"))

        ftable = Table(show_header=True, header_style="bold magenta")
        ftable.add_column("嚴重度", width=10)
        ftable.add_column("代碼", width=20)
        ftable.add_column("說明")
        ftable.add_column("建議處置")

        sev_style = {
            Severity.OK: "green",
            Severity.INFO: "cyan",
            Severity.WARNING: "yellow",
            Severity.CRITICAL: "red",
        }
        for item in rep.findings:
            color = sev_style[item.severity]
            ftable.add_row(
                f"[{color}]{item.severity.value.upper()}[/{color}]",
                item.code,
                item.message,
                item.recommendation,
            )
        console.print(ftable)

        plan = rep.recommended_plan
        console.print(
            f"[bold green]建議修復計畫：[/bold green]"
            f"container={plan.container_action or 'none'}, "
            f"audio={plan.audio_preset.value if plan.audio_preset else 'none'}\n"
        )

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            reports[0].model_dump_json(indent=2)
            if len(reports) == 1
            else "[" + ",\n".join(r.model_dump_json(indent=2) for r in reports) + "]"
        )
        json_out.write_text(payload, encoding="utf-8")
        console.print(f"[green]已寫入 JSON 報告：[/green]{json_out}")


@app.command()
def repair(
    target: Path = typer.Argument(..., exists=True, help="要修復的影音檔或資料夾"),
    out: Path = typer.Option(Path("./repaired"), "--out", "-o", help="輸出資料夾（絕不覆寫原檔）"),
    preset: RepairPreset = typer.Option(RepairPreset.AUTO, "--preset", "-p", help="修復策略預設"),
    ref_file: Optional[Path] = typer.Option(None, "--ref-file", help="untrunc 所需的正常參考檔"),
    hwaccel: HwAccelMode = typer.Option(HwAccelMode.AUTO, "--hwaccel", help="轉碼硬體加速模式"),
    compress: VideoCompressMode = typer.Option(
        VideoCompressMode.NONE, "--compress", "-c", help="維持原畫質之影片壓縮模式 (none/hevc/av1/h264)"
    ),
    atten_lim: float = typer.Option(18.0, "--atten-lim", help="DeepFilterNet 最大降噪衰減(dB)"),
    no_resume: bool = typer.Option(False, "--no-resume", help="停用 manifest.jsonl 斷點續傳"),
) -> None:
    """執行容器修復與原聲保真增強，並自動驗證修復結果。"""
    entries = repair_batch(
        target=target,
        out_dir=out,
        preset=preset,
        ref_file=ref_file,
        hwaccel=hwaccel,
        atten_lim_db=atten_lim,
        compress=compress,
        resume=not no_resume,
    )

    table = Table(title="修復結果總覽", show_lines=True)
    table.add_column("來源檔案")
    table.add_column("狀態")
    table.add_column("套用策略")
    table.add_column("前後驗證 (Errors / LUFS)")
    table.add_column("輸出檔案")

    for e in entries:
        status_str = {
            "completed": "[green]COMPLETED[/green]",
            "skipped": "[cyan]SKIPPED (已處理)[/cyan]",
            "failed": "[red]FAILED[/red]",
        }.get(e.status, e.status)

        v_str = e.error or ""
        if e.verification:
            v = e.verification
            v_str = (
                f"err: {v.before_errors} -> {v.after_errors} | "
                f"LUFS: {v.before_lufs} -> {v.after_lufs}"
            )
        table.add_row(
            Path(e.source_path).name,
            status_str,
            f"{e.container_action_used or '-'} / {e.preset_used}",
            v_str,
            Path(e.output_path).name if e.output_path else "-",
        )
    console.print(table)


@app.command()
def verify(
    before: Path = typer.Argument(..., exists=True, help="修復前檔案"),
    after: Path = typer.Argument(..., exists=True, help="修復後檔案"),
) -> None:
    """量化比對修復前後的解碼錯誤與聲學指標。"""
    res = verify_pair(before, after)
    color = "green" if res.passed else "red"
    console.print(
        Panel(
            f"[bold]驗證結果：[/bold][{color}]{'PASS' if res.passed else 'FAIL'}[/{color}]\n"
            f"解碼錯誤數：{res.before_errors} -> {res.after_errors}\n"
            f"整合響度 (LUFS)：{res.before_lufs} -> {res.after_lufs}\n"
            f"True Peak (dBTP)：{res.before_true_peak_dbtp} -> {res.after_true_peak_dbtp}\n"
            f"時長 (s)：{res.before_duration} -> {res.after_duration}\n"
            + ("\n".join(res.notes) if res.notes else ""),
            title="Verify Comparison",
        )
    )


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", "--host", help="監聽主機位址"),
    port: int = typer.Option(8765, "--port", help="監聽連接埠"),
) -> None:
    """啟動地端網頁版介面，支援拖曳上傳、診斷、修復與前後試聽對比。"""
    import uvicorn

    console.print(f"[bold green]啟動地端網頁介面：[/bold green]http://{host}:{port}")
    uvicorn.run("media_repair.web:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from media_repair import web


def test_web_index_and_inspect_repair_flow(
    golden_media: dict[str, Path], tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(web, "WEB_WORKSPACE", tmp_path / "web_ws")
    monkeypatch.setattr(web, "UPLOAD_DIR", tmp_path / "web_ws" / "uploads")
    monkeypatch.setattr(web, "REPAIRED_DIR", tmp_path / "web_ws" / "repaired")

    client = TestClient(web.app)

    # 1. Index HTML & Capabilities
    home = client.get("/")
    assert home.status_code == 200
    assert "media-repair-kit" in home.text
    caps = client.get("/api/capabilities")
    assert caps.status_code == 200
    assert "deepfilternet_available" in caps.json()

    # 2. Upload & Inspect
    src = golden_media["quiet_mp4"]
    with src.open("rb") as f:
        ins = client.post("/api/inspect", files={"file": ("quiet_speech.mp4", f, "video/mp4")})
    assert ins.status_code == 200
    ins_data = ins.json()
    file_id = ins_data["file_id"]
    assert any(item["code"] == "TOO_QUIET" for item in ins_data["report"]["findings"])

    # 3. Repair with voice-clean & hevc
    rep = client.post(
        "/api/repair",
        data={
            "file_id": file_id,
            "preset": "voice-clean",
            "compress": "hevc",
            "atten_lim": "18",
            "hwaccel": "auto",
        },
    )
    assert rep.status_code == 200
    rep_data = rep.json()
    assert rep_data["entry"]["status"] == "completed"
    assert rep_data["entry"]["verification"]["passed"] is True

    # 4. Stream / Download repaired media
    media_res = client.get(f"/api/media/{rep_data['after_id']}")
    assert media_res.status_code == 200
    assert len(media_res.content) > 0

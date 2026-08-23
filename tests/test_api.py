from __future__ import annotations

import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from bookvoice.api import create_app


def wait_for_jobs(client: TestClient, project_id: str, segment_ids: list[str]) -> list[dict]:
    selected = set(segment_ids)
    for _ in range(100):
        jobs = [job for job in client.get(f"/api/projects/{project_id}/jobs").json() if job["segment_id"] in selected]
        if jobs and all(job["state"] in {"done", "failed"} for job in jobs):
            return jobs
        time.sleep(0.01)
    raise AssertionError("jobs did not finish")


def test_import_edit_and_render():
    with tempfile.TemporaryDirectory() as temporary:
        client = TestClient(create_app(Path(temporary), test_mode=True))
        assert client.get("/api/health").json()["status"] == "ok"
        backend_ids = {item["id"] for item in client.get("/api/backends").json()["items"]}
        assert {"qwen3-tts-0.6b-base", "xtts-v2", "kokoro-82m-en", "silero-v3-tts-en", "cosyvoice3-0.5b", "f5-tts-russian-v2", "silero-v5-tts-ru", "ruaccent", "silero-stress"} <= backend_ids
        assert "chatterbox-multilingual-v3" not in backend_ids
        response = client.post(
            "/api/projects/import",
            files={"file": ("story.txt", "Chapter 1\n\n— Hello, — said Alice.".encode(), "text/plain")},
        )
        assert response.status_code == 200, response.text
        project = response.json()
        assert project["chapters"][0]["title"] == "Chapter 1"
        assert "alice" in project["characters"]
        segment = project["segments"][0]
        changed = client.patch(
            f"/api/projects/{project['id']}/segments/{segment['id']}",
            json={"speaker_id": "alice", "status": "reviewed"},
        )
        assert changed.json()["speaker_id"] == "alice"
        rendered = client.post(f"/api/projects/{project['id']}/synthesis", json={"segment_ids": [segment["id"]]})
        assert rendered.status_code == 409
        blocked = client.patch(
            f"/api/projects/{project['id']}/characters/alice", json={"voice": "mock-warm"}
        )
        assert blocked.status_code == 422
        phrase = client.patch(
            f"/api/projects/{project['id']}/characters/alice",
            json={"test_phrase": "Hello there.", "test_phrase_source": "manual", "test_phrase_language": "en"},
        )
        assert phrase.status_code == 200
        preview = client.post(
            f"/api/projects/{project['id']}/characters/alice/preview",
            json={"voice_ids": ["mock-warm", "mock-deep"]},
        )
        assert preview.status_code == 200
        assert len(preview.json()["previews"]) == 2
        audio = client.get(preview.json()["previews"][0]["url"])
        assert audio.status_code == 200
        assert audio.headers["content-type"].startswith("audio/wav")
        dotted_voice = "qwen3-tts-0.6b-base--preset-vivian"
        dotted_path = Path(temporary) / "projects" / project["id"] / "audio" / "previews" / "alice" / f"{dotted_voice}.wav"
        dotted_path.write_bytes(audio.content)
        assert client.get(f"/api/projects/{project['id']}/preview-audio/alice/{dotted_voice}").status_code == 200
        chosen = client.patch(
            f"/api/projects/{project['id']}/characters/alice", json={"voice": "mock-warm"}
        )
        assert chosen.status_code == 200
        scene = client.post(
            f"/api/projects/{project['id']}/test-scene", json={"segment_ids": [segment["id"]]}
        )
        assert scene.status_code == 200
        assert wait_for_jobs(client, project["id"], [segment["id"]])[0]["state"] == "done"
        chapters = client.get(f"/api/projects/{project['id']}/chapter-outputs").json()
        # The author clause is the second segment in this chapter, so a
        # partial test scene must not publish an incomplete chapter file.
        assert chapters[0]["ready"] is False
        benchmark = client.post(
            f"/api/projects/{project['id']}/benchmark",
            json={"voice_id": "mock-warm", "device": "cpu", "segment_id": segment["id"]},
        )
        assert benchmark.status_code == 200
        assert benchmark.json()["rtf"] >= 0
        assert client.get(benchmark.json()["url"]).status_code == 200
        merged = client.post(
            f"/api/projects/{project['id']}/test-scene/merge", json={"segment_ids": [segment["id"]]}
        )
        assert merged.status_code == 200
        merged_audio = client.get(merged.json()["url"])
        assert merged_audio.status_code == 200
        assert merged_audio.headers["content-type"].startswith("audio/wav")
        assert client.post(f"/api/projects/{project['id']}/test-scene/approve").status_code == 200
        rendered = client.post(f"/api/projects/{project['id']}/synthesis", json={"segment_ids": [segment["id"]]})
        assert rendered.status_code == 200
        assert wait_for_jobs(client, project["id"], [segment["id"]])[0]["state"] == "done"

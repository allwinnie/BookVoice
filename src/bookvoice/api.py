from __future__ import annotations

import shutil
import re
import threading
import time
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .importers import import_book
from .characters import phrase_candidates
from .queue import JobQueue
from .segmenter import segment_document
from .storage import ProjectStore
from .storage import read_json, write_json
from .tts import MockTTS, SynthesisRequest, WorkerTTS
from .voices import save_reference, voice_registry
from .backend_registry import BackendRegistry
from .accent import WorkerAccentor
from .audio import concatenate_wav


class SegmentPatch(BaseModel):
    display_text: str | None = None
    tts_text: str | None = None
    language: str | None = None
    speaker_id: str | None = None
    status: str | None = None


class SynthesisBody(BaseModel):
    segment_ids: list[str]
    engine: str = "mock"
    device: str | None = None
    devices: dict[str, str] = Field(default_factory=dict)
    voice_mode: str = "cast"


class AssemblyBody(BaseModel):
    export_mp3: bool = False
    mp3_bitrate_kbps: int = 128


class BenchmarkBody(BaseModel):
    voice_id: str
    device: str
    segment_id: str | None = None


class CharacterPatch(BaseModel):
    name: str | None = None
    aliases: list[str] | None = None
    test_phrase: str | None = None
    test_phrase_source: str | None = None
    test_phrase_language: str | None = None
    voice: str | None = None
    voice_note: str | None = None
    locked: bool | None = None


class PreviewBody(BaseModel):
    voice_ids: list[str]
    speed: float = 1.0


class BackendConfiguration(BaseModel):
    python_path: str
    device: str = "cpu"
    accepted_license: bool = False


class AccentorSelection(BaseModel):
    backend_id: str | None


def _single_voice_text_overrides(segments: list[dict], selected_ids: set[str]) -> dict[str, str]:
    """Reconstruct paragraph-sized chunks without changing the cast script."""

    selected = sorted(
        (segment for segment in segments if segment["id"] in selected_ids),
        key=lambda segment: segment["order"],
    )
    groups: list[list[dict]] = []
    for segment in selected:
        locator = segment.get("source_locator") or {}
        key = (segment["chapter_id"], locator.get("paragraph", segment["id"]), segment["language"])
        previous = groups[-1][-1] if groups else None
        previous_locator = (previous or {}).get("source_locator") or {}
        previous_key = (
            previous.get("chapter_id"), previous_locator.get("paragraph", previous.get("id")), previous.get("language")
        ) if previous else None
        if previous is None or key != previous_key:
            groups.append([segment])
        else:
            groups[-1].append(segment)
    overrides: dict[str, str] = {}
    for group in groups:
        text = " ".join(str(segment.get("tts_text", "")).strip() for segment in group if str(segment.get("tts_text", "")).strip())
        if not text:
            continue
        overrides[group[0]["id"]] = text
        for segment in group[1:]:
            overrides[segment["id"]] = JobQueue.SKIP_GROUP_MEMBER
    return overrides


def _queue_with_assigned_voices(
    store: ProjectStore, queue: JobQueue, project_id: str, segment_ids: list[str],
    available_voices: list[dict], device: str | None = None,
    devices: dict[str, str] | None = None, voice_mode: str = "cast",
) -> list[dict]:
    project = store.project(project_id)
    voices = {voice["id"]: voice for voice in available_voices}
    segments = {segment["id"]: segment for segment in project["segments"]}
    assignments: list[tuple[str, str, str]] = []
    text_overrides = _single_voice_text_overrides(project["segments"], set(segment_ids)) if voice_mode == "narrator" else {}
    missing: set[str] = set()
    for segment_id in segment_ids:
        segment = segments.get(segment_id)
        if not segment:
            continue
        character_id = "narrator" if voice_mode == "narrator" else (segment.get("speaker_id") or "narrator")
        character = project["characters"].get(character_id, {})
        voice_id = character.get("voice") if voice_mode == "narrator" else (segment.get("voice_override") or character.get("voice"))
        if not voice_id or voice_id not in voices:
            missing.add(character.get("name") or character_id)
            continue
        assignments.append((segment_id, voices[voice_id]["engine"], voice_id))
    if missing:
        raise ValueError("Не назначены голоса: " + ", ".join(sorted(missing)))
    # A legacy client sends one global device. It is safe for a single engine,
    # but must not force Qwen onto CPU merely because Silero is CPU-only.
    engines_in_request = {engine for _segment_id, engine, _voice_id in assignments}
    legacy_device = device if len(engines_in_request) <= 1 else None
    grouped: dict[tuple[str, str, str | None], list[str]] = {}
    for segment_id, engine, voice_id in assignments:
        selected_device = (devices or {}).get(engine, legacy_device)
        grouped.setdefault((engine, voice_id, selected_device), []).append(segment_id)
    for (engine, voice_id, selected_device), ids in grouped.items():
        queue.enqueue(project_id, ids, engine, voice_id, selected_device, text_overrides)
    selected_chapters = {
        segments[segment_id]["chapter_id"]
        for segment_id in segment_ids if segment_id in segments
    }
    # Enqueue is grouped by voice/backend. Run one final assembly sweep only
    # after every group has adopted its cached WAVs or entered the queue.
    queue.merge_ready_chapters(project_id, selected_chapters)
    requested = {
        (segment_id, engine)
        for (engine, _voice_id, _selected_device), ids in grouped.items()
        for segment_id in ids
    }
    return [
        job for job in queue.status(project_id)
        if (job["segment_id"], job["engine"]) in requested
    ]


def _queue_summary(jobs: list[dict]) -> dict[str, int]:
    return {
        "total": len(jobs),
        "queued": sum(job["state"] in {"pending", "running"} for job in jobs),
        "cached": sum(job["state"] == "done" and bool(job.get("cache_hit")) for job in jobs),
        "done": sum(job["state"] == "done" for job in jobs),
        "failed": sum(job["state"] == "failed" for job in jobs),
    }


def create_app(data_dir: Path, test_mode: bool = False) -> FastAPI:
    app = FastAPI(title="BookVoice", version="0.1.0")
    store = ProjectStore(data_dir)
    backend_registry = BackendRegistry(store.data_dir)
    adapters: dict[object, Any] = {"mock": MockTTS()} if test_mode else {}
    worker_script = Path(__file__).parents[2] / "workers" / "model_worker.py"
    for backend in backend_registry.list():
        if backend["kind"] == "tts" and backend["installed"] and backend["enabled"]:
            for device in backend.get("runtime_devices") or [backend["device"]]:
                adapters[(backend["id"], device)] = WorkerTTS(backend["id"], Path(backend["python_path"]), device, worker_script)
            adapters[backend["id"]] = adapters[(backend["id"], backend["device"])]
    accentor = None
    accentor_id = backend_registry.configurations().get("accentor")
    if accentor_id:
        accent_config = next((item for item in backend_registry.list() if item["id"] == accentor_id and item["installed"]), None)
        if accent_config:
            accentor = WorkerAccentor(accentor_id, Path(accent_config["python_path"]), accent_config["device"] or "cpu", Path(__file__).parents[2] / "workers" / "accent_worker.py")
    queue = JobQueue(store, adapters, accentor)
    refreshed_imports = {
        project["id"]: excluded
        for project in store.list_projects()
        if (excluded := store.refresh_import_structure(project["id"]))
    }
    excluded_endnotes = {
        project["id"]: excluded
        for project in store.list_projects()
        if (excluded := store.exclude_trailing_endnotes(project["id"]))
    }
    startup_queue_cleanup = queue.clear_stale_queue()
    runner_guard = threading.Lock()
    runner_thread: threading.Thread | None = None
    interactive_condition = threading.Condition()
    interactive_requests = 0

    @contextmanager
    def interactive_inference():
        """Give previews/benchmarks the next model slot after the current segment."""
        nonlocal interactive_requests
        with interactive_condition:
            interactive_requests += 1
            interactive_condition.notify_all()
        try:
            yield
        finally:
            with interactive_condition:
                interactive_requests -= 1
                interactive_condition.notify_all()

    def drain_queue() -> None:
        nonlocal runner_thread, interactive_requests
        while True:
            with interactive_condition:
                while interactive_requests:
                    interactive_condition.wait(timeout=0.5)
            if queue.run_one() is not None:
                continue
            with runner_guard:
                if any(job["state"] == "pending" for project in store.list_projects() for job in queue.status(project["id"])):
                    continue
                runner_thread = None
                return

    def start_queue_runner() -> None:
        nonlocal runner_thread
        with runner_guard:
            if runner_thread and runner_thread.is_alive():
                return
            runner_thread = threading.Thread(
                target=drain_queue,
                name="bookvoice-synthesis", daemon=True,
            )
            runner_thread.start()
    static = Path(__file__).parent / "static"

    def available_voices() -> list[dict]:
        voices = voice_registry(store)
        if test_mode:
            voices += [
                {"id": "mock-warm", "name": "Mock warm", "kind": "test", "engine": "mock", "languages": ["ru", "en"]},
                {"id": "mock-deep", "name": "Mock deep", "kind": "test", "engine": "mock", "languages": ["ru", "en"]},
            ]
        return voices

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "engines": sorted({key if isinstance(key, str) else key[0] for key in queue.adapters}),
            "startup_queue_cleanup": startup_queue_cleanup,
            "refreshed_imports": refreshed_imports,
            "excluded_endnotes": excluded_endnotes,
        }

    @app.get("/api/projects")
    def projects():
        return store.list_projects()

    @app.post("/api/projects/import")
    async def upload(file: UploadFile = File(...)):
        suffix = Path(file.filename or "book").suffix.lower()
        if suffix not in {".txt", ".text", ".md", ".fb2", ".epub", ".rtf"}:
            raise HTTPException(415, "Поддерживаются TXT, FB2, EPUB и RTF")
        target = store.uploads_dir / f"upload-{__import__('uuid').uuid4().hex}{suffix}"
        with target.open("wb") as output:
            shutil.copyfileobj(file.file, output)
        try:
            document = import_book(target)
            project_id = store.create_project(document, segment_document(document), target, file.filename or target.name)
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(422, str(exc)) from exc
        target.unlink(missing_ok=True)
        return store.project(project_id)

    @app.get("/api/projects/{project_id}")
    def project(project_id: str):
        try:
            return store.project(project_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, "Проект не найден") from exc

    @app.post("/api/projects/{project_id}/analyze")
    def analyze(project_id: str):
        try:
            return store.reanalyze(project_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, "Проект не найден") from exc

    @app.get("/api/projects/{project_id}/characters/{character_id}/phrases")
    def phrases(project_id: str, character_id: str):
        project_data = store.project(project_id)
        return phrase_candidates(character_id, project_data["segments"])

    @app.patch("/api/projects/{project_id}/characters/{character_id}")
    def patch_character(project_id: str, character_id: str, body: CharacterPatch):
        root = store.project_path(project_id)
        characters = read_json(root / "characters.json", {})
        if character_id not in characters:
            raise HTTPException(404, "Персонаж не найден")
        changes = body.model_dump(exclude_unset=True)
        candidate = {**characters[character_id], **changes}
        if candidate.get("voice") and not str(candidate.get("test_phrase", "")).strip():
            raise HTTPException(422, "Сначала выберите или введите тестовую фразу")
        characters[character_id] = candidate
        write_json(root / "characters.json", characters)
        return candidate

    @app.get("/api/voices")
    def voices():
        return available_voices()

    @app.get("/api/backends")
    def backends():
        return {"items": backend_registry.list(), "accentor": backend_registry.configurations().get("accentor")}

    @app.put("/api/backends/{backend_id}")
    def configure_backend(backend_id: str, body: BackendConfiguration):
        try:
            configured = backend_registry.configure(backend_id, Path(body.python_path), body.device, body.accepted_license)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"backend": configured, "restart_required": True}

    @app.put("/api/accentor")
    def select_accentor(body: AccentorSelection):
        try:
            backend_registry.set_accentor(body.backend_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"accentor": body.backend_id, "restart_required": True}

    @app.post("/api/voices/reference")
    async def upload_voice(file: UploadFile = File(...), consent: bool = Form(False)):
        content = await file.read()
        try:
            return save_reference(store, file.filename or "reference.wav", content, consent)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/projects/{project_id}/characters/{character_id}/voice-reference")
    async def upload_character_voice(project_id: str, character_id: str, file: UploadFile = File(...), consent: bool = Form(False)):
        project_data = store.project(project_id)
        character = project_data["characters"].get(character_id)
        if not character:
            raise HTTPException(404, "Персонаж не найден")
        content = await file.read()
        try:
            reference = save_reference(store, file.filename or "reference.wav", content, consent, character_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        clone_ids = [
            f"qwen3-tts-0.6b-base--{reference['id']}",
            f"xtts-v2--{reference['id']}",
        ]
        voice = next((item for item in available_voices() if item["id"] in clone_ids), None)
        if not voice:
            raise HTTPException(409, "Не подключёны Qwen3-TTS или XTTS v2")
        return voice

    @app.post("/api/projects/{project_id}/characters/{character_id}/preview")
    def preview_voices(project_id: str, character_id: str, body: PreviewBody):
        project_data = store.project(project_id)
        character = project_data["characters"].get(character_id)
        if not character:
            raise HTTPException(404, "Персонаж не найден")
        phrase = str(character.get("test_phrase", "")).strip()
        language = character.get("test_phrase_language") or project_data["language"]
        if not phrase:
            raise HTTPException(422, "Сначала выберите или введите тестовую фразу")
        known = {voice["id"]: voice for voice in available_voices()}
        unknown = [voice_id for voice_id in body.voice_ids if voice_id not in known]
        if unknown:
            raise HTTPException(422, f"Неизвестные голоса: {', '.join(unknown)}")
        unavailable = [known[voice_id]["name"] for voice_id in body.voice_ids if not known[voice_id].get("available", True)]
        if unavailable:
            raise HTTPException(422, f"Недоступно без референса: {', '.join(unavailable)}")
        previews = []
        with interactive_inference():
            for voice_id in body.voice_ids:
                output = store.project_path(project_id) / "audio" / "previews" / character_id / f"{voice_id}.wav"
                voice = known[voice_id]
                try:
                    reference = voice.get("reference_path")
                    queue.synthesize(voice["engine"], None, SynthesisRequest(
                        text=phrase, language=language, output=output, speaker_id=character_id,
                        voice_id=voice_id, speed=body.speed,
                        voice_reference=store.data_dir / reference if reference else None,
                        preset_voice=voice.get("preset_voice"),
                    ))
                except RuntimeError as exc:
                    raise HTTPException(502, f"Ошибка TTS {voice['name']}: {exc}") from exc
                previews.append({"voice": voice, "url": f"/api/projects/{project_id}/preview-audio/{character_id}/{voice_id}"})
        return {"phrase": phrase, "language": language, "previews": previews}

    @app.get("/api/projects/{project_id}/preview-audio/{character_id}/{voice_id}")
    def preview_audio(project_id: str, character_id: str, voice_id: str):
        if not all(re.fullmatch(r"[A-Za-z0-9._-]+", value) for value in (character_id, voice_id)):
            raise HTTPException(404)
        path = store.project_path(project_id) / "audio" / "previews" / character_id / f"{voice_id}.wav"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    @app.patch("/api/projects/{project_id}/segments/{segment_id}")
    def patch_segment(project_id: str, segment_id: str, body: SegmentPatch):
        try:
            return store.update_segment(project_id, segment_id, body.model_dump(exclude_unset=True))
        except KeyError as exc:
            raise HTTPException(404, "Сегмент не найден") from exc

    @app.put("/api/projects/{project_id}/{name}")
    def put_named(project_id: str, name: str, value: dict[str, Any]):
        try:
            store.save_named_json(project_id, name, value)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"saved": True}

    @app.post("/api/projects/{project_id}/synthesis")
    def synthesize(project_id: str, body: SynthesisBody):
        project_data = store.project(project_id)
        if not project_data.get("test_scene_approved"):
            raise HTTPException(409, "Сначала сгенерируйте и утвердите тестовую сцену")
        try:
            if body.voice_mode not in {"cast", "narrator"}:
                raise ValueError("Неизвестный режим голосов")
            processed = _queue_with_assigned_voices(store, queue, project_id, body.segment_ids, available_voices(), body.device, body.devices, body.voice_mode)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        start_queue_runner()
        return {**_queue_summary(processed), "segment_ids": body.segment_ids, "jobs": processed}

    @app.post("/api/projects/{project_id}/test-scene")
    def test_scene(project_id: str, body: SynthesisBody):
        try:
            if body.voice_mode not in {"cast", "narrator"}:
                raise ValueError("Неизвестный режим голосов")
            processed = _queue_with_assigned_voices(store, queue, project_id, body.segment_ids, available_voices(), body.device, body.devices, body.voice_mode)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        start_queue_runner()
        return {**_queue_summary(processed), "segment_ids": body.segment_ids, "jobs": processed}

    @app.post("/api/projects/{project_id}/test-scene/approve")
    def approve_test_scene(project_id: str):
        metadata = store.update_project_metadata(project_id, {"test_scene_approved": True})
        return {"approved": metadata["test_scene_approved"]}

    @app.post("/api/projects/{project_id}/test-scene/merge")
    def merge_test_scene(project_id: str, body: SynthesisBody):
        project_data = store.project(project_id)
        segments = {segment["id"]: segment for segment in project_data["segments"]}
        parts = []
        for segment_id in body.segment_ids:
            segment = segments.get(segment_id)
            path = store.project_path(project_id) / "audio" / "segments" / f"{segment_id}.wav"
            if not segment or not path.is_file():
                raise HTTPException(409, f"Фрагмент тестовой сцены ещё не готов: {segment_id}")
            parts.append((path, int(segment.get("pause_after_ms", 250))))
        try:
            concatenate_wav(parts, store.project_path(project_id) / "audio" / "test-scene.wav")
        except (ValueError, wave.Error) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"url": f"/api/projects/{project_id}/test-scene/audio", "segments": len(parts)}

    @app.get("/api/projects/{project_id}/test-scene/audio")
    def test_scene_audio(project_id: str):
        path = store.project_path(project_id) / "audio" / "test-scene.wav"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/projects/{project_id}/segment-audio/{segment_id}")
    def segment_audio(project_id: str, segment_id: str):
        if not re.fullmatch(r"[a-f0-9-]{36}", segment_id):
            raise HTTPException(404)
        path = store.project_path(project_id) / "audio" / "segments" / f"{segment_id}.wav"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/projects/{project_id}/jobs")
    def jobs(project_id: str):
        return queue.status(project_id)

    @app.post("/api/projects/{project_id}/benchmark")
    def benchmark(project_id: str, body: BenchmarkBody):
        project_data = store.project(project_id)
        voices = {voice["id"]: voice for voice in available_voices()}
        voice = voices.get(body.voice_id)
        if not voice:
            raise HTTPException(422, "Неизвестный голос для benchmark")
        segment = next((item for item in project_data["segments"] if item["id"] == body.segment_id), None)
        if segment is None:
            segment = next((item for item in project_data["segments"] if item.get("speaker_id") == "narrator"), project_data["segments"][0])
        text = segment["tts_text"].strip()
        if len(text) > 280:
            text = text[:280].rsplit(" ", 1)[0].rstrip(" ,;:-") + "."
        output = store.project_path(project_id) / "audio" / "benchmarks" / f"{voice['engine']}-{body.device}.wav"
        reference = voice.get("reference_path")
        request = SynthesisRequest(
            text=text, language=segment["language"], output=output,
            speaker_id=segment.get("speaker_id"), voice_id=body.voice_id,
            voice_reference=store.data_dir / reference if reference else None,
            preset_voice=voice.get("preset_voice"),
        )
        try:
            with interactive_inference():
                warmup = SynthesisRequest(
                    text="Короткая проверка.", language=segment["language"],
                    output=output.with_name(output.stem + "-warmup.wav"),
                    speaker_id=request.speaker_id, voice_id=request.voice_id,
                    voice_reference=request.voice_reference, preset_voice=request.preset_voice,
                )
                preparation_started = time.perf_counter()
                queue.synthesize(voice["engine"], body.device, warmup)
                preparation = time.perf_counter() - preparation_started
                started = time.perf_counter()
                queue.synthesize(voice["engine"], body.device, request)
                elapsed = time.perf_counter() - started
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        with wave.open(str(output)) as audio:
            duration = audio.getnframes() / audio.getframerate()
        return {
            "device": body.device, "preparation_seconds": round(preparation, 3), "elapsed_seconds": round(elapsed, 3),
            "audio_seconds": round(duration, 3), "rtf": round(elapsed / max(duration, .001), 3),
            "url": f"/api/projects/{project_id}/benchmark-audio/{voice['engine']}/{body.device}",
            "text": text,
        }

    @app.get("/api/projects/{project_id}/benchmark-audio/{engine}/{device}")
    def benchmark_audio(project_id: str, engine: str, device: str):
        if not all(re.fullmatch(r"[A-Za-z0-9._-]+", value) for value in (engine, device)):
            raise HTTPException(404)
        path = store.project_path(project_id) / "audio" / "benchmarks" / f"{engine}-{device}.wav"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/projects/{project_id}/chapter-outputs")
    def chapter_outputs(project_id: str):
        project_data = store.project(project_id)
        root = store.project_path(project_id) / "audio" / "chapters"
        result = []
        for chapter in project_data.get("chapters", []):
            path = root / f"{chapter['id']}.wav"
            assembly = read_json(path.with_suffix(".json"), {})
            result.append({
                **chapter, "ready": path.is_file(),
                "assembly_state": assembly.get("state", "ready" if path.is_file() else "waiting"),
                "assembly_error": assembly.get("error"),
                "url": f"/api/projects/{project_id}/chapter-audio/{chapter['id']}",
                "segment_count": sum(1 for segment in project_data["segments"] if segment["chapter_id"] == chapter["id"]),
            })
        return result

    @app.get("/api/projects/{project_id}/chapter-audio/{chapter_id}")
    def chapter_audio(project_id: str, chapter_id: str):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", chapter_id):
            raise HTTPException(404)
        path = store.project_path(project_id) / "audio" / "chapters" / f"{chapter_id}.wav"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/projects/{project_id}/final-output")
    def final_output(project_id: str):
        root = store.project_path(project_id)
        path = root / "audio" / "final" / "book.wav"
        metadata = read_json(path.with_suffix(".json"), {})
        return {
            **metadata, "ready": path.is_file() and metadata.get("state") == "ready",
            "url": f"/api/projects/{project_id}/final-audio",
            "mp3_ready": (root / "audio" / "final" / "book.mp3").is_file(),
            "mp3_url": f"/api/projects/{project_id}/final-audio.mp3",
        }

    @app.post("/api/projects/{project_id}/final-output/assemble")
    def assemble_final_output(project_id: str, body: AssemblyBody):
        queue.merge_ready_chapters(project_id)
        path = queue.merge_book_if_complete(project_id)
        if path is None:
            raise HTTPException(409, "Не все главы готовы к общей склейке")
        if body.export_mp3:
            queue.export_book_mp3(project_id, body.mp3_bitrate_kbps)
        return final_output(project_id)

    @app.get("/api/projects/{project_id}/final-audio")
    def final_audio(project_id: str):
        path = store.project_path(project_id) / "audio" / "final" / "book.wav"
        if not path.is_file():
            raise HTTPException(404)
        project_data = store.project(project_id)
        filename = re.sub(r"[^A-Za-zА-Яа-яЁё0-9._-]+", "-", project_data["title"]).strip("-") or "book"
        return FileResponse(path, media_type="audio/wav", filename=f"{filename}.wav")

    @app.get("/api/projects/{project_id}/final-audio.mp3")
    def final_audio_mp3(project_id: str):
        path = store.project_path(project_id) / "audio" / "final" / "book.mp3"
        if not path.is_file():
            raise HTTPException(404)
        project_data = store.project(project_id)
        filename = re.sub(r"[^A-Za-zА-Яа-яЁё0-9._-]+", "-", project_data["title"]).strip("-") or "book"
        return FileResponse(path, media_type="audio/mpeg", filename=f"{filename}.mp3")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    app.mount("/static", StaticFiles(directory=static), name="static")
    # Chapter WAVs are derived artifacts. Recreate missing outputs at startup
    # when every source segment is already complete (including cache-only runs).
    for project in store.list_projects():
        queue.merge_ready_chapters(project["id"])
    return app

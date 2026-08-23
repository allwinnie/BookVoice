from __future__ import annotations

import datetime as dt
import hashlib
import json
import uuid
import threading
import wave
from pathlib import Path

from .audio import concatenate_wav, convert_wav_to_mp3, write_silence_wav
from .pronunciation import adapt_accented_text
from .storage import ProjectStore, read_json, read_jsonl, write_json
from .text_normalization import normalize_numbers, is_nonverbal_separator
from .tts import MockTTS, SynthesisRequest, TTSAdapter


class JobQueue:
    CACHE_VERSION = "segment-audio-v3"
    SKIP_GROUP_MEMBER = "__BOOKVOICE_GROUP_MEMBER__"
    NONVERBAL_PAUSE = "__BOOKVOICE_NONVERBAL_PAUSE__"

    def __init__(self, store: ProjectStore, adapters: dict[object, TTSAdapter] | None = None, accentor=None):
        self.store = store
        self.adapters = adapters if adapters is not None else {"mock": MockTTS()}
        self.accentor = accentor
        self._db_lock = threading.RLock()
        self._model_lock = threading.RLock()
        self._active_adapter: TTSAdapter | None = None
        self._voice_lock = threading.RLock()
        self._voice_cache_key: tuple[int | None, int | None] | None = None
        self._voice_cache: dict[str, dict] = {}

    def _voices(self) -> dict[str, dict]:
        """Cache the registry until backend or reference configuration changes.

        Building the registry probes isolated Python runtimes. Doing that for
        every segment used to spawn several subprocesses before each inference.
        """

        paths = (self.store.data_dir / "backends.json", self.store.data_dir / "voices.json")
        key = tuple(path.stat().st_mtime_ns if path.exists() else None for path in paths)
        with self._voice_lock:
            if key != self._voice_cache_key:
                from .voices import voice_registry
                self._voice_cache = {voice["id"]: voice for voice in voice_registry(self.store)}
                self._voice_cache_key = key
            return self._voice_cache

    def _adapter(self, engine: str, device: str | None = None) -> TTSAdapter:
        adapter = self.adapters.get((engine, device)) if device else self.adapters.get(engine)
        if adapter is None and device and not any(
            isinstance(key, tuple) and key[0] == engine for key in self.adapters
        ):
            # Lightweight adapters used by tests may be device-independent.
            adapter = self.adapters.get(engine)
        if adapter is None:
            raise ValueError(f"unknown engine/device: {engine}/{device or 'default'}")
        return adapter

    def synthesize(self, engine: str, device: str | None, request: SynthesisRequest) -> Path:
        """Run one model at a time and evict the previously resident TTS.

        Apple Silicon uses unified memory, so keeping CPU and MPS copies (or
        two different TTS models) alive at once can make both dramatically
        slower.
        """

        with self._model_lock:
            adapter = self._adapter(engine, device)
            if adapter is not self._active_adapter:
                release = getattr(self._active_adapter, "release", None)
                if release:
                    release()
                self._active_adapter = adapter
            return adapter.synthesize(request)

    def release_adapter(self, engine: str, device: str | None = None) -> None:
        with self._model_lock:
            adapter = self._adapter(engine, device)
            release = getattr(adapter, "release", None)
            if release:
                release()
            if adapter is self._active_adapter:
                self._active_adapter = None

    def enqueue(
        self, project_id: str, segment_ids: list[str], engine: str,
        voice_id: str | None = None, device: str | None = None,
        text_overrides: dict[str, str] | None = None,
    ) -> int:
        self._adapter(engine, device)
        selected = set(segment_ids)
        root = self.store.project_path(project_id)
        segment_rows = read_jsonl(root / "segments.jsonl")
        segments = {segment["id"]: segment for segment in segment_rows}
        lexicon = read_json(root / "lexicon.json", {"entries": []})
        voices = self._voices()
        chapters = {segments[segment_id]["chapter_id"] for segment_id in selected if segment_id in segments}
        (root / "audio" / "final" / "book.wav").unlink(missing_ok=True)
        (root / "audio" / "final" / "book.mp3").unlink(missing_ok=True)
        (root / "audio" / "final" / "book.json").unlink(missing_ok=True)
        for chapter_id in chapters:
            (root / "audio" / "chapters" / f"{chapter_id}.wav").unlink(missing_ok=True)
            (root / "audio" / "chapters" / f"{chapter_id}.json").unlink(missing_ok=True)
        created = 0
        with self._db_lock:
            for segment_id in segment_ids:
                segment = segments.get(segment_id)
                if segment is None:
                    continue
                text_override = (text_overrides or {}).get(segment_id)
                effective_text = text_override if text_override is not None else segment.get("tts_text", "")
                if text_override != self.SKIP_GROUP_MEMBER and is_nonverbal_separator(effective_text):
                    text_override = self.NONVERBAL_PAUSE
                request_segment = {**segment, "tts_text": text_override} if text_override is not None else segment
                # Only the latest selected backend may own a segment. Historical
                # jobs otherwise pollute progress and can later overwrite audio.
                self.store.db.execute(
                    "UPDATE jobs SET state='superseded', lease_until=NULL, error='Superseded by a newer synthesis request', "
                    "updated_at=CURRENT_TIMESTAMP WHERE project_id=? AND segment_id=? AND engine<>? AND state<>'superseded'",
                    (project_id, segment_id, engine),
                )
                request_hash = self._request_hash(project_id, request_segment, engine, voice_id, lexicon, voices.get(voice_id))
                output = root / "audio" / "segments" / f"{segment_id}.wav"
                metadata_path = output.with_suffix(".json")
                cache_hit = self._cache_reusable(
                    output, metadata_path, request_hash, request_segment, engine, voice_id,
                    allow_legacy=True,
                )
                state = "done" if cache_hit else "pending"
                relative = output.relative_to(root).as_posix() if cache_hit else None
                cursor = self.store.db.execute(
                    "INSERT INTO jobs(id, project_id, segment_id, engine, voice_id, device, state, output_path, request_hash, cache_hit, text_override) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(project_id, segment_id, engine) DO UPDATE SET "
                    "state=excluded.state, voice_id=excluded.voice_id, device=excluded.device, error=NULL, output_path=excluded.output_path, "
                    "request_hash=excluded.request_hash, cache_hit=excluded.cache_hit, text_override=excluded.text_override, lease_until=NULL, updated_at=CURRENT_TIMESTAMP",
                    (uuid.uuid4().hex, project_id, segment_id, engine, voice_id, device, state, relative, request_hash, int(cache_hit), text_override),
                )
                created += cursor.rowcount
            self.store.db.commit()
        for chapter_id in chapters:
            representative = next((segment["id"] for segment in segment_rows if segment["chapter_id"] == chapter_id), None)
            if representative:
                try:
                    self._merge_chapter_if_complete(project_id, representative)
                except Exception:
                    pass
        return created

    def merge_ready_chapters(self, project_id: str, chapter_ids: set[str] | None = None) -> list[dict]:
        """Assemble every fully rendered chapter, including all-cache runs."""
        segments = read_jsonl(self.store.project_path(project_id) / "segments.jsonl")
        representatives: dict[str, str] = {}
        for segment in segments:
            chapter_id = segment["chapter_id"]
            if chapter_ids is None or chapter_id in chapter_ids:
                representatives.setdefault(chapter_id, segment["id"])
        results = []
        for chapter_id, segment_id in representatives.items():
            output = self.store.project_path(project_id) / "audio" / "chapters" / f"{chapter_id}.wav"
            metadata = read_json(output.with_suffix(".json"), {})
            if output.is_file() and self._valid_wav(output) and metadata.get("state") == "ready":
                results.append({"chapter_id": chapter_id, "state": "ready"})
                continue
            try:
                assembled = self._merge_chapter_if_complete(project_id, segment_id)
                results.append({"chapter_id": chapter_id, "state": "ready" if assembled else "waiting"})
            except Exception as exc:
                metadata_path = self.store.project_path(project_id) / "audio" / "chapters" / f"{chapter_id}.json"
                write_json(metadata_path, {"chapter_id": chapter_id, "state": "failed", "error": str(exc)})
                results.append({"chapter_id": chapter_id, "state": "failed", "error": str(exc)})
        try:
            self.merge_book_if_complete(project_id)
        except Exception as exc:
            write_json(
                self.store.project_path(project_id) / "audio" / "final" / "book.json",
                {"state": "failed", "error": str(exc)},
            )
        return results

    def merge_book_if_complete(self, project_id: str) -> Path | None:
        """Assemble all chapter WAVs in document order when every one is ready."""

        root = self.store.project_path(project_id)
        document = read_json(root / "document.json", {})
        chapters = sorted(document.get("chapters", []), key=lambda chapter: chapter["order"])
        if not chapters:
            return None
        chapter_paths = [root / "audio" / "chapters" / f"{chapter['id']}.wav" for chapter in chapters]
        if any(not path.is_file() or not self._valid_wav(path) for path in chapter_paths):
            return None
        signatures = [
            {"chapter_id": chapter["id"], "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for chapter, path in zip(chapters, chapter_paths)
        ]
        output = root / "audio" / "final" / "book.wav"
        metadata_path = output.with_suffix(".json")
        metadata = read_json(metadata_path, {})
        if output.is_file() and self._valid_wav(output) and metadata.get("chapter_signatures") == signatures:
            return output
        parts = [
            (path, 1_500 if index < len(chapter_paths) - 1 else 0)
            for index, path in enumerate(chapter_paths)
        ]
        assembled = concatenate_wav(parts, output)
        with wave.open(str(assembled)) as audio:
            duration = audio.getnframes() / audio.getframerate()
            audio_metadata = {
                "sample_rate": audio.getframerate(), "channels": audio.getnchannels(),
                "sample_width": audio.getsampwidth(), "duration_seconds": round(duration, 3),
            }
        write_json(metadata_path, {
            "state": "ready", "chapter_count": len(chapters),
            "output_path": assembled.relative_to(root).as_posix(),
            "bytes": assembled.stat().st_size, "chapter_signatures": signatures,
            **audio_metadata,
        })
        return assembled

    def export_book_mp3(self, project_id: str, bitrate_kbps: int = 128) -> Path:
        root = self.store.project_path(project_id)
        wav = self.merge_book_if_complete(project_id)
        if wav is None:
            raise ValueError("Не все главы готовы к общей склейке")
        output = root / "audio" / "final" / "book.mp3"
        metadata_path = root / "audio" / "final" / "book.json"
        metadata = read_json(metadata_path, {})
        wav_signature = {"bytes": wav.stat().st_size, "mtime_ns": wav.stat().st_mtime_ns}
        if (
            output.is_file()
            and metadata.get("mp3_source_signature") == wav_signature
            and metadata.get("mp3_bitrate_kbps") == bitrate_kbps
        ):
            return output
        convert_wav_to_mp3(wav, output, bitrate_kbps)
        metadata.update({
            "mp3_path": output.relative_to(root).as_posix(),
            "mp3_bytes": output.stat().st_size,
            "mp3_bitrate_kbps": bitrate_kbps,
            "mp3_source_signature": wav_signature,
        })
        write_json(metadata_path, metadata)
        return output

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _valid_wav(path: Path) -> bool:
        try:
            with wave.open(str(path)) as audio:
                return audio.getnframes() > 0 and audio.getframerate() > 0
        except (OSError, EOFError, wave.Error):
            return False

    def _request_hash(self, project_id: str, segment: dict, engine: str, voice_id: str | None, lexicon: dict | None = None, voice: dict | None = None) -> str:
        if voice is None:
            voice = self._voices().get(voice_id, {})
        payload = {
            "version": self.CACHE_VERSION,
            "engine": engine,
            "voice_id": voice_id,
            "preset_voice": voice.get("preset_voice"),
            "reference_sha256": voice.get("reference_sha256"),
            "language": segment["language"],
            "tts_text": segment["tts_text"],
            "lexicon": lexicon if lexicon is not None else read_json(self.store.project_path(project_id) / "lexicon.json", {"entries": []}),
            "accentor": getattr(self.accentor, "backend_id", None),
            "speed": 1.0,
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _cache_reusable(
        self, output: Path, metadata_path: Path, request_hash: str, segment: dict,
        engine: str, voice_id: str | None, *, allow_legacy: bool = False,
        expected_engine_text: str | None = None,
    ) -> bool:
        if not output.is_file() or not metadata_path.is_file() or not self._valid_wav(output):
            return False
        metadata = read_json(metadata_path, {})
        stored_hash = metadata.get("request_hash")
        if stored_hash and stored_hash != request_hash:
            return False
        if not stored_hash:
            if not allow_legacy:
                return False
            if any((
                metadata.get("engine") != engine,
                metadata.get("voice_id") != voice_id,
                metadata.get("language") != segment["language"],
                metadata.get("source_tts_text") != segment["tts_text"],
            )):
                return False
            engine_text = str(metadata.get("engine_text", ""))
            if not engine_text or (engine.startswith(("qwen3-tts", "cosyvoice", "xtts")) and ("+" in engine_text or "\u0301" in engine_text)):
                return False
            if normalize_numbers(segment["tts_text"], segment["language"]) != segment["tts_text"] and any(character.isdigit() for character in engine_text):
                return False
            if expected_engine_text is not None and engine_text != expected_engine_text:
                return False
            current_accentor = getattr(self.accentor, "backend_id", None)
            traced_accentor = next((item.get("backend") for item in metadata.get("transformation_trace", []) if item.get("stage") == "accentor"), None)
            if traced_accentor != current_accentor:
                return False
        actual_audio_hash = self._file_sha256(output)
        if metadata.get("audio_sha256") and metadata["audio_sha256"] != actual_audio_hash:
            return False
        if not stored_hash or not metadata.get("audio_sha256"):
            metadata.update({"request_hash": request_hash, "audio_sha256": actual_audio_hash, "cache_adopted": not bool(stored_hash)})
            write_json(metadata_path, metadata)
        return True

    def recover_expired(self) -> int:
        now = dt.datetime.now(dt.UTC).isoformat()
        with self._db_lock:
            cursor = self.store.db.execute(
                "UPDATE jobs SET state='pending', lease_until=NULL, updated_at=CURRENT_TIMESTAMP "
                "WHERE state='running' AND lease_until < ?", (now,)
            )
            self.store.db.commit()
        return cursor.rowcount

    def clear_stale_queue(self) -> dict[str, int]:
        """Discard unfinished work from a previous server process.

        Finished segment artifacts remain the durable source of truth. If a
        worker completed the atomic WAV + metadata write just before the
        process died, adopt that result; otherwise retire the old queue entry.
        A new explicit render request will rebuild a fresh queue and reuse every
        matching cached artifact.
        """

        summary = {"adopted": 0, "discarded": 0}
        with self._db_lock:
            rows = self.store.db.execute(
                "SELECT * FROM jobs WHERE state IN ('pending','running','failed')"
            ).fetchall()
            projects: dict[str, dict[str, dict]] = {}
            for row in rows:
                project_id = row["project_id"]
                if project_id not in projects:
                    try:
                        segments = read_jsonl(self.store.project_path(project_id) / "segments.jsonl")
                    except (FileNotFoundError, ValueError):
                        segments = []
                    projects[project_id] = {segment["id"]: segment for segment in segments}
                segment = projects[project_id].get(row["segment_id"])
                root = self.store.project_path(project_id)
                output = root / "audio" / "segments" / f"{row['segment_id']}.wav"
                output.with_suffix(".partial.wav").unlink(missing_ok=True)
                text_override = row["text_override"]
                special_audio = text_override in {self.SKIP_GROUP_MEMBER, self.NONVERBAL_PAUSE}
                request_segment = ({**segment, "tts_text": text_override} if segment and text_override is not None else segment)
                reusable = bool(
                    segment and row["request_hash"] and (
                        (special_audio and self._valid_wav(output))
                        or self._cache_reusable(
                            output, output.with_suffix(".json"), row["request_hash"], request_segment,
                            row["engine"], row["voice_id"], allow_legacy=True,
                        )
                    )
                )
                if reusable:
                    self.store.db.execute(
                        "UPDATE jobs SET state='done', output_path=?, error=NULL, cache_hit=1, "
                        "lease_until=NULL, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                        (output.relative_to(root).as_posix(), row["id"]),
                    )
                    summary["adopted"] += 1
                else:
                    self.store.db.execute(
                        "UPDATE jobs SET state='superseded', output_path=NULL, "
                        "error='Discarded on application restart; start a new render to resume', "
                        "lease_until=NULL, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                        (row["id"],),
                    )
                    summary["discarded"] += 1
            self.store.db.commit()
        return summary

    def recover_interrupted(self) -> int:
        """Compatibility wrapper: interrupted work is now deliberately retired."""
        return self.clear_stale_queue()["discarded"]

    def run_one(self) -> dict | None:
        self.recover_expired()
        lease = (dt.datetime.now(dt.UTC) + dt.timedelta(minutes=12)).isoformat()
        with self._db_lock:
            self.store.db.execute("BEGIN IMMEDIATE")
            row = self.store.db.execute("SELECT * FROM jobs WHERE state='pending' ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                self.store.db.commit()
                return None
            self.store.db.execute(
                "UPDATE jobs SET state='running', attempts=attempts+1, lease_until=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (lease, row["id"]),
            )
            self.store.db.commit()
        request_hash = row["request_hash"]
        cache_hit = False
        try:
            segments = read_jsonl(self.store.project_path(row["project_id"]) / "segments.jsonl")
            segment = next(item for item in segments if item["id"] == row["segment_id"])
            text_override = row["text_override"]
            skip_group_member = text_override == self.SKIP_GROUP_MEMBER
            nonverbal_pause = text_override == self.NONVERBAL_PAUSE
            if text_override is not None:
                segment = {**segment, "tts_text": "" if skip_group_member or nonverbal_pause else text_override}
            lexicon = read_json(self.store.project_path(row["project_id"]) / "lexicon.json", {"entries": []})
            text = segment["tts_text"]
            trace = []
            normalized = normalize_numbers(text, segment["language"])
            if normalized != text:
                trace.append({"stage": "number_normalization", "before": text, "after": normalized})
                text = normalized
            # User pronunciation rules are the final authority and run after
            # deterministic text normalization, but before the accentor.
            for entry in lexicon.get("entries", []):
                if entry.get("enabled", True) and entry.get("source") and entry.get("replacement"):
                    if entry.get("language") in {None, "", segment["language"]}:
                        replaced = text.replace(entry["source"], entry["replacement"])
                        if replaced != text:
                            trace.append({"stage": "user_lexicon", "rule_id": entry.get("id"), "before": text, "after": replaced})
                            text = replaced
            if self.accentor and segment["language"].startswith("ru"):
                before_accent = text
                try:
                    accented = self.accentor.process(before_accent)
                    engine_text, representation = adapt_accented_text(accented, row["engine"])
                    trace.append({
                        "stage": "accentor", "backend": self.accentor.backend_id,
                        "before": before_accent, "accentor_output": accented,
                        "after": engine_text, "representation": representation,
                    })
                    text = engine_text
                except Exception as exc:
                    # Accentuation is optional. Unknown output syntax or missing
                    # weights must never leak markup into the generated speech.
                    trace.append({
                        "stage": "accentor", "backend": self.accentor.backend_id,
                        "before": before_accent, "after": before_accent,
                        "error": str(exc), "fallback": "pre_accent_text",
                    })
                    text = before_accent
            output = self.store.project_path(row["project_id"]) / "audio" / "segments" / f"{row['segment_id']}.wav"
            request_hash = request_hash or self._request_hash(
                row["project_id"], segment, row["engine"], row["voice_id"], lexicon
            )
            if skip_group_member or nonverbal_pause:
                special_metadata = read_json(output.with_suffix(".json"), {})
                cache_hit = self._valid_wav(output) and special_metadata.get("request_hash") == request_hash
            else:
                cache_hit = self._cache_reusable(
                    output, output.with_suffix(".json"), request_hash, segment,
                    row["engine"], row["voice_id"], allow_legacy=True,
                    expected_engine_text=text,
                )
            request = SynthesisRequest(
                text=text, language=segment["language"], output=output,
                speaker_id=segment.get("speaker_id"), voice_id=row["voice_id"],
                voice_reference=self._voice_reference(row["voice_id"]),
                preset_voice=self._voice_property(row["voice_id"], "preset_voice"),
            )
            if not cache_hit:
                if skip_group_member or nonverbal_pause:
                    write_silence_wav(output, 1 if skip_group_member else 1_250)
                else:
                    self.synthesize(row["engine"], row["device"], request)
                write_json(output.with_suffix(".json"), {
                    "segment_id": row["segment_id"], "engine": row["engine"], "voice_id": row["voice_id"], "device": row["device"],
                    "language": segment["language"], "source_tts_text": segment["tts_text"], "engine_text": text,
                    "transformation_trace": trace, "request_hash": request_hash,
                    "audio_sha256": self._file_sha256(output),
                })
            relative = output.relative_to(self.store.project_path(row["project_id"])).as_posix()
            final_state = ("done", relative, None)
        except Exception as exc:
            final_state = ("failed", None, str(exc))
        with self._db_lock:
            self.store.db.execute(
                "UPDATE jobs SET state=?, output_path=?, error=?, cache_hit=?, request_hash=?, lease_until=NULL, updated_at=CURRENT_TIMESTAMP "
                "WHERE id=? AND state='running'",
                (*final_state, int(cache_hit), request_hash, row["id"]),
            )
            self.store.db.commit()
            result = dict(self.store.db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())
        if result["state"] == "done":
            # Keep segment success independent from assembly, but persist any
            # assembly failure so the WebUI can show it instead of failing
            # silently. A later segment/cache pass retries the chapter.
            self.merge_ready_chapters(result["project_id"], {segment["chapter_id"]})
        return result

    def _merge_chapter_if_complete(self, project_id: str, completed_segment_id: str) -> Path | None:
        segments = read_jsonl(self.store.project_path(project_id) / "segments.jsonl")
        completed = next((item for item in segments if item["id"] == completed_segment_id), None)
        if not completed:
            return None
        chapter = sorted(
            (item for item in segments if item["chapter_id"] == completed["chapter_id"]),
            key=lambda item: item["order"],
        )
        with self._db_lock:
            rows = self.store.db.execute(
                "SELECT rowid, * FROM jobs WHERE project_id=? AND state<>'superseded' ORDER BY updated_at, rowid",
                (project_id,),
            ).fetchall()
        latest = {}
        for job in rows:
            latest[job["segment_id"]] = job
        parts = []
        root = self.store.project_path(project_id)
        for segment in chapter:
            job = latest.get(segment["id"])
            path = root / "audio" / "segments" / f"{segment['id']}.wav"
            if not job or job["state"] != "done" or not path.is_file():
                return None
            if job["text_override"] == self.SKIP_GROUP_MEMBER:
                continue
            parts.append((path, int(segment.get("pause_after_ms", 250))))
        output = root / "audio" / "chapters" / f"{completed['chapter_id']}.wav"
        assembled = concatenate_wav(parts, output)
        write_json(output.with_suffix(".json"), {
            "chapter_id": completed["chapter_id"], "state": "ready",
            "segment_count": len(parts), "output_path": assembled.relative_to(root).as_posix(),
        })
        return assembled

    def _voice_reference(self, voice_id: str | None) -> Path | None:
        if not voice_id:
            return None
        voice = self._voices().get(voice_id)
        if voice and voice.get("reference_path"):
            return self.store.data_dir / voice["reference_path"]
        return None

    def _voice_property(self, voice_id: str | None, name: str):
        if not voice_id:
            return None
        voice = self._voices().get(voice_id)
        return voice.get(name) if voice else None

    def status(self, project_id: str, include_superseded: bool = False) -> list[dict]:
        with self._db_lock:
            condition = "" if include_superseded else " AND state<>'superseded'"
            return [dict(row) for row in self.store.db.execute(
                f"SELECT * FROM jobs WHERE project_id=?{condition} ORDER BY updated_at, rowid", (project_id,)
            )]

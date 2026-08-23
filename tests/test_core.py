from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from bookvoice.importers import import_book, split_trailing_endnotes, select_reading_content
from bookvoice.queue import JobQueue
from bookvoice.segmenter import segment_document
from bookvoice.characters import build_characters
from bookvoice.storage import ProjectStore, slug
from bookvoice.storage import write_json
from bookvoice.models import BookDocument, Chapter
from bookvoice.pronunciation import ruaccent_to_qwen_text
from bookvoice.text_normalization import normalize_numbers, is_nonverbal_separator
from bookvoice.tts import SynthesisRequest, WorkerTTS
from bookvoice.accent import WorkerAccentor
from bookvoice.api import create_app, _queue_with_assigned_voices, _single_voice_text_overrides
from bookvoice.audio import concatenate_wav
from bookvoice.text_chunking import split_text_chunks


class CoreTest(unittest.TestCase):
    def test_scene_ornament_becomes_silence_instead_of_tts_error(self):
        self.assertTrue(is_nonverbal_separator("* * *"))
        self.assertTrue(is_nonverbal_separator("— — —"))
        self.assertFalse(is_nonverbal_separator("Chapter One"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "book.txt"
            source.write_text("source", encoding="utf-8")
            document = BookDocument(
                title="Separator", author=None, language="en",
                chapters=[Chapter(id="c1", title="Chapter", order=0, paragraphs=["* * *"])],
            )
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, source)
            queue = JobQueue(store)

            queue.enqueue(project_id, [segments[0].id], "mock")
            result = queue.run_one()

            self.assertEqual(result["state"], "done")
            self.assertEqual(result["text_override"], JobQueue.NONVERBAL_PAUSE)
            chapter = store.project_path(project_id) / "audio" / "chapters" / "c1.wav"
            with wave.open(str(chapter)) as audio:
                self.assertAlmostEqual(audio.getnframes() / audio.getframerate(), 1.5, places=2)

    def test_english_epub_spine_keeps_only_novel_chapters(self):
        chapters = [
            Chapter(id="front", title="Глава 1", order=0, paragraphs=["Begin Reading", "Table of Contents"]),
            Chapter(id="copyright", title="Глава 2", order=1, paragraphs=["Copyright Page", "All rights reserved."]),
            Chapter(id="one", title="Глава 3", order=2, paragraphs=["CHAPTER ONE", "The story begins."]),
            Chapter(id="two", title="Глава 4", order=3, paragraphs=["CHAPTER TWO", "The story continues."]),
            Chapter(id="thanks", title="Глава 5", order=4, paragraphs=["ACKNOWLEDGMENTS", "Thank you."]),
            Chapter(id="toc", title="Глава 6", order=5, paragraphs=["CONTENTS", "CHAPTER ONE"]),
        ]

        selected = select_reading_content(chapters, "en")

        self.assertEqual([chapter.title for chapter in selected], ["CHAPTER ONE", "CHAPTER TWO"])
        self.assertEqual([chapter.id for chapter in selected], ["chapter-0001", "chapter-0002"])

    def test_single_voice_plan_rejoins_dialogue_and_author_words_by_paragraph(self):
        document = BookDocument(
            title="Single voice", author=None, language="ru",
            chapters=[Chapter(id="c1", title="Chapter", order=0, paragraphs=[
                "— Дави! — орал мексиканец.",
                "Следующий цельный абзац.",
            ])],
        )
        segments = [segment.to_dict() for segment in segment_document(document)]
        first_paragraph = [segment for segment in segments if segment["source_locator"]["paragraph"] == 0]

        overrides = _single_voice_text_overrides(segments, {segment["id"] for segment in segments})

        self.assertGreaterEqual(len(first_paragraph), 2)
        self.assertIn("Дави!", overrides[first_paragraph[0]["id"]])
        self.assertIn("орал мексиканец", overrides[first_paragraph[0]["id"]])
        self.assertTrue(all(overrides[item["id"]] == JobQueue.SKIP_GROUP_MEMBER for item in first_paragraph[1:]))

    def test_single_voice_group_is_synthesized_once_and_assembled_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "book.txt"
            source.write_text("source", encoding="utf-8")
            document = BookDocument(
                title="Single voice", author=None, language="ru",
                chapters=[Chapter(id="c1", title="Chapter", order=0, paragraphs=[
                    "— Дави! — орал мексиканец.",
                ])],
            )
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, source)
            queue = JobQueue(store)
            rows = [segment.to_dict() for segment in segments]
            overrides = _single_voice_text_overrides(rows, {segment.id for segment in segments})

            queue.enqueue(project_id, [segment.id for segment in segments], "mock", text_overrides=overrides)
            while queue.run_one() is not None:
                pass

            chapter = store.project_path(project_id) / "audio" / "chapters" / "c1.wav"
            metadata = json.loads(chapter.with_suffix(".json").read_text())
            self.assertTrue(chapter.is_file())
            self.assertEqual(metadata["segment_count"], 1)

    def test_trailing_numeric_epub_endnotes_are_excluded_from_chapters(self):
        chapters = [
            Chapter(id="main", title="Глава 1", order=0, paragraphs=["Текст книги."]),
            Chapter(id="n1", title="1", order=1, paragraphs=["1", "Первая сноска."]),
            Chapter(id="n2", title="2", order=2, paragraphs=["2", "Вторая сноска."]),
            Chapter(id="n3", title="3", order=3, paragraphs=["3", "Третья сноска."]),
        ]

        kept, notes = split_trailing_endnotes(chapters)

        self.assertEqual([chapter.id for chapter in kept], ["main"])
        self.assertEqual(notes, [
            {"id": "1", "text": "Первая сноска."},
            {"id": "2", "text": "Вторая сноска."},
            {"id": "3", "text": "Третья сноска."},
        ])

    def test_single_latin_word_does_not_make_russian_segment_mixed(self):
        document = BookDocument(
            title="Language", author=None, language="ru",
            chapters=[Chapter(
                id="chapter", title="Глава", order=0,
                paragraphs=["Шартелль уже пожимал руку мужчине в ordana."],
            )],
        )

        self.assertEqual(segment_document(document)[0].language, "ru")

    def test_concatenation_normalizes_mixed_wav_parameters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "qwen.wav"
            second = root / "silero.wav"
            output = root / "chapter.wav"
            with wave.open(str(first), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(24_000)
                audio.writeframes(b"\0\0" * 24_000)
            with wave.open(str(second), "wb") as audio:
                audio.setnchannels(2)
                audio.setsampwidth(2)
                audio.setframerate(48_000)
                audio.writeframes(b"\0\0\0\0" * 48_000)

            concatenate_wav([(first, 100), (second, 0)], output)

            with wave.open(str(output)) as audio:
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.getsampwidth(), 2)
                self.assertEqual(audio.getframerate(), 48_000)
                self.assertAlmostEqual(audio.getnframes() / audio.getframerate(), 2.1, places=2)

    def test_silero_long_text_is_split_on_linguistic_boundaries(self):
        text = (
            "Первое длинное предложение, " + "слово " * 80 + ". "
            "Второе предложение; третья часть."
        )

        chunks = split_text_chunks(text, max_chars=180)

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(0 < len(chunk) <= 180 for chunk in chunks))
        self.assertEqual(" ".join(chunks), " ".join(text.split()))

    def test_switching_engine_releases_previous_resident_model(self):
        class TrackingTTS:
            def __init__(self, name):
                self.name = name
                self.releases = 0

            def synthesize(self, request):
                request.output.parent.mkdir(parents=True, exist_ok=True)
                request.output.write_bytes(self.name.encode())
                return request.output

            def release(self):
                self.releases += 1

        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary))
            qwen = TrackingTTS("qwen")
            silero = TrackingTTS("silero")
            queue = JobQueue(store, {
                ("qwen", "mps"): qwen, "qwen": qwen,
                ("silero", "cpu"): silero, "silero": silero,
            })

            queue.synthesize("qwen", "mps", SynthesisRequest(
                text="one", language="en", output=Path(temporary) / "one.wav",
            ))
            queue.synthesize("qwen", "mps", SynthesisRequest(
                text="two", language="en", output=Path(temporary) / "two.wav",
            ))
            self.assertEqual(qwen.releases, 0)
            queue.synthesize("silero", "cpu", SynthesisRequest(
                text="three", language="ru", output=Path(temporary) / "three.wav",
            ))

            self.assertEqual(qwen.releases, 1)
            self.assertEqual(silero.releases, 0)

    def test_mixed_engines_keep_independent_devices(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "book.txt"
            source.write_text("source", encoding="utf-8")
            document = BookDocument(
                title="Mixed", author=None, language="ru",
                chapters=[Chapter(id="chapter-0001", title="Chapter", order=0, paragraphs=[
                    "Narration.", "Dialogue.",
                ])],
            )
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, source)
            store.update_segment(project_id, segments[1].id, {"speaker_id": "alice"})
            write_json(store.project_path(project_id) / "characters.json", {
                "narrator": {"id": "narrator", "name": "Narrator", "voice": "silero-voice", "test_phrase": "A"},
                "alice": {"id": "alice", "name": "Alice", "voice": "qwen-voice", "test_phrase": "B"},
            })
            silero = object()
            qwen = object()
            queue = JobQueue(store, {
                ("silero", "cpu"): silero, "silero": silero,
                ("qwen", "mps"): qwen, "qwen": qwen,
            })
            voices = [
                {"id": "silero-voice", "engine": "silero"},
                {"id": "qwen-voice", "engine": "qwen"},
            ]

            _queue_with_assigned_voices(
                store, queue, project_id, [segment.id for segment in segments], voices,
                devices={"silero": "cpu", "qwen": "mps"},
            )
            jobs = {job["segment_id"]: job for job in queue.status(project_id)}

            self.assertEqual(jobs[segments[0].id]["device"], "cpu")
            self.assertEqual(jobs[segments[1].id]["device"], "mps")

            write_json(store.project_path(project_id) / "characters.json", {
                "narrator": {"id": "narrator", "name": "Narrator", "voice": "silero-voice", "test_phrase": "A"},
                "alice": {"id": "alice", "name": "Alice", "voice": None, "test_phrase": "B"},
            })
            _queue_with_assigned_voices(
                store, queue, project_id, [segment.id for segment in segments], voices,
                devices={"silero": "cpu"}, voice_mode="narrator",
            )
            jobs = {job["segment_id"]: job for job in queue.status(project_id)}
            self.assertTrue(all(job["voice_id"] == "silero-voice" for job in jobs.values()))
            self.assertTrue(all(job["engine"] == "silero" for job in jobs.values()))

            write_json(store.project_path(project_id) / "characters.json", {
                "narrator": {"id": "narrator", "name": "Narrator", "voice": "silero-voice", "test_phrase": "A"},
                "alice": {"id": "alice", "name": "Alice", "voice": "qwen-voice", "test_phrase": "B"},
            })

            # An old cached WebUI may still submit one global CPU value. For a
            # mixed-engine book it must be ignored in favour of each backend's
            # configured default rather than forcing Qwen onto CPU.
            _queue_with_assigned_voices(
                store, queue, project_id, [segment.id for segment in segments], voices,
                device="cpu",
            )
            jobs = {job["segment_id"]: job for job in queue.status(project_id)}
            self.assertIsNone(jobs[segments[0].id]["device"])
            self.assertIsNone(jobs[segments[1].id]["device"])

    def test_voice_registry_is_not_reprobed_for_every_segment(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary))
            queue = JobQueue(store)
            with patch("bookvoice.voices.voice_registry", return_value=[{"id": "voice"}]) as registry:
                self.assertIn("voice", queue._voices())
                self.assertIn("voice", queue._voices())
                self.assertEqual(registry.call_count, 1)
                write_json(store.data_dir / "voices.json", [{"id": "new"}])
                queue._voices()
                self.assertEqual(registry.call_count, 2)

    def test_restart_discards_old_queue_and_preserves_completed_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "book.txt"
            source.write_text("source", encoding="utf-8")
            document = BookDocument(
                title="Restart", author=None, language="en",
                chapters=[Chapter(id="chapter-0001", title="Chapter", order=0, paragraphs=[
                    "Already completed.", "Must not resume automatically.",
                ])],
            )
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, source)
            queue = JobQueue(store)
            queue.enqueue(project_id, [segment.id for segment in segments], "mock")
            completed = queue.run_one()
            self.assertEqual(completed["state"], "done")
            self.assertEqual(len([job for job in queue.status(project_id) if job["state"] == "pending"]), 1)
            # Simulate a crash after the atomic audio/metadata publication but
            # before the final database state was committed.
            store.db.execute("UPDATE jobs SET state='running' WHERE id=?", (completed["id"],))
            store.db.commit()

            app = create_app(root / "data", test_mode=True)
            from fastapi.testclient import TestClient
            with TestClient(app) as client:
                cleanup = client.get("/api/health").json()["startup_queue_cleanup"]
                jobs = client.get(f"/api/projects/{project_id}/jobs").json()

            self.assertEqual(cleanup, {"adopted": 1, "discarded": 1})
            self.assertEqual([(job["segment_id"], job["state"]) for job in jobs], [
                (completed["segment_id"], "done"),
            ])
            self.assertFalse(
                (store.project_path(project_id) / "audio" / "segments" / f"{segments[1].id}.wav").exists()
            )

    def test_russian_numbers_are_inflected_and_score_is_disambiguated(self):
        self.assertEqual(
            normalize_numbers("Шоферы выигрывали 6:5 у соперников.", "ru"),
            'Шоферы выигрывали со счётом шесть к пяти у соперников.',
        )
        self.assertEqual(
            normalize_numbers("В 2024 году он подошёл к 3 домам в 12:30.", "ru"),
            'В две тысячи двадцать четвёртом году он подошёл к трём домам в двенадцать часов тридцать минут.',
        )
        self.assertEqual(
            normalize_numbers("Матч начался в 6:05.", "ru"),
            'Матч начался в шесть часов пять минут.',
        )

    def test_narrator_paragraph_is_not_split_into_sentences(self):
        text = (
            "«Шоферы» выигрывали 6:5 у «Кузнецов Пуэбло». "
            "На скамейках вдоль поля сидели семьи игроков, их друзья."
        )
        document = BookDocument(
            title="Test", author=None, language="ru",
            chapters=[Chapter(id="c1", title="Глава", order=0, paragraphs=[text])],
        )

        segments = segment_document(document)

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].speaker_id, "narrator")
        self.assertEqual(segments[0].source_text, text)

    def test_ruaccent_markup_is_safe_for_qwen(self):
        converted = ruaccent_to_qwen_text("З+амок сто+ял, а на двери висел зам+ок. Уже́.")

        self.assertEqual(converted, "Замок стоял, а на двери висел замок. Уже.")
        self.assertNotIn("+", converted)

    def test_unknown_ruaccent_plus_marker_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            ruaccent_to_qwen_text("два + два")

    def test_queue_applies_lexicon_before_accentor_and_adapts_for_qwen(self):
        class CapturingTTS:
            def __init__(self):
                self.request = None

            def synthesize(self, request):
                self.request = request
                request.output.parent.mkdir(parents=True, exist_ok=True)
                request.output.write_bytes(b"wav")
                return request.output

        class CheckingAccentor:
            backend_id = "ruaccent"

            def process(self, text):
                self.input = text
                return text.replace("Шартэль", "Шарт+эль")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            book = root / "book.txt"
            book.write_text("Глава 1\n\nШартелль вошёл.", encoding="utf-8")
            document = import_book(book)
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, book)
            write_json(store.project_path(project_id) / "lexicon.json", {"entries": [{
                "id": "name", "language": "ru", "source": "Шартелль",
                "replacement": "Шартэль", "enabled": True,
            }]})
            tts = CapturingTTS()
            accentor = CheckingAccentor()
            queue = JobQueue(store, {"qwen3-tts-0.6b-base": tts}, accentor)
            queue.enqueue(project_id, [segments[0].id], "qwen3-tts-0.6b-base")

            result = queue.run_one()

            self.assertEqual(result["state"], "done")
            self.assertIn("Шартэль", accentor.input)
            self.assertIn("Шартэль", tts.request.text)
            self.assertNotIn("+", tts.request.text)
            metadata = json.loads((store.project_path(project_id) / "audio" / "segments" / f"{segments[0].id}.json").read_text())
            self.assertEqual([item["stage"] for item in metadata["transformation_trace"]], ["user_lexicon", "accentor"])
            self.assertEqual(metadata["transformation_trace"][-1]["representation"], "plain_text_stress_markers_removed")

    def test_cyrillic_title_produces_safe_project_id(self):
        self.assertEqual(slug("Выборы: том №1"), "vybory-tom-no1")

    def test_fb2_with_cyrillic_title_creates_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            book = root / "vybory.fb2"
            book.write_text(
                '<?xml version="1.0" encoding="utf-8"?>'
                '<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">'
                '<description><title-info><book-title>Выборы</book-title><lang>ru</lang>'
                '</title-info></description><body><section><title><p>Глава 1</p></title>'
                '<p>Начало истории.<a type="note" href="#n1">[1]</a></p></section></body>'
                '<body name="notes"><section id="n1"><p>Текст сноски.</p></section></body></FictionBook>',
                encoding="utf-8",
            )
            document = import_book(book)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segment_document(document), book)
            self.assertRegex(project_id, r"^vybory-[a-f0-9]{8}$")
            self.assertTrue(store.project_path(project_id).is_dir())
            self.assertEqual(document.chapters[0].paragraphs, ["Начало истории."])
            self.assertEqual(document.footnotes[0]["text"], "Текст сноски.")

    def test_import_skips_contents_and_segments_dialogue(self):
        with tempfile.TemporaryDirectory() as temporary:
            book = Path(temporary) / "book.txt"
            book.write_text(
                "Содержание\n\nГлава 1 .... 3\n\nГлава 1\n\n— Привет, — сказала Анна.\n\nЭто был ясный день.",
                encoding="utf-8",
            )
            document = import_book(book)
            self.assertEqual(document.chapters[0].title, "Глава 1")
            segments = segment_document(document)
            self.assertEqual(segments[0].kind, "dialogue")
            self.assertEqual(segments[0].speaker_id, "Анна")

    def test_character_analysis_rejects_pronouns_and_groups_case_forms_by_chapter(self):
        rows = [
            {"id": "1", "chapter_id": "c1", "role": "dialogue", "source_text": "Да", "speaker_id": "Шартелль", "speaker_confidence": .96},
            {"id": "2", "chapter_id": "c1", "role": "dialogue", "source_text": "Нет", "speaker_id": "Шартелля", "speaker_confidence": .96},
            {"id": "3", "chapter_id": "c2", "role": "dialogue", "source_text": "Не знаю", "speaker_id": "он", "speaker_confidence": .2},
            {"id": "4", "chapter_id": "c2", "role": "narrator", "source_text": "Анна вошла", "speaker_id": "narrator", "speaker_confidence": 1},
        ]

        characters = build_characters(rows)

        self.assertEqual(set(characters), {"narrator", "shartell"})
        self.assertEqual(characters["shartell"]["dialogue_count"], 2)
        self.assertEqual(characters["shartell"]["chapters"], ["c1"])
        self.assertIn("Шартелля", characters["shartell"]["aliases"])
        self.assertEqual(rows[2]["speaker_id"], "narrator")

    def test_dialogue_scene_uses_only_author_clauses_and_safe_two_party_alternation(self):
        document = BookDocument(title="Test", author=None, language="ru", chapters=[Chapter(
            id="c1", title="Глава", order=0, paragraphs=[
                "— Привет, — сказал Шартелль.",
                "— Добрый день, — ответил я.",
                "— Как дела?",
                "— Хорошо.",
                "— Кеннеди произнес тогда прекрасную речь.",
                "— Я — Колхун из агентства.",
            ],
        )])

        dialogue = [segment for segment in segment_document(document) if segment.role == "dialogue"]

        self.assertEqual([segment.speaker_id for segment in dialogue[:4]], ["Шартелль", "narrator", "Шартелль", "narrator"])
        self.assertEqual(dialogue[2].speaker_reason, "two_party_scene_local_alternation")
        self.assertEqual(dialogue[4].speaker_id, "narrator")
        self.assertEqual(dialogue[5].source_text, "Я — Колхун из агентства.")
        self.assertEqual(dialogue[5].speaker_id, "narrator")

    def test_project_is_durable_and_queue_writes_wav(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            book = root / "book.txt"
            book.write_text("Chapter 1\n\nHello world.", encoding="utf-8")
            document = import_book(book)
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, book)
            self.assertEqual(json.loads((store.project_path(project_id) / "project.json").read_text())["schema_version"], 1)
            queue = JobQueue(store)
            self.assertEqual(queue.enqueue(project_id, [segments[0].id], "mock"), 1)
            result = queue.run_one()
            self.assertEqual(result["state"], "done")
            output = store.project_path(project_id) / result["output_path"]
            with wave.open(str(output)) as audio:
                self.assertEqual(audio.getframerate(), 24_000)
            chapter_output = store.project_path(project_id) / "audio" / "chapters" / f"{segments[0].chapter_id}.wav"
            self.assertTrue(chapter_output.is_file())
            with self.assertRaisesRegex(ValueError, "test phrase"):
                store.save_named_json(project_id, "characters", {"alice": {"voice": "voice.wav", "test_phrase": ""}})

    def test_queue_reuses_valid_audio_with_matching_request_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            book = root / "book.txt"
            book.write_text("Chapter 1\n\nHello world.", encoding="utf-8")
            document = import_book(book)
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, book)
            queue = JobQueue(store)
            segment_id = segments[0].id

            queue.enqueue(project_id, [segment_id], "mock")
            first = queue.run_one()
            output = store.project_path(project_id) / first["output_path"]
            audio_hash = queue._file_sha256(output)
            modified = output.stat().st_mtime_ns
            chapter_output = store.project_path(project_id) / "audio" / "chapters" / f"{segments[0].chapter_id}.wav"
            chapter_output.unlink()

            queue.enqueue(project_id, [segment_id], "mock")
            cached = queue.status(project_id)[-1]

            self.assertEqual(cached["state"], "done")
            self.assertEqual(cached["cache_hit"], 1)
            self.assertIsNone(queue.run_one())
            self.assertEqual(queue._file_sha256(output), audio_hash)
            self.assertEqual(output.stat().st_mtime_ns, modified)
            self.assertTrue(chapter_output.is_file(), "all-cache enqueue must rebuild the chapter")
            chapter_metadata = json.loads(chapter_output.with_suffix(".json").read_text())
            self.assertEqual(chapter_metadata["state"], "ready")

            store.update_segment(project_id, segment_id, {"tts_text": "Changed text."})
            queue.enqueue(project_id, [segment_id], "mock")
            invalidated = queue.status(project_id)[-1]
            self.assertEqual(invalidated["state"], "pending")
            self.assertEqual(invalidated["cache_hit"], 0)

    def test_worker_terminates_hung_inference_after_timeout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker_script = root / "hanging_worker.py"
            worker_script.write_text(
                "import sys, time\nfor _line in sys.stdin:\n    time.sleep(60)\n",
                encoding="utf-8",
            )
            worker = WorkerTTS("hung", Path(sys.executable), "cpu", worker_script, timeout_seconds=0.1)
            started = time.monotonic()

            with self.assertRaisesRegex(RuntimeError, "timed out"):
                worker.synthesize(SynthesisRequest(
                    text="test", language="en", output=root / "output.wav",
                ))

            self.assertLess(time.monotonic() - started, 3)
            self.assertIsNone(worker._process)

    def test_fully_cached_multi_segment_chapter_is_concatenated_immediately(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "book.txt"
            source.write_text("source", encoding="utf-8")
            document = BookDocument(
                title="Cached chapter", author=None, language="en",
                chapters=[Chapter(
                    id="chapter-0001", title="Chapter", order=0,
                    paragraphs=["First paragraph.", "Second paragraph."],
                )],
            )
            segments = segment_document(document)
            store = ProjectStore(root / "data")
            project_id = store.create_project(document, segments, source)
            queue = JobQueue(store)
            segment_ids = [segment.id for segment in segments]

            queue.enqueue(project_id, segment_ids, "mock")
            while queue.run_one() is not None:
                pass
            chapter_output = store.project_path(project_id) / "audio" / "chapters" / "chapter-0001.wav"
            self.assertTrue(chapter_output.is_file())
            chapter_output.unlink()
            chapter_output.with_suffix(".json").unlink()

            queue.enqueue(project_id, segment_ids, "mock")

            jobs = [job for job in queue.status(project_id) if job["segment_id"] in segment_ids]
            self.assertTrue(all(job["state"] == "done" and job["cache_hit"] for job in jobs))
            self.assertTrue(chapter_output.is_file())
            with wave.open(str(chapter_output)) as audio:
                self.assertGreater(audio.getnframes(), 0)

            chapter_output.unlink()
            chapter_output.with_suffix(".json").unlink()
            create_app(root / "data", test_mode=True)
            self.assertTrue(chapter_output.is_file(), "startup must recover a missing derived chapter")

    def test_accentor_terminates_hung_inference_after_timeout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker_script = root / "hanging_accentor.py"
            worker_script.write_text(
                "import sys, time\nfor _line in sys.stdin:\n    time.sleep(60)\n",
                encoding="utf-8",
            )
            worker = WorkerAccentor("hung", Path(sys.executable), "cpu", worker_script, timeout_seconds=0.1)
            started = time.monotonic()

            with self.assertRaisesRegex(RuntimeError, "timed out"):
                worker.process("тест")

            self.assertLess(time.monotonic() - started, 3)
            self.assertIsNone(worker._process)


if __name__ == "__main__":
    unittest.main()

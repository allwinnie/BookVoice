from __future__ import annotations

import json
import hashlib
import os
import re
import sqlite3
import tempfile
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Iterable

from .models import BookDocument, Chapter, Segment
from .characters import build_characters
from .resources import analysis_resource_policy


def atomic_write(path: Path, data: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if isinstance(data, bytes) else "w"
    kwargs = {} if isinstance(data, bytes) else {"encoding": "utf-8", "newline": "\n"}
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, mode, **kwargs) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_json(path: Path, value: Any) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slug(text: str) -> str:
    cyrillic = str.maketrans({
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
        "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
        "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
        "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
        "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    })
    normalized = unicodedata.normalize("NFKD", text.lower().translate(cyrillic)).lower()
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-z0-9-]+", "-", ascii_text).strip("-")
    return value[:48] or "book"


class ProjectStore:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        self.projects_dir = self.data_dir / "projects"
        self.uploads_dir = self.data_dir / "uploads"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.data_dir / "bookvoice.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
              id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS jobs (
              id TEXT PRIMARY KEY, project_id TEXT NOT NULL, segment_id TEXT NOT NULL,
              engine TEXT NOT NULL, voice_id TEXT, state TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
              lease_until TEXT, error TEXT, output_path TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              UNIQUE(project_id, segment_id, engine)
            );
            """
        )
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(jobs)")}
        if "voice_id" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN voice_id TEXT")
        if "device" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN device TEXT")
        if "request_hash" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN request_hash TEXT")
        if "cache_hit" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN cache_hit INTEGER NOT NULL DEFAULT 0")
        if "text_override" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN text_override TEXT")
        self.db.commit()

    def project_path(self, project_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", project_id):
            raise ValueError("invalid project id")
        return self.projects_dir / project_id

    def create_project(self, document: BookDocument, segments: list[Segment], source: Path, source_name: str | None = None) -> str:
        base = slug(document.title)
        project_id = f"{base}-{uuid.uuid4().hex[:8]}"
        root = self.project_path(project_id)
        (root / "audio" / "segments").mkdir(parents=True)
        segment_rows = [segment.to_dict() for segment in segments]
        source_bytes = source.read_bytes() if source.exists() else b""
        source_hash = hashlib.sha256(source_bytes).hexdigest() if source_bytes else None
        original_name = source_name or source.name
        write_json(root / "project.json", {
            "schema_version": 1, "id": project_id, "title": document.title,
            "author": document.author, "language": document.language,
            "source_filename": original_name, "source_sha256": source_hash,
            "pipeline": {"normalization": 2, "segmentation": "rules-4", "characters": "rules-2", "import_filter": 2},
            "analysis_resources": analysis_resource_policy(),
            "test_scene_approved": False,
        })
        write_json(root / "document.json", document.to_dict())
        if source_bytes:
            atomic_write(root / "source" / original_name, source_bytes)
        characters = build_characters(segment_rows)
        write_jsonl(root / "segments.jsonl", segment_rows)
        write_json(root / "characters.json", characters)
        write_json(root / "lexicon.json", {"entries": []})
        self.db.execute("INSERT INTO projects(id, title) VALUES (?, ?)", (project_id, document.title))
        self.db.commit()
        return project_id

    def list_projects(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.db.execute("SELECT * FROM projects ORDER BY created_at DESC")]

    def project(self, project_id: str) -> dict[str, Any]:
        root = self.project_path(project_id)
        metadata = read_json(root / "project.json")
        if metadata is None:
            raise FileNotFoundError(project_id)
        metadata["segments"] = read_jsonl(root / "segments.jsonl")
        document = read_json(root / "document.json", {})
        metadata["chapters"] = [
            {"id": chapter["id"], "title": chapter["title"], "order": chapter["order"]}
            for chapter in document.get("chapters", [])
        ]
        metadata["characters"] = read_json(root / "characters.json", {})
        metadata["chapter_cast"] = {
            chapter_id: ["narrator"] + [character_id for character_id, character in metadata["characters"].items() if character_id != "narrator" and chapter_id in character.get("chapters", [])]
            for chapter_id in sorted({segment.get("chapter_id") for segment in metadata["segments"] if segment.get("chapter_id")})
        }
        metadata["lexicon"] = read_json(root / "lexicon.json", {"entries": []})
        return metadata

    def update_segment(self, project_id: str, segment_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        allowed = {"display_text", "tts_text", "language", "speaker_id", "status", "speaker_locked", "voice_override", "pause_after_ms"}
        rows = read_jsonl(self.project_path(project_id) / "segments.jsonl")
        found = None
        for row in rows:
            if row["id"] == segment_id:
                row.update({key: value for key, value in changes.items() if key in allowed})
                found = row
                break
        if found is None:
            raise KeyError(segment_id)
        write_jsonl(self.project_path(project_id) / "segments.jsonl", rows)
        return found

    def save_named_json(self, project_id: str, name: str, value: Any) -> None:
        if name not in {"characters", "lexicon"}:
            raise ValueError(name)
        if name == "characters":
            for character_id, character in value.items():
                if character.get("voice") and not str(character.get("test_phrase", "")).strip():
                    raise ValueError(f"select a test phrase before choosing a voice for {character_id}")
        write_json(self.project_path(project_id) / f"{name}.json", value)

    def update_project_metadata(self, project_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        path = self.project_path(project_id) / "project.json"
        metadata = read_json(path)
        metadata.update(changes)
        write_json(path, metadata)
        return metadata

    def exclude_trailing_endnotes(self, project_id: str) -> list[str]:
        """Migrate legacy imports that represented EPUB endnotes as chapters."""

        from .importers import split_trailing_endnotes

        root = self.project_path(project_id)
        raw = read_json(root / "document.json", {})
        chapters = [Chapter(**chapter) for chapter in raw.get("chapters", [])]
        kept, notes = split_trailing_endnotes(chapters)
        excluded = [chapter.id for chapter in chapters[len(kept):]]
        if not excluded:
            return []
        raw["chapters"] = [chapter.to_dict() for chapter in kept]
        existing_notes = raw.get("footnotes", [])
        known = {(str(note.get("id", "")), str(note.get("text", ""))) for note in existing_notes}
        raw["footnotes"] = existing_notes + [
            note for note in notes if (note["id"], note["text"]) not in known
        ]
        write_json(root / "document.json", raw)

        old_rows = read_jsonl(root / "segments.jsonl")
        excluded_set = set(excluded)
        excluded_segment_ids = [row["id"] for row in old_rows if row.get("chapter_id") in excluded_set]
        rows = [row for row in old_rows if row.get("chapter_id") not in excluded_set]
        for order, row in enumerate(rows):
            row["order"] = order
        write_jsonl(root / "segments.jsonl", rows)
        characters = build_characters(rows)
        previous = read_json(root / "characters.json", {})
        for character_id, character in characters.items():
            if character_id in previous:
                for key in ("test_phrase", "test_phrase_source", "test_phrase_language", "voice", "voice_note", "locked"):
                    character[key] = previous[character_id].get(key, character.get(key))
        write_json(root / "characters.json", characters)

        for offset in range(0, len(excluded_segment_ids), 500):
            batch = excluded_segment_ids[offset:offset + 500]
            placeholders = ",".join("?" for _ in batch)
            self.db.execute(
                f"UPDATE jobs SET state='superseded', error='Excluded trailing endnote', lease_until=NULL "
                f"WHERE project_id=? AND segment_id IN ({placeholders})",
                (project_id, *batch),
            )
        metadata = read_json(root / "project.json", {})
        metadata["excluded_footnote_chapters"] = excluded
        write_json(root / "project.json", metadata)
        self.db.commit()
        return excluded

    def reanalyze(self, project_id: str) -> dict[str, Any]:
        root = self.project_path(project_id)
        raw = read_json(root / "document.json")
        document = BookDocument(
            title=raw["title"], author=raw.get("author"), language=raw["language"],
            chapters=[Chapter(**chapter) for chapter in raw["chapters"]],
            footnotes=raw.get("footnotes", []),
        )
        from .segmenter import segment_document

        old_rows = read_jsonl(root / "segments.jsonl")
        locked = {row["source_text"]: row for row in old_rows if row.get("speaker_locked")}
        rows = [segment.to_dict() for segment in segment_document(document)]
        for row in rows:
            if row["source_text"] in locked:
                previous = locked[row["source_text"]]
                for key in ("speaker_id", "speaker_locked", "status", "voice_override", "language"):
                    if key in previous:
                        row[key] = previous[key]
        characters = build_characters(rows)
        previous_characters = read_json(root / "characters.json", {})
        for character_id, character in characters.items():
            if character_id in previous_characters:
                for key in ("test_phrase", "test_phrase_source", "test_phrase_language", "voice", "voice_note", "locked"):
                    character[key] = previous_characters[character_id].get(key, character.get(key))
        write_jsonl(root / "segments.jsonl", rows)
        write_json(root / "characters.json", characters)
        metadata = read_json(root / "project.json", {})
        metadata["pipeline"] = {"normalization": 2, "segmentation": "rules-4", "characters": "rules-2"}
        metadata["analysis_resources"] = analysis_resource_policy()
        write_json(root / "project.json", metadata)
        return self.project(project_id)

    def refresh_import_structure(self, project_id: str) -> list[str]:
        """Re-run the source-level English reading-content filter once."""

        root = self.project_path(project_id)
        metadata = read_json(root / "project.json", {})
        pipeline = metadata.get("pipeline", {})
        if not str(metadata.get("language", "")).lower().startswith("en") or pipeline.get("import_filter", 0) >= 2:
            return []
        source = root / "source" / metadata.get("source_filename", "")
        if not source.is_file():
            return []
        from .importers import import_book

        previous = read_json(root / "document.json", {})
        document = import_book(source)
        old_ids = [chapter["id"] for chapter in previous.get("chapters", [])]
        new_ids = [chapter.id for chapter in document.chapters]
        write_json(root / "document.json", document.to_dict())
        self.db.execute(
            "UPDATE jobs SET state='superseded', lease_until=NULL, error='Source structure changed by reading-content filter' "
            "WHERE project_id=? AND state<>'superseded'",
            (project_id,),
        )
        self.db.commit()
        self.reanalyze(project_id)
        metadata = read_json(root / "project.json", {})
        metadata.setdefault("pipeline", {})["import_filter"] = 2
        metadata["excluded_non_content_sections"] = max(0, len(old_ids) - len(new_ids))
        write_json(root / "project.json", metadata)
        return [chapter_id for chapter_id in old_ids if chapter_id not in new_ids]

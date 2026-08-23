from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


SegmentKind = Literal["narration", "dialogue"]


@dataclass(slots=True)
class Segment:
    id: str
    order: int
    chapter_id: str
    kind: SegmentKind
    source_text: str
    display_text: str
    tts_text: str
    language: str
    speaker_id: str | None = None
    speaker_confidence: float | None = None
    speaker_reason: str | None = None
    status: str = "draft"
    utterance_id: str | None = None
    role: str = "narrator"
    language_source: str = "auto"
    speaker_locked: bool = False
    attribution: dict[str, Any] = field(default_factory=dict)
    source_locator: dict[str, Any] = field(default_factory=dict)
    pause_after_ms: int = 250
    voice_override: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Chapter:
    id: str
    title: str
    order: int
    paragraphs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BookDocument:
    title: str
    author: str | None
    language: str
    chapters: list[Chapter]
    footnotes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "author": self.author,
            "language": self.language,
            "chapters": [chapter.to_dict() for chapter in self.chapters],
            "footnotes": self.footnotes,
        }

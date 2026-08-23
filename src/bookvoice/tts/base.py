from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SynthesisRequest:
    text: str
    language: str
    output: Path
    speaker_id: str | None = None
    voice_reference: Path | None = None
    preset_voice: str | None = None
    speed: float = 1.0
    voice_id: str | None = None


class TTSAdapter(Protocol):
    name: str

    def synthesize(self, request: SynthesisRequest) -> Path: ...

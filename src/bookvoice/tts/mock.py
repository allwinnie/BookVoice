from __future__ import annotations

import math
import struct
import wave
import hashlib

from .base import SynthesisRequest


class MockTTS:
    """Deterministic WAV generator used to validate the complete pipeline."""

    name = "mock"

    def synthesize(self, request: SynthesisRequest):
        request.output.parent.mkdir(parents=True, exist_ok=True)
        rate = 24_000
        duration = max(0.25, min(4.0, len(request.text) / (18 * max(request.speed, 0.2))))
        frames = int(rate * duration)
        voice_key = request.voice_id or request.speaker_id or "narrator"
        frequency = 170 + int(hashlib.sha256(voice_key.encode()).hexdigest()[:4], 16) % 160
        with wave.open(str(request.output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            # A quiet tone makes accidental playback distinguishable from a real voice.
            payload = bytearray()
            for i in range(frames):
                envelope = min(1.0, i / 240) * min(1.0, (frames - i) / 240)
                sample = int(350 * envelope * math.sin(2 * math.pi * frequency * i / rate))
                payload.extend(struct.pack("<h", sample))
            wav.writeframes(payload)
        return request.output

from __future__ import annotations

import hashlib
import uuid
import wave
from .backend_registry import BackendRegistry
from pathlib import Path
from typing import Any

from .storage import ProjectStore, atomic_write, read_json, write_json


SILERO_V5_RU_SPEAKERS = (
    "ru_aigul", "ru_albina", "ru_alexandr", "ru_alfia", "ru_alfia2",
    "ru_bogdan", "ru_dmitriy", "ru_ekaterina", "ru_vika", "ru_gamat",
    "ru_igor", "ru_karina", "ru_kejilgan", "ru_kermen", "ru_marat",
    "ru_miyau", "ru_nurgul", "ru_oksana", "ru_onaoy", "ru_ramilia",
    "ru_roman", "ru_safarhuja", "ru_saida", "ru_sibday", "ru_zara",
    "ru_zhadyra", "ru_zhazira", "ru_zinaida", "ru_eduard",
)


def voice_registry(store: ProjectStore) -> list[dict[str, Any]]:
    references = read_json(store.data_dir / "voices.json", [])
    backends = [item for item in BackendRegistry(store.data_dir).list() if item["kind"] == "tts" and item["installed"] and item["enabled"]]
    qwen_presets = [
        {
            "id": f"qwen3-tts-0.6b-base--preset-{speaker.lower().replace('_', '-')}",
            "name": f"Qwen3-TTS · {speaker.replace('_', ' ')}",
            "kind": "preset", "engine": "qwen3-tts-0.6b-base", "preset_voice": speaker,
            "languages": backend["languages"], "reference_path": None,
            "parameters": {"speed": False, "pitch": False, "emotion": False},
        }
        for backend in backends
        if backend["id"] == "qwen3-tts-0.6b-base"
        for speaker in ("Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee")
    ]
    xtts_presets = [
        {
            "id": f"xtts-v2--preset-{speaker.lower().replace(' ', '-')}",
            "name": f"XTTS v2 · {speaker}", "kind": "preset", "engine": "xtts-v2",
            "preset_voice": speaker, "languages": backend["languages"], "reference_path": None,
            "parameters": {"speed": True, "pitch": False, "emotion": False},
        }
        for backend in backends if backend["id"] == "xtts-v2"
        for speaker in ("Ana Florence", "Claribel Dervla", "Daisy Studious", "Gracie Wise", "Andrew Chipper", "Thomas Narrow")
    ]
    f5_presets = [
        {
            "id": "f5-tts-russian-v2--preset-nature",
            "name": "F5-TTS Russian · Nature",
            "kind": "preset", "engine": "f5-tts-russian-v2", "preset_voice": "nature",
            "languages": backend["languages"], "reference_path": None,
            "parameters": {"speed": True, "pitch": False, "emotion": False},
        }
        for backend in backends if backend["id"] == "f5-tts-russian-v2"
    ]
    silero_presets = [
        {
            "id": f"silero-v5-tts-ru--preset-{speaker.removeprefix('ru_')}",
            "name": f"Silero v5 · {speaker.removeprefix('ru_').replace('_', ' ').title()}",
            "kind": "preset", "engine": "silero-v5-tts-ru", "preset_voice": speaker,
            "languages": backend["languages"], "reference_path": None,
            "parameters": {"speed": False, "pitch": False, "emotion": False},
        }
        for backend in backends if backend["id"] == "silero-v5-tts-ru"
        for speaker in SILERO_V5_RU_SPEAKERS
    ]
    silero_en_presets = [
        {
            "id": f"silero-v3-tts-en--preset-{speaker}",
            "name": f"Silero English · {speaker}", "kind": "preset",
            "engine": "silero-v3-tts-en", "preset_voice": speaker,
            "languages": ["en"], "reference_path": None,
            "parameters": {"speed": False, "pitch": False, "emotion": False},
        }
        for backend in backends if backend["id"] == "silero-v3-tts-en"
        for speaker in (f"en_{index}" for index in range(118))
    ]
    kokoro_presets = [
        {
            "id": f"kokoro-82m-en--preset-{speaker.replace('_', '-')}",
            "name": f"Kokoro · {speaker}", "kind": "preset", "engine": "kokoro-82m-en",
            "preset_voice": speaker, "languages": ["en"], "reference_path": None,
            "parameters": {"speed": True, "pitch": False, "emotion": False},
        }
        for backend in backends if backend["id"] == "kokoro-82m-en"
        for speaker in (
            "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
            "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky", "am_adam",
            "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
            "am_puck", "am_santa", "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
            "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
        )
    ]
    cloned = [
        {
            **reference, "id": f"{backend['id']}--{reference['id']}",
            "name": f"{reference['name']} · {backend['name']}", "kind": "cloned",
            "engine": backend["id"], "languages": backend["languages"],
            "parameters": {"speed": True, "pitch": False, "emotion": False},
            "base_reference_id": reference["id"],
        }
        for reference in references for backend in backends
        if backend["id"] in {"qwen3-tts-0.6b-base", "xtts-v2"}
    ]
    return qwen_presets + xtts_presets + f5_presets + silero_presets + silero_en_presets + kokoro_presets + cloned


def save_reference(store: ProjectStore, filename: str, content: bytes, consent: bool, character_id: str | None = None) -> dict[str, Any]:
    if not consent:
        raise ValueError("Необходимо подтвердить право и согласие на использование голоса")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".wav", ".flac", ".mp3"}:
        raise ValueError("Поддерживаются WAV, FLAC и MP3")
    voice_id = f"cloned-{uuid.uuid4().hex[:10]}"
    root = store.data_dir / "voice-references" / voice_id
    target = root / f"reference{suffix}"
    atomic_write(target, content)
    diagnostics: dict[str, Any] = {"bytes": len(content), "format": suffix[1:], "warnings": []}
    if suffix == ".wav":
        try:
            with wave.open(str(target)) as audio:
                duration = audio.getnframes() / max(audio.getframerate(), 1)
                diagnostics.update({"duration_seconds": round(duration, 2), "channels": audio.getnchannels(), "sample_rate": audio.getframerate()})
                if duration < 3:
                    diagnostics["warnings"].append("Референс короче рекомендуемых 3 секунд")
                if audio.getnchannels() != 1:
                    diagnostics["warnings"].append("Рекомендуется один канал")
        except wave.Error as exc:
            target.unlink(missing_ok=True)
            raise ValueError("Некорректный WAV-файл") from exc
    profile = {
        "id": voice_id, "name": Path(filename).stem, "kind": "reference", "engine": None,
        "languages": ["ru", "en"], "synthetic": True, "consent_confirmed": True,
        "reference_sha256": hashlib.sha256(content).hexdigest(), "reference_path": str(target.relative_to(store.data_dir)),
        "diagnostics": diagnostics, "parameters": {"speed": True, "pitch": False, "emotion": False},
        "character_id": character_id,
    }
    voices = read_json(store.data_dir / "voices.json", [])
    voices.append(profile)
    write_json(store.data_dir / "voices.json", voices)
    return profile

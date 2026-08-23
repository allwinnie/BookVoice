from __future__ import annotations

import tempfile
import sys
from pathlib import Path
from unittest.mock import patch

from bookvoice.backend_registry import BackendRegistry
from bookvoice.storage import ProjectStore, write_json
from bookvoice.voices import voice_registry


def test_production_registry_has_no_system_or_mock_voices():
    with tempfile.TemporaryDirectory() as temporary:
        store = ProjectStore(Path(temporary))
        assert voice_registry(store) == []
        ids = {item["id"] for item in BackendRegistry(store.data_dir).list()}
        assert "mock" not in ids
        assert "espeak" not in ids
        assert "macos-say" not in ids


def test_reference_expands_only_over_installed_backends():
    with tempfile.TemporaryDirectory() as temporary:
        store = ProjectStore(Path(temporary))
        reference = store.data_dir / "voice-references" / "cloned-test" / "reference.wav"
        reference.parent.mkdir(parents=True)
        reference.write_bytes(b"not-used-by-registry")
        from bookvoice.storage import write_json
        write_json(store.data_dir / "voices.json", [{
            "id": "cloned-test", "name": "Test", "kind": "reference",
            "reference_path": str(reference.relative_to(store.data_dir)),
        }])
        fake_python = Path(temporary) / "fake-python"
        fake_python.write_text("#!/bin/sh\nexit 0\n")
        fake_python.chmod(0o755)
        BackendRegistry(store.data_dir).configure("qwen3-tts-0.6b-base", fake_python, "cpu")
        voices = voice_registry(store)
        assert len([voice for voice in voices if voice["kind"] == "preset"]) == 9
        assert [voice["id"] for voice in voices if voice["kind"] == "cloned"] == ["qwen3-tts-0.6b-base--cloned-test"]


def test_backend_has_preset_voices_before_reference_upload():
    with tempfile.TemporaryDirectory() as temporary:
        store = ProjectStore(Path(temporary))
        fake_python = Path(temporary) / "fake-python"
        fake_python.write_text("#!/bin/sh\nexit 0\n")
        fake_python.chmod(0o755)
        BackendRegistry(store.data_dir).configure("qwen3-tts-0.6b-base", fake_python, "cpu")

        voices = voice_registry(store)

        assert voices[0]["id"] == "qwen3-tts-0.6b-base--preset-vivian"
        assert voices[0]["preset_voice"] == "Vivian"
        assert all(voice.get("available", True) for voice in voices)


def test_f5_and_all_silero_v5_preset_voices_are_selectable():
    with tempfile.TemporaryDirectory() as temporary:
        store = ProjectStore(Path(temporary))
        fake_python = Path(temporary) / "fake-python"
        fake_python.write_text("#!/bin/sh\nexit 0\n")
        fake_python.chmod(0o755)
        registry = BackendRegistry(store.data_dir)
        registry.configure("f5-tts-russian-v2", fake_python, "cpu", accepted_license=True)
        registry.configure("silero-v5-tts-ru", fake_python, "cpu")

        voices = voice_registry(store)
        f5 = [voice for voice in voices if voice["engine"] == "f5-tts-russian-v2"]
        silero = [voice for voice in voices if voice["engine"] == "silero-v5-tts-ru"]

        assert [(voice["preset_voice"], voice["kind"]) for voice in f5] == [("nature", "preset")]
        assert len(silero) == 29
        assert {voice["preset_voice"] for voice in silero} >= {"ru_eduard", "ru_aigul", "ru_albina"}


def test_english_backends_expose_language_specific_voices():
    with tempfile.TemporaryDirectory() as temporary:
        store = ProjectStore(Path(temporary))
        configured = {
            "backends": {
                backend: {"python": sys.executable, "device": "cpu", "enabled": True}
                for backend in ("xtts-v2", "kokoro-82m-en", "silero-v3-tts-en")
            },
            "accentor": None,
        }
        write_json(store.data_dir / "backends.json", configured)
        with patch.object(BackendRegistry, "_runtime_has_module", return_value=True):
            voices = voice_registry(store)
        english = [voice for voice in voices if voice["engine"] in {"kokoro-82m-en", "silero-v3-tts-en"}]
        assert len([voice for voice in english if voice["engine"] == "kokoro-82m-en"]) == 28
        assert len([voice for voice in english if voice["engine"] == "silero-v3-tts-en"]) == 118
        assert all(voice["languages"] == ["en"] for voice in english)

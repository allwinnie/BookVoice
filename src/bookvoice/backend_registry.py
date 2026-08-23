from __future__ import annotations

import json
import shutil
import subprocess
import platform
import sys
from pathlib import Path
from typing import Any

from .storage import read_json, write_json


BACKENDS: dict[str, dict[str, Any]] = {
    "qwen3-tts-0.6b-base": {
        "id": "qwen3-tts-0.6b-base", "name": "Qwen3-TTS 0.6B Base", "kind": "tts",
        "model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base", "license": "Apache-2.0",
        "usage": "commercial-and-noncommercial", "languages": ["ru", "en", "es", "zh"],
        "devices": ["cpu", "cuda", "rocm", "mps"], "cloning": True,
        "package": "qwen-tts", "worker": "qwen", "python": ">=3.12,<3.13",
        "import_name": "qwen_tts",
    },
    "xtts-v2": {
        "id": "xtts-v2", "name": "XTTS v2", "kind": "tts",
        "model": "tts_models/multilingual/multi-dataset/xtts_v2", "license": "CPML",
        "usage": "noncommercial-project", "languages": ["ru", "en", "es", "zh"],
        "devices": ["cpu", "cuda", "rocm", "mps"], "cloning": True,
        "package": "coqui-tts", "install_packages": ["coqui-tts"],
        "worker": "xtts", "python": ">=3.10,<3.13", "runtime_python": "3.11",
        "import_name": "TTS", "acceptance_required": True,
    },
    "cosyvoice3-0.5b": {
        "id": "cosyvoice3-0.5b", "name": "Fun-CosyVoice 3 0.5B", "kind": "tts",
        "model": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "license": "Apache-2.0",
        "usage": "commercial-and-noncommercial", "languages": ["ru", "en", "es", "zh"],
        "devices": ["cpu", "cuda", "rocm"], "cloning": True,
        "package": "source checkout", "worker": "cosyvoice", "python": ">=3.10,<3.11",
        "source_install": True,
        "import_name": "cosyvoice",
        "platforms": ["linux"],
    },
    "f5-tts-russian-v2": {
        "id": "f5-tts-russian-v2", "name": "F5-TTS Russian v2", "kind": "tts",
        "model": "Misha24-10/F5-TTS_RUSSIAN/F5TTS_v1_Base_v2", "license": "CC-BY-NC-4.0",
        "usage": "noncommercial-only", "languages": ["ru", "en"],
        "devices": ["cpu", "cuda", "rocm", "mps"], "cloning": False,
        "package": "f5-tts", "install_packages": ["f5-tts", "huggingface-hub"],
        "worker": "f5-russian", "python": ">=3.11,<3.13", "runtime_python": "3.11",
        "import_name": "f5_tts", "acceptance_required": True,
    },
    "silero-v5-tts-ru": {
        "id": "silero-v5-tts-ru", "name": "Silero TTS v5 Russian", "kind": "tts",
        "model": "v5_cis_base", "license": "MIT", "usage": "commercial-and-noncommercial",
        "languages": ["ru"], "devices": ["cpu", "cuda", "rocm"], "cloning": False,
        "package": "silero", "install_packages": ["silero", "soundfile"],
        "worker": "silero-v5", "python": ">=3.11,<3.13", "runtime_python": "3.12",
        "import_name": "silero",
    },
    "silero-v3-tts-en": {
        "id": "silero-v3-tts-en", "name": "Silero TTS v3 English", "kind": "tts",
        "model": "v3_en", "license": "CC-BY-NC", "usage": "noncommercial-only",
        "languages": ["en"], "devices": ["cpu", "cuda", "rocm"], "cloning": False,
        "package": "silero", "install_packages": ["silero", "soundfile"],
        "worker": "silero-v3-en", "python": ">=3.11,<3.13", "runtime_python": "3.12",
        "import_name": "silero", "acceptance_required": True,
    },
    "kokoro-82m-en": {
        "id": "kokoro-82m-en", "name": "Kokoro 82M English", "kind": "tts",
        "model": "hexgrad/Kokoro-82M", "license": "Apache-2.0",
        "usage": "commercial-and-noncommercial", "languages": ["en"],
        "devices": ["cpu", "cuda", "rocm", "mps"], "cloning": False,
        "package": "kokoro", "install_packages": [
            "kokoro>=0.9.4", "soundfile", "misaki[en]",
            "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
        ],
        "worker": "kokoro", "python": ">=3.10,<3.13", "runtime_python": "3.11",
        "import_name": "kokoro", "required_binary": "espeak-ng",
    },
    "ruaccent": {
        "id": "ruaccent", "name": "RUAccent turbo3.1", "kind": "accentor",
        "model": "turbo3.1", "license": "MIT", "languages": ["ru"],
        "devices": ["cpu", "cuda"], "package": "ruaccent", "install_packages": ["ruaccent", "transformers>=4.57,<5"], "worker": "ruaccent",
        "import_name": "ruaccent",
    },
    "silero-stress": {
        "id": "silero-stress", "name": "Silero Stress", "kind": "accentor",
        "model": "silero-stress", "license": "MIT", "languages": ["ru"],
        "devices": ["cpu", "cuda"], "package": "silero-stress", "worker": "silero",
        "import_name": "silero_stress",
    },
}


class BackendRegistry:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.config_path = data_dir / "backends.json"

    def configurations(self) -> dict[str, Any]:
        return read_json(self.config_path, {"backends": {}, "accentor": None})

    def list(self) -> list[dict[str, Any]]:
        configured = self.configurations()["backends"]
        result = []
        for backend_id, manifest in BACKENDS.items():
            config = configured.get(backend_id, {})
            python = config.get("python")
            installed = self._runtime_has_module(Path(python), manifest["import_name"]) if python else False
            host = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(platform.system(), platform.system().lower())
            compatible = host in manifest.get("platforms", ["macos", "linux"])
            runtime_devices = []
            if installed:
                runtime_devices.append("cpu")
                configured_device = config.get("device")
                if configured_device and configured_device not in runtime_devices:
                    runtime_devices.append(configured_device)
                if host == "macos" and "mps" in manifest.get("devices", []) and "mps" not in runtime_devices:
                    runtime_devices.append("mps")
            result.append({**manifest, "installed": installed, "enabled": bool(config.get("enabled", installed)), "device": config.get("device"), "runtime_devices": runtime_devices, "python_path": python, "host_compatible": compatible, "host_reason": None if compatible else f"не поддерживается на {host}"})
        return result

    @staticmethod
    def _runtime_has_module(python: Path, module: str) -> bool:
        if not python.is_file():
            return False
        check = "import importlib.util,sys;sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)"
        try:
            return subprocess.run([str(python), "-c", check, module], timeout=10, capture_output=True).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def configure(self, backend_id: str, python: Path, device: str, accepted_license: bool = False) -> dict[str, Any]:
        if backend_id not in BACKENDS:
            raise ValueError("Неизвестный backend")
        manifest = BACKENDS[backend_id]
        host = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(platform.system(), platform.system().lower())
        if host not in manifest.get("platforms", ["macos", "linux"]):
            raise ValueError(f"{manifest['name']} не поддерживается на {host}")
        if manifest.get("acceptance_required") and not accepted_license:
            raise ValueError("Необходимо принять лицензию модели")
        runtime_python = python.expanduser().absolute()
        if not runtime_python.is_file():
            raise ValueError("Python worker-окружения не найден")
        if not self._runtime_has_module(runtime_python, manifest["import_name"]):
            raise ValueError(f"В указанном окружении отсутствует пакет {manifest['package']}")
        if device not in manifest["devices"]:
            raise ValueError(f"Устройство {device} не поддерживается профилем")
        config = self.configurations()
        config["backends"][backend_id] = {"python": str(runtime_python), "device": device, "enabled": True, "accepted_license": accepted_license}
        write_json(self.config_path, config)
        return next(item for item in self.list() if item["id"] == backend_id)

    def set_accentor(self, backend_id: str | None) -> None:
        if backend_id is not None and BACKENDS.get(backend_id, {}).get("kind") != "accentor":
            raise ValueError("Выбранный backend не является акцентором")
        config = self.configurations()
        config["accentor"] = backend_id
        write_json(self.config_path, config)

    def install(self, backend_id: str, device: str, accepted_license: bool = False) -> dict[str, Any]:
        if backend_id not in BACKENDS:
            raise ValueError("Неизвестный backend")
        manifest = BACKENDS[backend_id]
        if manifest.get("source_install"):
            raise ValueError("CosyVoice требует отдельный checkout с submodules; подготовьте окружение по официальной инструкции и подключите его через backend configure")
        if manifest.get("acceptance_required") and not accepted_license:
            raise ValueError("Перед установкой укажите --accept-license")
        if device not in manifest["devices"]:
            raise ValueError(f"Устройство {device} не поддерживается")
        uv = shutil.which("uv")
        if not uv:
            raise ValueError("Для установки требуется uv")
        python_version = manifest.get("runtime_python", "3.12")
        runtime = self.data_dir / "runtimes" / backend_id
        python = runtime / ".venv" / "bin" / "python"
        runtime.mkdir(parents=True, exist_ok=True)
        subprocess.run([uv, "venv", "--python", python_version, str(runtime / ".venv")], check=True)
        torch_command = [uv, "pip", "install", "--python", str(python), "torch", "torchaudio"]
        if device in {"cuda", "rocm"}:
            torch_command.extend(["--torch-backend", device])
        subprocess.run(torch_command, check=True)
        packages = manifest.get("install_packages", [manifest["package"]])
        subprocess.run([uv, "pip", "install", "--python", str(python), *packages], check=True)
        return self.configure(backend_id, python, device, accepted_license)

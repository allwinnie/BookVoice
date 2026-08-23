from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path

from ..pronunciation import ruaccent_to_qwen_text
from .base import SynthesisRequest


class WorkerTTS:
    def __init__(self, backend_id: str, python: Path, device: str, worker_script: Path, timeout_seconds: int = 600):
        self.name = backend_id
        self.backend_id = backend_id
        self.python = python
        self.device = device
        self.worker_script = worker_script
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen[str]:
        if self._process and self._process.poll() is None:
            return self._process
        self._process = subprocess.Popen(
            [str(self.python), str(self.worker_script), "--backend", self.backend_id, "--device", self.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        return self._process

    def synthesize(self, request: SynthesisRequest) -> Path:
        text = request.text
        # Defence in depth for previews and future call sites that do not use
        # JobQueue: Qwen must never receive RUAccent's +vowel notation.
        if self.backend_id.startswith("qwen3-tts") and "+" in text:
            text = ruaccent_to_qwen_text(text)
        payload = {
            "operation": "synthesize", "text": text, "language": request.language,
            "output": str(request.output), "voice_reference": str(request.voice_reference) if request.voice_reference else None,
            "voice_id": request.voice_id, "preset_voice": request.preset_voice, "speed": request.speed,
        }
        with self._lock:
            process = self._start()
            assert process.stdin and process.stdout
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
            response: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

            def read_response() -> None:
                logs = []
                try:
                    while True:
                        line = process.stdout.readline()
                        if not line:
                            raise RuntimeError("TTS worker stopped: " + "".join(logs[-20:])[-2000:])
                        try:
                            result = json.loads(line)
                        except json.JSONDecodeError:
                            logs.append(line)
                            continue
                        if result.get("_bookvoice_protocol") == 1:
                            response.put(("result", result))
                            return
                        logs.append(line)
                except Exception as exc:
                    response.put(("error", exc))

            threading.Thread(target=read_response, name=f"{self.backend_id}-response", daemon=True).start()
            try:
                kind, value = response.get(timeout=self.timeout_seconds)
            except queue.Empty as exc:
                process.kill()
                process.wait(timeout=10)
                self._process = None
                request.output.with_suffix(".partial.wav").unlink(missing_ok=True)
                raise RuntimeError(f"TTS inference timed out after {self.timeout_seconds} seconds") from exc
            if kind == "error":
                raise value
            result = value
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "TTS worker error"))
        return request.output

    def release(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            if not process or process.poll() is not None:
                return
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

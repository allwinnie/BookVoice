from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path


class WorkerAccentor:
    def __init__(self, backend_id: str, python: Path, device: str, worker_script: Path, timeout_seconds: int = 600):
        self.backend_id = backend_id
        self.command = [str(python), str(worker_script), "--backend", backend_id, "--device", device]
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def process(self, text: str) -> str:
        with self._lock:
            if not self._process or self._process.poll() is not None:
                self._process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            process = self._process
            assert process.stdin and process.stdout
            process.stdin.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            process.stdin.flush()
            response: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

            def read_response() -> None:
                logs = []
                try:
                    while True:
                        line = process.stdout.readline()
                        if not line:
                            raise RuntimeError("Accentor stopped: " + "".join(logs[-20:])[-2000:])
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
                raise RuntimeError(f"Accentor timed out after {self.timeout_seconds} seconds") from exc
            if kind == "error":
                raise value
            result = value
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "accentor error"))
            return result["text"]

    def release(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.terminate()

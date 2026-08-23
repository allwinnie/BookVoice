from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path


OUTPUT_CHANNELS = 1
OUTPUT_SAMPLE_WIDTH = 2
OUTPUT_SAMPLE_RATE = 48_000


def _copy_pcm(source_path: Path, destination: wave.Wave_write) -> None:
    """Stream one WAV as normalized mono/48 kHz/16-bit PCM."""

    try:
        with wave.open(str(source_path), "rb") as source:
            compatible = (
                source.getnchannels() == OUTPUT_CHANNELS
                and source.getsampwidth() == OUTPUT_SAMPLE_WIDTH
                and source.getframerate() == OUTPUT_SAMPLE_RATE
                and source.getcomptype() == "NONE"
            )
            if compatible:
                while frames := source.readframes(65_536):
                    destination.writeframesraw(frames)
                return
    except (EOFError, wave.Error):
        # FFmpeg below provides a more useful diagnostic for unusual WAVs.
        pass

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError(
            "WAV-фрагменты имеют разные параметры; "
            "для нормализации установите FFmpeg"
        )
    process = subprocess.Popen(
        [
            ffmpeg, "-nostdin", "-v", "error", "-i", str(source_path),
            "-ac", str(OUTPUT_CHANNELS), "-ar", str(OUTPUT_SAMPLE_RATE),
            "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert process.stdout and process.stderr
    while chunk := process.stdout.read(256 * 1024):
        destination.writeframesraw(chunk)
    error = process.stderr.read().decode("utf-8", "replace").strip()
    if process.wait() != 0:
        raise ValueError(f"Не удалось нормализовать {source_path.name}: {error}")


def concatenate_wav(parts: list[tuple[Path, int]], output: Path) -> Path:
    if not parts:
        raise ValueError("Нет аудиофрагментов для склейки")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".wav", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with wave.open(str(temporary), "wb") as destination:
            destination.setnchannels(OUTPUT_CHANNELS)
            destination.setsampwidth(OUTPUT_SAMPLE_WIDTH)
            destination.setframerate(OUTPUT_SAMPLE_RATE)
            destination.setcomptype("NONE", "not compressed")
            for source_path, pause_ms in parts:
                _copy_pcm(source_path, destination)
                silence_frames = round(OUTPUT_SAMPLE_RATE * max(0, pause_ms) / 1000)
                destination.writeframesraw(
                    b"\0" * silence_frames * OUTPUT_CHANNELS * OUTPUT_SAMPLE_WIDTH
                )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def write_silence_wav(output: Path, duration_ms: int = 1_250) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".wav", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with wave.open(str(temporary), "wb") as audio:
            audio.setnchannels(OUTPUT_CHANNELS)
            audio.setsampwidth(OUTPUT_SAMPLE_WIDTH)
            audio.setframerate(OUTPUT_SAMPLE_RATE)
            audio.writeframes(b"\0" * round(OUTPUT_SAMPLE_RATE * duration_ms / 1000) * OUTPUT_SAMPLE_WIDTH)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def convert_wav_to_mp3(source: Path, output: Path, bitrate_kbps: int = 128) -> Path:
    """Stream a WAV through FFmpeg into an atomically replaced MP3."""

    if bitrate_kbps not in {64, 96, 128, 160, 192, 256, 320}:
        raise ValueError("Неподдерживаемый битрейт MP3")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Для экспорта MP3 установите FFmpeg")
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".mp3", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        result = subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source),
                "-map_metadata", "-1", "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k",
                str(temporary),
            ],
            capture_output=True, text=True,
        )
        if result.returncode:
            raise RuntimeError(f"Не удалось создать MP3: {result.stderr.strip()}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output

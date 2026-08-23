from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bookvoice.text_chunking import split_text_chunks


def device_for_torch(name: str) -> str:
    return {"cuda": "cuda", "rocm": "cuda", "mps": "mps", "cpu": "cpu"}[name]


def qwen_backend(device: str):
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    torch_device = device_for_torch(device)
    dtype = torch.bfloat16 if torch_device != "cpu" else torch.float32
    models = {}

    def get_model(kind):
        if kind not in models:
            model_id = "Qwen/Qwen3-TTS-12Hz-0.6B-Base" if kind == "clone" else "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
            models[kind] = Qwen3TTSModel.from_pretrained(model_id, device_map=torch_device, dtype=dtype)
        return models[kind]

    def synthesize(request):
        reference = request.get("voice_reference")
        language = {"ru": "Russian", "en": "English", "es": "Spanish", "zh": "Chinese"}.get(request["language"], "Auto")
        if reference:
            wavs, sample_rate = get_model("clone").generate_voice_clone(
                text=request["text"], language=language, ref_audio=reference, x_vector_only_mode=True,
            )
        else:
            speaker = request.get("preset_voice") or "Ryan"
            wavs, sample_rate = get_model("preset").generate_custom_voice(
                text=request["text"], language=language, speaker=speaker,
            )
        sf.write(request["output"], wavs[0], sample_rate)
    return synthesize


def cosyvoice_backend(device: str):
    import torchaudio
    from huggingface_hub import snapshot_download
    from cosyvoice.cli.cosyvoice import AutoModel

    model_dir = snapshot_download("FunAudioLLM/Fun-CosyVoice3-0.5B-2512")
    model = AutoModel(model_dir=model_dir)

    def synthesize(request):
        reference = request.get("voice_reference")
        if not reference:
            raise ValueError("CosyVoice 3 требует референс голоса")
        prefix = "You are a helpful assistant.<|endofprompt|>"
        chunks = list(model.inference_cross_lingual(prefix + request["text"], reference, stream=False))
        if not chunks:
            raise RuntimeError("CosyVoice не вернул аудио")
        waveform = chunks[0]["tts_speech"] if len(chunks) == 1 else __import__("torch").cat([item["tts_speech"] for item in chunks], dim=-1)
        torchaudio.save(request["output"], waveform, model.sample_rate)
    return synthesize


def xtts_backend(device: str):
    import torch
    from TTS.api import TTS

    torch_device = device_for_torch(device)
    model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(torch_device)

    def synthesize(request):
        language = str(request.get("language") or "en").lower().split("-")[0]
        if language not in {"ru", "en", "es", "zh"}:
            raise ValueError(f"XTTS v2: неподдерживаемый язык {language}")
        language = "zh-cn" if language == "zh" else language
        kwargs = {
            "text": request["text"], "language": language,
            "file_path": request["output"],
        }
        reference = request.get("voice_reference")
        if reference:
            kwargs["speaker_wav"] = reference
        else:
            kwargs["speaker"] = request.get("preset_voice") or "Ana Florence"
        with torch.inference_mode():
            model.tts_to_file(**kwargs)
    return synthesize


def f5_russian_backend(device: str):
    from importlib.resources import files
    from huggingface_hub import hf_hub_download
    from f5_tts.api import F5TTS

    torch_device = device_for_torch(device)
    repo = "Misha24-10/F5-TTS_RUSSIAN"
    checkpoint = hf_hub_download(repo, "F5TTS_v1_Base_v2/model_last_inference.safetensors")
    vocabulary = hf_hub_download(repo, "F5TTS_v1_Base/vocab.txt")
    presets = {
        "nature": (
            str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav")),
            "Some call me nature, others call me mother nature.",
        ),
    }
    model = F5TTS(
        model="F5TTS_v1_Base", ckpt_file=checkpoint,
        vocab_file=vocabulary, device=torch_device,
    )

    def synthesize(request):
        preset = request.get("preset_voice") or "nature"
        if preset not in presets:
            raise ValueError(f"Неизвестный голос F5-TTS: {preset}")
        reference_audio, reference_text = presets[preset]
        model.infer(
            ref_file=reference_audio, ref_text=reference_text,
            gen_text=request["text"], file_wave=request["output"],
            speed=request.get("speed", 1.0),
        )
    return synthesize


def silero_v5_backend(device: str):
    import soundfile as sf
    import torch
    import silero

    torch_device = device_for_torch(device)
    sample_rate = 48_000
    model, _ = silero.silero_tts(language="ru", speaker="v5_cis_base", sample_rate=sample_rate)
    model.to(torch_device)
    speakers = {speaker for speaker in getattr(model, "speakers", []) if speaker.startswith("ru_")}

    def synthesize(request):
        if str(request.get("language", "ru")).lower() not in {"ru", "mixed"}:
            raise ValueError("Silero TTS v5 Russian поддерживает только русский язык")
        speaker = request.get("preset_voice") or "ru_eduard"
        if speakers and speaker not in speakers:
            raise ValueError(f"Неизвестный голос Silero v5: {speaker}")
        chunks = split_text_chunks(request["text"])
        if not chunks:
            raise ValueError("Пустой текст для Silero TTS")
        audio_parts = []
        with torch.no_grad():
            for index, chunk in enumerate(chunks, start=1):
                try:
                    audio = model.apply_tts(
                        text=chunk, speaker=speaker, sample_rate=sample_rate,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Silero не сгенерировал часть {index}/{len(chunks)} "
                        f"({len(chunk)} символов): {exc}"
                    ) from exc
                if not isinstance(audio, torch.Tensor):
                    audio = torch.as_tensor(audio)
                audio_parts.append(audio.detach().cpu().flatten())
        silence = torch.zeros(int(sample_rate * 0.16))
        joined = torch.cat([
            item
            for index, audio in enumerate(audio_parts)
            for item in ((audio, silence) if index < len(audio_parts) - 1 else (audio,))
        ])
        sf.write(request["output"], joined.numpy(), sample_rate)
    return synthesize


def silero_v3_en_backend(device: str):
    import soundfile as sf
    import torch
    import silero

    torch_device = device_for_torch(device)
    sample_rate = 48_000
    model, _ = silero.silero_tts(language="en", speaker="v3_en", sample_rate=sample_rate)
    model.to(torch_device)
    speakers = set(getattr(model, "speakers", []))

    def synthesize(request):
        if str(request.get("language", "en")).lower().split("-")[0] != "en":
            raise ValueError("Silero TTS v3 English поддерживает только английский язык")
        speaker = request.get("preset_voice") or "en_0"
        if speakers and speaker not in speakers:
            raise ValueError(f"Неизвестный голос Silero English: {speaker}")
        chunks = split_text_chunks(request["text"])
        parts = []
        with torch.inference_mode():
            for chunk in chunks:
                parts.append(model.apply_tts(text=chunk, speaker=speaker, sample_rate=sample_rate).detach().cpu().flatten())
        silence = torch.zeros(int(sample_rate * 0.16))
        joined = torch.cat([item for index, audio in enumerate(parts) for item in ((audio, silence) if index < len(parts)-1 else (audio,))])
        sf.write(request["output"], joined.numpy(), sample_rate)
    return synthesize


def kokoro_en_backend(device: str):
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    if str(device) == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    pipelines = {}

    def synthesize(request):
        if str(request.get("language", "en")).lower().split("-")[0] != "en":
            raise ValueError("Kokoro 82M English поддерживает только английский язык")
        voice = request.get("preset_voice") or "af_heart"
        lang_code = "b" if voice.startswith("b") else "a"
        if lang_code not in pipelines:
            pipelines[lang_code] = KPipeline(lang_code=lang_code)
        pipeline = pipelines[lang_code]
        audio = [np.asarray(item[2], dtype=np.float32) for item in pipeline(request["text"], voice=voice, speed=request.get("speed", 1.0))]
        if not audio:
            raise RuntimeError("Kokoro не вернул аудио")
        sf.write(request["output"], np.concatenate(audio), 24_000)
    return synthesize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    factories = {
        "qwen3-tts-0.6b-base": qwen_backend, "cosyvoice3-0.5b": cosyvoice_backend,
        "xtts-v2": xtts_backend,
        "f5-tts-russian-v2": f5_russian_backend,
        "silero-v5-tts-ru": silero_v5_backend,
        "silero-v3-tts-en": silero_v3_en_backend,
        "kokoro-82m-en": kokoro_en_backend,
    }
    factory = factories.get(args.backend)
    if factory is None:
        raise SystemExit("unsupported backend")
    synthesize = factory(args.device)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            final_output = Path(request["output"])
            final_output.parent.mkdir(parents=True, exist_ok=True)
            partial = str(final_output.with_suffix(".partial.wav"))
            request["output"] = partial
            synthesize(request)
            os.replace(partial, final_output)
            response = {"_bookvoice_protocol": 1, "ok": True}
        except Exception as exc:
            response = {"_bookvoice_protocol": 1, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def ensure_ruaccent_assets() -> None:
    import ruaccent
    from huggingface_hub import hf_hub_download

    root = Path(ruaccent.__file__).resolve().parent
    required = [
        "nn/nn_omograph/turbo3.1/added_tokens.json", "nn/nn_omograph/turbo3.1/config.json",
        "nn/nn_omograph/turbo3.1/merges.txt", "nn/nn_omograph/turbo3.1/model.onnx",
        "nn/nn_omograph/turbo3.1/special_tokens_map.json", "nn/nn_omograph/turbo3.1/tokenizer.json",
        "nn/nn_omograph/turbo3.1/tokenizer_config.json", "nn/nn_omograph/turbo3.1/vocab.json",
        "koziev/rulemma/rulemma.dat", "koziev/rulemma/rulemma.py",
        "koziev/rupostagger/__init__.py", "koziev/rupostagger/database/ruword2tags.db",
        "koziev/rupostagger/rupostagger.config", "koziev/rupostagger/rupostagger.model",
        "koziev/rupostagger/rupostagger.py", "koziev/rupostagger/rusyllab.py",
        "koziev/rupostagger/ruword2tags.dat", "koziev/rupostagger/ruword2tags.py",
    ]
    for filename in required:
        if not (root / filename).is_file():
            hf_hub_download(repo_id="ruaccent/accentuator", filename=filename, local_dir=root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.backend == "ruaccent":
        ensure_ruaccent_assets()
        from ruaccent import RUAccent
        accentor = RUAccent()
        accentor.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False, device="CUDA" if args.device == "cuda" else "CPU")
        process = accentor.process_all
    elif args.backend == "silero-stress":
        from silero_stress import load_accentor
        accentor = load_accentor()
        process = accentor
    else:
        raise SystemExit("unsupported accentor")
    for line in sys.stdin:
        try:
            result = {"_bookvoice_protocol": 1, "ok": True, "text": process(json.loads(line)["text"])}
        except Exception as exc:
            result = {"_bookvoice_protocol": 1, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

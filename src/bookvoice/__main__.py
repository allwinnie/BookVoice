from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="bookvoice")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the local WebUI")
    serve.add_argument("--data-dir", type=Path, default=Path("data"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    backend = sub.add_parser("backend", help="manage isolated TTS/accentor runtimes")
    backend_sub = backend.add_subparsers(dest="backend_command", required=True)
    backend_list = backend_sub.add_parser("list")
    backend_list.add_argument("--data-dir", type=Path, default=Path("data"))
    backend_install = backend_sub.add_parser("install")
    backend_install.add_argument("backend_id")
    backend_install.add_argument("--data-dir", type=Path, default=Path("data"))
    backend_install.add_argument("--device", choices=["cpu", "cuda", "rocm", "mps"], default="cpu")
    backend_install.add_argument("--accept-license", action="store_true")
    backend_configure = backend_sub.add_parser("configure")
    backend_configure.add_argument("backend_id")
    backend_configure.add_argument("python", type=Path)
    backend_configure.add_argument("--data-dir", type=Path, default=Path("data"))
    backend_configure.add_argument("--device", choices=["cpu", "cuda", "rocm", "mps"], default="cpu")
    backend_configure.add_argument("--accept-license", action="store_true")
    args = parser.parse_args()
    if args.command == "serve":
        if args.host not in {"127.0.0.1", "::1", "localhost"}:
            parser.error("P0 permits loopback hosts only")
        import uvicorn
        from .api import create_app

        uvicorn.run(create_app(args.data_dir), host=args.host, port=args.port)
    elif args.command == "backend":
        import json
        from .backend_registry import BackendRegistry

        registry = BackendRegistry(args.data_dir.resolve())
        if args.backend_command == "list":
            print(json.dumps(registry.list(), ensure_ascii=False, indent=2))
        elif args.backend_command == "install":
            print(json.dumps(registry.install(args.backend_id, args.device, args.accept_license), ensure_ascii=False, indent=2))
        elif args.backend_command == "configure":
            print(json.dumps(registry.configure(args.backend_id, args.python, args.device, args.accept_license), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

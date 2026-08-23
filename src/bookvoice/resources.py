from __future__ import annotations

import os
import platform
import re
import subprocess


def available_memory_bytes() -> int | None:
    """Best-effort physical memory currently available without extra packages."""
    if platform.system() == "Darwin":
        try:
            output = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2, check=True).stdout
            page_size_match = re.search(r"page size of (\d+) bytes", output)
            page_size = int(page_size_match.group(1)) if page_size_match else 16_384
            available_pages = 0
            for label in ("free", "inactive", "speculative", "purgeable"):
                match = re.search(rf"Pages {label}:\s+(\d+)", output)
                if match:
                    available_pages += int(match.group(1))
            if available_pages:
                return available_pages * page_size
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        return None
    return None


def analysis_resource_policy() -> dict[str, int | str | None]:
    available = available_memory_bytes()
    # Keep context deliberately small: analysis creates several normalized and
    # tokenized copies. Never allocate from more than ~1/32 of available RAM.
    context_chars = 120_000 if available is None else max(32_000, min(200_000, available // 64))
    return {
        "strategy": "chapter_then_memory_bounded_chunks",
        "available_memory_bytes": available,
        "max_context_characters": int(context_chars),
        "fallback_speaker": "narrator",
    }

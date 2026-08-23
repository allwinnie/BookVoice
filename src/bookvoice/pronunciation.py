from __future__ import annotations

import re


_RU_VOWEL_AFTER_STRESS = re.compile(r"\+([\u0410\u0415\u0401\u0418\u041e\u0423\u042b\u042d\u042e\u042f\u0430\u0435\u0451\u0438\u043e\u0443\u044b\u044d\u044e\u044f])")
_PLAIN_TEXT_STRESS_ENGINES = ("qwen3-tts", "cosyvoice", "xtts")


def ruaccent_to_qwen_text(text: str) -> str:
    """Remove RUAccent's stress syntax while preserving safe spelling fixes.

    Qwen3-TTS accepts plain text and documents no stress-control notation.
    Both ``+vowel`` and combining acute accents noticeably damage its Russian
    output.  Removing ``+`` retains useful RUAccent changes such as restored
    ``ё``, but sends Qwen only the orthography on which it was trained.

    Raise for an unknown remaining marker so callers can safely fall back to
    the pre-accented text instead of leaking backend syntax into speech.
    """

    converted = _RU_VOWEL_AFTER_STRESS.sub(lambda match: match.group(1), text).replace("\u0301", "")
    if "+" in converted:
        raise ValueError("RUAccent returned an unsupported '+' marker")
    return converted


def adapt_accented_text(text: str, engine: str) -> tuple[str, str]:
    """Return engine-safe accented text and the representation used."""

    if engine.startswith(_PLAIN_TEXT_STRESS_ENGINES):
        return ruaccent_to_qwen_text(text), "plain_text_stress_markers_removed"
    return text, "backend_native"

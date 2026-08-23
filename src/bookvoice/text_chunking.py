from __future__ import annotations

import re


def split_text_chunks(text: str, max_chars: int = 450) -> list[str]:
    """Split long TTS input at strong, then weak, linguistic boundaries."""

    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    strong = re.split(r"(?<=[.!?…;:])\s+", normalized)
    units: list[str] = []
    for part in strong:
        if len(part) <= max_chars:
            units.append(part)
            continue
        weak = re.split(r"(?<=,)\s+", part)
        for clause in weak:
            if len(clause) <= max_chars:
                units.append(clause)
                continue
            current = ""
            for word in clause.split():
                if len(word) > max_chars:
                    if current:
                        units.append(current)
                        current = ""
                    units.extend(word[index:index + max_chars] for index in range(0, len(word), max_chars))
                elif not current:
                    current = word
                elif len(current) + 1 + len(word) <= max_chars:
                    current += " " + word
                else:
                    units.append(current)
                    current = word
            if current:
                units.append(current)
    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= max_chars:
            current += " " + unit
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks

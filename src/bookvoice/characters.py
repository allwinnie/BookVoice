from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

STOPWORDS = {
    "Глава", "Часть", "Пролог", "Эпилог", "Это", "Тогда", "Когда", "Она", "Он", "Они",
    "Chapter", "Part", "The", "This", "Then", "She", "He", "They", "I",
}
PRONOUNS = {
    "я", "ты", "он", "она", "оно", "мы", "вы", "они", "кто", "что", "тот", "этот", "эта", "это", "эти",
    "мне", "меня", "мной", "тебе", "тебя", "им", "ему", "ей", "его", "ее", "её", "их", "себя", "себе",
    "мой", "моя", "твой", "твоя", "наш", "ваш", "he", "she", "it", "they", "i", "you", "we", "who",
}
PROPER_NAME = re.compile(r"\b[A-ZА-ЯЁ][a-zа-яё]{2,}(?:\s+[A-ZА-ЯЁ][a-zа-яё]{2,})?\b")


def _character_id(name: str) -> str:
    transliterated = name.lower().translate(str.maketrans({
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh",
        "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
        "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts",
        "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    }))
    ascii_name = unicodedata.normalize("NFKD", transliterated).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-") or "character"


def _name_key(name: str) -> str:
    """A conservative key for common Russian case forms of a person name."""
    words = []
    raw_words = name.casefold().replace("ё", "е").split()
    titles = {"мистер", "мисс", "миссис", "месье", "доктор", "вождь", "майор", "капитан", "полковник", "генерал", "мадам"}
    if len(raw_words) > 1 and raw_words[0] in titles:
        raw_words = raw_words[1:]
    for raw in raw_words:
        word = re.sub(r"[^a-zа-я-]", "", raw)
        if len(word) >= 5:
            for ending in ("иями", "ями", "ами", "ого", "ему", "ому", "лем", "ой", "ей", "ом", "ем", "ах", "ях", "а", "я", "у", "ю", "е", "ы", "и"):
                if word.endswith(ending) and len(word) - len(ending) >= 3:
                    word = word[:-len(ending)]
                    break
        words.append(word.rstrip("ь"))
    return " ".join(words)


def build_characters(segments: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    aliases: dict[str, Counter[str]] = defaultdict(Counter)
    evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    chapters: dict[str, set[str]] = defaultdict(set)
    dialogue_count: Counter[str] = Counter()
    for segment in segments:
        raw_name = segment.get("speaker_id")
        if segment.get("role") != "dialogue" or raw_name in {None, "narrator"}:
            segment["speaker_id"] = "narrator"
            continue
        name = str(raw_name).strip()
        if not name or name.casefold() in PRONOUNS:
            segment["speaker_id"] = "narrator"
            segment["speaker_confidence"] = 0.0
            segment["speaker_reason"] = "pronoun_or_unresolved_to_narrator"
            continue
        key = _name_key(name)
        if not key or key in PRONOUNS:
            segment["speaker_id"] = "narrator"
            continue
        aliases[key][name] += 1
        dialogue_count[key] += 1
        chapters[key].add(str(segment.get("chapter_id", "")))
        if len(evidence[key]) < 12:
            evidence[key].append({"segment_id": segment["id"], "chapter_id": segment.get("chapter_id"), "kind": "speaker", "score": segment.get("speaker_confidence")})
    result: dict[str, dict[str, Any]] = {
        "narrator": {
            "id": "narrator", "name": "Рассказчик", "aliases": [], "confidence": 1.0,
            "mentions": 0, "evidence": [], "test_phrase": "", "test_phrase_source": None,
            "test_phrase_language": None, "voice": None, "voice_note": "", "locked": True,
        }
    }
    redirects: dict[str, str] = {}
    for key in list(dialogue_count):
        parts = key.split()
        target = next((part for part in reversed(parts) if part in dialogue_count and dialogue_count[part] >= dialogue_count[key]), None)
        if target and target != key:
            redirects[key] = target
            dialogue_count[target] += dialogue_count.pop(key)
            aliases[target].update(aliases.pop(key))
            evidence[target].extend(evidence.pop(key))
            chapters[target].update(chapters.pop(key))
    used = {"narrator"}
    key_to_id: dict[str, str] = {}
    for key, count in dialogue_count.most_common(200):
        name = aliases[key].most_common(1)[0][0]
        title_words = {"мистер", "мисс", "миссис", "месье", "доктор", "вождь", "майор", "капитан", "полковник", "генерал", "мадам"}
        if len(name.split()) > 1 and name.split()[0].casefold() in title_words:
            name = " ".join(name.split()[1:])
        base = _character_id(name)
        character_id = base
        index = 2
        while character_id in used:
            character_id = f"{base}-{index}"
            index += 1
        used.add(character_id)
        key_to_id[key] = character_id
        result[character_id] = {
            "id": character_id, "name": name, "aliases": [alias for alias, _ in aliases[key].most_common() if alias != name],
            "confidence": 0.96, "mentions": count, "dialogue_count": count,
            "chapters": sorted(chapter for chapter in chapters[key] if chapter),
            "evidence": evidence[key], "test_phrase": "",
            "test_phrase_source": None, "test_phrase_language": None, "voice": None,
            "voice_note": "", "locked": False,
            "status": "confirmed",
        }
    for segment in segments:
        speaker = segment.get("speaker_id")
        if speaker not in {None, "narrator"}:
            key = _name_key(str(speaker))
            segment["speaker_id"] = key_to_id.get(redirects.get(key, key), "narrator")
    return result


def phrase_candidates(character_id: str, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for segment in segments:
        expected_role = "narrator" if character_id == "narrator" else "dialogue"
        if segment.get("speaker_id") != character_id or segment.get("role") != expected_role:
            continue
        length = len(segment["display_text"])
        ideal = 180 if character_id == "narrator" else 100
        score = 1.0 - min(abs(length - ideal) / 220, 0.8)
        if 25 <= length <= 360:
            candidates.append({"segment_id": segment["id"], "text": segment["display_text"], "language": segment["language"], "score": round(score, 3)})
    return sorted(candidates, key=lambda row: row["score"], reverse=True)[:8]

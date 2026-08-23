from __future__ import annotations

import re

from num2words import num2words
from ru_normalizr import NormalizeOptions, normalize as normalize_ru


_DIGIT = re.compile(r"\d")
_SCORE = re.compile(r"(?<!\d)(?P<left>\d{1,3}):(?P<right>\d{1,3})(?!\d)")
_TIME = re.compile(r"(?<!\d)(?P<hour>\d{1,2}):(?P<minute>\d{2})(?!\d)")
_SCORE_CONTEXT = re.compile(
    r"выигр|проигр|побед|сч[её]т|разгром|уступ|ничь|одерж|"
    r"завершил|закончил|won|lost|beat|score|finished|ended",
    re.IGNORECASE,
)
_PLAIN_NUMBER = re.compile(r"(?<![\w.,])(?P<number>\d+)(?![\w.,])")
_SCORE_VERB = re.compile(r"выигр|проигр|побед|разгром|уступ|одерж|завершил|закончил", re.IGNORECASE)

_RU_NUMBER_OPTIONS = NormalizeOptions.safe(
    enable_abbreviation_expansion=False,
    enable_contextual_abbreviation_expansion=False,
    enable_years_ago_expansion=False,
    enable_dictionary_normalization=False,
)


def _plural_ru(number: int, one: str, few: str, many: str) -> str:
    if number % 100 in range(11, 15):
        return many
    if number % 10 == 1:
        return one
    if number % 10 in range(2, 5):
        return few
    return many


def _disambiguate_scores(text: str, language: str) -> str:
    """Turn sports scores into a spoken pause without mistaking times for scores."""

    def replace(match: re.Match[str]) -> str:
        context = text[max(0, match.start() - 90):match.start()] + text[match.end():match.end() + 45]
        if not _SCORE_CONTEXT.search(context):
            return match.group(0)
        left, right = match.group("left"), match.group("right")
        if language == "ru":
            before = text[max(0, match.start() - 90):match.start()]
            prefix = "со счётом " if _SCORE_VERB.search(before) and not re.search(r"сч[её]т\w*\s*$", before, re.I) else ""
            return f"{prefix}{num2words(int(left), lang='ru')} к {right}"
        if language == "en":
            return f"{num2words(int(left), lang='en')} to {num2words(int(right), lang='en')}"
        if language == "es":
            return f"{num2words(int(left), lang='es')} a {num2words(int(right), lang='es')}"
        return f"{left} — {right}"

    return _SCORE.sub(replace, text)


def _expand_ru_times(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        hour, minute = int(match.group("hour")), int(match.group("minute"))
        if hour > 23 or minute > 59:
            return match.group(0)
        hour_words = num2words(hour, lang="ru", gender="masculine")
        hour_noun = _plural_ru(hour, "час", "часа", "часов")
        if minute == 0:
            return f"{hour_words} {hour_noun} ровно"
        minute_words = num2words(minute, lang="ru", gender="feminine")
        minute_noun = _plural_ru(minute, "минута", "минуты", "минут")
        return f"{hour_words} {hour_noun} {minute_words} {minute_noun}"

    return _TIME.sub(replace, text)


def normalize_numbers(text: str, language: str) -> str:
    """Expand numeric notation before pronunciation and TTS tokenization."""

    if not _DIGIT.search(text):
        return text
    language = language.split("-", 1)[0].lower()
    if language == "mixed":
        language = "ru" if len(re.findall(r"[А-Яа-яЁё]", text)) >= len(re.findall(r"[A-Za-z]", text)) else "en"
    prepared = _disambiguate_scores(text, language)
    if language == "ru":
        prepared = _expand_ru_times(prepared)
        return normalize_ru(prepared, _RU_NUMBER_OPTIONS)
    if language in {"en", "es"}:
        return _PLAIN_NUMBER.sub(
            lambda match: num2words(int(match.group("number")), lang=language),
            prepared,
        )
    return prepared


def is_nonverbal_separator(text: str) -> bool:
    """True for scene ornaments such as ``* * *`` or em-dash rules."""

    cleaned = text.strip()
    return bool(cleaned) and not any(character.isalpha() or character.isdigit() for character in cleaned)

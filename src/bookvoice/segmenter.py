from __future__ import annotations

import hashlib
import re
import uuid

from .models import BookDocument, Segment


VERSION = "rules-4"
SPEECH_VERBS = (
    r"сказал(?:а|и)?|спросил(?:а|и)?|ответил(?:а|и)?|произн[её]с(?:ла|ли)?|"
    r"воскликнул(?:а|и)?|прошептал(?:а|и)?|крикнул(?:а|и)?|заметил(?:а|и)?|"
    r"пояснил(?:а|и)?|добавил(?:а|и)?|возразил(?:а|и)?|предложил(?:а|и)?|"
    r"подтвердил(?:а|и)?|согласил(?:ся|ась|ись)|огрызнул(?:ся|ась|ись)|"
    r"усмехнул(?:ся|ась|ись)|улыбнул(?:ся|ась|ись)|кивнул(?:а|и)?|"
    r"фыркнул(?:а|и)?|проворковал(?:а|и)?|проговорил(?:а|и)?|буркнул(?:а|и)?|орал(?:а|и)?|"
    r"said|asked|replied|whispered|shouted|answered"
)
NAME = r"[A-ZА-ЯЁ][a-zа-яё]+(?:\s+[A-ZА-ЯЁ][a-zа-яё]+)?"
ROLE_NOUN = r"старик|старуха|секретарь|майор|доктор|капитан|капрал|полковник|генерал|мадам|мамаша|вдова|лидер|резидент|вождь|мексиканец"
TITLE = r"мистер|мисс|миссис|месье|доктор|вождь|майор|капитан|полковник|генерал|мадам"
SPEAKER_NOUN = rf"(?:(?:{TITLE})\s+{NAME}|{NAME}|{ROLE_NOUN})"
# Case-insensitivity belongs only to the speech verb. Applying it to the whole
# expression used to turn pronouns and arbitrary lowercase words into people.
ATTRIBUTION_AFTER = re.compile(rf"\b(?P<verb>(?i:{SPEECH_VERBS}))\s+(?P<name>{SPEAKER_NOUN})\b")
ATTRIBUTION_BEFORE = re.compile(rf"\b(?P<name>{SPEAKER_NOUN})\s+(?P<verb>(?i:{SPEECH_VERBS}))\b")
FIRST_PERSON_AFTER = re.compile(rf"\b(?P<verb>(?i:{SPEECH_VERBS}))\s+(?P<name>я|I)\b")
FIRST_PERSON_BEFORE = re.compile(rf"\b(?P<name>я|I)\s+(?P<verb>(?i:{SPEECH_VERBS}))\b")
AUTHOR_SUBJECT_START = re.compile(rf"^(?P<name>{SPEAKER_NOUN}|я|I)\b")
RU_DASH = re.compile(r"^[—–-]\s*(?P<speech>.*?)(?:(?<=[,!?…])\s+[—–-]\s*(?P<author>.+))?$", re.S)
QUOTED = re.compile(r"^[«“\"](?P<speech>.+?)[»”\"](?:[,—–-]*\s*(?P<author>.+))?$", re.S)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+(?=[«„\"'—–A-ZА-ЯЁ])")


def _stable_id(chapter_id: str, paragraph: int, part: int, text: str) -> str:
    value = uuid.uuid5(uuid.NAMESPACE_URL, f"bookvoice:{VERSION}:{chapter_id}:{paragraph}:{part}:{text}")
    return str(value)


def _utterance_id(chapter_id: str, paragraph: int, text: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"bookvoice:utterance:{chapter_id}:{paragraph}:{text}"))


def _language(text: str, default: str) -> tuple[str, float]:
    cyr = len(re.findall(r"[А-Яа-яЁё]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    total = max(cyr + lat, 1)
    if cyr > lat * 3:
        return "ru", cyr / total
    if lat > cyr * 3:
        return "en", lat / total
    if min(cyr, lat) >= 10 and min(cyr, lat) / max(cyr, lat) > 0.2:
        return "mixed", max(cyr, lat) / total
    if cyr > lat * 2:
        return "ru", cyr / total
    if lat > cyr * 2:
        return "en", lat / total
    return default[:2].lower(), 0.5


def _speaker(author_text: str) -> tuple[str | None, dict]:
    author_text = author_text.strip(" ,.;:()")
    for pattern in (FIRST_PERSON_AFTER, FIRST_PERSON_BEFORE):
        match = pattern.search(author_text)
        if match:
            return "narrator", {
                "version": VERSION, "origin": "rule", "rule": "explicit_first_person_narrator",
                "features": {"verb": match.group("verb"), "author_text": author_text},
                "score": 0.99, "decision": "auto_accept",
            }
    for pattern in (ATTRIBUTION_AFTER, ATTRIBUTION_BEFORE):
        match = pattern.search(author_text)
        if match:
            return match.group("name"), {
                "version": VERSION, "origin": "rule", "rule": "explicit_speech_verb_subject",
                "features": {"verb": match.group("verb"), "author_text": author_text},
                "score": 0.96, "decision": "auto_accept",
            }
    subject = AUTHOR_SUBJECT_START.match(author_text)
    if subject and len(author_text.split()) >= 2:
        name = subject.group("name")
        return ("narrator" if name.casefold() in {"я", "i"} else name), {
            "version": VERSION, "origin": "rule", "rule": "author_clause_subject",
            "features": {"author_text": author_text}, "score": 0.9, "decision": "auto_accept",
        }
    return None, {"version": VERSION, "origin": "rule", "rule": "unresolved", "features": {}, "score": 0.0, "decision": "unassigned"}


def _pieces(paragraph: str) -> list[tuple[str, str, str | None, dict]]:
    """Return (text, role, speaker, evidence), separating speech from author words."""
    match = RU_DASH.match(paragraph) if paragraph.lstrip().startswith(("—", "–", "-")) else QUOTED.match(paragraph)
    if not match:
        # A prose paragraph is one coherent narrator turn. Sentence-level
        # splitting destroyed prosody and context while adding no speaker
        # information, so keep it intact for the TTS backend.
        return [(paragraph.strip(), "narrator", None, {})] if paragraph.strip() else []
    speech = match.group("speech").strip()
    author = (match.groupdict().get("author") or "").strip()
    continuation = ""
    if author:
        author_parts = re.split(r"\s+[—–]\s+", author, maxsplit=1)
        if len(author_parts) == 2:
            author, continuation = author_parts[0].strip(), author_parts[1].strip()
    if author:
        speaker, evidence = _speaker(author)
        if speaker is None:
            # If a possible opening quote cannot be attributed but the rest is
            # clearly authorial prose, the conservative P0 decision is one
            # narrator segment rather than two artificial voices/chunks.
            return [(paragraph.strip(), "narrator", None, {
                "version": VERSION, "origin": "structure",
                "rule": "unresolved_opening_with_author_context",
                "score": 1.0, "decision": "narrator_fallback",
            })]
    else:
        content_mentions_speech = any(pattern.search(speech) for pattern in (ATTRIBUTION_AFTER, ATTRIBUTION_BEFORE, FIRST_PERSON_AFTER, FIRST_PERSON_BEFORE))
        rule = "internal_dash_not_author" if re.search(r"\s+[—–]\s+", speech) else ("speech_content_not_attribution" if content_mentions_speech else "unresolved")
        speaker, evidence = None, {"version": VERSION, "origin": "rule", "rule": rule, "features": {}, "score": 0.0, "decision": "unassigned"}
    dialogue_text = " ".join(part for part in (speech, continuation) if part).strip()
    result = [(dialogue_text, "dialogue", speaker, evidence)] if dialogue_text else []
    if author:
        result.append((author, "narrator", None, {"version": VERSION, "origin": "structure", "rule": "author_words"}))
    return result


def _infer_two_party_scenes(segments: list[Segment]) -> None:
    dialogues = [segment for segment in segments if segment.role == "dialogue"]
    blocks: list[list[Segment]] = []
    for segment in dialogues:
        paragraph = int(segment.source_locator.get("paragraph", 0))
        previous = int(blocks[-1][-1].source_locator.get("paragraph", 0)) if blocks else None
        if not blocks or previous is None or paragraph - previous > 2:
            blocks.append([segment])
        else:
            blocks[-1].append(segment)
    for block in blocks:
        participants = {segment.speaker_id for segment in block if segment.speaker_id not in {None, "narrator"}}
        has_narrator_anchor = any(
            segment.speaker_id == "narrator" and (
                segment.speaker_reason == "explicit_first_person_narrator"
                or (
                    segment.speaker_reason == "author_clause_subject"
                    and str(segment.attribution.get("features", {}).get("author_text", "")).casefold().startswith(("я ", "i "))
                )
            )
            for segment in block
        )
        if has_narrator_anchor:
            participants.add("narrator")
        if len(participants) != 2:
            continue
        anchors = [segment for segment in block if segment.speaker_id in participants and segment.speaker_reason != "unresolved"]
        if len(anchors) < 2:
            continue
        previous_speaker = None
        distance_from_anchor = 0
        for segment in block:
            if segment.speaker_reason != "unresolved" and segment.speaker_id in participants:
                previous_speaker = segment.speaker_id
                distance_from_anchor = 0
                continue
            if segment.speaker_reason == "unresolved":
                distance_from_anchor += 1
                if previous_speaker is None or distance_from_anchor > 6:
                    continue
                segment.speaker_id = next(iter(participants - {previous_speaker}))
                previous_speaker = segment.speaker_id
                segment.speaker_confidence = 0.86
                segment.speaker_reason = "two_party_scene_local_alternation"
                segment.status = "ready"
                segment.attribution = {
                    "version": VERSION, "origin": "rule", "rule": segment.speaker_reason,
                    "features": {"participants": sorted(participants), "anchor_count": len(anchors), "distance_from_anchor": distance_from_anchor},
                    "score": 0.86, "decision": "auto_accept",
                }


def segment_document(document: BookDocument) -> list[Segment]:
    result: list[Segment] = []
    order = 0
    for chapter in document.chapters:
        chapter_start = len(result)
        for paragraph_index, paragraph in enumerate(chapter.paragraphs):
            utterance_id = _utterance_id(chapter.id, paragraph_index, paragraph)
            pieces = _pieces(paragraph)
            for part_index, (text, role, speaker, attribution) in enumerate(pieces):
                language, language_confidence = _language(text, document.language)
                score = attribution.get("score", 1.0 if role == "narrator" else 0.0)
                status = "ready" if role == "narrator" or score >= 0.85 else "needs_review"
                source_locator = {"chapter_id": chapter.id, "paragraph": paragraph_index, "part": part_index}
                segment = Segment(
                    id=_stable_id(chapter.id, paragraph_index, part_index, text), order=order,
                    chapter_id=chapter.id, kind="dialogue" if role == "dialogue" else "narration",
                    source_text=text, display_text=text, tts_text=text, language=language,
                    speaker_id=speaker if role == "dialogue" and speaker else "narrator",
                    speaker_confidence=score, speaker_reason=attribution.get("rule"), status=status,
                    utterance_id=utterance_id, role=role, language_source="auto",
                    attribution={**attribution, "language_confidence": language_confidence},
                    source_locator=source_locator,
                )
                result.append(segment)
                order += 1
        _infer_two_party_scenes(result[chapter_start:])
    return result

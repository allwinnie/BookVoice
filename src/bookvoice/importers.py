from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from .models import BookDocument, Chapter


HEADING = re.compile(r"^(?:chapter|глава|часть|part)\s+(?:\d+|[ivxlcdm]+)\b", re.I)
TOC = re.compile(r"^(?:contents|table of contents|оглавление|содержание)$", re.I)
ENDNOTES = re.compile(r"^(?:notes|footnotes|endnotes|сноски|примечания|комментарии)$", re.I)
EN_READING_HEADING = re.compile(
    r"^(?:chapter\s+(?:\d+|[ivxlcdm]+|[a-z]+(?:[- ]+[a-z]+){0,4})|prologue|epilogue)$",
    re.I,
)
NON_CONTENT_HEADING = re.compile(
    r"^(?:contents|table of contents|title page|copyright(?: notice| page)?|"
    r"acknowledg(?:e)?ments?|about the author|about the publisher|"
    r"also by|newsletter|notes|footnotes|endnotes|index|bibliography|"
    r"thank you for buying this)$",
    re.I,
)


def _text_language(text: str) -> str:
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return "ru" if cyrillic >= latin else "en"


def _clean(value: str) -> str:
    return re.sub(r"[ \t\xa0]+", " ", value).strip()


def _visible_text(node: ET.Element, skip_footnote_links: bool = True) -> str:
    pieces = [node.text or ""]
    for child in node:
        local = child.tag.rsplit("}", 1)[-1].lower()
        link_type = " ".join(str(value) for key, value in child.attrib.items() if key.endswith("type") or key.endswith("role")).lower()
        skip = local == "sup" or (skip_footnote_links and local == "a" and any(word in link_type for word in ("note", "noteref")))
        if not skip:
            pieces.append(_visible_text(child, skip_footnote_links))
        pieces.append(child.tail or "")
    return "".join(pieces)


def _chapters_from_blocks(blocks: list[tuple[str | None, list[str]]]) -> list[Chapter]:
    result: list[Chapter] = []
    for title, paragraphs in blocks:
        cleaned = [_clean(p) for p in paragraphs if _clean(p)]
        if not cleaned:
            continue
        actual_title = _clean(title or f"Глава {len(result) + 1}")
        if TOC.match(actual_title):
            continue
        result.append(Chapter(f"chapter-{len(result) + 1:04d}", actual_title, len(result), cleaned))
    return result


def split_trailing_endnotes(chapters: list[Chapter]) -> tuple[list[Chapter], list[dict[str, str]]]:
    """Move a confidently detected trailing endnote run out of the P0 script."""

    start = next((index for index, chapter in enumerate(chapters) if ENDNOTES.match(chapter.title)), None)
    if start is None:
        start = len(chapters)
        while start and re.fullmatch(r"\[?\d+\]?", chapters[start - 1].title.strip()) and len(chapters[start - 1].paragraphs) <= 4:
            start -= 1
        tail = chapters[start:]
        numbers = [int(re.sub(r"\D", "", chapter.title)) for chapter in tail]
        # Avoid treating books whose real chapters are simply named 1, 2, 3
        # as notes. Endnote exports form a trailing sequence starting at one,
        # contain several tiny documents, and follow at least one real chapter.
        if start == 0 or len(tail) < 3 or numbers != list(range(1, len(tail) + 1)):
            start = None
    if start is None:
        return chapters, []
    notes = []
    for chapter in chapters[start:]:
        paragraphs = [
            paragraph for paragraph in chapter.paragraphs
            if _clean(paragraph) != _clean(chapter.title)
        ]
        text = _clean(" ".join(paragraphs))
        if text:
            notes.append({"id": chapter.title.strip(), "text": text})
    return chapters[:start], notes


def select_reading_content(chapters: list[Chapter], language: str) -> list[Chapter]:
    """Keep the actual English book body, excluding EPUB front/back matter.

    Many commercial EPUBs expose every XHTML spine item as an untitled
    "chapter".  The visible first paragraph is therefore more reliable than
    the XHTML title or manifest id.
    """

    if not language.lower().startswith("en") or not chapters:
        return chapters

    def visible_heading(chapter: Chapter) -> str:
        candidates = [chapter.title, *chapter.paragraphs[:2]]
        for candidate in candidates:
            cleaned = _clean(candidate).strip("\ufeff")
            if cleaned and not re.fullmatch(r"Глава\s+\d+", cleaned, re.I):
                return cleaned
        return _clean(chapter.paragraphs[0]) if chapter.paragraphs else ""

    headings = [visible_heading(chapter) for chapter in chapters]
    body_markers = [index for index, heading in enumerate(headings) if EN_READING_HEADING.fullmatch(heading)]
    if body_markers:
        first, last = body_markers[0], body_markers[-1]
        selected = chapters[first:last + 1]
    else:
        selected = [
            chapter for chapter, heading in zip(chapters, headings)
            if not NON_CONTENT_HEADING.fullmatch(heading)
        ]

    result = []
    for chapter in selected:
        heading = visible_heading(chapter)
        if NON_CONTENT_HEADING.fullmatch(heading):
            continue
        title = heading if EN_READING_HEADING.fullmatch(heading) else chapter.title
        result.append(Chapter(f"chapter-{len(result) + 1:04d}", title, len(result), chapter.paragraphs))
    return result


def _plain_chapters(text: str) -> list[Chapter]:
    paragraphs = [_clean(p) for p in re.split(r"\n\s*\n|\r\n\s*\r\n", text) if _clean(p)]
    blocks: list[tuple[str | None, list[str]]] = []
    title: str | None = None
    body: list[str] = []
    for paragraph in paragraphs:
        first = paragraph.splitlines()[0].strip()
        if HEADING.match(first) and len(first) < 120:
            if body:
                blocks.append((title, body))
            title, body = first, []
            remainder = " ".join(paragraph.splitlines()[1:]).strip()
            if remainder:
                body.append(remainder)
        else:
            body.append(" ".join(paragraph.splitlines()))
    if body:
        blocks.append((title, body))
    # If explicit chapter headings exist, metadata accumulated before the first
    # heading is front matter (often a title page or a textual table of contents).
    first_explicit = next((i for i, (block_title, _) in enumerate(blocks) if block_title), None)
    if first_explicit is not None:
        blocks = blocks[first_explicit:]
    chapters = _chapters_from_blocks(blocks)
    # Front matter is deliberately skipped when a real chapter follows it.
    first_named = next((i for i, chapter in enumerate(chapters) if HEADING.match(chapter.title)), None)
    return chapters[first_named:] if first_named is not None else chapters


def _rtf_to_text(raw: str) -> str:
    def unicode_char(match: re.Match[str]) -> str:
        value = int(match.group(1))
        return chr(value if value >= 0 else value + 65536)

    raw = re.sub(r"\\u(-?\d+)\??", unicode_char, raw)
    raw = re.sub(r"\\'(\w{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252", "replace"), raw)
    raw = re.sub(r"\\(?:par|line)\b", "\n\n", raw)
    raw = re.sub(r"\\[a-z]+-?\d* ?", "", raw, flags=re.I)
    return re.sub(r"[{}]", "", raw)


def _fb2(path: Path) -> BookDocument:
    root = ET.fromstring(path.read_bytes())
    ns = root.tag.partition("}")[0] + "}" if "}" in root.tag else ""
    title = root.findtext(f".//{ns}book-title") or path.stem
    author_parts = [root.findtext(f".//{ns}first-name"), root.findtext(f".//{ns}last-name")]
    language = root.findtext(f".//{ns}lang") or ""
    blocks: list[tuple[str | None, list[str]]] = []
    footnotes: list[dict[str, str]] = []
    bodies = root.findall(f".//{ns}body")
    main_bodies = [body for body in bodies if body.attrib.get("name", "").lower() not in {"notes", "comments"}]
    for section in [section for body in main_bodies for section in body.findall(f"{ns}section")]:
        section_title = " ".join(section.find(f"{ns}title").itertext()) if section.find(f"{ns}title") is not None else None
        paragraphs = [_visible_text(node) for node in section.findall(f"{ns}p")]
        blocks.append((section_title, paragraphs))
    for body in bodies:
        if body.attrib.get("name", "").lower() in {"notes", "comments"}:
            for section in body.findall(f"{ns}section"):
                footnotes.append({"id": section.attrib.get("id", ""), "text": _clean(" ".join(section.itertext()))})
    chapters = _chapters_from_blocks(blocks)
    sample = " ".join(p for c in chapters for p in c.paragraphs[:2])
    return BookDocument(_clean(title), _clean(" ".join(x for x in author_parts if x)) or None, language or _text_language(sample), chapters, footnotes)


def _epub(path: Path) -> BookDocument:
    with zipfile.ZipFile(path) as book:
        container = ET.fromstring(book.read("META-INF/container.xml"))
        package_path = next(node.attrib["full-path"] for node in container.iter() if node.tag.endswith("rootfile"))
        package = ET.fromstring(book.read(package_path))
        base = Path(package_path).parent
        manifest = {node.attrib["id"]: node.attrib["href"] for node in package.iter() if node.tag.endswith("item") and "id" in node.attrib}
        spine = [node.attrib["idref"] for node in package.iter() if node.tag.endswith("itemref")]
        metadata = {node.tag.rsplit("}", 1)[-1]: (node.text or "") for node in package.iter()}
        blocks = []
        for item_id in spine:
            href = manifest.get(item_id)
            if not href:
                continue
            page = ET.fromstring(book.read((base / href).as_posix()))
            title = next((_clean("".join(n.itertext())) for n in page.iter() if n.tag.rsplit("}", 1)[-1] in {"h1", "h2"}), None)
            paragraphs = [_clean(_visible_text(n)) for n in page.iter() if n.tag.rsplit("}", 1)[-1] in {"p", "blockquote"}]
            blocks.append((title, paragraphs))
    chapters = _chapters_from_blocks(blocks)
    sample = " ".join(p for c in chapters for p in c.paragraphs[:2])
    return BookDocument(html.unescape(metadata.get("title") or path.stem), metadata.get("creator") or None, metadata.get("language") or _text_language(sample), chapters)


def import_book(path: Path) -> BookDocument:
    suffix = path.suffix.lower()
    if suffix == ".fb2":
        document = _fb2(path)
    elif suffix == ".epub":
        document = _epub(path)
    elif suffix == ".rtf":
        raw = path.read_text(encoding="utf-8", errors="replace")
        text = _rtf_to_text(raw)
        document = BookDocument(path.stem, None, _text_language(text), _plain_chapters(text))
    elif suffix in {".txt", ".text", ".md"}:
        raw = path.read_bytes()
        for encoding in ("utf-8-sig", "cp1251", "latin-1"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        document = BookDocument(path.stem, None, _text_language(text), _plain_chapters(text))
    else:
        raise ValueError(f"unsupported book format: {suffix or '(none)'}")
    document.chapters, trailing_notes = split_trailing_endnotes(document.chapters)
    document.footnotes.extend(trailing_notes)
    document.chapters = select_reading_content(document.chapters, document.language)
    if not document.chapters:
        raise ValueError("book contains no readable chapters")
    return document

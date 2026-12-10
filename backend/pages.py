from collections.abc import Iterator
from difflib import SequenceMatcher
from pathlib import Path


EXTRACTED_TEXT = Path(__file__).resolve().parents[1] / "data/All_text"


def page_text_path(volume: int, page_number: int) -> Path:
    return EXTRACTED_TEXT / f"vol{volume}-{page_number:03d}.txt"


def _page_words(path: Path) -> list[str]:
    # Match the short-line cleanup and whitespace normalization used for the index.
    words = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if len(line) > 2 or line.isdigit():
            words.extend(line.split())
    return words


def _chunk_start(chunk: list[str], archive_words: list[str], ocr_fixes: int) -> int | None:
    joined = " ".join(archive_words)
    position = f" {joined} ".find(f" {' '.join(chunk)} ")
    if position >= 0:
        return joined.count(" ", 0, position)
    if not ocr_fixes:
        return None

    # Dictionary corrections can change words without moving the page boundaries.
    anchor = SequenceMatcher(None, chunk, archive_words, autojunk=False).find_longest_match()
    start = anchor.b - anchor.a
    end = start + len(chunk)
    if start < 0 or end > len(archive_words) or anchor.size <= len(chunk) / 2:
        return None
    differences = sum(a != b for a, b in zip(chunk, archive_words[start:end]))
    if differences <= 2 * ocr_fixes:
        return start
    return None


def page_passages(match: dict) -> Iterator[tuple[int, str]]:
    """Yield portions of a retrieved passage that can be cited to individual scans."""
    raw_text = match["raw_text"].strip()
    if not raw_text:
        return

    page_numbers = match.get("source_pages") or [match["page_number"]]
    if len(page_numbers) == 1:
        yield page_numbers[0], raw_text
        return

    try:
        pages = [_page_words(page_text_path(match["volume"], page)) for page in page_numbers]
    except OSError:
        return

    chunk = raw_text.split()
    archive_words = [word for page in pages for word in page]
    start = _chunk_start(chunk, archive_words, match.get("ocr_fixes_applied", 0))
    if start is None:
        return

    page_start = 0
    for page_number, words in zip(page_numbers, pages):
        page_end = page_start + len(words)
        excerpt = " ".join(chunk[max(0, page_start - start):max(0, page_end - start)])
        page_start = page_end
        # The chunker drops standalone page numbers. Apply the same rule after splitting.
        if excerpt and not (excerpt.isdigit() and len(excerpt) <= 5):
            yield page_number, excerpt

"""Conservative source boundaries shared by chunking, derivation and delivery."""

from __future__ import annotations

from collections.abc import Iterable
import re


# Writers preserve known independent passages with a paragraph boundary.
PASSAGE_SEPARATOR = "\n\n"


def passage_spans(text: str) -> list[tuple[int, int, int]]:
    """Keep ambiguous punctuation inside a candidate, without an abbreviation list.

    Soft newlines and semicolons stay inside a passage. Blank lines separate
    paragraphs. A capitalized continuation suggests a new sentence. Periods
    additionally need a lowercase alphabetic terminal word longer than three letters: short,
    dotted, capitalized and numeric tokens can be abbreviations or references.
    This is a textual heuristic, not a parser; word-shaped abbreviations remain
    ambiguous. Conservative merging can leave late text in an oversized passage,
    which a bounded consumer may omit or explicitly mark as incomplete.
    """

    passages = []
    paragraph_start = 0
    breaks = [match.span() for match in re.finditer(r"\n\s*\n", text)]
    for paragraph_index, (paragraph_end, next_start) in enumerate([*breaks, (len(text), len(text))]):
        paragraph = text[paragraph_start:paragraph_end]
        def append(start: int, end: int) -> None:
            segment = paragraph[start:end]
            left = start + len(segment) - len(segment.lstrip())
            right = end - len(segment) + len(segment.rstrip())
            if left < right:
                passages.append((paragraph_start + left, paragraph_start + right, paragraph_index))

        start = 0
        for match in re.finditer(r"(?<!\S)(\S+)([.!?])\s+(?=\S)", paragraph):
            word, punctuation = match.groups()
            if not paragraph[match.end()].isupper():
                continue
            if punctuation == "." and not (word.isalpha() and word.islower() and len(word) > 3):
                continue
            append(start, match.start(2) + 1)
            start = match.end()
        append(start, len(paragraph))
        paragraph_start = next_start
    return passages


_EVIDENCE = "Evidence: "
_FENCE = re.compile(r"(?m)^-{3,}$")
_LEGACY_LABEL = re.compile(r"\n(- [A-Za-z0-9]{12,}: )")


def format_evidence(trigger: str, records: Iterable[tuple[str, str]]) -> str:
    """Fence every label with the same line, absent from all verbatim bodies."""
    heading = f"{_EVIDENCE}{' '.join(trigger.splitlines())} (case records, not steps)"
    lines = [f"- {source}: {body}" for source, body in records]
    widths = {len(match[0]) for line in lines for match in _FENCE.finditer(line)}
    width = 3
    while width in widths:
        width += 1
    return ("\n" + "-" * width + "\n").join([heading, *lines])


def evidence_spans(content: str) -> tuple[str, list[tuple[str, int, int]]]:
    """Return display heading and (label, start, end) in stored character offsets."""
    if content.startswith(_EVIDENCE):
        fence = _FENCE.match(content, content.find("\n") + 1)
        if fence:
            labels = list(re.finditer(rf"\n{fence[0]}\n(- [^:\n]+: )", content))
        else:
            labels = list(_LEGACY_LABEL.finditer(content))
        if labels:
            heading = content[:labels[0].start()]
            # Unframed labels are textual hints only. Even a real ID may be a quote.
            if not fence and len(labels) > 1:
                heading += "\n[Unverified source labels]"
                # A source occurs only once. Conflicting hints must not split
                # a qualification from the quoted line that follows it.
                if len({label[1] for label in labels}) != len(labels):
                    return heading, [("> ", labels[0].start() + 1, len(content))]
            return heading, [
                (label[1], label.end(), labels[i + 1].start() if i + 1 < len(labels) else len(content))
                for i, label in enumerate(labels)
            ]
    return "", [("", 0, len(content))]

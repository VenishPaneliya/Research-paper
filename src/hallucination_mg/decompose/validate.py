"""Parse and validate extractor output (Stage 4 claim_extraction_architecture.md §6).

Statuses: valid, no_claim, duplicate, empty_or_trivial, too_long, copy_of_sentence, novel_content,
truncated (sentence-level flag), extraction_failed (sentence-level).
Nothing is dropped silently: every parsed line is returned with a status.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NVC = "No verifiable claim."
USABLE = {"valid", "too_long", "copy_of_sentence", "novel_content"}
_ALPHA = re.compile(r"[A-Za-z]+")
_NORM = re.compile(r"[^\w\s]")
_STOP = set("""a an the of to in on at for by with from and or but is are was were be been being it its this that these
those as into over under about than then so such not no nor do does did has have had will would can could may might
must shall should which who whom whose what when where why how there their they them he she his her him we our you your
i me my mine""".split())


@dataclass
class ParsedClaim:
    idx: int
    text: str
    status: str
    flags: dict = field(default_factory=dict)


def _norm(s: str) -> str:
    return " ".join(_NORM.sub(" ", s.lower()).split())


def _content(s: str) -> set[str]:
    return {w for w in _norm(s).split() if w not in _STOP and (len(w) > 2 or w.isdigit())}


def parse_output(raw: str) -> tuple[str, list[str]]:
    """Return (kind, lines). kind in {no_claim, lines, unparseable}."""
    txt = raw.strip()
    if txt == NVC or (txt.startswith(NVC) and "- " not in txt):
        return "no_claim", []
    lines = []
    for ln in txt.splitlines():
        ln = ln.rstrip()
        if not ln.strip():
            continue
        if not ln.startswith("- "):
            return "unparseable", []
        lines.append(ln[2:].strip())  # strip ONLY the leading bullet (not VeriScore's global replace)
    return ("lines", lines) if lines else ("unparseable", [])


def validate_claims(lines: list[str], sentence: str, window: str, max_words: int = 60) -> list[ParsedClaim]:
    out: list[ParsedClaim] = []
    seen: set[str] = set()
    sent_norm = _norm(sentence)
    sent_clauses = len(re.findall(r"[,;:]| and | but | which | while ", sentence)) + 1
    allowed = _content(sentence) | _content(window)
    for k, txt in enumerate(lines):
        n = _norm(txt)
        flags: dict = {}
        if len(_ALPHA.findall(txt)) < 3 or n == _norm(NVC):
            status = "empty_or_trivial"
        elif n in seen:
            status = "duplicate"
        else:
            seen.add(n)
            status = "valid"
            if len(txt.split()) > max_words:
                status = "too_long"
            elif n == sent_norm and sent_clauses >= 2:
                status = "copy_of_sentence"
            novel = sorted(_content(txt) - allowed)
            if novel and status == "valid":
                status = "novel_content"
            if novel:
                flags["novel_tokens"] = novel[:10]
        out.append(ParsedClaim(k, txt, status, flags))
    return out

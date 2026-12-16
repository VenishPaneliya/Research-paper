"""Claim-extraction prompt (version claim_extraction_v1).

Derived from VeriScore (Song et al., Findings of EMNLP 2024; github.com/Yixiao-Song/VeriScore
@ 8714bca2, Apache-2.0). The VeriScore instruction text and few-shot demonstrations are used
verbatim from prompts/veriscore/*; we INSERT an additional rule block (our rules 3-5 from
docs/claim_extraction_architecture.md §4) immediately before the demonstrations.
The ChatML wrapper is rendered explicitly (the GGUF-embedded template is not used).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..config import PROJECT_ROOT
from ..utils.io import sha256_text

PROMPT_VERSION = "claim_extraction_v1"
_DIR = PROJECT_ROOT / "prompts" / "veriscore"
_MARK = "Here are some examples:"

ADDED_RULES = (
    "Additional rules (they take priority):\n"
    "1. Do NOT add any information that is not stated in the marked sentence, except resolving references "
    "from the shown text.\n"
    "2. Preserve exactly: numbers, dates, times, units, names, negations (\"not\", \"never\"), modality and hedges "
    "(\"may\", \"might\", \"could\", \"reportedly\", \"about\", \"approximately\"), quantifiers (\"all\", \"some\", "
    "\"most\", \"only\"), comparisons, conditions (\"if\", \"unless\") and causal words (\"because\", \"so\"). "
    "A fact must never be more certain, more general or more specific than the sentence; if the sentence is hedged, "
    "keep the hedge in the fact.\n"
    "3. Keep a comparison or causal relation inside ONE fact; do not split it into separate facts.\n"
    "4. Output each fact on its own line starting with \"- \", or exactly \"No verifiable claim.\"\n\n"
)

STRICT_SUFFIX = ("\nAnswer ONLY with lines that start with \"- \" (one fact per line), or with exactly "
                 "\"No verifiable claim.\". Do not write anything else.")


def _load_template(qa: bool) -> str:
    name = "extraction_qa_template.txt" if qa else "extraction_non_qa_template.txt"
    t = (_DIR / name).read_text(encoding="utf-8")
    if _MARK not in t:
        raise RuntimeError("VeriScore template format changed")
    return t.replace(_MARK, ADDED_RULES + _MARK, 1)


_TEMPLATES = {False: None, True: None}


def template(qa: bool) -> str:
    if _TEMPLATES[qa] is None:
        _TEMPLATES[qa] = _load_template(qa)
    return _TEMPLATES[qa]


def template_sha(qa: bool) -> str:
    return sha256_text(PROMPT_VERSION, template(qa), STRICT_SUFFIX)


def build_snippet(sentences: Sequence[str], i: int, before: int = 3, after: int = 1, lead_if_more_than: int = 5) -> str:
    """VeriScore context window: up to `before` previous + `after` following sentences (+ lead sentence)."""
    lo, hi = max(0, i - before), min(len(sentences), i + after + 1)
    parts = []
    if len(sentences) > lead_if_more_than and lo > 0:
        parts.append(sentences[0])
    for j in range(lo, hi):
        parts.append(f"<SOS>{sentences[j]}<EOS>" if j == i else sentences[j])
    return " ".join(p.strip() for p in parts)


def render_user(sentences: Sequence[str], i: int, question: str | None, strict: bool = False, **win) -> str:
    snippet = build_snippet(sentences, i, **win)
    qa = question is not None
    if qa:
        snippet = f"Question: {question.strip()}\nResponse: {snippet}"
    body = template(qa).replace("{snippet}", snippet).replace("{sentence}", sentences[i].strip())
    return body + (STRICT_SUFFIX if strict else "")


def chatml(user: str) -> str:
    """Explicit Qwen ChatML (non-thinking; no system message)."""
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


# GBNF grammar v2: either "No verifiable claim." or 1..20 bullet lines; the FINAL newline is optional.
# (v1 required a newline after every line, which forbade end-of-sequence after the last claim and forced
#  run-on generation to max_tokens -- found in the Stage 5 dev pilot; see docs/implementation_changes.md #14.)
GRAMMAR_VERSION = "GRAMMAR_BULLETS_v2"
GRAMMAR_BULLETS = r'''
root   ::= nvc | bullet (nl bullet){0,19} nl?
nvc    ::= "No verifiable claim."
bullet ::= "- " text
nl     ::= "\n"
text   ::= [^\n]{3,400}
'''

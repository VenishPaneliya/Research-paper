"""Decomposition-quality signals (Eqs. 12-16). φ/κ come from V1 scores supplied by the caller;
lexical / numeric / qualifier / reference signals are computed here with spaCy (non-NLI by design).
These are automatic ESTIMATES, never ground truth.
"""
from __future__ import annotations

import re
from typing import Callable, Sequence

LEXICON_VERSION = "qual_lex_v1"
NEGATION = {"not", "no", "never", "n't", "none", "nobody", "nothing", "neither", "nor", "without", "cannot"}
MODAL = {"may", "might", "could", "can", "would", "should", "must", "will", "shall"}
HEDGE = {"reportedly", "allegedly", "approximately", "about", "around", "roughly", "nearly", "almost", "likely",
         "possibly", "probably", "perhaps", "apparently", "estimated", "potentially", "seemingly", "supposedly"}
QUANT = {"all", "some", "most", "many", "few", "several", "only", "every", "each", "any", "both", "always", "often",
         "sometimes", "rarely", "usually"}
QUALIFIERS = NEGATION | MODAL | HEDGE | QUANT
PRONOUNS = {"he", "she", "it", "they", "him", "her", "them", "his", "its", "their", "hers", "theirs",
            "this", "that", "these", "those"}
NUM_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
MONTHS = {"january", "february", "march", "april", "may_month", "june", "july", "august", "september", "october",
          "november", "december"}
_NUM = re.compile(r"\d+(?:[.,:]\d+)*")
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "NUM"}


def numbers(text: str) -> set[str]:
    out = {m.group(0).replace(",", "") for m in _NUM.finditer(text)}
    for w in re.findall(r"[A-Za-z]+", text.lower()):
        if w in NUM_WORDS:
            out.add(NUM_WORDS[w])
        elif w in MONTHS:
            out.add(w)
    return out


def qualifiers(doc) -> set[str]:
    return {t.lower_ for t in doc if t.lower_ in QUALIFIERS}


def lexical(doc) -> set[str]:
    out = set()
    for t in doc:
        if t.dep_ == "neg":
            out.add("NEG")
        elif t.pos_ in CONTENT_POS and not t.is_stop and not t.is_punct:
            out.add(t.lemma_.lower())
    return out


def unresolved_reference(doc) -> int:
    return int(any(t.lower_ in PRONOUNS and t.pos_ == "PRON" and t.dep_ != "expl" for t in doc))


def sentence_quality(nlp, sentence: str, claims: Sequence[str], faith: Sequence[Sequence[float]] | None,
                     cov: Sequence[float] | None, count: Callable[[str], int]) -> dict:
    """faith: per-claim (P_E,P_N,P_X) of P_i ⊨ a_ij ; cov: (P_E,P_N,P_X) of concat(A_i) ⊨ s_i."""
    if not claims:
        return {k: float("nan") for k in ("phi_min", "phix_max", "kappa", "kappax", "clex", "cnum", "mu", "omega", "rholen")}
    sdoc = nlp(sentence)
    cdocs = [nlp(c) for c in claims]
    lex_s = lexical(sdoc)
    lex_a = set().union(*(lexical(d) for d in cdocs))
    num_s, num_a = numbers(sentence), set().union(*(numbers(c) for c in claims))
    q_s, q_a = qualifiers(sdoc), set().union(*(qualifiers(d) for d in cdocs))
    return {
        "phi_min": float(min(f[0] for f in faith)),
        "phix_max": float(max(f[2] for f in faith)),
        "kappa": float(cov[0]),
        "kappax": float(cov[2]),
        "clex": len(lex_s & lex_a) / max(1, len(lex_s)),
        "cnum": (len(num_s & num_a) / len(num_s)) if num_s else 1.0,
        "mu": float(bool(q_s ^ q_a)),
        "omega": float(max(unresolved_reference(d) for d in cdocs)),
        "rholen": float(min(5.0, sum(count(c) for c in claims) / max(1, count(sentence)))),
    }


def coverage_premise(claims: Sequence[str]) -> str:
    """Concatenate claims as separate sentences (duplicates already removed upstream)."""
    return " ".join(c.strip() if c.strip().endswith((".", "!", "?")) else c.strip() + "." for c in claims)


def permitted_context(sentences: Sequence[str], i: int, question: str | None) -> str:
    """Eq. 4: [Q] ⊕ s_{i-1} ⊕ s_i."""
    parts = ([question.strip()] if question else []) + ([sentences[i - 1].strip()] if i > 0 else []) + [sentences[i].strip()]
    return " ".join(parts)

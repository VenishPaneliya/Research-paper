"""Deterministic context linearization (Stage 4, evidence_processing_architecture.md §2).

Rules for D2T (Yelp) values:
  True -> "yes", False -> "no", None -> "not provided"  (NEVER "no": an unknown attribute must not
  become a negative factual assertion). String literals "True"/"False"/"None" are treated identically.
  Nested dicts (or strings that parse as dict literals) are flattened as "Key (subkey): value".
  Everything else is kept verbatim (hours are NOT normalised).
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

VERSION = "lin_d2t_v1"
_WS = re.compile(r"\s+")


def _scalar(v: Any) -> str:
    if v is None:
        return "not provided"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, str):
        s = v.strip()
        if s in ("True", "False", "None"):
            return {"True": "yes", "False": "no", "None": "not provided"}[s]
        # Yelp stores some values as python-repr strings such as "u'free'" or "'no'"
        m = re.fullmatch(r"u?'(.*)'", s)
        if m:
            s = m.group(1)
        return _WS.sub(" ", s)
    if isinstance(v, float) and v.is_integer():
        return str(v)
    return str(v)


def _maybe_dict(v: Any) -> dict | None:
    if isinstance(v, dict):
        return v
    if isinstance(v, str) and v.strip().startswith("{"):
        try:
            parsed = ast.literal_eval(v.strip())
            return parsed if isinstance(parsed, dict) else None
        except (ValueError, SyntaxError):
            return None
    return None


def linearize_d2t(info: dict) -> str:
    lines: list[str] = []
    lines.append(f"Business name: {_scalar(info.get('name'))}.")
    lines.append(f"Address: {_scalar(info.get('address'))}, {_scalar(info.get('city'))}, {_scalar(info.get('state'))}.")
    lines.append(f"Categories: {_scalar(info.get('categories'))}.")
    lines.append(f"Overall rating: {_scalar(info.get('business_stars'))} stars.")
    hours = info.get("hours")
    if isinstance(hours, dict) and hours:
        lines.append("Opening hours: " + "; ".join(f"{k}: {_scalar(v)}" for k, v in hours.items()) + ".")
    else:
        lines.append(f"Opening hours: {_scalar(hours)}.")
    attrs = info.get("attributes")
    if isinstance(attrs, dict) and attrs:
        parts = []
        for k, v in attrs.items():
            sub = _maybe_dict(v)
            if sub is not None:
                if not sub:
                    parts.append(f"{k}: not provided")
                parts.extend(f"{k} ({sk}): {_scalar(sv)}" for sk, sv in sub.items())
            else:
                parts.append(f"{k}: {_scalar(v)}")
        lines.append("Attributes: " + "; ".join(parts) + ".")
    else:
        lines.append(f"Attributes: {_scalar(attrs)}.")
    for j, rv in enumerate(info.get("review_info") or [], start=1):
        lines.append(f"Review {j} ({_scalar(rv.get('review_stars'))} stars, {_scalar(rv.get('review_date'))}): "
                     f"{_scalar(rv.get('review_text'))}")
    known = {"name", "address", "city", "state", "categories", "hours", "attributes", "business_stars", "review_info"}
    for k in info:  # never drop unknown fields silently
        if k not in known:
            lines.append(f"{k}: {_scalar(info[k]) if not isinstance(info[k], (dict, list)) else json.dumps(info[k], ensure_ascii=False)}")
    return "\n".join(lines)


def linearize(source_info: Any, task: str) -> tuple[str, str | None]:
    """Return (context_text, question). The QA question is NOT evidence."""
    if task == "Summary":
        return str(source_info), None
    if task == "QA":
        return str(source_info["passages"]), str(source_info["question"])
    if task == "Data2txt":
        return linearize_d2t(source_info), None
    raise ValueError(f"unknown task {task!r}")


def scalar_values(obj: Any) -> list[str]:
    """All scalar leaves (as rendered strings) -- used by the preservation invariant test."""
    out: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            sub = _maybe_dict(v)
            out.extend(scalar_values(sub if sub is not None else v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(scalar_values(v))
    else:
        out.append(_scalar(obj))
    return out

"""Annotation infrastructure (annotation_protocol.md; Stage 4 change: pilot drawn from DEV).

Lightweight, file-based: one CSV row per (sentence, claim) to annotate in Excel / LibreOffice, plus a
self-contained HTML viewer per item showing the context with the target sentence highlighted.
Phase-1 files never contain model verification outputs (blinding). Phase-2 files are produced separately.
No annotation is generated automatically; every label column starts EMPTY.
"""
from __future__ import annotations

import html
import json
import random
from pathlib import Path

import pandas as pd

SENT_LABELS = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT", "NON_VERIFIABLE", "MIXED"]
CLAIM_LABELS = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT", "NON_VERIFIABLE"]
CLAIM_ACTIONS = ["keep", "edit", "delete"]
DECOMP_CODES = ["D1_omission", "D2_hallucinated_claim", "D3_decontextualization", "D4_scope_modality_loss",
                "D5_non_atomic", "D6_over_splitting_compositional", "D7_verifiability_misclassified"]
CAUSES = [f"T{i}" for i in range(1, 14)]


def _viewer_html(item_id: str, context: str, response: str, s0: int, s1: int, question: str | None,
                 ctx_sentences: list[str] | None = None) -> str:
    resp = html.escape(response[:s0]) + "<mark>" + html.escape(response[s0:s1]) + "</mark>" + html.escape(response[s1:])
    if ctx_sentences:  # numbered context sentences = the IDs to use in evidence_sentence_ids
        ctx = "<br>".join(f"<b>[{k}]</b> {html.escape(s)}" for k, s in enumerate(ctx_sentences, start=1))
    else:
        ctx = html.escape(context).replace("\n", "<br>")
    q = f"<h3>Question</h3><p>{html.escape(question)}</p>" if question else ""
    return (f"<!doctype html><meta charset='utf-8'><title>{item_id}</title>"
            "<style>body{font-family:sans-serif;max-width:60em;margin:2em auto;line-height:1.5}"
            "mark{background:#ffe066}.ctx{background:#f4f4f4;padding:1em;white-space:normal}</style>"
            f"<h2>Item {item_id}</h2>{q}<h3>Response (target sentence highlighted)</h3><p>{resp}</p>"
            f"<h3>Supporting context (sentence IDs in [brackets] in the CSV)</h3><div class='ctx'>{ctx}</div>")


def export_phase1(units, out_dir: str | Path, annotator_ids=("A1",), seed: int = 0, sentences_per_response: int = 2,
                  enriched_ids: dict | None = None, sentinels: list | None = None, split_context=None) -> pd.DataFrame:
    """units: pipeline.Unit with claims. enriched_ids: response_id -> preferred enriched sentence index.
    Writes items.csv (one row per claim, plus an empty 'added claim' row per sentence), viewers/*.html, and
    a blank copy per annotator. Returns the item table."""
    out = Path(out_dir)
    (out / "viewers").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for u in units:
        if not u.sentences:
            continue
        idx = list(range(len(u.sentences)))
        chosen = [rng.choice(idx)]
        e = (enriched_ids or {}).get(u.response_id)
        if e is not None and e not in chosen and sentences_per_response > 1:
            chosen.append(e)
        for stratum, i in zip(["random", "enriched"], chosen):
            s = u.sentences[i]
            item_id = f"{u.response_id}_s{i}"
            (out / "viewers" / f"{item_id}.html").write_text(
                _viewer_html(item_id, u.context, u.response, s.start, s.end, u.question,
                             split_context(u.context) if split_context else None), encoding="utf-8")
            claims = u.claims[i] if u.claims else []
            base = {"item_id": item_id, "response_id": u.response_id, "sent_idx": i, "task": u.task,
                    "stratum_hidden": stratum, "sentence": s.text, "sentence_label": "", "sentence_ambiguous": "",
                    "decomp_codes": "", "notes": ""}
            for j, c in enumerate(claims):
                rows.append({**base, "claim_idx": j, "model_claim": c, "claim_action": "", "corrected_claim": "",
                             "claim_label": "", "claim_ambiguous": "", "evidence_sentence_ids": "", "multi_hop": ""})
            rows.append({**base, "claim_idx": "ADD", "model_claim": "(add a missing claim here if needed)",
                         "claim_action": "", "corrected_claim": "", "claim_label": "", "claim_ambiguous": "",
                         "evidence_sentence_ids": "", "multi_hop": ""})
    df = pd.DataFrame(rows)
    # randomise presentation order across items (interleave strata/tasks); keep claims of an item together
    order = df.item_id.drop_duplicates().tolist()
    rng.shuffle(order)
    df["order"] = df.item_id.map({k: n for n, k in enumerate(order)})
    df = df.sort_values(["order", "claim_idx"], key=lambda s: s.astype(str)).drop(columns="order")
    blind = df.drop(columns=["stratum_hidden"])
    for a in annotator_ids:
        blind.to_csv(out / f"phase1_{a}.csv", index=False, encoding="utf-8-sig")
    df.to_csv(out / "phase1_key_DO_NOT_SHARE.csv", index=False, encoding="utf-8-sig")
    (out / "label_schema.json").write_text(json.dumps({
        "sentence_label": SENT_LABELS, "claim_label": CLAIM_LABELS, "claim_action": CLAIM_ACTIONS,
        "decomp_codes (semicolon-separated)": DECOMP_CODES, "ambiguous": ["yes", "no"],
        "evidence_sentence_ids": "comma-separated context sentence IDs, e.g. 3,7", "multi_hop": ["yes", "no"],
        "disagreement_cause (phase 2 only)": CAUSES}, indent=2), encoding="utf-8")
    return df


def validate_annotations(path: str | Path) -> list[str]:
    """Return a list of problems in a filled annotation CSV (empty list = valid)."""
    df = pd.read_csv(path, dtype=str).fillna("")
    problems = []
    for _, r in df.iterrows():
        if r.sentence_label and r.sentence_label not in SENT_LABELS:
            problems.append(f"{r.item_id}: bad sentence_label {r.sentence_label!r}")
        if r.claim_label and r.claim_label not in CLAIM_LABELS:
            problems.append(f"{r.item_id}/{r.claim_idx}: bad claim_label {r.claim_label!r}")
        if r.claim_action and r.claim_action not in CLAIM_ACTIONS:
            problems.append(f"{r.item_id}/{r.claim_idx}: bad claim_action {r.claim_action!r}")
        for code in filter(None, (c.strip() for c in r.decomp_codes.split(";"))):
            if code not in DECOMP_CODES:
                problems.append(f"{r.item_id}: bad decomp code {code!r}")
    return problems


def krippendorff_alpha_nominal(a: list, b: list) -> float:
    """Two-coder nominal Krippendorff's alpha (pairs with a missing value are skipped)."""
    pairs = [(x, y) for x, y in zip(a, b) if x not in ("", None) and y not in ("", None)]
    if not pairs:
        return float("nan")
    vals = [v for p in pairs for v in p]
    n = len(vals)
    from collections import Counter

    cnt = Counter(vals)
    do = sum(x != y for x, y in pairs) * 2 / n
    de = (n * n - sum(c * c for c in cnt.values())) / (n * (n - 1))
    return 1.0 - do / de if de > 0 else 1.0


def write_xlsx(csv_path: str | Path, xlsx_path: str | Path, instructions: list[str], examples: list[dict]) -> None:
    """Spreadsheet interface: dropdown validation on every categorical column + Instructions + Examples sheets."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    wb = Workbook()
    ws = wb.active
    ws.title = "Annotate"
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    head = Font(bold=True, color="FFFFFF")
    for c in ws[1]:
        c.font, c.fill = head, PatternFill("solid", fgColor="305496")
    editable = {"sentence_label", "sentence_ambiguous", "decomp_codes", "claim_action", "corrected_claim", "claim_label",
                "claim_ambiguous", "evidence_sentence_ids", "multi_hop", "notes"}
    yellow = PatternFill("solid", fgColor="FFF2CC")
    widths = {"sentence": 60, "model_claim": 55, "corrected_claim": 45, "notes": 30, "decomp_codes": 30}
    cols = {name: i + 1 for i, name in enumerate(df.columns)}
    for name, j in cols.items():
        letter = ws.cell(1, j).column_letter
        ws.column_dimensions[letter].width = widths.get(name, 16)
        for r in range(2, len(df) + 2):
            cell = ws.cell(r, j)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if name in editable:
                cell.fill = yellow
    lists = {"sentence_label": SENT_LABELS, "claim_label": CLAIM_LABELS, "claim_action": CLAIM_ACTIONS,
             "sentence_ambiguous": ["yes", "no"], "claim_ambiguous": ["yes", "no"], "multi_hop": ["yes", "no"]}
    for name, vals in lists.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Invalid value", error="Choose a value from the list.")
        ws.add_data_validation(dv)
        letter = ws.cell(1, cols[name]).column_letter
        dv.add(f"{letter}2:{letter}{len(df) + 1}")
    ws.freeze_panes = "A2"
    wi = wb.create_sheet("Instructions")
    for line in instructions:
        wi.append([line])
    wi.column_dimensions["A"].width = 140
    we = wb.create_sheet("Examples")
    we.append(list(examples[0].keys()))
    for e in examples:
        we.append(list(e.values()))
    for c in we[1]:
        c.font = Font(bold=True)
    for letter in "ABCDEFG":
        we.column_dimensions[letter].width = 45
    wc = wb.create_sheet("Codes")
    wc.append(["decomp_codes (type one or more, separated by ;)"])
    for code in DECOMP_CODES:
        wc.append([code])
    wb.save(xlsx_path)


def read_xlsx_to_csv(xlsx_path: str | Path, csv_path: str | Path) -> None:
    df = pd.read_excel(xlsx_path, sheet_name="Annotate", dtype=str).fillna("")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

"""Export / validate / score the DEV annotation pilot (no annotations are generated here).

  python scripts/export_annotation_pilot.py --name devpilot            # write phase-1 files (A1, A2)
  python scripts/export_annotation_pilot.py --validate <filled.csv>     # check a filled file
  python scripts/export_annotation_pilot.py --repeat 0.2                # 1H protocol: 20% re-annotation file
  python scripts/export_annotation_pilot.py --g3 <filled.csv>           # compute G3 from HUMAN labels only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

from hallucination_mg.annotation.export import export_phase1, read_xlsx_to_csv, validate_annotations, write_xlsx  # noqa: E402
from hallucination_mg.config import PROJECT_ROOT, load_config  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402

OUT = PROJECT_ROOT / "data" / "annotations" / "pilot_dev"

INSTRUCTIONS = [
    "HOW TO ANNOTATE (full guide: docs/annotation_instructions.md)",
    "1. For each item_id, open viewers/<item_id>.html in a browser. The target sentence is highlighted; context sentences are numbered [1], [2], ...",
    "2. Fill ONLY the yellow columns. Use the dropdowns. Model claims are in column model_claim.",
    "3. sentence_label (first row of each item): SUPPORTED / CONTRADICTED / INSUFFICIENT / NON_VERIFIABLE / MIXED.",
    "4. For each model claim: claim_action keep/edit/delete; if edit, write the fixed claim in corrected_claim.",
    "5. Row 'ADD': if the sentence states a fact that no claim covers, write that fact in corrected_claim (action: edit).",
    "6. claim_label for every kept/edited/added claim. CONTRADICTED = context says the opposite or a different value; "
    "INSUFFICIENT = context is silent (even if true in the real world).",
    "7. decomp_codes (first row of the item): judged on the ORIGINAL model claims; type codes separated by ';' (see sheet Codes).",
    "8. evidence_sentence_ids: context sentence numbers, e.g. 3 or 3,7. multi_hop = yes if you needed 2+ sentences together.",
    "9. Unsure? Choose the most plausible reading and set *_ambiguous = yes. Never leave a label blank on purpose.",
    "10. Do NOT open phase1_key_DO_NOT_SHARE.csv. Max 2 hours per session. Save as .xlsx.",
]
EXAMPLES = [  # INVENTED illustration (not dataset items)
    {"situation": "Context [1]: 'The bakery operates 14 stores.' Sentence: 'It now runs 41 stores and employs 300 people.' "
                  "Model claim: 'The bakery runs 41 stores.'",
     "CORRECT annotation": "claim_action=keep; claim_label=CONTRADICTED; evidence_sentence_ids=1; sentence_label=MIXED or "
                           "CONTRADICTED (300 people: INSUFFICIENT if not in context -> MIXED)",
     "INCORRECT annotation": "claim_label=INSUFFICIENT (wrong: the context gives a DIFFERENT number, so it is CONTRADICTED)"},
    {"situation": "Sentence: 'The company may open a store in Lisbon.' Model claim: 'The company will open a store in Lisbon.'",
     "CORRECT annotation": "claim_action=edit; corrected_claim='The company may open a store in Lisbon.'; "
                           "decomp_codes=D4_scope_modality_loss; then label the CORRECTED claim",
     "INCORRECT annotation": "keep the claim and label it CONTRADICTED (wrong: the error was made by the claim splitter, "
                             "not by the response)"},
    {"situation": "Sentence: 'Founded in Leeds in 2011 by former banker Maria Costa, it runs 14 stores.' Claims cover Leeds, "
                  "2011, Maria Costa, 14 stores -- but not 'former banker'.",
     "CORRECT annotation": "ADD row: corrected_claim='Maria Costa was a banker before founding the bakery.'; "
                           "decomp_codes=D1_omission; label that claim (e.g. CONTRADICTED if context says pastry chef)",
     "INCORRECT annotation": "only label the 4 model claims SUPPORTED and sentence SUPPORTED (wrong: the omitted part is "
                             "exactly where the error is)"},
    {"situation": "Sentence: 'Here is a summary of the article:'",
     "CORRECT annotation": "sentence_label=NON_VERIFIABLE; delete any model claims; no evidence",
     "INCORRECT annotation": "sentence_label=INSUFFICIENT (wrong: it is not a factual statement at all)"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="devpilot")
    ap.add_argument("--validate")
    ap.add_argument("--repeat", type=float)
    ap.add_argument("--g3")
    a = ap.parse_args()
    if a.validate:
        if a.validate.endswith(".xlsx"):
            csv = str(Path(a.validate).with_suffix(".csv"))
            read_xlsx_to_csv(a.validate, csv)
            a.validate = csv
        probs = validate_annotations(a.validate)
        print("VALID" if not probs else "\n".join(probs))
        return
    if a.repeat:
        key = pd.read_csv(OUT / "phase1_key_DO_NOT_SHARE.csv", dtype=str)
        items = key.item_id.drop_duplicates().sample(frac=a.repeat, random_state=99)
        rep = key[key.item_id.isin(items)].drop(columns=["stratum_hidden"])
        for c in ("sentence_label", "sentence_ambiguous", "decomp_codes", "claim_action", "corrected_claim", "claim_label",
                  "claim_ambiguous", "evidence_sentence_ids", "multi_hop", "notes"):
            rep[c] = ""
        rep.to_csv(OUT / "phase1_A1_repeat.csv", index=False, encoding="utf-8-sig")
        print("wrote", len(items), "items")
        return
    if a.g3:
        if a.g3.endswith(".xlsx"):
            csv = str(Path(a.g3).with_suffix(".csv"))
            read_xlsx_to_csv(a.g3, csv)
            a.g3 = csv
        df = pd.read_csv(a.g3, dtype=str).fillna("")
        if validate_annotations(a.g3):
            raise SystemExit("file has invalid values; run --validate first")
        first = df.drop_duplicates("item_id")
        if (first.sentence_label == "").any():
            raise SystemExit("incomplete: some items have no sentence_label (annotation not finished)")
        has_err = first.decomp_codes.str.contains(r"D[1-5]_", regex=True)
        res = {"gate": "G3 (human part)", "n_sentences": int(len(first)), "share_with_D1_D5": float(has_err.mean()),
               "threshold": 0.5, "pass_human_part": bool(has_err.mean() <= 0.5),
               "by_code": {c: int(first.decomp_codes.str.contains(c).sum()) for c in
                           ["D1_", "D2_", "D3_", "D4_", "D5_", "D6_", "D7_"]}}
        atomic_write_json(PROJECT_ROOT / "outputs" / "gates" / "G3_human.json", res)
        print(json.dumps(res, indent=1))
        return
    from run_pilot import load_units

    cfg = load_config()
    units, seg, _ = load_units(a.name, cfg)
    # enriched sentence = the sentence with the largest |d_e| (frozen V1 features), excluding the random pick later
    sent = pd.read_parquet(Path(cfg["paths"]["store_root"]) / "cache" / "features" / f"pilot_{a.name}" / "per_sentence_v1.parquet")
    sent["absd"] = sent.d_e_abs
    enriched = (sent[sent.k0 == 0].sort_values("absd", ascending=False).drop_duplicates("response_id")
                .set_index("response_id").sent_idx.astype(int).to_dict())
    df = export_phase1(units, OUT, annotator_ids=("A1", "A2"), seed=20261220, enriched_ids=enriched,
                       split_context=lambda ctx: [ctx[s.start:s.end] for s in seg.split(ctx)])
    for ann in ("A1", "A2"):
        write_xlsx(OUT / f"phase1_{ann}.csv", OUT / f"phase1_{ann}.xlsx", INSTRUCTIONS, EXAMPLES)
    print(f"exported {df.item_id.nunique()} sentences / {len(df)} rows to {OUT}")


if __name__ == "__main__":
    main()

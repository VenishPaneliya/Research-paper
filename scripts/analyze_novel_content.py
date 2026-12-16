"""Investigate the `novel_content` heuristic (status flag only). Re-checks flagged claims with spaCy LEMMAS
(read-only: cached statuses are NOT rewritten, to preserve truthful provenance) and verifies that the flag
cannot influence features or labels. Writes outputs/pilots/novel_content_analysis.json."""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spacy  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_config  # noqa: E402
from hallucination_mg.decompose import prompt as P  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402
from run_pilot import load_units  # noqa: E402


def lemmas(doc):
    return {t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop} | {t.text for t in doc if t.like_num}


def main(names):
    cfg = load_config()
    nlp = spacy.load("en_core_web_sm", exclude=["ner"])
    total = flagged = still = 0
    residual_tokens = collections.Counter()
    examples = []
    for n in names:
        units, _, _ = load_units(n, cfg)
        for u in units:
            texts = [s.text for s in u.sentences]
            for i, rec in enumerate(u.claim_recs):
                window = P.build_snippet(texts, i).replace("<SOS>", " ").replace("<EOS>", " ")
                allowed = lemmas(nlp(window + " " + (u.question or "")))
                for c in rec["claims"]:
                    if c["status"] in ("valid", "novel_content", "too_long", "copy_of_sentence"):
                        total += 1
                    if c["status"] != "novel_content":
                        continue
                    flagged += 1
                    extra = sorted(lemmas(nlp(c["text"])) - allowed)
                    if extra:
                        still += 1
                        residual_tokens.update(extra)
                        if len(examples) < 15:
                            examples.append({"sentence": texts[i], "claim": c["text"], "novel_lemmas": extra})
    # static check: the status never enters features/labels
    src = PROJECT_ROOT / "src" / "hallucination_mg"
    uses = [str(p.relative_to(PROJECT_ROOT)) for p in src.rglob("*.py")
            if "novel_content" in p.read_text(encoding="utf-8") and p.name not in ("validate.py", "extractor.py")]
    out = {"pilots": names, "usable_claims": total, "flagged_novel_content": flagged,
           "flag_rate": flagged / max(1, total), "still_novel_after_lemma_check": still,
           "lemma_check_rate": still / max(1, total), "false_positive_share_of_flags(lexical/inflectional)": 1 - still / max(1, flagged),
           "top_residual_lemmas": residual_tokens.most_common(25), "residual_examples": examples,
           "files_other_than_validate/extractor_mentioning_novel_content": uses,
           "influences_features_or_labels": bool(uses),
           "note": "Residual 'novel' lemmas are NOT evidence of invented facts (paraphrase, world-knowledge words, "
                   "resolved references from outside the window). Invention is measured only by human code D2."}
    atomic_write_json(PROJECT_ROOT / "outputs" / "pilots" / "novel_content_analysis.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "residual_examples"}, indent=1))
    for e in examples[:8]:
        print("S:", e["sentence"][:120], "\n C:", e["claim"][:120], "\n N:", e["novel_lemmas"])


if __name__ == "__main__":
    main(sys.argv[1:] or ["devpilot", "fitpilot"])

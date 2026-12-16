# Dataset Feasibility Analysis

**Stage 2 deliverable, 2026-12-16.** Full evidence, field lists and per-dataset notes are in [notes/stage2_dataset_verification.md](notes/stage2_dataset_verification.md).

**Provenance tags:**
- **[computed]**: counted directly from the official raw files.
- **[paper]**, **[repo]**, **[card]**: stated in the paper, the repository or the dataset card.
- **unverified**: not confirmed.

## 1. Summary: can we get supervision at each level?

| Level | Human labels with supporting context? | Realistic source |
|---|---|---|
| **Response** | **Yes** | RAGTruth: human, a response counts as hallucinated if it has any span. Also FaithBench, REVEAL (answer-level) and HaluBench (mixed). |
| **Sentence** | **Yes, two routes**: (a) projected deterministically from human RAGTruth spans; (b) human sentence labels in TofuEval, FRANK and ANAH | (a) depends on the sentence splitter; (b) these are summarization or knowledge-QA, not RAG |
| **Atomic claim** | **Only in small or non-grounded sets** | Factcheck-Bench: human, but **no supplied context** and only 94 responses. LLM-AggreFact's FactCheck-GPT subset: atomic claims. EnokiQA: **automatic** labels. **A new human-annotated subset is required.** |

**Conclusion.** Response and sentence supervision can realistically be obtained at scale (RAGTruth train has 15,090 responses). **Claim-level gold labels cannot be obtained at scale.** Claim-level verdicts will therefore be used as *features* from frozen verifiers. They are *evaluated* on a small human-annotated subset ([claim_annotation_strategy.md](claim_annotation_strategy.md)) and never used as training targets. This fits the research question: the claim level is an evidence channel, and its correctness is a diagnostic question.

## 2. Primary dataset: RAGTruth

- **Citation:** Niu et al., ACL 2024 (2024.acl-long.585). github.com/ParticleMedia/RAGTruth. **License: MIT** [repo]. Underlying sources (MS MARCO, Yelp, CNN/DM) carry their own terms; check them before redistributing derived data (unverified).
- **Structure:**
  - `response.jsonl`: 17,790 rows [computed]. Fields: `id, source_id, model, temperature, labels, split, quality, response`.
  - `source_info.jsonl`: 2,965 rows. Fields: `source_id, task_type, source, source_info, prompt`.
  - Span offsets are exact for all 14,289 spans [computed].
- **Context:** yes. MS MARCO passages (QA, 3 per question), Yelp structured data plus reviews (Data2txt), CNN/DM and recent news (Summary).
- **Generators:** GPT-3.5-turbo-0613, GPT-4-0613, Llama-2-7B/13B/70B-chat and Mistral-7B-Instruct, balanced across splits [computed].
- **Annotation:** human professional annotators, 2 per response, adjudicated. Agreement 91.8% at response level and 78.8% at span level [paper]. Four span types: Evident Conflict, Subtle Conflict, Evident Baseless, Subtle Baseless. These map to our formal labels as Conflict → $\mathsf X$ and Baseless → $\mathsf N$.

| Split | Source items | Responses | Hallucinated responses (any span) |
|---|---|---|---|
| Train | 2,515 | 15,090 | 6,721 (44.5%) |
| Test | 450 (150 per task) | 2,700 | 943 (34.9%) |

[computed; totals match the paper]

Hallucination rates differ sharply by task (e.g., test Data2txt 579/900 vs QA 160/900), so **per-task reporting is mandatory**.

**Issues to handle (all verified):**
1. **Label convention.** Excluding `implicit_true` spans changes hallucinated responses to 6,116 (train) and 894 (test). **Primary convention:** all spans, as in the paper. **Sensitivity analysis:** `implicit_true` excluded.
2. **Sentence projection.** 990 of 14,289 spans (6.9%) cross a sentence boundary under a naive splitter [computed]. Pin the splitter (library and version), use an any-overlap rule, and release the projected labels. Data2txt has list-like outputs, so check the splitter there.
3. **Under-labelling.** RT4CHART's re-annotation reports **1.68× more hallucination cases** [paper]. RAGTruth++ (408 re-annotated responses) reports 865 spans vs 86 originally [card]. The original test labels probably miss hallucinations. Mitigations:
   - Also evaluate on RAGTruth++ once its licence is checked (none is stated on the card).
   - Our annotated subset re-checks response labels.
   - Report false positives with this caveat.
   - RAGTruth-Enhance is **not confirmed released**; use it only if it becomes available.
4. **Six responses per source item.** Any internal train/calibration split must be made **by `source_id`**. The official test split is source-disjoint, with 450 separate items.
5. **PARALLAX** (arXiv 2605.17028, preprint) reports near-chance results on RAGTruth for activation-based detectors (all 22 methods within 0.43–0.57 according to its text; its Table 2 is internally inconsistent). The paper calls live-generation corpora such as RAGTruth the *more* trustworthy benchmarks. **Implication:** keep RAGTruth as primary, but add PARALLAX-style artefact baselines (TF-IDF similarity between context and response, response length, generator identity) to show that gains are not surface artefacts.

**Suitability:** best available. It has a real train split, human context-grounded labels and multiple generators and tasks. Sentence labels are derivable; claim labels are not available.

## 3. External and auxiliary datasets

| Dataset | Source / status | Size (verified) | Context | Label granularity, provenance | License | Role in our study |
|---|---|---|---|---|---|---|
| **LLM-AggreFact** | Tang et al., EMNLP 2024; HF `lytang/LLM-AggreFact` | dev 30,420 / test 29,320 [card]; 11 subsets | Yes (document per claim) | Claim = **single sentence** in all subsets except FactCheck-GPT (atomic); labels inherited from human source sets; **no response level** | **CC BY-ND 4.0, gated, evaluation only** (no training) [card] | **External sentence-level evaluation only.** Exclude the RAGTruth-derived subset from any claim of external generalization. The RAGTruth subset size (dev 15,340 / test 16,371) is derived by subtraction and unverified. |
| **Factcheck-Bench** | Wang et al., Findings EMNLP 2024 | 94 responses / 311 sentences / 678 claims [computed]. The file differs from the paper (68 vs 61 false responses; 47 vs 30 undetermined claims). | **No supplied context** (Google evidence snippets) | **Human, all three levels** | Apache-2.0 (repo; data licence not separately stated) | **Three-level sanity check only**, using concatenated evidence snippets as a pseudo-context. Exploratory; reported separately. |
| **FaithBench** | arXiv 2410.13210 (venue unverified) | 660 summaries (66 passages × 10 LLMs) [paper] | Yes | Human spans; α = 0.58–0.748 [paper] | Licence file present, type unverified | **External response- and projected sentence-level test** (hard, selected where detectors disagree) |
| **TofuEval** | Tang et al., NAACL 2024 | about 1.8K summaries, about 5K sentences [repo] | Yes (documents must be exported from MediaSum and MeetingBank) | **Human sentence-level** labels plus error type | MIT-0 | External sentence-level test (dialogue summarization). Also inside LLM-AggreFact, so count it once. |
| **FRANK** | Pagnoni et al., NAACL 2021 | valid 671 / test 1,575 summaries [repo] | Yes | Human sentence-level error typology | MIT | Optional external sentence-level test; older, pre-LLM summarizers |
| **ANAH** | ACL 2024; HF `opencompass/anah` | about 4.3k responses, about 12k sentences [card/paper] | Reference documents (retrieved after generation) | Human-in-the-loop sentence labels (contradictory / unverifiable / none) | Apache-2.0 | Optional external sentence-level test. Enoki's Table 9 uses it, which allows direct comparison. |
| **EnokiQA** | Enoki, arXiv 2609.00581; HF `s-nlp/EnokiQA` | dev 1,995 / test 1,995 labelled; 19,594 unlabelled [card] | Yes (Wikipedia article) | **Automatic** claim and span labels (GPT-OSS-120B + NLI); 100-example human check | CC BY-SA 4.0 | **Silver** claim-level evaluation only. Never treated as gold. |
| **HaluEval** | Li et al., EMNLP 2023 | 35K | Yes (QA knowledge, summarization documents) | **Synthetic** paired right/hallucinated; response level only | MIT | **Excluded from headline results.** The forced 50/50 pairing invites style and length shortcuts. At most an artefact sanity check. |
| **HaluBench** | Lynx, arXiv 2407.08488 | about 14.9k, test only [card] | Yes | Mixed; GPT-4o perturbations | CC BY-NC 2.0 | **Excluded.** Contains 900 RAGTruth **test** QA examples (leakage). |
| **ExpertQA, ClaimVerify, REVEAL, WiCE** | Various | — | URL/passage evidence | Claim or statement level | Various (REVEAL is eval-only) | Already inside LLM-AggreFact; **do not double count** |
| **FELM, Mu-SHROOM** | — | — | **No context** | — | — | **Out of scope** (not context-grounded) |

## 4. Overlap and leakage checklist (must pass before Stage 6)

1. LLM-AggreFact's RAGTruth subset overlaps RAGTruth train **and** test.
2. HaluBench overlaps RAGTruth test (900 QA examples).
3. LLM-AggreFact's FactCheck-GPT subset overlaps Factcheck-Bench.
4. LLM-AggreFact's TofuEval, WiCE, REVEAL, ClaimVerify and ExpertQA subsets overlap the standalone releases.
5. FaithBench overlaps FRANK and XSum sources.
6. **Frozen verifiers' training data:**
   - AlignScore's training data predates RAGTruth, which is plausible but must be verified on the model card.
   - MiniCheck: ANLI plus synthetic data; verify the variant.
   - LettuceDetect is trained **on RAGTruth train**. That is acceptable for testing on RAGTruth test, but must be disclosed, and it makes it a "reference system", not an isolated backbone.
   - HHEM: unknown.
   - Record each verifier's training data before use. Unverified for all here.
7. Deduplicate exact and normalized (context, response) pairs across all evaluation sets, plus MinHash near-duplicate checks.

## 5. Recommendation

| Role | Dataset |
|---|---|
| **Fusion-head training** | RAGTruth train, split **by `source_id`** into train (about 85%) and calibration (about 15%). Response labels are human; sentence labels are projected. Learning-curve subsets (10/25/50/100%) feed H2. |
| **Primary test** | RAGTruth test (2,700), reported per task and per generator |
| **Label-noise check** | RAGTruth++ (408), after the licence is checked |
| **Claim-level and disagreement diagnosis** | **New human-annotated subset of RAGTruth test** (about 300 responses; [claim_annotation_strategy.md](claim_annotation_strategy.md)) |
| **External, without retraining** | FaithBench (response and projected sentence), TofuEval (sentence), ANAH (sentence), LLM-AggreFact minus the RAGTruth subset (sentence/claim, evaluation only) |
| **Three-level sanity check** | Factcheck-Bench (exploratory; pseudo-context) |
| **Silver only** | EnokiQA |
| **Excluded** | HaluEval and HaluBench as headline sets; FELM and Mu-SHROOM |

**Not invented, and not available:** human claim-level labels on RAGTruth. Our annotation must create them, and they will be labelled as new human annotations, with provenance tiers kept separate.

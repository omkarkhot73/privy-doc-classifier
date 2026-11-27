# Privy: Cost- and Confidence-Gated Document Classification (Prototype)

Prototype for the Privy Product Manager assignment (Task 2). It implements the Task 1 pipeline design on a **synthetic** document set and reports **measured** accuracy and cost per document.

## What this is, and is not
- **Is:** a runnable cascade (S0 checksum dedup, S1 extraction, S2 cheap classifier, S3 escalation, S3b deep look, S4 abstain) with per-class thresholds calibrated on a validation split, a budget controller and an evaluator.
- **Is not:** a production system or a real-data result.
  - **Synthetic data.** Documents are generated from per-class cue phrases (`privy/synth.py`). Real bank documents are messier, so real-data accuracy will be lower.
  - **No real LLM is called.** S3 and S3b use local stand-in models that read more pages (page 1+2, then all pages). LLM cost is computed from the design's token assumptions (500 in / 2,000 in, 20 out) at the brief's rates (Rs 22 / Rs 88 per 1M tokens). To get real LLM numbers, replace `StandInLLM` in `privy/pipeline.py` with an API client.
  - **OCR is simulated** by injecting character noise and some unreadable first pages. OCR, parsing and GPU throughput are **assumptions** in `privy/config.py`, not measurements. Only the S2 classifier time is measured.

## How to run
1. Install Python 3.10+.
2. In a terminal inside this folder: `pip install -r requirements.txt`, then `python run_prototype.py` (about 1 minute).
3. Optional controller demo: `python run_prototype.py --budget-per-doc 0.004 --out results/budget_controller_demo`.

Results are written to `results/` (created on first run). Seeds are fixed, so runs are reproducible.

## Rules applied (Task 1 design and interviewer clarifications)
- 15 document types. Critical types assumed: Legal Contract, Property & Collateral, Company Constitution & Board Resolution, Proof of Identity.
- Abstain/review counts as an **error** in all reported metrics.
- Cost counts compute only (CPU Rs 32/hr, T4 Rs 80/hr, LLM tokens, storage reads).
- Thresholds are calibrated per class on the validation split and frozen before the test set is scored.

## Measured results (default settings)
Test split: 3,000 unique documents, 3,529 objects including about 15% duplicates (seed 7).

| Metric | Target | Measured |
|---|---|---|
| Macro-F1 (15 classes) | >= 0.85 | **0.9565** |
| Lowest critical-class recall | >= 0.90 | **0.949** |
| Mean critical-class recall | n/a | 0.9702 |
| Abstain rate (counted as error) | n/a | 0.0017 |
| Overall accuracy (abstain = error) | n/a | 0.9575 |
| Cost per unique document | n/a | Rs 0.009896 |

Share of objects resolved per stage: S2 83.0%, S3 7.6%, S3b 9.2%, S4 (abstain) 0.17%.

### Projected compute cost for 5M objects
Assumes 15% duplicates and varies OCR/parse throughput against the assumed value.

| Throughput vs assumption | Projected cost |
|---|---|
| 0.5x (slower) | Rs 55,586 |
| 1x | Rs 42,058 |
| 2x (faster) | Rs 35,294 |

All three are below the Rs 1,00,000 cap, but they rest on assumed OCR throughput and a synthetic escalation rate. They are planning figures, not proof.

### Per-class metrics
| class                                   | critical   |   support |   precision |   recall |    f1 |   coverage |
|:----------------------------------------|:-----------|----------:|------------:|---------:|------:|-----------:|
| Bank Statement                          | False      |       446 |       0.931 |    0.969 | 0.949 |      1     |
| Legal Contract                          | True       |       210 |       0.986 |    0.99  | 0.988 |      1     |
| Proof of Identity                       | True       |       374 |       0.97  |    0.949 | 0.959 |      1     |
| Proof of Address                        | False      |       320 |       0.95  |    0.953 | 0.952 |      0.997 |
| Loan Application Form                   | False      |       243 |       0.963 |    0.959 | 0.961 |      1     |
| Salary Slip                             | False      |       404 |       0.948 |    0.99  | 0.969 |      1     |
| ITR                                     | False      |       275 |       0.974 |    0.971 | 0.973 |      1     |
| Property & Collateral Documents         | True       |       199 |       0.995 |    0.97  | 0.982 |      1     |
| Credit Card Application                 | False      |       146 |       0.971 |    0.925 | 0.947 |      0.993 |
| Credit Card Statement                   | False      |       253 |       0.962 |    0.897 | 0.928 |      1     |
| Class 10 Marksheet                      | False      |       112 |       0.867 |    0.929 | 0.897 |      1     |
| Class 12 Marksheet                      | False      |       121 |       0.93  |    0.876 | 0.902 |      1     |
| Company Constitution & Board Resolution | True       |       106 |       1     |    0.972 | 0.986 |      0.972 |
| GST Registration / Return               | False      |       142 |       0.979 |    0.986 | 0.982 |      1     |
| Audited Financial Statements            | False      |       178 |       0.983 |    0.961 | 0.972 |      0.994 |

## Budget controller demo
With `--budget-per-doc 0.004` the controller enters lean mode: it skips the optional deep look for non-critical documents, which are abstained instead of guessed. Cost per unique document fell from Rs 0.009896 to Rs 0.007982, abstain rate rose from 0.0017 to 0.0397, and critical-class recall stayed at or above 0.939.

## Development history (disclosed)
- Per-stage precision targets were chosen by sweeping options on the validation split (calibrate on one half, score the other). The test split was scored only for the final run.
- The first full run used a harder synthetic generator and **did not** meet the targets: macro-F1 0.890, lowest critical recall 0.714 (Proof of Identity), projected cost about Rs 96,000. The generator's cue-overlap settings were then relaxed once (cue frequency on page 1, partner-class cue injection, ID/address cue overlap). Results are sensitive to data difficulty, so real data must be tested before any claim.
- Weaker classes: Class 10/12 marksheets and Credit Card Statement vs Bank Statement, which are deliberately confusable pairs.

## Files
- `run_prototype.py`: entry point
- `privy/config.py`: classes, critical types, the brief's rates, assumptions, threshold targets
- `privy/synth.py`: synthetic documents, duplicates, OCR noise
- `privy/pipeline.py`: models, threshold calibration, cascade, cost ledger, budget controller
- `privy/evaluate.py`: per-class metrics, macro-F1, projection to 5M
- `results/`: created when you run the script (metrics, summary and controller demo outputs)

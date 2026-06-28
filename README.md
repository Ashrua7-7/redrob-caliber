# Caliber — Redrob Hackathon Submission

Ranks the top 100 of 100,000 candidates for the released Senior AI Engineer JD by
demonstrated evidence in career history — not by matching the self-reported skills list.

## Repo layout

```
redrob-caliber/
├── README.md                      ← this file
├── requirements.txt
├── submission_metadata.yaml       ← fill in before submitting (see placeholders)
├── precompute.py                  ← untimed: builds embeddings/FAISS/cross-encoder artifacts
├── rank.py                        ← TIMED (<=5min, CPU-only, no network): produces submission.csv
├── caliber/                       ← shared scoring logic, imported by both scripts above
│   ├── jd.py                      JD decomposed into 11 weighted requirements
│   ├── evidence.py                3-tier skill evidence, era-aware wrapper trap, evidence chunking
│   ├── honeypot.py                6-rule internal-consistency impossible-profile detector
│   ├── disqualifiers.py           JD categorical "will not move forward" gates
│   ├── features.py                structured features: seniority, signals, certifications/languages
│   └── score.py                   ensemble scoring, calibration, hardened selection, reasoning
├── notebooks/
│   ├── Caliber_Final_v2.ipynb     original development notebook (Colab, GPU precompute)
│   └── sandbox_demo.ipynb         small (<=100 candidate) sandbox version — see Section 10.5
├── artifacts/                     precomputed embeddings/FAISS/cross-encoder scores (or regenerate)
└── submission.csv                 final ranked output
```

## Why two scripts

`submission_spec.docx`'s compute constraints apply to the **ranking step only**:

> "pre-computation may exceed the 5-minute window, but the ranking step that
> produces the CSV must complete within it." ... "You CANNOT, during the
> ranking step: Call hosted LLM APIs. Use GPUs. Exceed the runtime/memory limits."

So the pipeline is split accordingly:

- **`precompute.py`** — no time limit, GPU optional. Loads all 100k candidates, builds
  evidence units from `career_history` (never the skills list), embeds them with
  `all-MiniLM-L6-v2`, builds a FAISS index, retrieves a per-requirement shortlist
  (~10-11k candidates), and runs `cross-encoder/ms-marco-MiniLM-L-6-v2` requirement-
  entailment scoring on that shortlist only. Saves everything to `--artifact-dir`.
- **`rank.py`** — the timed step. Imports only `numpy`, `faiss-cpu`, and the standard
  library — never `sentence-transformers` or `torch` — so it cannot accidentally pull
  in a GPU or network dependency. Loads the artifacts, runs the ensemble scorer, applies
  the honeypot/disqualifier hardened selection, generates factual reasoning, writes
  `submission.csv`.

## Setup

```bash
pip install -r requirements.txt
```

## Step 1 — Precompute (run once; takes longer, not timed)

```bash
python precompute.py --candidates ./candidates.jsonl --artifact-dir ./artifacts
```

Add `--device cuda` if you have a GPU available (auto-detected by default). On CPU
this is slower but not time-constrained by the spec.

## Step 2 — Rank (the timed, CPU-only, no-network step)

```bash
python rank.py --candidates ./candidates.jsonl --artifact-dir ./artifacts --out ./submission.csv
```

Reads only from `--artifact-dir` (plus `candidates.pkl`, saved by precompute.py, to avoid
a redundant full re-parse of the 100k-line JSONL during the timed step). Prints its own
elapsed time against the 300-second budget at the end.

## Step 3 — Validate

```bash
python validate_submission.py submission.csv
```

(`validate_submission.py` is provided in the official hackathon bundle, not this repo —
copy it in, or run it from wherever you extracted the challenge dataset.)

## Architecture

1. **JD decomposition** (`caliber/jd.py`) — the released JD hand-decomposed into 11 atomic,
   weighted requirements (6 must-have, 5 nice-to-have), each traceable to a specific part
   of the actual `job_description.docx` text.
2. **Evidence chunking** (`caliber/evidence.py`) — every candidate's 4 most recent
   `career_history` entries are split into evidence units. The `skills` list is never used
   for requirement matching.
3. **Stage A — bi-encoder + FAISS** (`precompute.py`) — `all-MiniLM-L6-v2` embeds every
   evidence unit and JD requirement; FAISS retrieves a per-requirement shortlist (union
   ~10-11k candidates) from the full 100k pool.
4. **Stage B — cross-encoder rerank** (`precompute.py`, shortlist only) —
   `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores the shortlist against the 5 must-have
   requirements with real keywords. Cached so `rank.py` never runs model inference.
5. **3-tier skill evidence** (`caliber/evidence.py`) — every skill is classified as
   *claimed* (skills list only), *demonstrated* (corroborated in career_history text), or
   *verified* (backed by `redrob_signals.skill_assessment_scores`, a platform-administered
   score — harder to game than self-reported endorsements).
6. **Era-aware LLM-wrapper trap** (`caliber/evidence.py`) — penalizes candidates whose only
   AI-flavored work is calendar-dated post-2023 (LangChain/API-wrapper language) with no
   earlier substantive ML/retrieval work anywhere in their career history.
7. **JD categorical disqualifiers** (`caliber/disqualifiers.py`) — near-zero gates for
   patterns the JD explicitly states as "we will not move forward" (non-ML titles with no
   corroborating domain evidence in career_history — not just summary/headline text).
8. **Honeypot detection** (`caliber/honeypot.py`) — 6 internal-consistency rules (expert
   skill with 0 months used, impossible total tenure, contradictory dates, etc.) against
   the dataset's documented ~80 impossible profiles.
9. **Structured features + signals** (`caliber/features.py`) — seniority, relevant years of
   experience, all 23 real `redrob_signals` fields, and a certifications/languages signal.
10. **Ensemble scoring + calibration** (`caliber/score.py`) — weighted composite (semantic
    fit 0.35, cross-encoder 0.25, structured 0.13, signals 0.12, skill trust 0.08, must-have
    coverage 0.05, certifications/languages 0.02 — sums to 1.00), multiplied by gates for
    missing top-3 must-haves, the era trap, and categorical disqualifiers. Final selection
    walks candidates in score order, skips any honeypot/disqualified profile, backfills the
    next clean candidate, and re-calibrates scores to span [0.45, 0.97] — a monotonic
    transform that cannot change rank order, only score readability.

## Known bugs found and fixed during development

1. **Disqualifier regex was dead code.** `NON_ML_TITLE_PATTERNS` originally used `\\b`
   (escaped backslash) instead of `\b` (word boundary) inside a raw string, so it matched
   nothing, ever. Found via direct regex testing, fixed.
2. **Score calibration computed percentile across the full 100,000-candidate pool**,
   putting the entire top-100 above the 99.9th percentile and collapsing scores into a
   ~0.0005-wide band. Fixed to compute percentile locally within the top-100 slice.
3. **Buzzword-stuffing loophole** — the domain-match check originally trusted free-text
   summary/headline at face value. Fixed to require career_history corroboration, the same
   standard already applied to the skills list.

## Known limitations

- **True honeypot rate in the top 100** cannot be externally verified without the hidden
  ground truth — the detector is implemented against the dataset's documented impossible-
  profile patterns, and the notebook's own audit reports 0 remaining in the final top-100.
- **Self-evaluation NDCG@10** (see `notebooks/Caliber_Final_v2.ipynb` Section 6) is based on
  hand-assigned relevance labels using the same surface signals (title, years of experience,
  GitHub score, verified-skill count) the model itself scores on — it demonstrates internal
  consistency between the labeler's judgment and the model's features, not independent
  validation against the actual hidden ground truth.

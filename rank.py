#!/usr/bin/env python3
"""
rank.py — loads precomputed artifacts (no model inference here) and produces
submission.csv. This IS the timed step per submission_spec.docx: must complete
in <=5 minutes, CPU only, <=16GB RAM, no network access.

Usage:
    python rank.py --candidates ./candidates.jsonl --artifact-dir ./artifacts --out ./submission.csv

Notes:
- --candidates is accepted for interface-compatibility with the spec's example
  command, but candidates.pkl from --artifact-dir is what's actually used for
  scoring (it's the exact same data, already parsed — this avoids a second,
  redundant 100k-line JSON parse during the timed step). If candidates.pkl is
  missing, this script falls back to parsing --candidates directly.
- This script imports faiss/numpy/csv only — never sentence_transformers or
  torch — so it cannot accidentally pull in a GPU dependency during the timed
  step.
"""

import argparse
import csv
import json
import os
import pickle
import time

import numpy as np

from caliber.score import (
    ScoringContext, score_all_candidates, hardened_top_n, generate_reasoning,
)
from caliber.jd import JD_REQUIREMENTS as DEFAULT_JD_REQUIREMENTS, get_xenc_requirements
from caliber.honeypot import is_honeypot


def load_candidates_fallback(path):
    candidates = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def build_req_fit(candidates, cand_embeddings, req_embeddings):
    """Per-requirement, per-candidate cosine similarity. Pure numpy — fast
    even for 100k candidates (a handful of matrix-vector products)."""
    req_fit = {}
    for rid, emb in req_embeddings.items():
        q = emb.reshape(1, -1)
        sims = (cand_embeddings @ q.T).flatten()
        req_fit[rid] = {idx: float(sims[idx]) for idx in range(len(candidates))}
    return req_fit


def main():
    parser = argparse.ArgumentParser(description="Produce the ranked submission.csv.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--artifact-dir", default="./artifacts")
    parser.add_argument("--out", default="./submission.csv")
    parser.add_argument("--top-n", type=int, default=100)
    args = parser.parse_args()

    # Timer starts now — this is the number that must stay under 300s.
    t0 = time.time()

    artifact_dir = args.artifact_dir

    candidates_pkl = os.path.join(artifact_dir, "candidates.pkl")
    if os.path.exists(candidates_pkl):
        with open(candidates_pkl, "rb") as f:
            candidates = pickle.load(f)
    else:
        print("[rank] candidates.pkl not found in artifact dir — parsing --candidates directly.")
        candidates = load_candidates_fallback(args.candidates)
    print(f"[rank] {len(candidates):,} candidates loaded")

    cand_embeddings = np.load(os.path.join(artifact_dir, "cand_embeddings.npy"))

    with open(os.path.join(artifact_dir, "req_embeddings.pkl"), "rb") as f:
        req_embeddings = pickle.load(f)

    with open(os.path.join(artifact_dir, "xenc_scores.pkl"), "rb") as f:
        xenc_scores = pickle.load(f)

    jd_req_path = os.path.join(artifact_dir, "jd_requirements.pkl")
    if os.path.exists(jd_req_path):
        with open(jd_req_path, "rb") as f:
            jd_requirements = pickle.load(f)
    else:
        jd_requirements = DEFAULT_JD_REQUIREMENTS

    xenc_reqs = get_xenc_requirements(jd_requirements)

    print("[rank] Computing per-requirement semantic scores ...")
    req_fit = build_req_fit(candidates, cand_embeddings, req_embeddings)
    print(f"[rank] Semantic scores done in {time.time() - t0:.1f}s")

    ctx = ScoringContext(
        candidates=candidates,
        req_fit=req_fit,
        xenc_scores=xenc_scores,
        xenc_reqs=xenc_reqs,
        jd_requirements=jd_requirements,
    )

    print("[rank] Scoring all candidates ...")
    t1 = time.time()
    raw_scores_list, disqualified_flags = score_all_candidates(ctx)
    print(f"[rank] Scoring done in {time.time() - t1:.1f}s")
    print(f"[rank] Disqualified: {sum(disqualified_flags):,}")
    print(f"[rank] Score range: {min(raw_scores_list):.4f} - {max(raw_scores_list):.4f}")

    submission_rows, stats = hardened_top_n(
        ctx, raw_scores_list, disqualified_flags, n=args.top_n
    )
    print(f"[harden] honeypots skipped during selection : {stats['honeypots_skipped']}")
    print(f"[harden] disqualified skipped               : {stats['disqualified_skipped']}")
    print(f"[harden] honeypots remaining in top-{args.top_n}     : "
          f"{stats['honeypots_remaining_in_top_n']}   (must be 0)")

    for row in submission_rows:
        row["reasoning"] = generate_reasoning(ctx, row["_idx"])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        for row in submission_rows:
            writer.writerow({
                "candidate_id": row["candidate_id"],
                "rank": row["rank"],
                "score": row["score"],
                "reasoning": row["reasoning"],
            })

    elapsed = time.time() - t0
    print(f"\n[output] Written {len(submission_rows)} rows to {args.out}")
    print(f"[timing] RANKING STEP completed in {elapsed:.1f}s "
          f"({'OK' if elapsed < 300 else 'OVER BUDGET'} vs 300s limit)")


if __name__ == "__main__":
    main()

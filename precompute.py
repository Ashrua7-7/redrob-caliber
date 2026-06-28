#!/usr/bin/env python3
"""
precompute.py — builds all model-derived artifacts ONCE: evidence-unit
embeddings (bi-encoder), per-candidate mean-pooled embeddings, a FAISS index,
a per-requirement shortlist, and cross-encoder requirement-entailment scores
for that shortlist.

Per submission_spec.docx: "pre-computation may exceed the 5-minute window,
but the ranking step that produces the CSV must complete within it." This
script has NO time limit and may use a GPU if available — it is not the
timed step. rank.py is the timed step and never imports a model.

Usage:
    python precompute.py --candidates ./candidates.jsonl --artifact-dir ./artifacts

Outputs (all written to --artifact-dir):
    cand_embeddings.npy     - per-candidate mean-pooled bi-encoder embedding
    unit_embeddings.npy     - per-evidence-unit bi-encoder embedding
    evidence_map.pkl        - {'records': [...], 'spans': [...]}
    faiss.index             - FAISS flat inner-product index over cand_embeddings
    shortlist.pkl           - sorted list of candidate indices in the union shortlist
    xenc_scores.pkl         - {cand_idx: {req_id: raw_cross_encoder_logit}}
    req_embeddings.pkl      - {req_id: embedding} for must-have requirements
    candidates.pkl          - the full loaded candidate list (so rank.py needs
                              no second pass over the raw .jsonl)
    jd_requirements.pkl     - JD_REQUIREMENTS, pickled for convenience
"""

import argparse
import json
import os
import pickle
import time
from collections import defaultdict

import numpy as np

from caliber.jd import JD_REQUIREMENTS, get_xenc_requirements
from caliber.evidence import build_evidence_units


def load_candidates(path):
    print("[load] Reading candidates.jsonl ...")
    candidates = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"[load] {len(candidates):,} candidates loaded")
    if candidates:
        print("[load] Top-level keys:", list(candidates[0].keys()))
        if "redrob_signals" in candidates[0]:
            print("[load] redrob_signals keys:", list(candidates[0]["redrob_signals"].keys()))
    return candidates


def build_embeddings(evidence_records, evidence_spans, n_candidates, model_name, batch_size, device):
    from sentence_transformers import SentenceTransformer

    print(f"[embed] Loading model '{model_name}' ...")
    model = SentenceTransformer(model_name, device=device)

    evidence_texts = [r["text"] for r in evidence_records]
    print(f"[embed] Encoding {len(evidence_texts):,} evidence units on {device} ...")
    unit_embeddings = model.encode(
        evidence_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    print(f"[embed] unit_embeddings shape: {unit_embeddings.shape}")

    cand_embeddings = np.zeros((n_candidates, unit_embeddings.shape[1]), dtype="float32")
    for i, (s, e) in enumerate(evidence_spans):
        if e > s:
            cand_embeddings[i] = unit_embeddings[s:e].mean(axis=0)

    norms = np.linalg.norm(cand_embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    cand_embeddings = cand_embeddings / norms
    print(f"[embed] cand_embeddings shape: {cand_embeddings.shape}")

    return model, unit_embeddings, cand_embeddings


def build_faiss_index(cand_embeddings):
    import faiss

    print("[faiss] Building FAISS flat index ...")
    dim = cand_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(cand_embeddings)
    print(f"[faiss] Index contains {index.ntotal:,} vectors")
    return index


def build_shortlist(model, index, candidates, shortlist_k):
    print("[retrieve] Encoding JD requirements ...")
    req_embeddings = {}
    for req in JD_REQUIREMENTS:
        if req["keywords"]:
            emb = model.encode([req["query"]], normalize_embeddings=True)[0]
            req_embeddings[req["id"]] = emb.astype("float32")

    print("[retrieve] Searching FAISS per requirement ...")
    shortlist_idxs = set()
    for req in JD_REQUIREMENTS:
        rid = req["id"]
        if rid not in req_embeddings:
            continue
        q = req_embeddings[rid].reshape(1, -1)
        D, I = index.search(q, shortlist_k)
        for idx in I[0]:
            shortlist_idxs.add(int(idx))

    shortlist = sorted(shortlist_idxs)
    print(f"[retrieve] Shortlist: {len(shortlist):,} candidates")
    return shortlist, req_embeddings


def best_evidence_text(evidence_texts, evidence_spans, cand_idx, max_units=8):
    s, e = evidence_spans[cand_idx]
    units = evidence_texts[s:e]
    if len(units) <= max_units:
        return units
    step = max(1, len(units) // max_units)
    return units[::step][:max_units]


def run_cross_encoder(shortlist, evidence_texts, evidence_spans, xenc_model_name, batch_size):
    from sentence_transformers.cross_encoder import CrossEncoder

    print(f"[xenc] Loading cross-encoder ({xenc_model_name}) ...")
    xenc = CrossEncoder(xenc_model_name, max_length=256)

    xenc_reqs = get_xenc_requirements(JD_REQUIREMENTS)
    print(f"[xenc] Scoring {len(shortlist):,} candidates x {len(xenc_reqs)} requirements ...")

    all_pairs, pair_meta = [], []
    for cand_idx in shortlist:
        evs = best_evidence_text(evidence_texts, evidence_spans, cand_idx)
        for req in xenc_reqs:
            req_query = req["query"][:200]
            for ev_text in evs:
                all_pairs.append((req_query, ev_text[:200]))
                pair_meta.append((cand_idx, req["id"]))

    print(f"[xenc] Total pairs to score: {len(all_pairs):,}")

    raw_scores = []
    for i in range(0, len(all_pairs), batch_size):
        batch = all_pairs[i:i + batch_size]
        raw_scores.extend(xenc.predict(batch, batch_size=batch_size).tolist())
        if (i // batch_size) % 50 == 0:
            print(f"  scored {min(i + batch_size, len(all_pairs)):,}/{len(all_pairs):,}", end="\r")
    print()

    xenc_scores = defaultdict(lambda: defaultdict(lambda: -999.0))
    for (cand_idx, req_id), raw in zip(pair_meta, raw_scores):
        if raw > xenc_scores[cand_idx][req_id]:
            xenc_scores[cand_idx][req_id] = raw

    print("[xenc] Cross-encoder scoring complete.")
    return {k: dict(v) for k, v in xenc_scores.items()}


def main():
    parser = argparse.ArgumentParser(description="Precompute embeddings/FAISS/cross-encoder artifacts.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--artifact-dir", default="./artifacts")
    parser.add_argument("--biencoder-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--xenc-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--batch-size", type=int, default=512,
                        help="Bi-encoder batch size. Increase if you have a GPU (e.g. 2048).")
    parser.add_argument("--xenc-batch-size", type=int, default=256)
    parser.add_argument("--shortlist-k", type=int, default=2000,
                        help="Top-K per requirement before taking the union shortlist.")
    parser.add_argument("--device", default=None,
                        help="'cuda' or 'cpu'. Auto-detected if not specified.")
    args = parser.parse_args()

    if args.device is None:
        try:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    print(f"[precompute] Using device: {args.device}")

    t_start = time.time()
    os.makedirs(args.artifact_dir, exist_ok=True)

    candidates = load_candidates(args.candidates)

    print("[evidence] Building evidence units ...")
    evidence_records, evidence_spans = build_evidence_units(candidates)
    print(f"[evidence] {len(evidence_records):,} evidence units across {len(candidates):,} candidates")

    model, unit_embeddings, cand_embeddings = build_embeddings(
        evidence_records, evidence_spans, len(candidates),
        args.biencoder_model, args.batch_size, args.device,
    )

    index = build_faiss_index(cand_embeddings)
    shortlist, req_embeddings = build_shortlist(model, index, candidates, args.shortlist_k)

    evidence_texts = [r["text"] for r in evidence_records]
    xenc_scores = run_cross_encoder(shortlist, evidence_texts, evidence_spans,
                                     args.xenc_model, args.xenc_batch_size)

    # ── Save everything ──────────────────────────────────────────────────────
    np.save(os.path.join(args.artifact_dir, "cand_embeddings.npy"), cand_embeddings)
    np.save(os.path.join(args.artifact_dir, "unit_embeddings.npy"), unit_embeddings)

    with open(os.path.join(args.artifact_dir, "evidence_map.pkl"), "wb") as f:
        pickle.dump({"records": evidence_records, "spans": evidence_spans}, f)

    import faiss
    faiss.write_index(index, os.path.join(args.artifact_dir, "faiss.index"))

    with open(os.path.join(args.artifact_dir, "xenc_scores.pkl"), "wb") as f:
        pickle.dump(xenc_scores, f)

    with open(os.path.join(args.artifact_dir, "shortlist.pkl"), "wb") as f:
        pickle.dump(shortlist, f)

    with open(os.path.join(args.artifact_dir, "req_embeddings.pkl"), "wb") as f:
        pickle.dump(req_embeddings, f)

    with open(os.path.join(args.artifact_dir, "candidates.pkl"), "wb") as f:
        pickle.dump(candidates, f)

    with open(os.path.join(args.artifact_dir, "jd_requirements.pkl"), "wb") as f:
        pickle.dump(JD_REQUIREMENTS, f)

    elapsed = time.time() - t_start
    print(f"\n[precompute] Done in {elapsed:.1f}s. Artifacts saved to: {args.artifact_dir}")
    print("[precompute] Files:", os.listdir(args.artifact_dir))
    print("\n[precompute] NOTE: this step is NOT timed by the submission spec — only")
    print("[precompute] rank.py's runtime counts toward the 5-minute / CPU-only limit.")


if __name__ == "__main__":
    main()

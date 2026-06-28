"""
score.py — ensemble scoring (Stage C), percentile calibration, hardened final
selection (honeypot/disqualifier backfill), and factual reasoning generation.

This is the same logic as the notebook's Cells 24/26/28/29, refactored to take
its dependencies (candidates, req_fit, xenc_scores, etc.) as explicit arguments
or via a small Context object, instead of relying on notebook-global variables.
This is what makes it importable from both precompute.py and rank.py.
"""

import math
import numpy as np

from .jd import JD_REQUIREMENTS, TOP3_MUST_HAVE
from .honeypot import is_honeypot
from .disqualifiers import disqualifier_multiplier
from .features import (
    seniority_score, years_relevant_experience, signals_score,
    certifications_languages_score,
)
from .evidence import skill_trust_score, classify_skill_tiers, era_aware_wrapper_penalty


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


class ScoringContext:
    """Bundles everything compute_raw_score needs, so rank.py can build one
    from loaded artifacts without notebook-global state."""

    def __init__(self, candidates, req_fit, xenc_scores, xenc_reqs,
                 jd_requirements=None, top3_must_have=None):
        self.candidates = candidates
        self.req_fit = req_fit                # {req_id: {cand_idx: score}}
        self.xenc_scores = xenc_scores         # {cand_idx: {req_id: raw_logit}}
        self.xenc_reqs = xenc_reqs             # list of must-have reqs with keywords
        self.jd_requirements = jd_requirements or JD_REQUIREMENTS
        self.top3_must_have = top3_must_have or TOP3_MUST_HAVE

    def get_xenc_score(self, cand_idx):
        """0-1 normalised cross-encoder score for this candidate over must-have reqs.
        Returns 0.5 (neutral) for candidates outside the precomputed shortlist."""
        if cand_idx not in self.xenc_scores:
            return 0.5
        rid_scores = self.xenc_scores[cand_idx]
        vals = [sigmoid(rid_scores[r['id']])
                for r in self.xenc_reqs if r['id'] in rid_scores]
        if not vals:
            return 0.5
        weighted = sum(
            v * r['weight']
            for v, r in zip(vals, self.xenc_reqs)
            if r['id'] in rid_scores
        )
        total_w = sum(r['weight'] for r in self.xenc_reqs if r['id'] in rid_scores)
        return weighted / total_w if total_w else 0.5

    def must_have_coverage(self, cand_idx):
        """Returns (coverage_score, top3_penalty)."""
        must_reqs = [r for r in self.jd_requirements
                     if r["tier"] == "must" and r["id"] in self.req_fit]
        if not must_reqs:
            return 0.5, 1.0

        threshold = 0.35
        covered = sum(
            1 for r in must_reqs
            if self.req_fit[r["id"]].get(cand_idx, 0) >= threshold
        )
        coverage = covered / len(must_reqs)

        top3_missed = sum(
            1 for rid in self.top3_must_have
            if self.req_fit.get(rid, {}).get(cand_idx, 0) < threshold
        )
        top3_penalty = {0: 1.0, 1: 0.55, 2: 0.20, 3: 0.07}.get(top3_missed, 0.07)

        return coverage, top3_penalty

    def compute_raw_score(self, cand_idx):
        """Compute raw composite score (before calibration) for one candidate.
        Returns (score, disqualify_reason_or_None)."""
        rec = self.candidates[cand_idx]

        # ── Disqualifiers (hard gates) ────────────────────────────────────
        is_hp, hp_reason = is_honeypot(rec)
        if is_hp:
            return 0.001, f"HONEYPOT: {hp_reason}"

        dq_mult = disqualifier_multiplier(rec)
        if dq_mult < 0.10:
            title = (rec.get("profile", {}) or {}).get("current_title", "unknown")
            return 0.001 * dq_mult, f"DISQUALIFIED: wrong domain, title={title}"

        # ── Component scores ──────────────────────────────────────────────
        sem_parts = []
        for req in self.jd_requirements:
            rid = req["id"]
            if rid not in self.req_fit:
                continue
            s = self.req_fit[rid].get(cand_idx, 0)
            sem_parts.append((s, req["weight"]))
        sem_score = (sum(s * w for s, w in sem_parts) / sum(w for _, w in sem_parts)
                     if sem_parts else 0.0)

        xenc_s = self.get_xenc_score(cand_idx)

        yoe = years_relevant_experience(rec)
        seniority = seniority_score(rec)
        struct_s = 0.55 * yoe + 0.45 * seniority

        sig_s = signals_score(rec)
        trust_s = skill_trust_score(rec)
        cert_lang_s = certifications_languages_score(rec)

        coverage, top3_penalty = self.must_have_coverage(cand_idx)
        era_mult = era_aware_wrapper_penalty(rec)

        # ── Weighted ensemble (weights sum = 1.00) ────────────────────────
        raw = (
            0.35 * sem_score +
            0.25 * xenc_s +
            0.13 * struct_s +
            0.12 * sig_s +
            0.08 * trust_s +
            0.05 * coverage +
            0.02 * cert_lang_s
        )

        raw = raw * top3_penalty
        raw = raw * era_mult
        raw = raw * dq_mult

        return raw, None


def score_all_candidates(ctx):
    """Run compute_raw_score over every candidate. Returns (raw_scores_list,
    disqualified_flags) — parallel lists indexed by candidate position."""
    raw_scores_list = []
    disqualified_flags = []
    for i in range(len(ctx.candidates)):
        raw, dq_reason = ctx.compute_raw_score(i)
        raw_scores_list.append(raw)
        disqualified_flags.append(dq_reason is not None)
    return raw_scores_list, disqualified_flags


def hardened_top_n(ctx, raw_scores_list, disqualified_flags, n=100,
                    score_min=0.45, score_max=0.97):
    """Walk candidates in raw-score order; skip any honeypot or hard-disqualified
    profile; take the first n CLEAN candidates (auto-backfilling replacements).
    Re-applies rank-based calibration over the final clean set so output scores
    are strictly non-increasing and span [score_min, score_max]. Returns a list
    of row dicts with candidate_id, rank, score, and _idx (internal index, used
    by reasoning generation — drop before writing the CSV)."""
    raw_arr = np.array(raw_scores_list, dtype=float)

    order = sorted(
        range(len(ctx.candidates)),
        key=lambda i: (-float(raw_arr[i]), ctx.candidates[i]['candidate_id'])
    )

    final_idx, hp_blocked, dq_blocked = [], 0, 0
    for i in order:
        hp, _r = is_honeypot(ctx.candidates[i])
        if hp:
            hp_blocked += 1
            continue
        if disqualified_flags[i]:
            dq_blocked += 1
            continue
        final_idx.append(i)
        if len(final_idx) == n:
            break

    N = len(final_idx)
    submission_rows = []
    for pos, idx in enumerate(final_idx):
        pct = 1.0 if N == 1 else 1.0 - (pos / (N - 1))
        submission_rows.append({
            'candidate_id': ctx.candidates[idx]['candidate_id'],
            'rank': pos + 1,
            'score': round(score_min + (score_max - score_min) * pct, 6),
            '_idx': idx,
        })

    hp_in_top = sum(1 for r in submission_rows if is_honeypot(ctx.candidates[r['_idx']])[0])

    stats = {
        'honeypots_skipped': hp_blocked,
        'disqualified_skipped': dq_blocked,
        'honeypots_remaining_in_top_n': hp_in_top,
    }
    return submission_rows, stats


def generate_reasoning(ctx, cand_idx):
    """Factual reasoning string — built purely from real fields, no LLM call,
    no invented facts."""
    rec = ctx.candidates[cand_idx]
    profile = rec.get("profile", {}) or {}
    signals = rec.get("redrob_signals", {}) or {}

    title = profile.get("current_title", "Engineer") or "Engineer"
    company = profile.get("current_company", "") or ""
    yoe = profile.get("years_of_experience", 0) or 0
    gh = signals.get("github_activity_score", -1)
    open_w = signals.get("open_to_work_flag", False)
    resp_rate = signals.get("recruiter_response_rate", None)
    notice = signals.get("notice_period_days", None)

    best_req, best_sim = None, -1
    for req in ctx.jd_requirements:
        rid = req["id"]
        if rid in ctx.req_fit:
            s = ctx.req_fit[rid].get(cand_idx, 0)
            if s > best_sim:
                best_sim, best_req = s, req

    tiers = classify_skill_tiers(rec)
    verified_skills = [sk for sk, t in tiers.items() if t == "verified"][:3]
    demonstrated_skills = [sk for sk, t in tiers.items() if t == "demonstrated"][:2]

    parts = []
    at_company = f" at {company}" if company else ""
    parts.append(f"{title}{at_company} with {yoe}yr experience")

    if best_req and best_sim > 0.3:
        req_label = best_req["id"].replace("_", " ")
        parts.append(f"strong semantic match on {req_label} (sim={best_sim:.2f})")

    if verified_skills:
        parts.append(f"verified skills: {', '.join(verified_skills)}")
    elif demonstrated_skills:
        parts.append(f"demonstrated skills in career history: {', '.join(demonstrated_skills)}")

    availability_parts = []
    if open_w:
        availability_parts.append("open to work")
    if resp_rate is not None and resp_rate >= 0.7:
        availability_parts.append(f"response rate {resp_rate:.0%}")
    if notice is not None and notice <= 30:
        availability_parts.append(f"{notice}d notice")
    if gh is not None and gh >= 50:
        availability_parts.append(f"GitHub score {gh}")
    if availability_parts:
        parts.append("; ".join(availability_parts))

    return ". ".join(parts) + "."

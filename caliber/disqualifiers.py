"""
disqualifiers.py — JD-stated categorical "we will not move forward" signals.

From the JD: "We will not move forward with candidates who...". These are hard
near-zero gates (multiplier 0.02), not score subtractions.
"""

import re

NON_ML_TITLE_PATTERNS = re.compile(
    r'\b(hr|human resources?|accountant|recruiter|content writer|'
    r'graphic design|marketing manager|sales manager|business analyst(?! ml| ai)|'
    r'project manager(?! ml| ai| data)|administrative|receptionist|'
    r'customer support(?! ai)|social media manager)\b',
    re.IGNORECASE
)

DOMAIN_TERMS_ML = [
    'machine learning', 'ml engineer', 'ai engineer', 'data scientist',
    'nlp engineer', 'deep learning', 'computer vision', 'recommendation',
    'search engineer', 'applied scientist', 'research engineer',
    'embedding', 'ranking', 'retrieval', 'neural', 'transformer'
]


def disqualifier_multiplier(rec):
    """
    Returns multiplier in (0, 1].
    0.02 = strongly disqualified (wrong domain entirely)
    0.15 = weak domain match (no ML signal anywhere)
    1.00 = no disqualifier

    has_ml_domain cross-references career_history description text, NOT just
    summary/headline. A buzzword-stuffer who writes "AI, Machine Learning" in
    their summary but has zero ML in their actual career_history is correctly
    penalised — this closes the loophole where free-text summary stuffing
    alone could neutralize the disqualifier.
    """
    profile = rec.get('profile', {}) or {}
    history = rec.get('career_history', []) or []

    title = (profile.get('current_title', '') or '').lower()
    all_titles = [title] + [(ch.get('title', '') or '').lower() for ch in history]

    non_ml_count = sum(1 for t in all_titles if NON_ML_TITLE_PATTERNS.search(t))
    ml_count = sum(
        1 for t in all_titles
        if any(kw in t for kw in ['engineer', 'scientist', 'researcher',
                                   'developer', 'architect'])
    )

    # Career history text only (not summary/headline) for the primary domain check —
    # career_history descriptions are harder to fake at scale and more specific.
    career_text_only = ' '.join(
        (ch.get('description', '') or '') + ' ' + (ch.get('title', '') or '')
        for ch in history
    ).lower()

    profile_text = (
        (profile.get('summary', '') or '') + ' ' +
        (profile.get('headline', '') or '')
    ).lower()

    has_ml_in_career = any(kw in career_text_only for kw in DOMAIN_TERMS_ML)
    has_ml_in_profile = any(kw in profile_text for kw in DOMAIN_TERMS_ML)

    # has_ml_domain is TRUE only when career history shows ML (not just profile
    # stuffing), OR when both profile AND career history corroborate.
    has_ml_domain = has_ml_in_career or (has_ml_in_profile and ml_count >= 1)

    if non_ml_count >= 2 and not has_ml_domain:
        return 0.02
    if non_ml_count >= 3:
        return 0.05
    if not has_ml_domain and ml_count == 0:
        return 0.15
    return 1.0

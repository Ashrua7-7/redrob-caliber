"""
features.py — structured features: seniority, relevant years of experience,
the 23 real redrob_signals composite, and certifications/languages signal.
"""

SENIORITY_TITLES = {
    'intern': 0.1, 'junior': 0.3, 'associate': 0.35,
    'mid': 0.5, 'mid-level': 0.5,
    'senior': 0.7, 'sr.': 0.7, 'sr ': 0.7,
    'staff': 0.8, 'principal': 0.85, 'lead': 0.75,
    'manager': 0.6, 'director': 0.85, 'vp': 0.9, 'head of': 0.8
}


def seniority_score(rec):
    profile = rec.get('profile', {}) or {}
    title = (profile.get('current_title', '') or '').lower()
    for kw, s in SENIORITY_TITLES.items():
        if kw in title:
            return s
    return 0.5   # unknown


def years_relevant_experience(rec):
    """Months of experience in ML/AI/data/search roles, capped + normalised."""
    history = rec.get('career_history', []) or []
    relevant_months = 0
    for ch in history:
        title = (ch.get('title', '') or '').lower()
        desc = (ch.get('description', '') or '').lower()
        dur = ch.get('duration_months', 0) or 0
        if any(kw in title or kw in desc for kw in [
            'machine learning', 'ml', 'ai', 'data scientist', 'nlp',
            'deep learning', 'search', 'recommendation', 'ranking',
            'computer vision', 'research', 'applied science'
        ]):
            relevant_months += dur
    years = relevant_months / 12.0
    return min(years, 15.0) / 15.0   # normalise 0-1, cap at 15yr


def signals_score(rec):
    """Weighted composite from the 23 real redrob_signals."""
    sig = rec.get('redrob_signals', {}) or {}
    if not sig:
        return 0.5   # neutral if no signals

    score = 0.0
    weight_total = 0.0

    def add(key, w, transform):
        nonlocal score, weight_total
        v = sig.get(key)
        if v is None or v == -1:
            return
        score += w * max(0.0, min(1.0, float(transform(v))))
        weight_total += w

    # Availability signals (high weight — best candidate who's unreachable = 0)
    add('open_to_work_flag', 3.0, lambda x: 1.0 if x else 0.0)
    add('recruiter_response_rate', 2.5, lambda x: x)
    add('interview_completion_rate', 2.0, lambda x: x)

    # Activity signals
    add('profile_completeness_score', 1.5, lambda x: x / 100.0)
    add('profile_views_received_30d', 1.0, lambda x: min(x / 50.0, 1.0))
    add('saved_by_recruiters_30d', 1.5, lambda x: min(x / 10.0, 1.0))
    add('search_appearance_30d', 1.0, lambda x: min(x / 100.0, 1.0))

    # Response speed (inverted — lower hours = better)
    add('avg_response_time_hours', 1.5, lambda x: max(0, 1 - x / 96.0))

    # Notice period (shorter = better for urgent hire)
    add('notice_period_days', 1.0, lambda x: max(0, 1 - x / 90.0))

    # Technical credibility
    add('github_activity_score', 2.0, lambda x: x / 100.0)
    add('skill_assessment_scores', 1.5,
        lambda x: (sum(x.values()) / len(x) / 100.0) if isinstance(x, dict) and x else 0.5)

    # Engagement
    add('endorsements_received', 1.0, lambda x: min(x / 30.0, 1.0))
    add('connection_count', 0.5, lambda x: min(x / 200.0, 1.0))

    # Verification
    add('verified_email', 0.5, lambda x: 1.0 if x else 0.0)
    add('verified_phone', 0.5, lambda x: 1.0 if x else 0.0)
    add('linkedin_connected', 0.5, lambda x: 1.0 if x else 0.0)

    # Salary / work-mode fit (soft — assume any flexible is fine)
    add('willing_to_relocate', 0.5, lambda x: 1.0 if x else 0.5)
    pref = sig.get('preferred_work_mode', 'flexible')
    if pref in ('hybrid', 'flexible', 'remote'):
        score += 0.5
        weight_total += 0.5

    # Recent application activity
    add('applications_submitted_30d', 0.7, lambda x: min(x / 5.0, 1.0))

    if weight_total == 0:
        return 0.5
    return score / weight_total


# ---------------------------------------------------------------------------
# Certifications + Languages signal (previously-unused schema fields)
# ---------------------------------------------------------------------------
ML_CERT_KEYWORDS = [
    'machine learning', 'deep learning', 'artificial intelligence', 'data science',
    'nlp', 'tensorflow', 'pytorch', 'aws certified machine learning',
    'google cloud professional machine learning', 'azure ai', 'mlops',
    'natural language', 'computer vision', 'reinforcement learning'
]


def _extract_cert_text(item):
    """Defensive extraction — handles string, dict with various key names."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ('name', 'title', 'certification', 'credential'):
            if item.get(key):
                return str(item[key])
        return str(item)
    return str(item)


def certifications_languages_score(rec):
    """
    Small signal from certifications and languages fields.
    Returns 0-1. Neutral (0.5) if both fields are empty/missing.
    Defensive against unknown internal shape (string list vs dict list).
    """
    certs = rec.get('certifications', []) or []
    langs = rec.get('languages', []) or []

    if isinstance(certs, list) and certs:
        cert_texts = [_extract_cert_text(c).lower() for c in certs]
        relevant = sum(1 for c in cert_texts if any(kw in c for kw in ML_CERT_KEYWORDS))
        cert_component = min(relevant / 2.0, 1.0)  # 2+ relevant certs = max
    else:
        cert_component = 0.0

    lang_count = len(langs) if isinstance(langs, list) else 0
    lang_component = min(lang_count / 3.0, 1.0)  # 3+ languages = max

    if not certs and not langs:
        return 0.5

    return 0.80 * cert_component + 0.20 * lang_component

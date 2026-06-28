"""
honeypot.py — internal-consistency detector for the dataset's ~80 impossible
("honeypot") profiles, per submission_spec Section 7. Hardened (6 rules) after
a prior version let one honeypot reach rank 5 in the top-100 output.
"""

from datetime import date

_REF_DATE = date(2026, 6, 1)   # dataset reference "today"


def _parse_iso(d):
    if not d:
        return None
    try:
        return date.fromisoformat(str(d)[:10])
    except Exception:
        return None


def is_honeypot(rec):
    """Returns (bool, reason_str). True => internally-impossible (synthetic) profile."""
    profile = rec.get('profile', {}) or {}
    skills = rec.get('skills', []) or []
    history = rec.get('career_history', []) or []
    yoe = profile.get('years_of_experience', 0) or 0

    # Rule 1: expert/advanced proficiency with zero months used
    for sk in skills:
        prof = (sk.get('proficiency', '') or '').lower()
        if prof in ('expert', 'advanced') and sk.get('duration_months', None) == 0:
            return True, f"expert skill '{sk.get('name','')}' with 0 months duration"

    # Rule 2: impossible total tenure (career months >> claimed experience)
    total_months = sum((ch.get('duration_months') or 0) for ch in history
                       if not ch.get('is_current', False))
    if yoe > 0 and total_months > (yoe * 12 + 36):
        return True, f"career history totals {total_months}mo but years_of_experience={yoe}"

    # Rule 3: end_date before start_date
    for ch in history:
        sd = ch.get('start_date', '') or ''
        ed = ch.get('end_date', '') or ''
        if sd and ed and ed < sd and not ch.get('is_current', False):
            return True, f"end_date {ed} before start_date {sd}"

    # Rule 4: career history present but years_of_experience = 0
    if total_months > 0 and yoe == 0:
        return True, "career history present but years_of_experience=0"

    # Rule 5: claimed experience FAR EXCEEDS career span from first job to now
    starts = [_parse_iso(ch.get('start_date')) for ch in history]
    starts = [s for s in starts if s]
    if starts and yoe > 0:
        span_years = (_REF_DATE - min(starts)).days / 365.25
        if yoe > span_years + 1.5:
            return True, (f"claims {yoe}yr but career spans only ~{span_years:.1f}yr "
                          f"since {min(starts).isoformat()}")

    # Rule 6: a role's duration_months contradicts its own start/end dates
    for ch in history:
        if ch.get('is_current', False):
            continue
        sd = _parse_iso(ch.get('start_date'))
        ed = _parse_iso(ch.get('end_date'))
        if sd and ed:
            real_months = (ed - sd).days / 30.44
            claimed = ch.get('duration_months', None)
            if claimed is not None and abs(real_months - claimed) > 9:
                return True, (f"{ch.get('company','role')}: duration {claimed}mo "
                              f"contradicts dates (~{real_months:.0f}mo)")

    return False, ''

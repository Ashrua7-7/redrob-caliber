"""
evidence.py — skill-tier classification, era-aware LLM-wrapper trap, and
evidence-unit chunking from career_history. Used identically by precompute.py
(to build embeddings) and rank.py (to score skill trust / era penalty).
"""

import re
from datetime import date

# ---------------------------------------------------------------------------
# Skill synonym map for cross-referencing skills against career_history text
# ---------------------------------------------------------------------------
SKILL_SYNONYMS = {
    "rag": ["retrieval augmented generation", "rag pipeline", "retrieval-augmented"],
    "llm fine-tuning": ["fine-tuning", "fine-tuned", "lora", "qlora", "peft", "finetuning"],
    "vector search": ["vector database", "embedding search", "semantic search",
                      "dense retrieval", "ann search"],
    "nlp": ["natural language processing", "text classification", "language model"],
    "recommendation systems": ["recommender system", "recommendation engine",
                                "ranking system", "collaborative filtering"],
    "a/b testing": ["ab test", "a/b test", "experimentation platform"],
    "kubernetes": ["k8s", "container orchestration"],
    "pytorch": ["torch", "libtorch"],
}


def _norm(text):
    return re.sub(r'[^a-z0-9 ]', ' ', (text or '').lower())


def _skill_in_text(skill_name, text):
    nt, ns = _norm(text), _norm(skill_name)
    if ns and ns in nt:
        return True
    for canonical, syns in SKILL_SYNONYMS.items():
        if ns == canonical or ns in syns:
            if any(_norm(s) in nt for s in [canonical] + syns):
                return True
    return False


def classify_skill_tiers(rec):
    """Return {skill_name: (tier, confidence)} where tier in claimed/demonstrated/verified.
    VERIFIED tier uses skill_assessment_scores directly when available
    (platform-administered score = harder to game than self-endorsements)."""
    skills = rec.get('skills', []) or []
    history = rec.get('career_history', []) or []
    profile = rec.get('profile', {}) or {}
    signals = rec.get('redrob_signals', {}) or {}

    career_text = ' '.join((ch.get('description', '') or '') for ch in history)
    full_text = (career_text + ' '
                 + (profile.get('summary', '') or '') + ' '
                 + (profile.get('headline', '') or ''))

    assessment_scores = signals.get('skill_assessment_scores', {}) or {}

    tiers = {}
    for sk in skills:
        name = (sk.get('name', '') or '').strip()
        if not name:
            continue

        assess_val = None
        for k, v in assessment_scores.items():
            if _norm(k) == _norm(name) or _norm(name) in _norm(k):
                assess_val = v
                break

        if assess_val is not None and assess_val >= 60:
            tiers[name] = ('verified', min(1.0, assess_val / 100.0))
            continue

        if not _skill_in_text(name, full_text):
            tiers[name] = ('claimed', 0.20)
            continue

        endorsements = sk.get('endorsements', 0) or 0
        duration = sk.get('duration_months', 0) or 0

        if assess_val is not None and assess_val >= 40:
            tiers[name] = ('verified', assess_val / 100.0)
        elif endorsements >= 4 and duration >= 6:
            tiers[name] = ('verified', 0.85)
        else:
            tiers[name] = ('demonstrated', 0.65)

    return tiers


TIER_WEIGHT = {'claimed': 0.20, 'demonstrated': 0.65, 'verified': 1.0}


def skill_trust_score(rec):
    """0-1 summary of how trustworthy the skills list is overall."""
    tiers = classify_skill_tiers(rec)
    if not tiers:
        return 0.45
    return sum(TIER_WEIGHT[t] * conf for t, conf in tiers.values()) / len(tiers)


# ---------------------------------------------------------------------------
# Era-aware LLM-wrapper trap
# ---------------------------------------------------------------------------
ERA_CUTOFF_YEAR = 2023   # post-2022 = "LLM wrapper era"

WRAPPER_SIGNALS = [
    'langchain', 'llamaindex', 'llama-index', 'openai api', 'anthropic api',
    'chatgpt api', 'gpt-4 api', 'gpt api', 'openai.chat', 'openai.completions',
    'azure openai', 'groq api', 'together api', 'replicate api',
    'haystack', 'flowise', 'chainlit', 'crewai', 'autogen'
]

SUBSTANTIVE_ML_SIGNALS = [
    'trained a model', 'fine-tuned', 'fine-tune', 'finetuned', 'training loop',
    'loss function', 'backprop', 'gradient', 'feature engineering',
    'model architecture', 'attention mechanism', 'transformer architecture',
    'embedding model', 'built a model', 'custom model', 'pretrained',
    'evaluation metric', 'ndcg', 'mrr', 'auc', 'f1 score',
    'data pipeline', 'feature store', 'mlops', 'model serving',
    'vector index', 'faiss', 'approximate nearest', 'ann',
    'recommendation system', 'ranking model', 'retrieval system'
]


def _entry_year(entry):
    """Extract start year from a career_history entry, or None."""
    sd = entry.get('start_date') or entry.get('start_year', '')
    if not sd:
        return None
    m = re.search(r'(20[0-9]{2}|19[0-9]{2})', str(sd))
    return int(m.group(1)) if m else None


def era_aware_wrapper_penalty(rec):
    """
    Returns a penalty multiplier in [0.3, 1.0].
    1.0  = no wrapper concern
    0.3  = likely pure post-2023 wrapper engineer, no pre-era ML substance
    Intermediate values when there's mixed evidence.
    """
    history = rec.get('career_history', []) or []
    if not history:
        return 1.0

    pre_era_entries, post_era_entries = [], []
    for entry in history:
        yr = _entry_year(entry)
        desc = _norm(entry.get('description', '') or '')
        if yr is None:
            continue
        if yr < ERA_CUTOFF_YEAR:
            pre_era_entries.append(desc)
        else:
            post_era_entries.append(desc)

    if not post_era_entries:
        return 1.0   # no post-era entries — can't be a wrapper-only candidate

    post_text = ' '.join(post_era_entries)
    pre_text = ' '.join(pre_era_entries)

    wrapper_hits = sum(1 for s in WRAPPER_SIGNALS if s in post_text)
    substance_pre = sum(1 for s in SUBSTANTIVE_ML_SIGNALS if s in pre_text)
    substance_post = sum(1 for s in SUBSTANTIVE_ML_SIGNALS if s in post_text)
    substance_total = substance_pre + substance_post

    if wrapper_hits == 0:
        return 1.0

    if substance_total >= 4:
        return 0.90
    if substance_total >= 2:
        return 0.75
    if pre_text and substance_pre >= 1:
        return 0.80

    if not pre_era_entries:
        return 0.30   # pure post-2023 wrapper engineer
    return 0.55       # mixed but low substance


# ---------------------------------------------------------------------------
# Evidence chunking — used by precompute.py to build bi-encoder/cross-encoder
# input text. Never reads the skills list — only career_history + summary.
# ---------------------------------------------------------------------------

def get_evidence_entries(rec):
    history = rec.get('career_history', []) or []
    history_sorted = sorted(
        history,
        key=lambda c: (c.get('start_date') or c.get('start_year', '') or ''),
        reverse=True
    )
    entries = []
    for ch in history_sorted[:4]:  # 4 most recent jobs
        title = ch.get('title', '') or ''
        company = ch.get('company', '') or ''
        desc = ch.get('description', '') or ''
        if desc:
            entries.append((title, company, desc))
    profile = rec.get('profile', {}) or {}
    summary = profile.get('summary', '') or ''
    if summary:
        entries.append(('', '', summary))
    return entries


def chunk_text(text, max_chars=600):
    pieces = re.split(r'[\n\u2022]|(?<=[.!?])\s{1,3}(?=[A-Z])', text)
    pieces = [p.strip() for p in pieces if len(p.strip()) > 15]
    return pieces[:2] if pieces else [text[:max_chars]]


def build_evidence_units(candidates_list):
    """Returns (evidence_records, evidence_spans). evidence_records is a flat
    list of {'candidate_idx', 'text'} dicts; evidence_spans[i] = (start, end)
    slice into evidence_records for candidate i."""
    records, spans = [], []
    for i, rec in enumerate(candidates_list):
        start = len(records)
        for title, company, desc in get_evidence_entries(rec):
            prefix = f'{title} at {company}: ' if (title or company) else ''
            for chunk in chunk_text(desc):
                records.append({'candidate_idx': i, 'text': (prefix + chunk).strip()})
        spans.append((start, len(records)))
    return records, spans

"""Optional semantic layer using sentence-transformers.

Auto-activated when the package is installed. Two jobs:
1. Whole-document semantic similarity (paraphrase-aware cosine).
2. Paraphrase evidence: detects JD skills the candidate clearly has
   but never named explicitly.
"""
from __future__ import annotations

import re

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"   # ~90MB, downloaded on first use
_model_cache = None


def is_available() -> bool:
    """True if sentence-transformers is installed."""
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def is_model_downloaded() -> bool:
    """True if the model is already cached locally (no download needed)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(
            repo_id=f"sentence-transformers/{MODEL_NAME}",
            filename="config.json",
        )
        return cached is not None
    except Exception:
        return False


def get_model():
    """Load (and cache in memory) the sentence-transformer model."""
    global _model_cache
    if _model_cache is None:
        from sentence_transformers import SentenceTransformer
        _model_cache = SentenceTransformer(MODEL_NAME)
    return _model_cache


def semantic_similarity(resume: str, jd: str) -> float:
    emb = get_model().encode(
        [resume[:6000], jd[:6000]], normalize_embeddings=True
    )
    return float(np.clip(emb[0] @ emb[1], 0.0, 1.0))


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?\u2022\n])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) > 15]


def paraphrase_matches(
    resume_text: str,
    missing_skills: list[str],
    threshold: float = 0.45,
) -> list[tuple[str, str, float]]:
    """For each missing JD skill, find its best-matching resume sentence."""
    chunks = sentence_split(resume_text)
    if not chunks or not missing_skills:
        return []

    model = get_model()
    chunk_emb = model.encode(chunks, normalize_embeddings=True)
    skill_emb = model.encode(missing_skills, normalize_embeddings=True)
    sims = skill_emb @ chunk_emb.T   # (n_skills, n_chunks)

    out = []
    for i, skill in enumerate(missing_skills):
        j = int(sims[i].argmax())
        score = float(sims[i, j])
        if score >= threshold:
            out.append((skill, chunks[j][:140], round(score, 2)))
    return out
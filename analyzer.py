from __future__ import annotations
import ai_engine
import vector_store
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills_db import ALL_SKILLS, SKILL_ALIASES, SKILL_CATEGORIES
import semantic


STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "this", "that", "these", "those", "it",
    "its", "we", "you", "they", "he", "she", "our", "your", "their", "i", "me",
    "my", "not", "no", "yes", "than", "then", "so", "such", "also", "into",
    "about", "over", "after", "before", "between", "through", "during", "under",
}

EDU_PATTERNS = [
    r"\b(ph\.?d|doctorate)\b",
    r"\b(m\.?s|m\.?sc|master'?s|mba|m\.?tech|m\.?eng)\b",
    r"\b(b\.?s|b\.?sc|bachelor'?s|b\.?tech|b\.?eng|b\.?a)\b",
    r"\b(associate'?s|diploma)\b",
]
EDU_LEVEL = {"phd": 5, "master": 4, "bachelor": 3, "associate": 2, "diploma": 1}


from typing import Optional


@dataclass
class AnalysisResult:
    match_percent: float
    cosine_score: float
    semantic_score: float
    skill_coverage: float
    matched_skills: list[str]
    missing_skills: list[str]
    extra_skills: list[str]
    matched_by_category: dict[str, list[str]]
    missing_by_category: dict[str, list[str]]
    resume_keywords: list[tuple[str, float]]
    jd_keywords: list[tuple[str, float]]
    overlapping_terms: list[tuple[str, float]]
    resume_word_count: int
    jd_word_count: int
    sections_found: list[str] = field(default_factory=list)
    years_experience: float = 0.0
    education_level: str = "Unknown"
    contact_info: dict = field(default_factory=dict)
    paraphrase_hits: list[tuple[str, str, float]] = field(default_factory=list)
    semantic_used: bool = False
    ai_score: Optional[dict] = None
    ai_parsed: Optional[dict] = None
    ai_summary: str = ""
    ai_used: bool = False

# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def extract_pdf_text(file) -> str:
    pages = []
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return clean_text("\n".join(pages))


def extract_docx_text(file) -> str:
    from docx import Document
    doc = Document(file)
    return clean_text("\n".join(p.text for p in doc.paragraphs))


def extract_any(file, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        return extract_pdf_text(file)
    if name.endswith(".docx"):
        return extract_docx_text(file)
    if name.endswith(".txt"):
        return clean_text(file.read().decode("utf-8", errors="ignore"))
    raise ValueError(f"Unsupported file type: {filename}")


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in normalize(text).split() if t not in STOPWORDS and len(t) > 1]


# ---------------------------------------------------------------------------
# Structured extractors
# ---------------------------------------------------------------------------
def extract_contact(text: str) -> dict:
    info = {}
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = re.search(r"(\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}", text)
    linkedin = re.search(r"linkedin\.com/in/[\w-]+", text, re.I)
    github = re.search(r"github\.com/[\w-]+", text, re.I)
    if email: info["email"] = email.group()
    if phone: info["phone"] = phone.group().strip()
    if linkedin: info["linkedin"] = linkedin.group()
    if github: info["github"] = github.group()
    return info


def extract_years_experience(text: str) -> float:
    """Best-effort: sum date ranges + explicit '5 years' mentions."""
    # Explicit mentions
    explicit = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience", text, re.I)
    if explicit:
        return max(float(x) for x in explicit)

    # Date ranges like "2019 - 2023" or "Jan 2020 - Present"
    ranges = re.findall(
        r"(\d{4})\s*[-–—to]+\s*(\d{4}|present|current|now)",
        text, re.I,
    )
    total_months = 0
    current_year = datetime.now().year
    for start, end in ranges:
        try:
            s = int(start)
            e = current_year if end.lower() in {"present", "current", "now"} else int(end)
            if 1970 < s <= current_year and s <= e <= current_year + 1:
                total_months += (e - s) * 12
        except ValueError:
            continue
    return round(total_months / 12, 1)


def extract_education_level(text: str) -> str:
    lower = text.lower()
    if re.search(r"\b(ph\.?d|doctorate)\b", lower): return "PhD"
    if re.search(r"\b(m\.?s|m\.?sc|master'?s|mba|m\.?tech|m\.?eng)\b", lower): return "Master's"
    if re.search(r"\b(b\.?s|b\.?sc|bachelor'?s|b\.?tech|b\.?eng|b\.?a)\b", lower): return "Bachelor's"
    if re.search(r"\b(associate'?s|diploma)\b", lower): return "Associate/Diploma"
    return "Not detected"


def detect_sections(resume_text: str) -> list[str]:
    headers = [
        "experience", "work experience", "employment", "education", "skills",
        "projects", "certifications", "summary", "objective", "publications",
        "awards", "volunteer", "languages",
    ]
    found = []
    lower = resume_text.lower()
    for h in headers:
        if re.search(rf"(^|\n)\s*{re.escape(h)}\s*[:\n]", lower):
            found.append(h.title())
    return found


# ---------------------------------------------------------------------------
# Skill extraction
# ---------------------------------------------------------------------------
def _skill_patterns() -> list[tuple[str, re.Pattern]]:
    skills = sorted(set(ALL_SKILLS) | set(SKILL_ALIASES.keys()), key=len, reverse=True)
    return [
        (s, re.compile(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", re.IGNORECASE))
        for s in skills
    ]


_PATTERNS = None


def extract_skills(text: str) -> set[str]:
    global _PATTERNS
    if _PATTERNS is None:
        _PATTERNS = _skill_patterns()
    found: set[str] = set()
    for raw, pat in _PATTERNS:
        if pat.search(text):
            found.add(SKILL_ALIASES.get(raw.lower(), raw.lower()))
    return found


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _tfidf_pair(resume: str, jd: str):
    docs = [normalize(resume), normalize(jd)]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, max_features=5000, stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.\-]{1,}\b",
    )
    matrix = vectorizer.fit_transform(docs)
    vocab = np.array(vectorizer.get_feature_names_out())
    r_vec = matrix[0].toarray().ravel()
    j_vec = matrix[1].toarray().ravel()
    score = float(cosine_similarity(matrix[0], matrix[1])[0, 0])
    return score, vocab, r_vec, j_vec


def top_weighted(vocab: np.ndarray, weights: np.ndarray, k: int = 15) -> list[tuple[str, float]]:
    idx = np.argsort(weights)[::-1]
    out = []
    for i in idx:
        if weights[i] <= 0: break
        out.append((str(vocab[i]), float(weights[i])))
        if len(out) >= k: break
    return out


def analyze(resume_text: str, jd_text: str,
            use_semantic: bool = True,
            use_ai: bool = False) -> AnalysisResult:
    """The `analyze` function takes two strings representing a resume and a job description, optional boolean flags for using semantic analysis and AI scoring, and returns an `AnalysisResult` object containing various metrics and details about the match between the resume and job description."""
    if not resume_text.strip():
        raise ValueError("Resume text is empty. Check the PDF or paste content.")
    if not jd_text.strip():
        raise ValueError("Job description is empty.")

    cosine, vocab, r_vec, j_vec = _tfidf_pair(resume_text, jd_text)

    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    extra = sorted(resume_skills - jd_skills)

    skill_coverage = len(matched) / len(jd_skills) if jd_skills else cosine

    # Semantic scoring
    semantic_score = 0.0
    paraphrase_hits: list[tuple[str, str, float]] = []
    semantic_used = False
    if use_semantic and semantic.is_available():
        try:
            semantic_score = semantic.semantic_similarity(resume_text, jd_text)
            paraphrase_hits = semantic.paraphrase_matches(resume_text, missing[:20])
            semantic_used = True
        except Exception:
            semantic_used = False

    # AI scoring (LLM)
    ai_score_dict = None
    ai_parsed_dict = None
    ai_summary_text = ""
    ai_used = False
    ai_fit_pct = 0.0
    if use_ai and ai_engine.is_available():
        try:
            parsed = ai_engine.parse_resume(resume_text)
            ai_result = ai_engine.ai_score_candidate(resume_text, jd_text, parsed)
            ai_summary_text = ai_engine.quick_summary(resume_text, jd_text)
            if parsed:
                ai_parsed_dict = parsed.model_dump()
            if ai_result:
                ai_score_dict = ai_result.model_dump()
                ai_fit_pct = ai_result.overall_fit_score / 100.0
                ai_used = True
        except Exception as e:
            print(f"[analyze] AI layer failed: {e}")

    # Blended weighting
    if ai_used and semantic_used:
        # Full stack: AI judgment weighted highest
        match_percent = 100.0 * (
            0.40 * ai_fit_pct +
            0.30 * skill_coverage +
            0.15 * semantic_score +
            0.15 * cosine
        )
    elif semantic_used:
        match_percent = 100.0 * (
            0.45 * skill_coverage + 0.25 * cosine + 0.30 * semantic_score
        )
    else:
        match_percent = 100.0 * (0.55 * skill_coverage + 0.45 * cosine)
    match_percent = float(np.clip(match_percent, 0, 100))

    matched_by_cat: dict[str, list[str]] = defaultdict(list)
    missing_by_cat: dict[str, list[str]] = defaultdict(list)
    for cat, skills in SKILL_CATEGORIES.items():
        for s in skills:
            if s in matched: matched_by_cat[cat].append(s)
            elif s in missing: missing_by_cat[cat].append(s)

    overlap_weights = np.minimum(r_vec, j_vec)
        # Auto-index into vector DB for future RAG queries
    try:
        candidate_name_hint = "Candidate"
        if ai_parsed_dict and ai_parsed_dict.get("name"):
            candidate_name_hint = ai_parsed_dict["name"]
        elif extract_contact(resume_text).get("email"):
            candidate_name_hint = extract_contact(resume_text)["email"].split("@")[0]
        vector_store.add_candidate(
            name=candidate_name_hint,
            resume_text=resume_text,
            metadata={
                "match_pct": round(match_percent, 1),
                "years": extract_years_experience(resume_text),
                "education": extract_education_level(resume_text),
            },
        )
    except Exception as e:
        print(f"[vector_store] indexing failed: {e}")
        
    return AnalysisResult(
        match_percent=round(match_percent, 1),
        cosine_score=round(cosine * 100, 1),
        semantic_score=round(semantic_score * 100, 1),
        skill_coverage=round(skill_coverage * 100, 1),
        matched_skills=matched,
        missing_skills=missing,
        extra_skills=extra,
        matched_by_category=dict(matched_by_cat),
        missing_by_category=dict(missing_by_cat),
        resume_keywords=top_weighted(vocab, r_vec),
        jd_keywords=top_weighted(vocab, j_vec),
        overlapping_terms=top_weighted(vocab, overlap_weights, k=20),
        resume_word_count=len(tokenize(resume_text)),
        jd_word_count=len(tokenize(jd_text)),
        sections_found=detect_sections(resume_text),
        years_experience=extract_years_experience(resume_text),
        education_level=extract_education_level(resume_text),
        contact_info=extract_contact(resume_text),
        paraphrase_hits=paraphrase_hits,
        semantic_used=semantic_used,
        ai_score=ai_score_dict,
        ai_parsed=ai_parsed_dict,
        ai_summary=ai_summary_text,
        ai_used=ai_used,
    )
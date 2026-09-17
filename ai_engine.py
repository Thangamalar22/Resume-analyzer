"""LLM-powered analysis using Groq (free tier)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

GROQ_MODEL = "llama-3.3-70b-versatile"  # Fast + smart, free on Groq
_client = None


def is_available() -> bool:
    """True if Groq API key is configured."""
    return bool(os.getenv("GROQ_API_KEY"))


def get_client():
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _client


# ---------------------------------------------------------------------------
# Structured schemas (Pydantic ensures the LLM returns clean data)
# ---------------------------------------------------------------------------
class ParsedResume(BaseModel):
    name: str = Field(default="Unknown", description="Full name")
    email: str = Field(default="", description="Email address")
    phone: str = Field(default="", description="Phone number")
    location: str = Field(default="", description="City / country")
    summary: str = Field(default="", description="1-2 sentence professional summary")
    total_years_experience: float = Field(default=0.0, description="Total professional YOE")
    current_role: str = Field(default="", description="Most recent job title")
    top_skills: list[str] = Field(default_factory=list, description="Top 10 technical skills")
    soft_skills: list[str] = Field(default_factory=list, description="Soft skills evident from resume")
    education: list[str] = Field(default_factory=list, description="Degrees + institutions")
    key_projects: list[str] = Field(default_factory=list, description="Notable projects (name + one-liner)")
    achievements: list[str] = Field(default_factory=list, description="Awards, publications, notable wins")
    industries: list[str] = Field(default_factory=list, description="Industries worked in")


class AIScoring(BaseModel):
    overall_fit_score: int = Field(description="0-100 overall fit score")
    technical_fit_score: int = Field(description="0-100 technical skill alignment")
    experience_fit_score: int = Field(description="0-100 experience level alignment")
    culture_fit_score: int = Field(description="0-100 soft-skill / culture signal")
    verdict: str = Field(description="One of: 'Strong Fit', 'Good Fit', 'Partial Fit', 'Weak Fit'")
    strengths: list[str] = Field(description="3-5 specific strengths for this role")
    gaps: list[str] = Field(description="3-5 specific gaps for this role")
    reasoning: str = Field(description="2-3 paragraph recruiter-style justification")
    red_flags: list[str] = Field(default_factory=list, description="Concerns worth flagging")
    green_flags: list[str] = Field(default_factory=list, description="Standout positives")


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
def _call_llm(system: str, user: str, temperature: float = 0.2,
              json_mode: bool = True) -> str:
    """Call Groq chat completion. Returns raw string."""
    client = get_client()
    kwargs = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": 2048,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_resume(resume_text: str) -> Optional[ParsedResume]:
    """Extract structured data from unstructured resume text."""
    system = (
        "You are an expert resume parser. Extract information from resumes "
        "and return ONLY valid JSON matching the requested schema. "
        "Do not invent data — leave fields empty if not present."
    )
    schema = ParsedResume.model_json_schema()
    user = (
        f"Extract structured data from this resume.\n\n"
        f"Return JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"RESUME TEXT:\n{resume_text[:8000]}"
    )
    try:
        raw = _call_llm(system, user, temperature=0.1)
        data = json.loads(raw)
        return ParsedResume(**data)
    except Exception as e:
        print(f"[parse_resume] Error: {e}")
        return None


def ai_score_candidate(resume_text: str, jd_text: str,
                       parsed: Optional[ParsedResume] = None) -> Optional[AIScoring]:
    """LLM plays the role of a senior recruiter, scores + justifies fit."""
    system = (
        "You are a senior technical recruiter with 15 years of experience. "
        "You evaluate candidates rigorously but fairly. Cite specific evidence "
        "from the resume in your reasoning. Return ONLY valid JSON."
    )

    parsed_context = ""
    if parsed:
        parsed_context = (
            f"\n\nSTRUCTURED CANDIDATE PROFILE:\n"
            f"- Name: {parsed.name}\n"
            f"- Experience: {parsed.total_years_experience} years\n"
            f"- Current role: {parsed.current_role}\n"
            f"- Top skills: {', '.join(parsed.top_skills)}\n"
            f"- Education: {'; '.join(parsed.education)}\n"
        )

    schema = AIScoring.model_json_schema()
    user = (
        f"Evaluate this candidate against the job description.\n\n"
        f"JOB DESCRIPTION:\n{jd_text[:4000]}\n\n"
        f"RESUME:\n{resume_text[:6000]}"
        f"{parsed_context}\n\n"
        f"Return JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Scoring guidance:\n"
        f"- 85-100 = Strong Fit (interview immediately)\n"
        f"- 70-84  = Good Fit (worth screening call)\n"
        f"- 50-69  = Partial Fit (coachable gaps)\n"
        f"- 0-49   = Weak Fit (misalignment)\n"
        f"Be honest. Cite specific resume evidence in reasoning."
    )
    try:
        raw = _call_llm(system, user, temperature=0.3)
        data = json.loads(raw)
        return AIScoring(**data)
    except Exception as e:
        print(f"[ai_score_candidate] Error: {e}")
        return None


def quick_summary(resume_text: str, jd_text: str) -> str:
    """One-paragraph verdict for hiring manager (fast, no JSON overhead)."""
    system = (
        "You are a senior recruiter. Write a single crisp paragraph "
        "(80-120 words) recommending whether to interview this candidate. "
        "Be direct, cite 2-3 specific reasons."
    )
    user = (
        f"JOB DESCRIPTION:\n{jd_text[:3000]}\n\n"
        f"RESUME:\n{resume_text[:5000]}\n\n"
        f"Write the recommendation."
    )
    try:
        return _call_llm(system, user, temperature=0.4, json_mode=False).strip()
    except Exception as e:
        return f"(AI summary unavailable: {e})"

def answer_with_evidence(
    question: str,
    evidence_chunks: list[dict],
    candidate_name: str = "the candidate",
) -> str:
    """Answer a question using retrieved resume chunks as grounded context."""
    if not evidence_chunks:
        return "No relevant evidence found in the resume(s)."

    context = "\n\n".join([
        f"[{i+1}] (from {c.get('name', 'Unknown')}, similarity={c.get('similarity')})\n"
        f"{c['chunk']}"
        for i, c in enumerate(evidence_chunks)
    ])

    system = (
        "You are a senior recruiter answering questions about candidates. "
        "Answer using ONLY the provided evidence. Cite evidence numbers like [1], [2]. "
        "If the evidence doesn't answer the question, say so honestly. "
        "Be concise (2-4 sentences)."
    )
    user = (
        f"QUESTION about {candidate_name}: {question}\n\n"
        f"EVIDENCE from resume(s):\n{context}\n\n"
        f"Answer the question with citations."
    )
    try:
        return _call_llm(system, user, temperature=0.2, json_mode=False).strip()
    except Exception as e:
        return f"(Answer generation failed: {e})"


def rank_candidates_for_query(
    query: str,
    candidates: list[dict],
) -> str:
    """LLM ranks + explains a shortlist of candidates for a natural-language brief."""
    if not candidates:
        return "No candidates match this query."

    profiles = "\n\n".join([
        f"[{i+1}] {c['name']} (similarity {c.get('similarity')})\n"
        f"Preview: {c['preview']}"
        for i, c in enumerate(candidates)
    ])
    system = (
        "You are a senior technical recruiter. Rank the given candidates "
        "against the hiring brief and justify briefly. Cite candidates by number."
    )
    user = (
        f"HIRING BRIEF: {query}\n\n"
        f"CANDIDATES:\n{profiles}\n\n"
        f"Provide a ranked shortlist with 1-2 sentence justification each. "
        f"Format as a numbered markdown list."
    )
    try:
        return _call_llm(system, user, temperature=0.3, json_mode=False).strip()
    except Exception as e:
        return f"(Ranking failed: {e})"
# ---------------------------------------------------------------------------
# Phase 3 — Generative outputs
# ---------------------------------------------------------------------------
class InterviewQuestions(BaseModel):
    technical: list[str] = Field(description="3-4 technical questions probing gaps + strengths")
    behavioral: list[str] = Field(description="2-3 behavioral / situational questions")
    role_specific: list[str] = Field(description="2 questions specific to this JD's context")


def generate_interview_questions(
    resume_text: str, jd_text: str,
    matched_skills: list[str], missing_skills: list[str],
) -> Optional[InterviewQuestions]:
    """Generate personalized interview questions based on gaps + strengths."""
    system = (
        "You are a senior technical interviewer. Generate incisive, specific "
        "interview questions tailored to the candidate's resume and the role. "
        "Probe both strengths (to verify depth) and gaps (to test learning agility). "
        "Avoid generic questions. Return ONLY valid JSON."
    )
    schema = InterviewQuestions.model_json_schema()
    user = (
        f"JOB DESCRIPTION (excerpt):\n{jd_text[:2500]}\n\n"
        f"RESUME (excerpt):\n{resume_text[:4000]}\n\n"
        f"Matched skills: {', '.join(matched_skills[:15]) or 'none'}\n"
        f"Missing skills (gaps): {', '.join(missing_skills[:15]) or 'none'}\n\n"
        f"Generate questions in this JSON schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Guidelines:\n"
        f"- Technical questions should test claimed skills with specific scenarios\n"
        f"- At least one technical question should probe a missing skill "
        f"(assess learning ability, not just knowledge)\n"
        f"- Behavioral questions should reference the candidate's actual experience level\n"
        f"- Role-specific questions must tie to concrete JD requirements"
    )
    try:
        raw = _call_llm(system, user, temperature=0.5)
        return InterviewQuestions(**json.loads(raw))
    except Exception as e:
        print(f"[generate_interview_questions] {e}")
        return None


def generate_candidate_feedback(
    candidate_name: str,
    role: str,
    verdict: str,       # "advance" | "reject" | "hold"
    strengths: list[str],
    gaps: list[str],
    tone: str = "warm",  # "warm" | "formal" | "brief"
) -> str:
    """Draft a candidate-facing feedback email."""
    verdict_prompts = {
        "advance": "invite them to the next interview round",
        "reject":  "respectfully decline while leaving the door open for future roles",
        "hold":    "let them know they are strong but on hold pending other candidates",
    }
    outcome_msg = verdict_prompts.get(verdict, verdict_prompts["hold"])

    system = (
        "You are a thoughtful HR / talent partner. Write candidate-facing "
        "feedback that is honest, specific, and human. "
        "Avoid corporate jargon. Never use the word 'unfortunately'."
    )
    user = (
        f"Write an email to {candidate_name} for the '{role}' role.\n"
        f"Outcome: {outcome_msg}.\n"
        f"Tone: {tone}.\n\n"
        f"Reference specifics:\n"
        f"- Strengths noticed: {', '.join(strengths[:5]) or 'general fit'}\n"
        f"- Areas to grow: {', '.join(gaps[:4]) or 'none major'}\n\n"
        f"Constraints:\n"
        f"- 120-180 words\n"
        f"- Include subject line as: 'Subject: ...'\n"
        f"- Sign as 'Talent Team'\n"
        f"- No emojis unless tone=warm"
    )
    try:
        return _call_llm(system, user, temperature=0.6, json_mode=False).strip()
    except Exception as e:
        return f"(Feedback generation failed: {e})"


def generate_hiring_manager_brief(
    candidate_name: str,
    role: str,
    match_pct: float,
    verdict: str,
    ai_reasoning: str,
    strengths: list[str],
    gaps: list[str],
) -> str:
    """Slack/email-ready summary for the hiring manager."""
    system = (
        "You are a recruiter briefing a busy hiring manager. Be direct, "
        "scannable, and actionable. Use bullet points. No fluff."
    )
    user = (
        f"Draft a hiring-manager brief for:\n"
        f"Candidate: {candidate_name}\n"
        f"Role: {role}\n"
        f"Overall match: {match_pct}% ({verdict})\n\n"
        f"Reasoning to distill: {ai_reasoning[:1500]}\n\n"
        f"Key strengths: {'; '.join(strengths[:5])}\n"
        f"Key gaps: {'; '.join(gaps[:5])}\n\n"
        f"Format (markdown):\n"
        f"**{candidate_name} — {role}** — recommendation in ONE sentence\n"
        f"**Why:** 3 bullets\n"
        f"**Watch-outs:** 2 bullets\n"
        f"**Next step:** 1 concrete action"
    )
    try:
        return _call_llm(system, user, temperature=0.3, json_mode=False).strip()
    except Exception as e:
        return f"(Brief generation failed: {e})"


def generate_candidate_coaching(
    resume_text: str,
    jd_text: str,
    missing_skills: list[str],
    gaps: list[str],
) -> str:
    """Private coaching notes: how the candidate can strengthen fit."""
    system = (
        "You are a career coach. Give the candidate concrete, actionable "
        "advice on how to become a stronger fit for the target role. "
        "Be specific — recommend resources, projects, framing changes."
    )
    user = (
        f"TARGET ROLE:\n{jd_text[:2000]}\n\n"
        f"CANDIDATE RESUME:\n{resume_text[:3500]}\n\n"
        f"Missing hard skills: {', '.join(missing_skills[:10])}\n"
        f"Recruiter-noted gaps: {'; '.join(gaps[:5])}\n\n"
        f"Write coaching notes in markdown with sections:\n"
        f"### 🎯 Quick wins (do this week)\n"
        f"### 📚 Skills to build (30-60 days)\n"
        f"### ✍️ Resume framing tweaks\n"
        f"### 🚀 Portfolio project ideas\n"
        f"Keep total under 350 words. Be specific, no clichés."
    )
    try:
        return _call_llm(system, user, temperature=0.5, json_mode=False).strip()
    except Exception as e:
        return f"(Coaching generation failed: {e})"


def run_full_agent(
    candidate_name: str,
    role: str,
    resume_text: str,
    jd_text: str,
    res_dict: dict,
) -> dict:
    """Multi-step AI agent — runs every generative step and returns a bundle."""
    ai = res_dict.get("ai_score") or {}
    strengths = ai.get("strengths", [])
    gaps = ai.get("gaps", [])
    reasoning = ai.get("reasoning", "")
    verdict = ai.get("verdict", "Partial Fit")
    match_pct = res_dict.get("match_percent", 0)
    matched = res_dict.get("matched_skills", [])
    missing = res_dict.get("missing_skills", [])

    bundle = {
        "questions": None,
        "feedback_advance": "",
        "feedback_reject": "",
        "manager_brief": "",
        "coaching": "",
    }

    q = generate_interview_questions(resume_text, jd_text, matched, missing)
    if q:
        bundle["questions"] = q.model_dump()

    bundle["manager_brief"] = generate_hiring_manager_brief(
        candidate_name, role, match_pct, verdict, reasoning, strengths, gaps)

    bundle["feedback_advance"] = generate_candidate_feedback(
        candidate_name, role, "advance", strengths, gaps, tone="warm")

    bundle["feedback_reject"] = generate_candidate_feedback(
        candidate_name, role, "reject", strengths, gaps, tone="warm")

    bundle["coaching"] = generate_candidate_coaching(
        resume_text, jd_text, missing, gaps)

    return bundle
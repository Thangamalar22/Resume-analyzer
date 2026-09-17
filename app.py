from __future__ import annotations
import ai_engine
import vector_store
import auth
import dashboard
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analyzer import AnalysisResult, analyze, extract_any
from report import build_pdf
import semantic

st.set_page_config(
    page_title="TalentMatch AI | Resume Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Optional login gate (no-op unless TALENTMATCH_AUTH_ENABLED=true)
_user, _display_name = auth.login_gate()

DB_PATH = Path("screenings.db")


def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS screenings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT, candidate TEXT, role TEXT,
            match_pct REAL, skill_pct REAL, cosine_pct REAL, semantic_pct REAL,
            years REAL, education TEXT, payload TEXT
        )
    """)
    con.commit()
    con.close()

# Cache the ML model across reruns
@st.cache_resource(show_spinner=False)
def _preload_semantic_model():
    if semantic.is_available():
        return semantic.get_model()
    return None


# Warm-load with user feedback
if semantic.is_available() and not semantic.is_model_downloaded():
    with st.status("⏬ First-time setup: downloading semantic AI model "
                   "(~90MB, one-time)…", expanded=True) as status:
        st.write("Downloading `all-MiniLM-L6-v2` from Hugging Face…")
        _preload_semantic_model()
        status.update(label="✅ Semantic model ready", state="complete")
else:
    _preload_semantic_model()  # instant if cached

def save_screening(candidate: str, role: str, res: AnalysisResult):
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO screenings (ts,candidate,role,match_pct,skill_pct,"
        "cosine_pct,semantic_pct,years,education,payload) VALUES "
        "(?,?,?,?,?,?,?,?,?,?)",
        (datetime.now().isoformat(timespec="seconds"), candidate, role,
         res.match_percent, res.skill_coverage, res.cosine_score,
         res.semantic_score, res.years_experience, res.education_level,
         json.dumps({
             "matched": res.matched_skills, "missing": res.missing_skills,
         })),
    )
    con.commit()
    con.close()


def load_history() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT ts,candidate,role,match_pct,skill_pct,semantic_pct,"
        "years,education FROM screenings ORDER BY id DESC LIMIT 50", con)
    con.close()
    return df


init_db()

# ---------------------------------------------------------------------------
# Theme (unchanged, trimmed for space)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 1320px; }
.hero { background: linear-gradient(135deg,#0f172a 0%,#1e293b 60%,#0ea5e9 160%);
        border-radius: 16px; padding: 28px 32px; color:#f8fafc;
        margin-bottom: 18px; border: 1px solid #334155; }
.hero h1 { margin:0 0 6px 0; font-size:1.85rem; letter-spacing:-.03em; }
.hero p { margin:0; color:#cbd5e1; font-size:.98rem; }
.metric-card { background:#0b1220; border:1px solid #1e293b; border-radius:14px;
               padding:16px 18px; color:#e2e8f0; }
.metric-label { color:#94a3b8; font-size:.78rem; text-transform:uppercase;
                letter-spacing:.08em; }
.metric-value { font-size:2rem; font-weight:700;
                font-family:'IBM Plex Mono',monospace; }
.chip { display:inline-block; padding:4px 10px; border-radius:999px;
        font-size:.82rem; margin:3px 4px 3px 0;
        font-family:'IBM Plex Mono',monospace; }
.chip-ok    { background:#064e3b; color:#6ee7b7; border:1px solid #065f46; }
.chip-miss  { background:#4c0519; color:#fda4af; border:1px solid #9f1239; }
.chip-extra { background:#1e3a5f; color:#93c5fd; border:1px solid #1d4ed8; }
.chip-sec   { background:#1e293b; color:#cbd5e1; border:1px solid #334155; }
.chip-warn  { background:#422006; color:#fcd34d; border:1px solid #92400e; }
.hint { color:#94a3b8; font-size:.88rem; }
</style>
""", unsafe_allow_html=True)


def score_color(p): return "#34d399" if p >= 75 else "#fbbf24" if p >= 50 else "#f87171"


def gauge(pct):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=pct,
        number={"suffix": "%", "font": {"size": 42, "color": "#e2e8f0"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#64748b"},
            "bar": {"color": score_color(pct), "thickness": 0.28},
            "bgcolor": "#0f172a", "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#1f2937"},
                {"range": [50, 75], "color": "#283548"},
                {"range": [75, 100], "color": "#1e3a3a"},
            ],
            "threshold": {"line": {"color": "#e2e8f0", "width": 2},
                          "thickness": 0.8, "value": pct},
        },
        title={"text": "Overall match", "font": {"color": "#94a3b8", "size": 14}},
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      height=250, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def chips(items, kind):
    if not items:
        return '<span class="hint">None detected</span>'
    cls = {"ok": "chip-ok", "miss": "chip-miss", "extra": "chip-extra",
           "sec": "chip-sec", "warn": "chip-warn"}[kind]
    return "".join(f'<span class="chip {cls}">{s}</span>' for s in items)


def verdict(pct):
    if pct >= 80: return "Strong fit — advance to interview."
    if pct >= 65: return "Good fit — worth a closer read."
    if pct >= 45: return "Partial fit — skill gaps may be coachable."
    return "Weak fit — missing core requirements."


def result_csv(res):
    rows = ([{"type": "matched", "skill": s} for s in res.matched_skills]
            + [{"type": "missing", "skill": s} for s in res.missing_skills]
            + [{"type": "extra", "skill": s} for s in res.extra_skills])
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _render_ai_studio(res, resume_text, jd_text, candidate_name, role_name):
    """The generative AI outputs panel."""
    st.markdown("### ✨ AI Studio — Generate everything")
    st.caption(
        "Auto-drafts interview questions, feedback emails, hiring-manager "
        "briefs, and candidate coaching notes. Every output is editable + exportable."
    )

    # Cache bundle in session so we don't re-generate on every rerun
    bundle_key = f"ai_bundle_{candidate_name}_{role_name}"
    if bundle_key not in st.session_state:
        st.session_state[bundle_key] = None

    col_run1, col_run2 = st.columns([2, 1])
    with col_run1:
        if st.button("🤖 Run AI agent — generate everything",
                     type="primary", use_container_width=True,
                     key=f"agent_run_{bundle_key}"):
            with st.spinner("AI agent working… (5 LLM calls, ~15-25 seconds)"):
                st.session_state[bundle_key] = ai_engine.run_full_agent(
                    candidate_name, role_name, resume_text, jd_text,
                    res_dict={
                        "ai_score": res.ai_score,
                        "match_percent": res.match_percent,
                        "matched_skills": res.matched_skills,
                        "missing_skills": res.missing_skills,
                    },
                )
    with col_run2:
        if st.button("Clear generated content", use_container_width=True,
                     key=f"agent_clear_{bundle_key}"):
            st.session_state[bundle_key] = None
            st.rerun()

    bundle = st.session_state.get(bundle_key)
    if not bundle:
        st.info(
            "Click **Run AI agent** to generate interview questions, "
            "feedback emails, coaching notes, and a hiring-manager brief "
            "in one shot."
        )
        return

    # ---------------- Interview Questions ----------------
    st.markdown("---")
    st.markdown("## 🎤 Interview Questions")
    q = bundle.get("questions")
    if q:
        qc1, qc2, qc3 = st.columns(3)
        with qc1:
            st.markdown("**💻 Technical**")
            for i, question in enumerate(q.get("technical", []), 1):
                st.markdown(f"{i}. {question}")
        with qc2:
            st.markdown("**🧠 Behavioral**")
            for i, question in enumerate(q.get("behavioral", []), 1):
                st.markdown(f"{i}. {question}")
        with qc3:
            st.markdown("**🎯 Role-specific**")
            for i, question in enumerate(q.get("role_specific", []), 1):
                st.markdown(f"{i}. {question}")
    else:
        st.warning("Interview question generation failed.")

    # ---------------- Hiring Manager Brief ----------------
    st.markdown("---")
    st.markdown("## 📧 Hiring Manager Brief")
    st.markdown(bundle.get("manager_brief", "_(empty)_"))
    st.text_area("Copy-ready version", value=bundle.get("manager_brief", ""),
                 height=180, key=f"mgr_brief_{bundle_key}")

    # ---------------- Candidate Feedback ----------------
    st.markdown("---")
    st.markdown("## ✍️ Candidate Feedback Emails")
    fb_tab1, fb_tab2 = st.tabs(["✅ Advance", "🚫 Polite Decline"])
    with fb_tab1:
        st.text_area("Advance email", value=bundle.get("feedback_advance", ""),
                     height=280, key=f"fb_adv_{bundle_key}")
    with fb_tab2:
        st.text_area("Decline email", value=bundle.get("feedback_reject", ""),
                     height=280, key=f"fb_rej_{bundle_key}")

    # ---------------- Coaching ----------------
    st.markdown("---")
    st.markdown("## 🎓 Candidate Coaching Notes")
    st.markdown(bundle.get("coaching", "_(empty)_"))

    # ---------------- Export bundle ----------------
    st.markdown("---")
    md = _bundle_to_markdown(candidate_name, role_name, res, bundle)
    st.download_button(
        "📥 Download complete brief (Markdown)",
        data=md.encode("utf-8"),
        file_name=f"talentmatch_brief_{candidate_name.replace(' ', '_')}.md",
        mime="text/markdown",
        use_container_width=True,
        key=f"dl_bundle_{bundle_key}",
    )


def _bundle_to_markdown(candidate, role, res, bundle) -> str:
    ai = res.ai_score or {}
    q = bundle.get("questions") or {}
    lines = [
        f"# TalentMatch AI Brief — {candidate}",
        f"**Role:** {role}",
        f"**Overall match:** {res.match_percent}%  ·  "
        f"**AI verdict:** {ai.get('verdict', 'N/A')}",
        "",
        "## 🤖 AI Reasoning",
        ai.get("reasoning", ""),
        "",
        "## 📧 Hiring Manager Brief",
        bundle.get("manager_brief", ""),
        "",
        "## 🎤 Interview Questions",
        "### Technical",
        *[f"- {x}" for x in q.get("technical", [])],
        "",
        "### Behavioral",
        *[f"- {x}" for x in q.get("behavioral", [])],
        "",
        "### Role-specific",
        *[f"- {x}" for x in q.get("role_specific", [])],
        "",
        "## ✍️ Feedback — Advance",
        bundle.get("feedback_advance", ""),
        "",
        "## ✍️ Feedback — Decline",
        bundle.get("feedback_reject", ""),
        "",
        "## 🎓 Candidate Coaching Notes",
        bundle.get("coaching", ""),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🎯 TalentMatch AI</h1>
    <p>End-to-end AI recruiting assistant · <b>LLM reasoning</b> · <b>RAG over talent pool</b>
         · <b>Auto-generated interview questions & emails</b> · <b>Zero-cost stack</b>.</p>
    <div style="margin-top:14px; display:flex; gap:10px; flex-wrap:wrap;">
        <span class="chip chip-ok">🤖 Llama 3.3 · Groq</span>
        <span class="chip chip-extra">🧠 MiniLM Embeddings</span>
        <span class="chip chip-extra">🗄 ChromaDB Vector Store</span>
        <span class="chip chip-sec">⚡ Streamlit</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Mode selector
# ---------------------------------------------------------------------------
mode = st.radio(
    "Mode",
    ["🎯 Single candidate", "📚 Batch ranking",
     "🔍 Talent Pool (RAG)", "📊 Analytics", "📜 History"],
    horizontal=True, label_visibility="collapsed",
)
# ===========================================================================
# SINGLE MODE
# ===========================================================================
if mode == "🎯 Single candidate":
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("1. Resume")
        candidate_name = st.text_input("Candidate name (optional)", value="")
        source = st.radio("Input method", ["Upload file", "Paste text"],
                          horizontal=True, label_visibility="collapsed")
        resume_text = ""
        if source == "Upload file":
            f = st.file_uploader("Resume (PDF / DOCX / TXT)",
                                 type=["pdf", "docx", "txt"],
                                 label_visibility="collapsed")
            if f is not None:
                try:
                    resume_text = extract_any(io.BytesIO(f.read()), f.name)
                    st.caption(f"Extracted {len(resume_text.split())} words from `{f.name}`")
                    with st.expander("Preview extracted text"):
                        st.text(resume_text[:4000] + ("…" if len(resume_text) > 4000 else ""))
                except Exception as exc:
                    st.error(f"Could not parse file: {exc}")
        else:
            resume_text = st.text_area("Resume text", height=260,
                                       placeholder="Paste resume…")

    with right:
        st.subheader("2. Job description")
        role_name = st.text_input("Role title (optional)", value="")
        jd_text = st.text_area("Job description", height=300,
                               placeholder="Paste role requirements…",
                               label_visibility="collapsed")

        col_toggle1, col_toggle2 = st.columns(2)
    with col_toggle1:
        use_sem = st.checkbox(
            "🧠 Semantic AI matching",
            value=semantic.is_available(),
            disabled=not semantic.is_available(),
            help="Paraphrase-aware similarity (MiniLM)",
        )
    with col_toggle2:
        use_ai = st.checkbox(
            "🤖 LLM recruiter analysis (Groq)",
            value=ai_engine.is_available(),
            disabled=not ai_engine.is_available(),
            help="LLM parses, scores, and justifies like a recruiter. "
                 "Requires GROQ_API_KEY in .env"
                 if ai_engine.is_available()
                 else "Set GROQ_API_KEY in .env to enable.",
        )
    run = st.button("Analyze match", type="primary",
                use_container_width=True, key="analyze_single")

    if run:
        if not resume_text.strip() or not jd_text.strip():
            st.warning("Provide both a resume and a job description.")
            st.stop()

        with st.spinner("Scoring resume against the role…"):
            try:
               res = analyze(resume_text, jd_text, use_semantic=use_sem, use_ai=use_ai)
            except ValueError as exc:
                st.error(str(exc)); st.stop()

        # Persist
        save_screening(candidate_name or "Anonymous",
                   role_name or "Untitled role", res)

        # Persist for AI Studio access
        st.session_state["last_res"] = res
        st.session_state["last_resume_text"] = resume_text
        st.session_state["last_jd_text"] = jd_text
        st.session_state["last_candidate"] = candidate_name or "Candidate"
        st.session_state["last_role"] = role_name or "Role"

        st.divider()
        st.subheader("Screening report")

        c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
        with c1:
            st.plotly_chart(gauge(res.match_percent), use_container_width=True)
        with c2:
            st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">Skill coverage</div>
                  <div class="metric-value" style="color:{score_color(res.skill_coverage)}">{res.skill_coverage:.0f}%</div>
                  <div class="hint">{len(res.matched_skills)} / {len(res.matched_skills)+len(res.missing_skills)} JD skills</div>
                </div>""", unsafe_allow_html=True)
            st.write("")
            if res.semantic_used:
                st.markdown(f"""
                    <div class="metric-card">
                      <div class="metric-label">Semantic similarity</div>
                      <div class="metric-value">{res.semantic_score:.0f}%</div>
                      <div class="hint">Paraphrase-aware (MiniLM)</div>
                    </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="metric-card">
                      <div class="metric-label">Lexical similarity</div>
                      <div class="metric-value">{res.cosine_score:.0f}%</div>
                      <div class="hint">TF-IDF cosine (1–2 grams)</div>
                    </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">Experience</div>
                  <div class="metric-value">{res.years_experience} yr</div>
                  <div class="hint">Education: {res.education_level}</div>
                </div>""", unsafe_allow_html=True)
            st.write("")
            st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">Recommendation</div>
                  <div style="margin-top:10px;font-size:1.02rem;line-height:1.4">{verdict(res.match_percent)}</div>
                </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown("**Contact info**")
            if res.contact_info:
                for k, v in res.contact_info.items():
                    st.markdown(f"- **{k.title()}:** `{v}`")
            else:
                st.markdown('<span class="hint">Not detected</span>',
                            unsafe_allow_html=True)
            st.markdown("**Detected sections**")
            st.markdown(chips(res.sections_found or ["None"], "sec"),
                        unsafe_allow_html=True)

            tab_labels = ["Matched", "Missing", "Extras", "🧠 Implicit evidence", "Keywords"]
            if res.ai_used:
                tab_labels.insert(0, "🤖 AI Recruiter")
                tab_labels.insert(1, "✨ AI Studio")
        tabs = st.tabs(tab_labels)

        tab_offset = 0
        if res.ai_used:
            with tabs[0]:
                ai = res.ai_score
                parsed = res.ai_parsed

                # AI verdict banner
                verdict_color = {
                    "Strong Fit": "#059669",
                    "Good Fit": "#0891b2",
                    "Partial Fit": "#d97706",
                    "Weak Fit": "#dc2626",
                }.get(ai.get("verdict", ""), "#64748b")

                st.markdown(f"""
                <div style="background:{verdict_color}20;
                            border-left:4px solid {verdict_color};
                            padding:14px 18px; border-radius:8px;
                            margin-bottom:16px;">
                  <div style="color:{verdict_color}; font-weight:600;
                              font-size:1.1rem;">
                    🤖 AI Verdict: {ai.get('verdict', 'N/A')}
                    &nbsp;·&nbsp; {ai.get('overall_fit_score', 0)}/100
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # AI summary
                st.markdown("### 📝 Recruiter Summary")
                st.info(res.ai_summary)

                # Sub-scores
                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    st.metric("Technical Fit", f"{ai.get('technical_fit_score', 0)}/100")
                with sc2:
                    st.metric("Experience Fit", f"{ai.get('experience_fit_score', 0)}/100")
                with sc3:
                    st.metric("Culture Signal", f"{ai.get('culture_fit_score', 0)}/100")

                # Reasoning
                st.markdown("### 💭 AI Reasoning")
                st.markdown(ai.get("reasoning", ""))

                # Strengths / Gaps
                col_s, col_g = st.columns(2)
                with col_s:
                    st.markdown("### ✅ Strengths")
                    for s in ai.get("strengths", []):
                        st.markdown(f"- {s}")
                with col_g:
                    st.markdown("### ⚠️ Gaps")
                    for g in ai.get("gaps", []):
                        st.markdown(f"- {g}")

                # Flags
                if ai.get("green_flags") or ai.get("red_flags"):
                    fc1, fc2 = st.columns(2)
                    with fc1:
                        if ai.get("green_flags"):
                            st.markdown("### 🟢 Green Flags")
                            for f in ai["green_flags"]:
                                st.success(f)
                    with fc2:
                        if ai.get("red_flags"):
                            st.markdown("### 🔴 Red Flags")
                            for f in ai["red_flags"]:
                                st.warning(f)

                # Parsed profile
                if parsed:
                    with st.expander("📋 AI-Parsed Candidate Profile"):
                        pc1, pc2 = st.columns(2)
                        with pc1:
                            st.markdown(f"**Name:** {parsed.get('name', 'N/A')}")
                            st.markdown(f"**Current role:** {parsed.get('current_role', 'N/A')}")
                            st.markdown(f"**Experience:** {parsed.get('total_years_experience', 0)} years")
                            st.markdown(f"**Location:** {parsed.get('location', 'N/A')}")
                            st.markdown(f"**Summary:** {parsed.get('summary', 'N/A')}")
                        with pc2:
                            st.markdown("**Top skills:**")
                            st.markdown(chips(parsed.get("top_skills", []), "ok"),
                                        unsafe_allow_html=True)
                            st.markdown("**Soft skills:**")
                            st.markdown(chips(parsed.get("soft_skills", []), "extra"),
                                        unsafe_allow_html=True)

                        if parsed.get("key_projects"):
                            st.markdown("**Key projects:**")
                            for p in parsed["key_projects"]:
                                st.markdown(f"- {p}")
                        if parsed.get("achievements"):
                            st.markdown("**Achievements:**")
                            for a in parsed["achievements"]:
                                st.markdown(f"- {a}")
            # NEW — AI Studio tab
            with tabs[1]:
                _render_ai_studio(res, resume_text, jd_text,
                                  candidate_name or "Candidate",
                                  role_name or "Role")
            tab_offset = 2

        with tabs[0 + tab_offset]:
            st.markdown(chips(res.matched_skills, "ok"), unsafe_allow_html=True)
            if res.matched_by_category:
                st.dataframe(pd.DataFrame([
                    {"Category": c, "Matched": ", ".join(s), "Count": len(s)}
                    for c, s in res.matched_by_category.items()
                ]), use_container_width=True, hide_index=True)

        with tabs[1 + tab_offset]:
            st.caption("In the JD, not detected on the resume.")
            st.markdown(chips(res.missing_skills, "miss"), unsafe_allow_html=True)
            if res.missing_by_category:
                st.dataframe(pd.DataFrame([
                    {"Category": c, "Missing": ", ".join(s), "Count": len(s)}
                    for c, s in res.missing_by_category.items()
                ]), use_container_width=True, hide_index=True)

        with tabs[2 + tab_offset]:
            st.caption("Resume skills not required by this JD.")
            st.markdown(chips(res.extra_skills, "extra"), unsafe_allow_html=True)

        with tabs[3 + tab_offset]:
            if not res.semantic_used:
                st.info("Enable semantic matching to see implicit skill evidence.")
            elif not res.paraphrase_hits:
                st.markdown('<span class="hint">'
                            'No strong implicit matches found for missing skills.'
                            '</span>', unsafe_allow_html=True)
            else:
                st.caption("Missing JD skills that the resume appears to "
                           "demonstrate via paraphrase.")
                for skill, sentence, score in res.paraphrase_hits:
                    st.markdown(
                        f"**`{skill}`** &nbsp; "
                        f"<span class='chip chip-warn'>{score:.2f} confidence</span><br>"
                        f"<span class='hint'>“…{sentence}…”</span>",
                        unsafe_allow_html=True)
                    st.write("")

        with tabs[4 + tab_offset]:
            k1, k2 = st.columns(2)
            with k1:
                st.markdown("**Top resume terms**")
                st.dataframe(pd.DataFrame(res.resume_keywords,
                                          columns=["term", "tfidf"]),
                             use_container_width=True, hide_index=True)
            with k2:
                st.markdown("**Top JD terms**")
                st.dataframe(pd.DataFrame(res.jd_keywords,
                                          columns=["term", "tfidf"]),
                             use_container_width=True, hide_index=True)

        with tabs[0]:
            st.markdown(chips(res.matched_skills, "ok"), unsafe_allow_html=True)
            if res.matched_by_category:
                st.dataframe(pd.DataFrame([
                    {"Category": c, "Matched": ", ".join(s), "Count": len(s)}
                    for c, s in res.matched_by_category.items()
                ]), use_container_width=True, hide_index=True)

        with tabs[1]:
            st.caption("In the JD, not detected on the resume.")
            st.markdown(chips(res.missing_skills, "miss"), unsafe_allow_html=True)
            if res.missing_by_category:
                st.dataframe(pd.DataFrame([
                    {"Category": c, "Missing": ", ".join(s), "Count": len(s)}
                    for c, s in res.missing_by_category.items()
                ]), use_container_width=True, hide_index=True)

        with tabs[2]:
            st.caption("Resume skills not required by this JD.")
            st.markdown(chips(res.extra_skills, "extra"), unsafe_allow_html=True)

        with tabs[3]:
            if not res.semantic_used:
                st.info("Enable semantic matching to see implicit skill evidence.")
            elif not res.paraphrase_hits:
                st.markdown('<span class="hint">'
                            'No strong implicit matches found for missing skills.'
                            '</span>', unsafe_allow_html=True)
            else:
                st.caption("Missing JD skills that the resume appears to "
                           "demonstrate via paraphrase.")
                for skill, sentence, score in res.paraphrase_hits:
                    st.markdown(
                        f"**`{skill}`** &nbsp; "
                        f"<span class='chip chip-warn'>{score:.2f} confidence</span><br>"
                        f"<span class='hint'>“…{sentence}…”</span>",
                        unsafe_allow_html=True)
                    st.write("")

        with tabs[4]:
            k1, k2 = st.columns(2)
            with k1:
                st.markdown("**Top resume terms**")
                st.dataframe(pd.DataFrame(res.resume_keywords,
                                          columns=["term", "tfidf"]),
                             use_container_width=True, hide_index=True)
            with k2:
                st.markdown("**Top JD terms**")
                st.dataframe(pd.DataFrame(res.jd_keywords,
                                          columns=["term", "tfidf"]),
                             use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "📥 Skill gap CSV",
                data=result_csv(res),
                file_name="talentmatch_skill_gap.csv",
                mime="text/csv", use_container_width=True,
            )
        with d2:
            pdf_bytes = build_pdf(res, candidate_name or "Candidate",
                                  role_name or "Role")
            st.download_button(
                "📄 Full PDF report",
                data=pdf_bytes,
                file_name=f"talentmatch_{(candidate_name or 'candidate').replace(' ','_')}.pdf",
                mime="application/pdf", use_container_width=True,
            )

# ===========================================================================
# BATCH MODE
# ===========================================================================
elif mode == "📚 Batch ranking":
    st.subheader("Rank multiple resumes against one JD")
    jd_text = st.text_area("Job description", height=200,
                           placeholder="Paste role requirements…")
    files = st.file_uploader(
        "Upload multiple resumes",
        type=["pdf", "docx", "txt"], accept_multiple_files=True,
    )
    use_sem = st.checkbox("Use semantic matching",
                          value=semantic.is_available(),
                          disabled=not semantic.is_available())
    go_btn = st.button("Rank candidates", type="primary",
                   use_container_width=True, key="analyze_batch")

    if go_btn:
        if not files or not jd_text.strip():
            st.warning("Upload at least one resume and paste a JD.")
            st.stop()

        rows = []
        progress = st.progress(0.0, text="Scoring…")
        details = {}
        for i, f in enumerate(files, 1):
            try:
                txt = extract_any(io.BytesIO(f.read()), f.name)
                res = analyze(txt, jd_text, use_semantic=use_sem)
                rows.append({
                    "Candidate": f.name,
                    "Match %": res.match_percent,
                    "Skills %": res.skill_coverage,
                    "Semantic %": res.semantic_score if res.semantic_used else None,
                    "Years": res.years_experience,
                    "Education": res.education_level,
                    "Matched": len(res.matched_skills),
                    "Missing": len(res.missing_skills),
                    "Email": res.contact_info.get("email", ""),
                })
                details[f.name] = res
            except Exception as exc:
                rows.append({"Candidate": f.name, "Match %": 0,
                             "Skills %": 0, "Semantic %": None,
                             "Years": 0, "Education": f"Error: {exc}",
                             "Matched": 0, "Missing": 0, "Email": ""})
            progress.progress(i / len(files), text=f"{i}/{len(files)}")

        df = pd.DataFrame(rows).sort_values("Match %", ascending=False)
        st.success(f"Scored {len(df)} candidates.")
        st.dataframe(
            df, use_container_width=True, hide_index=True,
            column_config={
                "Match %": st.column_config.ProgressColumn(
                    "Match %", min_value=0, max_value=100, format="%.1f%%"),
                "Skills %": st.column_config.ProgressColumn(
                    "Skills %", min_value=0, max_value=100, format="%.1f%%"),
            },
        )

        st.download_button(
            "📥 Ranking CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="talentmatch_ranking.csv",
            mime="text/csv", use_container_width=True,
        )

        # Detail viewer
        pick = st.selectbox("Inspect a candidate",
                            [""] + df["Candidate"].tolist())
        if pick and pick in details:
            r = details[pick]
            st.markdown(f"### {pick} — {r.match_percent}%")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Matched**")
                st.markdown(chips(r.matched_skills, "ok"), unsafe_allow_html=True)
            with c2:
                st.markdown("**Missing**")
                st.markdown(chips(r.missing_skills, "miss"), unsafe_allow_html=True)
# ===========================================================================
# TALENT POOL — RAG
# ===========================================================================
elif mode == "🔍 Talent Pool (RAG)":
    st.subheader("🔍 Chat with your candidate pool")
    st.caption(f"Vector store has **{vector_store.count()}** candidates indexed. "
               "Every candidate you analyze is automatically added.")

    tab_search, tab_ask, tab_manage = st.tabs([
        "🎯 Natural-language search",
        "💬 Ask about a candidate",
        "🗂 Manage pool",
    ])

    # -----------------------------------------------------------------------
    # TAB 1 — Semantic search + LLM ranking
    # -----------------------------------------------------------------------
    with tab_search:
        st.markdown(
            "Describe the ideal candidate in plain English. "
            "Example: *'Senior backend engineer with Python, AWS, and fintech background.'*"
        )
        query = st.text_area("Hiring brief", height=100,
                             placeholder="Describe who you're looking for…",
                             key="rag_search_query")
        k = st.slider("How many candidates to retrieve", 1, 20, 5,
                      key="rag_search_k")
        use_llm_rank = st.checkbox("🤖 Add LLM ranking + justification",
                                   value=ai_engine.is_available(),
                                   disabled=not ai_engine.is_available(),
                                   key="rag_use_llm_rank")

        if st.button("Search pool", type="primary",
                     use_container_width=True, key="rag_search_btn"):
            if not query.strip():
                st.warning("Enter a hiring brief.")
            elif vector_store.count() == 0:
                st.info("No candidates in pool yet. Analyze at least one "
                        "candidate in Single or Batch mode first.")
            else:
                with st.spinner("Searching pool…"):
                    hits = vector_store.search_candidates(query, k=k)

                if not hits:
                    st.warning("No matches.")
                else:
                    st.success(f"Top {len(hits)} matches:")
                    for h in hits:
                        st.markdown(
                            f"**{h['name']}** &nbsp;"
                            f"<span class='chip chip-extra'>"
                            f"similarity {h['similarity']}</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(h["preview"])
                        st.markdown("---")

                    if use_llm_rank:
                        with st.spinner("🤖 LLM ranking + justifying…"):
                            ranking = ai_engine.rank_candidates_for_query(
                                query, hits)
                        st.markdown("### 🤖 AI Recruiter Shortlist")
                        st.markdown(ranking)

    # -----------------------------------------------------------------------
    # TAB 2 — Q&A on one candidate
    # -----------------------------------------------------------------------
    with tab_ask:
        st.markdown("Ask a specific question about a candidate. "
                    "The LLM will answer using cited resume evidence.")
        pool = vector_store.list_candidates()
        if not pool:
            st.info("No candidates indexed yet.")
        else:
            names = [f"{c['name']}  ·  {c['candidate_id']}" for c in pool]
            pick = st.selectbox("Candidate", names, key="rag_ask_pick")
            picked_id = pool[names.index(pick)]["candidate_id"]
            picked_name = pool[names.index(pick)]["name"]

            question = st.text_input(
                "Your question",
                placeholder="e.g. Does this candidate have leadership experience?",
                key="rag_ask_q",
            )
            if st.button("Ask", type="primary",
                         use_container_width=True, key="rag_ask_btn"):
                if not question.strip():
                    st.warning("Enter a question.")
                elif not ai_engine.is_available():
                    st.error("LLM not configured. Set GROQ_API_KEY in .env.")
                else:
                    with st.spinner("Retrieving evidence + reasoning…"):
                        evidence = vector_store.retrieve_evidence(
                            question, candidate_id=picked_id, k=4)
                        answer = ai_engine.answer_with_evidence(
                            question, evidence, candidate_name=picked_name)
                    st.markdown("### 🤖 Answer")
                    st.info(answer)
                    with st.expander(f"📎 Evidence ({len(evidence)} chunks)"):
                        for i, e in enumerate(evidence, 1):
                            st.markdown(
                                f"**[{i}]** _similarity {e['similarity']}_"
                            )
                            st.text(e["chunk"])
                            st.markdown("---")

    # -----------------------------------------------------------------------
    # TAB 3 — Manage pool
    # -----------------------------------------------------------------------
    with tab_manage:
        pool = vector_store.list_candidates()
        if not pool:
            st.info("Pool is empty.")
        else:
            df = pd.DataFrame(pool)
            st.dataframe(df, use_container_width=True, hide_index=True)

            colm1, colm2 = st.columns(2)
            with colm1:
                to_del = st.selectbox("Delete a candidate",
                                      [""] + [c["candidate_id"] for c in pool],
                                      key="rag_del_pick")
                if st.button("Delete selected", key="rag_del_btn") and to_del:
                    vector_store.delete_candidate(to_del)
                    st.success(f"Deleted {to_del}")
                    st.rerun()
            with colm2:
                st.markdown("**Danger zone**")
                if st.button("🗑 Wipe entire pool", key="rag_wipe_btn"):
                    vector_store.wipe_all()
                    st.success("Pool wiped.")
                    st.rerun()
# ===========================================================================
# ANALYTICS
# ===========================================================================
elif mode == "📊 Analytics":
    dashboard.render()

# ===========================================================================
# HISTORY
# ===========================================================================
else:
    st.subheader("Recent screenings")
    hist = load_history()
    if hist.empty:
        st.info("No screenings yet. Run one from Single or Batch mode.")
    else:
        st.dataframe(
            hist, use_container_width=True, hide_index=True,
            column_config={
                "match_pct": st.column_config.ProgressColumn(
                    "Match %", min_value=0, max_value=100, format="%.1f%%"),
            },
        )
        if st.button("🗑 Clear history", key="clear_history"):
            DB_PATH.unlink(missing_ok=True)
            st.rerun()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Industry pitch")
    st.info("Automated talent-acquisition tool: parse PDFs, score against "
            "requirements, cut time-to-first-screen from hours to seconds.")
    st.markdown("### Scoring model")
    if semantic.is_available():
        st.markdown("""
        **Semantic mode (active):**
        - 45% Skill coverage
        - 25% TF-IDF lexical overlap
        - 30% Sentence-transformer cosine
        """)
    else:
        st.markdown("""
        **Classic mode:**
        - 55% Skill coverage
        - 45% TF-IDF lexical

        _Install `sentence-transformers` for semantic mode._
        """)
    st.markdown("### Features")
    st.markdown("""
    - ✅ PDF / DOCX / TXT parsing
    - ✅ Batch ranking N resumes
    - ✅ Experience + education extraction
    - ✅ Contact auto-detection
    - ✅ Semantic paraphrase evidence
    - ✅ SQLite history log
    - ✅ Exportable PDF + CSV reports
    """)
    st.markdown("### AI Stack Status")
    if ai_engine.is_available():
        st.success("🤖 **LLM:** Groq (Llama 3.3 70B)")
    else:
        st.warning("🤖 LLM: Set `GROQ_API_KEY` in `.env`")

    if semantic.is_available():
        st.success("🧠 **Embeddings:** MiniLM (local)")
    else:
        st.warning("🧠 Embeddings: install sentence-transformers")
    st.success(f"🗄 **Vector store:** {vector_store.count()} candidates")

    st.markdown("### Scoring blend")
    if ai_engine.is_available() and semantic.is_available():
        st.markdown("""
        **Full AI mode:**
        - 40% LLM recruiter judgment
        - 30% Skill taxonomy match
        - 15% Semantic embedding cosine
        - 15% TF-IDF lexical overlap
        """)
    elif semantic.is_available():
        st.markdown("""
        **Semantic mode:**
        - 45% Skill coverage
        - 25% TF-IDF lexical
        - 30% Semantic cosine
        """)
    else:
        st.markdown("**Classic mode:** 55% skills + 45% TF-IDF")
    st.code("Streamlit · pdfplumber · scikit-learn · "
            "sentence-transformers · ReportLab · SQLite",
            language="text")
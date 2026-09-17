# 🎯 TalentMatch AI

**End-to-end AI recruiting assistant.** Screens resumes against job descriptions using LLMs, semantic embeddings, and RAG — then auto-generates interview questions, feedback emails, and hiring-manager briefs.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?logo=streamlit&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Llama_3.3_70B-8B5CF6)
![RAG](https://img.shields.io/badge/RAG-ChromaDB-0EA5E9)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Highlights

| Layer | Tech |
|---|---|
| 🤖 **LLM reasoning** | Groq API (Llama 3.3 70B) — free tier |
| 🧠 **Semantic embeddings** | `sentence-transformers` (MiniLM-L6) — local |
| 🗄 **Vector store (RAG)** | ChromaDB — persistent |
| 📄 **Parsing** | `pdfplumber`, `python-docx` |
| 🖼 **UI** | Streamlit + Plotly |
| 🔐 **Auth (optional)** | `streamlit-authenticator` (bcrypt) |
| 📦 **Ship** | Docker + docker-compose |

---

## 🎬 Features

### Analysis
- 📄 Parse PDF / DOCX / TXT resumes
- 🎯 Blended scoring: **LLM judgment + skill taxonomy + semantic + TF-IDF**
- 📊 Skill-gap analysis with category breakdown
- 🧠 Paraphrase detection (find implicit skills)
- 👤 Structured extraction: name, contact, experience, education

### AI Studio (generative)
- 🎤 Auto-generated **interview questions** (technical + behavioral + role-specific)
- ✍️ Draft **candidate feedback emails** (advance / decline / hold)
- 📧 **Hiring-manager brief** in Slack-ready markdown
- 🎓 **Candidate coaching notes** — how to strengthen fit

### Talent Pool (RAG)
- 🔍 **Natural-language candidate search** — "Senior React dev with AWS experience"
- 💬 **Ask questions about any candidate** — LLM answers with cited resume evidence
- 🤖 **LLM-ranked shortlists** with justification

### Ops
- 📊 Analytics dashboard (funnel, roles, fit distribution)
- 📜 Screening history (SQLite)
- 📥 Export as CSV / PDF / Markdown

---

## 🚀 Quick start

```bash
git clone <your-repo>
cd resume-analyzer

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # Add your GROQ_API_KEY
streamlit run app.py
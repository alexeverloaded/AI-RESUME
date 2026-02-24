# AI-Powered Resume Analyzer and Job Recommendation System

A starter project for an **AI-powered resume analyzer** that extracts candidate skills from uploaded resumes, scores resume strength, and recommends jobs or learning paths.

## Core Concept

Users upload a resume (PDF/TXT). The system:

1. Extracts text from the resume.
2. Runs NLP-based skill extraction (keyword matching + optional BERT similarity).
3. Scores resume strength across sections and skill coverage.
4. Recommends relevant jobs from a local dataset and suggests learning paths for missing skills.

## Unique Value

- NLP-based skill extraction pipeline.
- Hybrid recommendation strategy:
  - Local job dataset (`data/jobs_sample.csv`).
  - Ready integration points for real APIs (LinkedIn/Indeed).
- Resume strength scoring for quick feedback.

## Tech Stack

- **Backend:** Python + Flask
- **NLP:** spaCy + optional Sentence Transformers (BERT embeddings)
- **UI:** HTML + Jinja templates
- **Data:** CSV job dataset (can be replaced by DB/API)

## Project Structure

```text
.
├── app.py
├── analyzer.py
├── requirements.txt
├── data/
│   └── jobs_sample.csv
└── templates/
    └── index.html
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open: `http://127.0.0.1:5000`

## How It Works

### 1) Resume Parsing

- Supports `.txt` by default.
- Optional PDF extraction with `PyPDF2` (if installed).

### 2) Skill Extraction

- Base skill extraction via curated vocabulary and phrase matching.
- Optional semantic matching (`use_bert=True`) using `all-MiniLM-L6-v2` embeddings.

### 3) Resume Strength Scoring

Simple rubric:

- Skill coverage (weight 50)
- Content length and structure indicators (weight 30)
- Presence of project/experience markers (weight 20)

### 4) Job + Learning Recommendations

- Compute overlap and (optional) semantic score between resume skills and job skills.
- Return top N jobs.
- Identify missing skills and suggest learning path modules.

## Real API Integrations (Extension Points)

In `analyzer.py`, replace/mock these functions:

- `fetch_linkedin_jobs(query, location)`
- `fetch_indeed_jobs(query, location)`

> Most platforms require approved partner APIs and strict TOS compliance. Use official APIs or licensed data providers.

## Notes for College/Final-Year Project

- Add authentication (student/admin roles).
- Store resume analyses in SQLite/PostgreSQL.
- Add dashboard analytics (top skills, match trends).
- Integrate course APIs (Coursera/Udemy/YouTube learning links).
- Deploy via Render/railway/AWS.

## Demo Flow

1. Upload resume.
2. View extracted skills.
3. See resume strength score + feedback.
4. Get top matching jobs.
5. Review missing skills + learning path recommendations.


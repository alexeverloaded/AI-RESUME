from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_VOCAB = {
    "python",
    "java",
    "c++",
    "sql",
    "nlp",
    "bert",
    "transformers",
    "pytorch",
    "tensorflow",
    "flask",
    "django",
    "fastapi",
    "machine learning",
    "deep learning",
    "data analysis",
    "data visualization",
    "statistics",
    "pandas",
    "numpy",
    "scikit-learn",
    "git",
    "rest api",
    "postgresql",
    "communication",
    "problem solving",
}


@dataclass
class ResumeAnalysis:
    extracted_skills: List[str]
    score: int
    strengths: List[str]
    improvements: List[str]
    job_recommendations: List[Dict]
    learning_paths: List[str]


class ResumeAnalyzer:
    def __init__(self, jobs_csv_path: str = "data/jobs_sample.csv", use_bert: bool = False) -> None:
        self.jobs_df = pd.read_csv(jobs_csv_path)
        self.use_bert = use_bert
        self._bert_model = None

    def _load_bert(self):
        if not self.use_bert:
            return None
        if self._bert_model is None:
            from sentence_transformers import SentenceTransformer

            self._bert_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._bert_model

    def extract_skills(self, resume_text: str) -> List[str]:
        text = resume_text.lower()
        found = [skill for skill in SKILL_VOCAB if skill in text]
        return sorted(found)

    def score_resume(self, resume_text: str, skills: List[str]) -> Tuple[int, List[str], List[str]]:
        text = resume_text.lower()
        score = 0
        strengths, improvements = [], []

        # Skill coverage (50)
        skill_points = min(len(skills) * 5, 50)
        score += skill_points
        if skill_points >= 25:
            strengths.append("Good breadth of relevant technical skills.")
        else:
            improvements.append("Add more role-specific keywords and technical skills.")

        # Content depth and structure (30)
        word_count = len(text.split())
        if word_count > 300:
            score += 20
            strengths.append("Resume has substantial content depth.")
        elif word_count > 150:
            score += 12
        else:
            improvements.append("Expand project and experience descriptions with measurable outcomes.")

        if any(section in text for section in ["experience", "projects", "education"]):
            score += 10
            strengths.append("Contains essential resume sections.")
        else:
            improvements.append("Add clear sections (Experience, Projects, Education).")

        # Impact indicators (20)
        if any(token in text for token in ["improved", "built", "developed", "%", "reduced", "increased"]):
            score += 20
            strengths.append("Highlights impact-oriented achievements.")
        else:
            improvements.append("Include quantified achievements (%, time saved, revenue impact).")

        return min(score, 100), strengths, improvements

    def recommend_jobs(self, resume_text: str, skills: List[str], top_n: int = 5) -> List[Dict]:
        resume_profile = " ".join(skills) if skills else resume_text

        df = self.jobs_df.copy()
        df["skills_text"] = df["skills"].str.replace(";", " ")

        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform([resume_profile, *df["skills_text"].tolist()])
        tfidf_scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

        semantic_scores = [0.0] * len(df)
        model = self._load_bert()
        if model is not None:
            embeddings = model.encode([resume_profile, *df["skills_text"].tolist()])
            semantic_scores = cosine_similarity([embeddings[0]], embeddings[1:]).flatten().tolist()

        final_scores = []
        resume_skill_set = set(skills)
        for idx, row in df.iterrows():
            job_skill_set = {s.strip().lower() for s in row["skills"].split(";")}
            overlap = len(resume_skill_set & job_skill_set)

            score = (0.6 * tfidf_scores[idx]) + (0.3 * semantic_scores[idx]) + (0.1 * min(overlap / 5, 1))
            final_scores.append(score)

        df["match_score"] = final_scores
        df = df.sort_values("match_score", ascending=False).head(top_n)

        return [
            {
                "title": row["title"],
                "company": row["company"],
                "location": row["location"],
                "skills": row["skills"],
                "match_score": round(float(row["match_score"]) * 100, 2),
                "description": row["description"],
            }
            for _, row in df.iterrows()
        ]

    def recommend_learning_path(self, extracted_skills: List[str], job_recommendations: List[Dict]) -> List[str]:
        extracted = set(extracted_skills)
        needed_skills = set()

        for job in job_recommendations:
            needed_skills.update(skill.strip().lower() for skill in job["skills"].split(";"))

        missing = sorted(needed_skills - extracted)
        if not missing:
            return ["Your skill profile is already strongly aligned with recommended jobs."]

        suggestions = [
            f"Learn {skill.title()} through a mini-project + certification module." for skill in missing[:8]
        ]
        return suggestions

    def analyze(self, resume_text: str) -> ResumeAnalysis:
        skills = self.extract_skills(resume_text)
        score, strengths, improvements = self.score_resume(resume_text, skills)
        jobs = self.recommend_jobs(resume_text, skills)
        learning_paths = self.recommend_learning_path(skills, jobs)

        return ResumeAnalysis(
            extracted_skills=skills,
            score=score,
            strengths=strengths,
            improvements=improvements,
            job_recommendations=jobs,
            learning_paths=learning_paths,
        )


# Extension stubs for real APIs

def fetch_linkedin_jobs(query: str, location: str) -> List[Dict]:
    """Replace with approved LinkedIn Jobs API integration."""
    return []


def fetch_indeed_jobs(query: str, location: str) -> List[Dict]:
    """Replace with approved Indeed API integration."""
    return []

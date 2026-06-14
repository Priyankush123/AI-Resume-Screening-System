from src.models.predict import predict_with_confidence
from src.features.hybrid_skill_engine import HybridSkillEngine
from src.engine.similarity_engine import SimilarityEngine
from src.data.loader import load_data
from src.features.skill_builder import generate_skill_db

class HybridEngine:
    def __init__(self):
        df = load_data("data/raw/Resume.csv")

        skill_db = generate_skill_db(df)

        self.skill_engine = HybridSkillEngine(skill_db)
        self.sim_engine = SimilarityEngine()

    def skill_match_score(self, resume_skills, jd_skills):
        if len(jd_skills) == 0:
            return 0

        match = len(set(resume_skills) & set(jd_skills))
        return match / len(jd_skills)

    def process(self, text, jd):

        role, confidence = predict_with_confidence(text)

        resume_skills = self.skill_engine.extract(text)
        jd_skills = self.skill_engine.extract(jd)

        skill_score = self.skill_match_score(resume_skills, jd_skills)
        sim_score = self.sim_engine.similarity(text, jd)

        # 🔥 missing skills
        missing_skills = list(set(jd_skills) - set(resume_skills))

        # 🔥 rejection reason
        reasons = []
        if skill_score < 0.3:
            reasons.append("Low skill match")
        if sim_score < 0.4:
            reasons.append("Low semantic relevance")
        if confidence < 0.5:
            reasons.append("Low role confidence")

        final_score = (
            0.5 * confidence +
            0.3 * skill_score +
            0.2 * sim_score
        )

        return {
            "role": role,
            "confidence": round(confidence * 100, 2),
            "skills": resume_skills[:15],
            "jd_skills": jd_skills[:15],
            "missing_skills": missing_skills[:10],
            "skill_match": round(skill_score * 100, 2),
            "similarity": round(sim_score * 100, 2),
            "final_score": round(final_score * 100, 2),
            "reasons": reasons
        }
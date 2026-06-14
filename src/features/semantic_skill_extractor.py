from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SemanticSkillExtractor:
    def __init__(self, skill_db):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.skills = skill_db
        self.embeddings = self.model.encode(skill_db)

    def extract(self, text):
        emb = self.model.encode([text])[0]

        sims = cosine_similarity([emb], self.embeddings)[0]

        return [
            self.skills[i]
            for i, s in enumerate(sims)
            if s > 0.55
        ]
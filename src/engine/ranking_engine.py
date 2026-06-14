from src.engine.similarity_engine import SimilarityEngine

class RankingEngine:
    def __init__(self):
        self.sim = SimilarityEngine()

    def rank(self, resumes, jd):
        results = []

        for i, r in enumerate(resumes):
            score = self.sim.similarity(r, jd)
            results.append((i, score))

        # 🔥 Save cache after batch
        self.sim.save_cache()

        return sorted(results, key=lambda x: x[1], reverse=True)
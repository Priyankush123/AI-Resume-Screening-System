class RankingEngine:
    def __init__(self, hybrid_engine):
        self.engine = hybrid_engine

    def rank(self, resumes, jd):
        results = []

        for i, r in enumerate(resumes):
            out = self.engine.process(r, jd)

            results.append({
                "id": i,
                "score": out["final_score"]
            })

        return sorted(results, key=lambda x: x["score"], reverse=True)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

class SimilarityEngine:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.cache_path = "models/embedding_cache.pkl"

        if os.path.exists(self.cache_path):
            self.cache = joblib.load(self.cache_path)
        else:
            self.cache = {}

    def clean_text(self, text):
        return text[:500]  # 🔥 important (reduce noise)

    def get_embedding(self, text):
        text = self.clean_text(text)

        if text in self.cache:
            return self.cache[text]

        emb = self.model.encode([text])[0]
        self.cache[text] = emb

        return emb

    def similarity(self, t1, t2):
        e1 = self.get_embedding(t1)
        e2 = self.get_embedding(t2)

        return cosine_similarity([e1], [e2])[0][0]
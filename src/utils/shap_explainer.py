import shap
import torch

class ShapExplainer:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def predict_proba(self, texts):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,  # 🔥 speed
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        return probs.numpy()

    def explain(self, text):
        explainer = shap.Explainer(self.predict_proba, self.tokenizer)
        return explainer([text[:300]])  # 🔥 limit size
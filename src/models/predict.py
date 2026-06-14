import torch
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.utils.shap_explainer import ShapExplainer

MODEL_PATH = "models/best_model"

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
le = joblib.load("models/label_encoder.pkl")
explainer = ShapExplainer(model, tokenizer)

model.eval()

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)

    outputs = model(**inputs)
    pred = outputs.logits.argmax(dim=1).item()

    return le.inverse_transform([pred])[0]


def predict_with_confidence(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)

    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)

    pred = probs.argmax(dim=1).item()
    confidence = probs.max().item()

    return le.inverse_transform([pred])[0], confidence


def predict_with_explain(text):
    label, confidence = predict_with_confidence(text)
    shap_values = explainer.explain(text)

    return label, confidence, shap_values
import os
import torch
import joblib
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import EarlyStoppingCallback
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments

from src.data.loader import load_data
from src.utils.error_analysis import save_misclassified


def main():

    # ========================
    # 🔥 LOAD DATA
    # ========================
    df = load_data("data/raw/Resume.csv")

    # ========================
    # 🔥 LABEL ENCODING
    # ========================
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["category"])

    os.makedirs("models", exist_ok=True)
    joblib.dump(le, "models/label_encoder.pkl")

    # ========================
    # 🔥 SPLIT
    # ========================
    train_df, val_df = train_test_split(
        df,
        test_size=0.1,
        stratify=df["label"],
        random_state=42
    )

    # ========================
    # 🔥 MODEL (FAST)
    # ========================
    MODEL_NAME = "distilbert-base-uncased"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(texts):
        return tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=180
        )

    train_enc = tokenize(train_df["resume_text"])
    val_enc = tokenize(val_df["resume_text"])

    # ========================
    # 🔥 DATASET CLASS
    # ========================
    class ResumeDataset(torch.utils.data.Dataset):
        def __init__(self, enc, labels):
            self.enc = enc
            self.labels = labels.tolist()

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

        def __len__(self):
            return len(self.labels)

    train_dataset = ResumeDataset(train_enc, train_df["label"])
    val_dataset = ResumeDataset(val_enc, val_df["label"])

    # ========================
    # 🔥 METRICS
    # ========================
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)

        precision, recall, f1, _ = precision_recall_fscore_support(
            labels,
            preds,
            average='weighted',
            zero_division=0
        )

        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1,
            "precision": precision,
            "recall": recall
        }

    # ========================
    # 🔥 MODEL LOAD
    # ========================
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(le.classes_)
    )

    # ========================
    # 🔥 TRAINING CONFIG (BEST PRACTICE)
    # ========================
    training_args = TrainingArguments(
        output_dir="models/saved",
        num_train_epochs=20,  
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,          
        metric_for_best_model="f1",
        greater_is_better=True,

        save_total_limit=2,                   
        logging_steps=100,
        dataloader_num_workers=0,
        report_to="none"
    )

    # ========================
    # 🔥 TRAINER + EARLY STOPPING
    # ========================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    # ========================
    # 🚀 TRAIN
    # ========================
    trainer.train()

    # ========================
    # 📊 EVALUATION
    # ========================
    pred = trainer.predict(val_dataset)

    y_true = pred.label_ids
    y_pred = np.argmax(pred.predictions, axis=1)

    print("\n📊 Classification Report:\n")
    print(classification_report(
        y_true,
        y_pred,
        target_names=le.classes_,
        zero_division=0
    ))

    save_misclassified(val_df, y_true, y_pred, le)

    # ========================
    # 💾 SAVE BEST MODEL CLEANLY (ROBUST)
    # ========================
    print("\n🔍 Finding best checkpoint...")

    save_dir = "models/saved"

    best_path = None
    best_score = -1

    # 🔥 find all checkpoints
    checkpoints = [
        os.path.join(save_dir, d)
        for d in os.listdir(save_dir)
        if d.startswith("checkpoint")
    ]

    if len(checkpoints) == 0:
        raise ValueError("❌ No checkpoints found!")

    # ========================
    # CHECK EACH CHECKPOINT
    # ========================
    for ckpt in checkpoints:
        state_file = os.path.join(ckpt, "trainer_state.json")

        if not os.path.exists(state_file):
            continue

        with open(state_file) as f:
            state = json.load(f)

        best_metric = state.get("best_metric", None)

        if best_metric is not None and best_metric > best_score:
            best_score = best_metric
            best_path = ckpt

    # ========================
    # FALLBACK → latest checkpoint
    # ========================
    if best_path is None:
        print("⚠ No best metric found, using latest checkpoint...")

        checkpoints = sorted(
            checkpoints,
            key=lambda x: int(x.split("-")[-1])
        )

        best_path = checkpoints[-1]

    print(f"✅ Selected checkpoint: {best_path}")

    # ========================
    # COPY TO CLEAN MODEL
    # ========================
    shutil.copytree(best_path, "models/best_model", dirs_exist_ok=True)

    tokenizer.save_pretrained("models/best_model")

    print("✅ Best model saved to models/best_model")
    
    # ========================
    # 📈 CONFUSION MATRIX
    # ========================
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, cmap="Blues")
    plt.savefig("models/confusion_matrix.png")
    plt.close()
    # ========================
    # 💾 SAVE METRICS
    # ========================
    metrics = trainer.evaluate()

    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\n🚀 TRAINING COMPLETE!")


# ========================
# 🔥 SAFE ENTRY POINT (WINDOWS FIX)
# ========================
if __name__ == "__main__":
    main()







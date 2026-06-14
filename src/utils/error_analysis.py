import os

def save_misclassified(df, y_true, y_pred, label_encoder, path="reports/misclassified.csv"):

    # 🔥 create folder if not exists
    os.makedirs(os.path.dirname(path), exist_ok=True)

    df = df.copy()
    df["true"] = label_encoder.inverse_transform(y_true)
    df["pred"] = label_encoder.inverse_transform(y_pred)

    errors = df[df["true"] != df["pred"]]

    errors["error"] = errors["true"] + " -> " + errors["pred"]

    errors.to_csv(path, index=False)

    print(f"Saved misclassified samples to {path}")
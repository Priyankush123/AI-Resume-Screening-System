import pandas as pd
import re
from sklearn.utils import resample

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    return text

def augment_text(text):
    # simple augmentation (safe)
    return text + " " + text[:100]

def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        "Resume_str": "resume_text",
        "Category": "category"
    })

    df = df.dropna(subset=["resume_text", "category"])
    df["resume_text"] = df["resume_text"].apply(clean_text)

    TARGET = 80   # 🔥 increased

    balanced = []

    for cat in df["category"].unique():
        df_cat = df[df["category"] == cat]

        if len(df_cat) >= TARGET:
            df_cat = df_cat.sample(TARGET, random_state=42)
        else:
            df_cat = resample(df_cat, replace=True, n_samples=TARGET)

            # 🔥 add augmentation
            df_cat["resume_text"] = df_cat["resume_text"].apply(augment_text)

        balanced.append(df_cat)

    df = pd.concat(balanced).reset_index(drop=True)

    print(df["category"].value_counts())

    return df
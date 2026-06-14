import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import requests
import pandas as pd
import plotly.express as px

from src.utils.highlighter import highlight

st.set_page_config(layout="wide")

st.title("👨‍💼 Recruiter Dashboard – AI Resume Screening")

job_desc = st.text_area("📝 Job Description")

files = st.file_uploader("📂 Upload Resumes", type=["pdf"], accept_multiple_files=True)

# ========================
# RUN ANALYSIS
# ========================
if files and job_desc:

    results = []

    for file in files:
        response = requests.post(
            "http://127.0.0.1:8000/analyze",
            files={"file": file},
            data={"job_description": job_desc}
        )

        data = response.json()

        if "error" in data:
            st.error(data["error"])
            continue

        results.append({
            "name": file.name,
            **data
        })

    # ========================
    # 🏆 LEADERBOARD TABLE
    # ========================
    st.subheader("🏆 Candidate Ranking")

    df = pd.DataFrame(results)
    df_sorted = df.sort_values("final_score", ascending=False)

    st.dataframe(df_sorted[[
        "name", "role", "confidence",
        "skill_match", "similarity", "final_score"
    ]])

    # ========================
    # 📊 SCORE DISTRIBUTION
    # ========================
    st.subheader("📊 Score Distribution")

    fig = px.bar(df_sorted, x="name", y="final_score", color="final_score")
    st.plotly_chart(fig, use_container_width=True)

    # ========================
    # 📄 DETAILED VIEW
    # ========================
    st.subheader("🔍 Candidate Deep Analysis")

    selected = st.selectbox("Select Candidate", df_sorted["name"])

    candidate = df_sorted[df_sorted["name"] == selected].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric("Confidence", f"{candidate['confidence']}%")
    col2.metric("Skill Match", f"{candidate['skill_match']}%")
    col3.metric("Similarity", f"{candidate['similarity']}%")

    st.metric("Final Score", f"{candidate['final_score']}%")

    # ========================
    # 🧠 SKILLS ANALYSIS
    # ========================
    st.subheader("🧠 Skills Match")

    st.write("✅ Matched Skills:", candidate["skills"])
    st.write("❌ Missing Skills:", candidate["missing_skills"])

    # ========================
    # ❗ REJECTION REASONS
    # ========================
    if candidate["reasons"]:
        st.subheader("⚠️ Weak Areas")
        for r in candidate["reasons"]:
            st.write(f"- {r}")

    # ========================
    # 📄 RESUME PREVIEW
    # ========================
    st.subheader("📄 Resume Preview")

    highlighted = highlight(candidate["text_preview"], candidate["skills"])
    st.markdown(highlighted, unsafe_allow_html=True)
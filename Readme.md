# 🚀 AI Resume Screening & Candidate Ranking System

An AI-powered Applicant Tracking System (ATS) that automatically analyzes resumes, predicts candidate roles, extracts skills, matches resumes with job descriptions, ranks candidates, and provides explainable insights for recruiters.

---

## 📌 Overview

Recruiters often spend hours manually reviewing resumes. This project automates the screening process using Natural Language Processing (NLP), Transformer-based models, semantic similarity, and skill extraction techniques.

The system can:

- Predict the candidate's job role from the resume
- Extract technical and non-technical skills
- Match resumes against job descriptions
- Rank candidates based on suitability
- Highlight matched skills
- Provide explainable AI insights
- Offer a recruiter-friendly dashboard

---

## ✨ Features

### 🤖 Resume Classification
Uses a fine-tuned Transformer model (DistilBERT/BERT) to classify resumes into job categories.

Examples:

- Data Science
- HR
- Java Developer
- Python Developer
- Testing
- Sales
- Finance
- Business Analyst
- Network Security Engineer

---

### 🧠 Skill Extraction

Hybrid skill extraction approach:

#### Keyword-Based Skills
Detects known skills directly from resume text.

#### Semantic Skill Detection
Uses Sentence Transformers to identify skills even when exact keywords are missing.

#### Multi-Word Skill Detection

Examples:

- Machine Learning
- Human Resource Management
- Financial Analysis
- Employee Relations
- Business Intelligence
- Data Visualization

---

### 📊 Job Description Matching

The system compares:

```text
Resume ↔ Job Description
```

using semantic embeddings and computes a relevance score.

---

### 🏆 Candidate Ranking

Candidates are ranked using:

```text
Final Score =
50% Model Confidence
+ 30% Skill Match
+ 20% Semantic Similarity
```

This provides a balanced ranking mechanism rather than relying solely on classification confidence.

---

### 🔍 Explainable AI

Uses SHAP (SHapley Additive Explanations) to identify the words and phrases that influenced model predictions.

Benefits:

- Transparency
- Recruiter trust
- Explainable decision-making

---

### 👨‍💼 Recruiter Dashboard

Interactive Streamlit dashboard featuring:

- Candidate Leaderboard
- Skill Match Analysis
- Missing Skills Detection
- Resume Preview
- Candidate Comparison
- Score Visualization

---

## 🏗️ System Architecture

```text
                    ┌────────────────┐
                    │ Job Description│
                    └────────┬───────┘
                             │
                             ▼
┌──────────────┐      ┌───────────────┐
│ Resume (PDF) │ ---> │ Text Extractor│
└──────┬───────┘      └───────┬───────┘
       │                      │
       ▼                      ▼

 ┌───────────────┐    ┌─────────────────┐
 │ BERT Classifier│   │ Skill Extraction│
 └───────┬───────┘    └────────┬────────┘
         │                     │
         ▼                     ▼

         ┌─────────────────────┐
         │ Semantic Similarity │
         └──────────┬──────────┘
                    │
                    ▼

           ┌─────────────────┐
           │ Hybrid Scoring  │
           └────────┬────────┘
                    │
                    ▼

           ┌─────────────────┐
           │ Recruiter UI    │
           └─────────────────┘
```

---

## 📂 Project Structure

```text
resume-screening-ai/
│
├── api/
│   └── main.py
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── raw/
│       └── Resume.csv
│
├── models/
│   ├── best_model/
│   ├── metrics.json
│   └── label_encoder.pkl
│
├── src/
│   ├── data/
│   │   └── loader.py
│   │
│   ├── engine/
│   │   ├── hybrid_engine.py
│   │   ├── similarity_engine.py
│   │   └── ranking_engine.py
│   │
│   ├── features/
│   │   ├── skill_builder.py
│   │   ├── skill_extractor.py
│   │   ├── semantic_skill_extractor.py
│   │   └── hybrid_skill_engine.py
│   │
│   ├── models/
│   │   ├── train_and_evaluate.py
│   │   └── predict.py
│   │
│   └── utils/
│       ├── pdf_parser.py
│       ├── shap_explainer.py
│       ├── highlighter.py
│       ├── class_weights.py
│       └── error_analysis.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🧰 Technologies Used

### Machine Learning

- PyTorch
- Hugging Face Transformers
- DistilBERT / BERT
- Sentence Transformers

### Data Science

- NumPy
- Pandas
- Scikit-Learn

### Explainability

- SHAP

### Backend

- FastAPI

### Frontend

- Streamlit
- Plotly

### NLP

- Transformers
- Sentence Embeddings

---

## 📈 Model Performance

Latest validation results:

| Metric | Score |
|----------|----------:|
| Accuracy | 86.98% |
| Precision | 87.42% |
| Recall | 86.98% |
| Weighted F1 | 86.07% |

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Resume-Screening-System.git

cd AI-Resume-Screening-System
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Training

Train the resume classification model:

```bash
python -m src.models.train_and_evaluate
```

Training automatically:

- Creates checkpoints
- Applies early stopping
- Saves best model
- Generates evaluation metrics

---

## 🚀 Run Backend API

```bash
uvicorn api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

## 🚀 Run Recruiter Dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## 📊 Example Workflow

### Step 1

Enter Job Description:

```text
Looking for an HR Manager with experience in recruitment,
employee relations, onboarding, payroll, and compliance.
```

### Step 2

Upload multiple resumes.

### Step 3

System automatically:

- Predicts candidate role
- Extracts skills
- Matches with JD
- Computes similarity
- Ranks candidates

### Step 4

Recruiter receives:

- Ranked candidates
- Missing skills
- Matching scores
- Explainable insights

---

## 🔮 Future Improvements

- Resume recommendation engine
- LLM-powered resume summarization
- Candidate chatbot
- Cloud deployment
- Multi-language support
- Recruiter analytics dashboard
- Interview question generation

---

## 👨‍💻 Author

**Priyankush Biswas**

AI Resume Screening & Candidate Ranking System

Built using NLP, Transformers, Semantic Search, Explainable AI, and Modern Web Technologies.

---


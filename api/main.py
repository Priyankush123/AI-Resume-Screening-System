from fastapi import FastAPI, UploadFile, Form
from src.utils.pdf_parser import extract_text_from_pdf
from src.engine.hybrid_engine import HybridEngine

app = FastAPI()

# 🔥 Load once (important for speed)
engine = HybridEngine()


@app.get("/")
def root():
    return {"message": "API is running 🚀"}


@app.post("/analyze")
async def analyze_resume(
    file: UploadFile,
    job_description: str = Form(...)
):
    try:
        # ========================
        # SAVE FILE
        # ========================
        contents = await file.read()

        temp_path = "temp.pdf"
        with open(temp_path, "wb") as f:
            f.write(contents)

        # ========================
        # EXTRACT TEXT
        # ========================
        text = extract_text_from_pdf(temp_path)

        if not text.strip():
            return {"error": "Could not extract text from PDF"}

        # ========================
        # 🔥 HYBRID ENGINE (MAIN LOGIC)
        # ========================
        result = engine.process(text, job_description)

        # ========================
        # RESPONSE
        # ========================
        return {
            **result,
            "text_preview": text[:500]
        }

    except Exception as e:
        return {"error": str(e)}
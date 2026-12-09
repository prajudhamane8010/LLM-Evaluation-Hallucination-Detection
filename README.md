# LLM Evaluation & Hallucination Detection System

A local Streamlit application to inspect AI-generated answers for relevance, grounding, and possible hallucination risk. Includes a lightweight document retrieval demo, evaluation history, CSV export, and PDF reports.

## Features
- Relevance and context-overlap/faithfulness screening
- Grounding status and heuristic hallucination-risk label
- Upload PDF/TXT documents and retrieve relevant passages
- SQLite evaluation history
- CSV export and downloadable PDF reports
- No API key required for the baseline app

## Tech stack
Python, Streamlit, scikit-learn TF-IDF, pypdf, SQLite, Plotly, ReportLab.

## Run locally

### 1. Create and activate a virtual environment
**Windows PowerShell**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Start the app
```bash
streamlit run app.py
```
Open the local URL printed in your terminal (usually http://localhost:8501).

## How to use
1. Open **Evaluate answer**.
2. Enter a question, a trusted reference context, and the AI answer.
3. Click **Evaluate answer**.
4. Review relevance, faithfulness, grounding, and risk.
5. In **RAG document test**, upload PDF/TXT documents and retrieve matching passages.
6. Review saved runs under **History**.

## Evaluation methodology and limitations
This repository intentionally uses a transparent TF-IDF/word-overlap baseline. It is useful as a learning and screening project, but it is **not a reliable truth detector**. Paraphrases, synonyms, domain language, and long answers can produce misleading scores. A low overlap score does not prove hallucination, and a high score does not prove truth. Always inspect sources and validate with human-labelled test cases.

## Suggested future upgrades
- Add a proper embedding model and vector database (FAISS/Chroma)
- Add RAGAS metrics such as faithfulness, answer relevancy, and context precision
- Add an optional LLM-as-a-judge with a clearly disclosed model and prompt
- Add benchmark datasets and human-labelled evaluation
- Add unit tests, Docker, CI with GitHub Actions, and deployment

## GitHub upload
```bash
git init
git add .
git commit -m "Initial LLM evaluation system"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/llm-evaluation-system.git
git push -u origin main
```

## License
MIT — see `LICENSE`.

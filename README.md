# Real-Time UPI Fraud Detection Engine (`AIHack26-PS01`)

**Theme 1:** BFSI & FinTech  
**Team:** Alpha Coders — G. Pullaiah College of Engineering and Technology (GPCET), Kurnool  
**Repository:** `https://github.com/hasiniambati/AlHack26-PS01-AlphaCoders`

## Team Members
1. **Ambati Hasini** (Team Lead) — Architecture, FastAPI Scoring Engine & SHAP Explainability
2. **Bodepati Jahnavi** — PaySim Dataset Pipeline & Synthetic Sampling (`src/data.py`)
3. **Bommana Keerthi Reddy** — Feature Engineering & Ledger Discrepancy Signals (`src/features.py`)
4. **Besta Neelima** — LightGBM & Baseline Model Training & Evaluation (`src/train.py`)
5. **Dulla Devi Priya** — PII Hashing & Privacy Compliance (`src/privacy.py`)
6. **Avula Golla Sai Sreeja** — Streamlit Dashboard & Live Transaction Simulator (`app/streamlit_app.py`)

## Project Structure
```text
AIHack26-PS01-AlphaCoders/
├── app/
│   └── streamlit_app.py      # Real-time Streamlit dashboard & batch simulator
├── docs/
│   └── ARCHITECTURE.md       # System architecture & decision thresholds
├── models/                   # Saved LightGBM artifact & metrics.json (auto-generated)
├── src/
│   ├── __init__.py
│   ├── api.py                # FastAPI /score & /health endpoints (<100 ms)
│   ├── data.py               # PaySim loader & synthetic data generator
│   ├── features.py           # 15 domain-engineered UPI fraud features
│   ├── privacy.py            # SHA-256 UPI ID hashing & PII stripping
│   └── train.py              # Baseline vs. LightGBM training & PR-AUC/Recall eval
├── tests/
│   └── test_pipeline.py      # Pytest verification for privacy, health & scoring
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Quickstart (Local Setup)

### 1. Create & Activate Virtual Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / WSL / macOS:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Data & Train Model
```bash
python -m src.train
```

### 4. Start FastAPI Backend
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

### 5. Launch Streamlit Dashboard (in a second terminal)
```bash
streamlit run app/streamlit_app.py
```

### 6. Run Tests
```bash
pytest -v
```

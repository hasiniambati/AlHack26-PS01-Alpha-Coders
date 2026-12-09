# AIHack26-PS01 — Real-Time UPI Fraud Detection Engine

## 1. Problem Statement
- **Problem ID:** `PS-01`
- **Problem Title:** Real-Time UPI Fraud Detection Engine
- **Theme:** Theme 1 — BFSI & FinTech

---

## Live Demo & Deliverables
- **Streamlit Cloud App:** [ShieldUPI Live App](https://shieldupi.streamlit.app/)
- **Demo Video (2–3 minutes):** [Google Drive Link](https://drive.google.com/file/d/1R_CvXi7flqBHJW1H2I2ycDTVCCEHvhzF/view?usp=sharing)
- **Pitch Deck (5 slides):** [5-Slide Pitch Deck PDF](docs/pitch_deck.pdf)---

## 2. Team Details
- **Team Name:** Alpha Coders
- **College:** G. Pullaiah College of Engineering and Technology (GPCET), Kurnool

| Role | Name | Roll Number | College |
| :--- | :--- | :--- | :--- |
| **Team Lead** | Ambati Hasini | 24ATA31005 | GPCET, Kurnool |
| **Member 2** | Bodepati Jahnavi | 24ATA31024 | GPCET, Kurnool |
| **Member 3** | Bommana Keerthi Reddy | 24ATA31025 | GPCET, Kurnool |
| **Member 4** | Besta Neelima | 24ATA31021 | GPCET, Kurnool |
| **Member 5** | Dulla Devi Priya | 24ATA31050 | GPCET, Kurnool |
| **Member 6** | Avula Golla Sai Sreeja | 24ATA31008 | GPCET, Kurnool |

---

## 3. Solution Overview
Digital payment platforms process millions of UPI transactions daily where fraud is rare (< 1%) yet costly, while false blocks hurt genuine users. Our solution provides a **CPU-first, real-time fraud scoring and explainability engine** built with open-source Python tools:

- **Imbalanced Fraud Modeling:** Trains `LightGBM` / `XGBoost` with class-imbalance handling on transaction features (amount-to-balance ratios, balance deltas, transaction types, and time/step patterns), benchmarked against a simple baseline (`Recall >= 85%`, `PR-AUC` comparison).
- **Sub-100 ms CPU Scoring & Runtime Thresholds:** Exposes a FastAPI scoring service (`/score`) and runtime-configurable decision bands (`allow`, `review`, `block`) adjustable without retraining.
- **Explainable Alerts (Top-3 SHAP Reason Codes):** Uses `SHAP TreeExplainer` to surface the top 3 human-readable factors behind every flagged transaction.
- **Privacy-by-Design Logging:** Strips/hashes raw customer and account identifiers so no sensitive IDs appear in logs or dashboards.
- **Analyst Dashboard & Stream Simulator:** Interactive Streamlit app featuring an alert queue, fraud trends, baseline vs. model metrics, live threshold sliders, and a simulated UPI transaction stream showing real-time alert-rate shifts.

---

## 4. Architecture & Data Flow
*(See `docs/architecture.md` for full design details)*

```text
PaySim / Simulated UPI Stream
        │
        ▼
[Ingestion & Privacy Guard]  ──► Strips/hashes raw account/customer IDs
        │
        ▼
[Leak-Free Feature Pipeline] ──► Amount ratios, balance deltas, type, time/step
        │
        ├──► [Offline Training & Eval] ──► Baseline vs LightGBM/XGBoost + Test Report
        │
        └──► [Real-Time Scoring (<100 ms CPU)]
                    │
                    ├──► SHAP Top-3 Reason Codes
                    └──► Configurable Thresholds (allow / review / block)
                                │
                                ▼
                    [FastAPI + Streamlit Analyst Dashboard]
```
---

## 5. Dataset Details

### Primary Benchmark Dataset
- **Name:** PaySim Synthetic Mobile-Money Dataset
- **Source Link:** [Kaggle — Synthetic Financial Datasets For Fraud Detection (`ealaxi/paysim1`)](https://www.kaggle.com/datasets/ealaxi/paysim1)
- **Licence:** CC BY-SA 4.0 (as listed on the Kaggle dataset card)
- **How We Use It:** Stratified sampling preserves a fraud rate well under 1% for fast CPU training, held-out test evaluation, and baseline comparison.

### Sample Data, Download Script & Simulated Stream Generator
- **Download / Sample Script:** `src/data.py` loads the local Kaggle CSV (`PS_20174392719_1491204439457_log.csv`) when present, creates a stratified sample for CPU runs, and saves a small sample file under `data/sample_transactions.csv`.
- **Simulated Data Generator:** `src/data.py` also includes a deterministic synthetic UPI/PaySim-compatible transaction generator (fraud rate under 1%) so the pipeline and live stream simulator run offline without waiting on a full dataset download.

## Project Structure

```text
AIHack26-PS01-AlphaCoders/
├── app/
│   └── streamlit_app.py      # Real-time Streamlit dashboard, batch simulator & manual tester
├── data/
│   └── paysim.csv            # Place Kaggle PaySim CSV here (auto-ignored by Git)
├── docs/
│   └── ARCHITECTURE.md       # End-to-end architecture & threshold routing notes
├── models/
│   ├── fraud_model.joblib    # Serialized LightGBM model, feature list & evaluation metrics
│   └── metrics.json          # Baseline vs. LightGBM benchmark summary
├── src/
│   ├── __init__.py
│   ├── api.py                # FastAPI /health & /score endpoints with SHAP / LightGBM contrib
│   ├── data.py               # Loads data/paysim.csv, paysim.csv, or generates synthetic data
│   ├── features.py           # 15 domain-engineered UPI fraud & ledger consistency features
│   ├── privacy.py            # Salted SHA-256 UPI ID hashing & sensitive field stripping
│   └── train.py              # Trains Logistic Regression baseline & LightGBM classifier
├── tests/
│   └── test_pipeline.py      # Pytest suite verifying privacy hashing, /health & /score
├── .env.example              # Environment variables for API host, thresholds & hash salt
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 6. Setup and Run Steps (CPU Laptop)
* **Requirements**: Python 3.10+ on a standard CPU laptop (no GPU required).

### 1. Create & Activate Virtual Environment:
```powershell
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / WSL / macOS:
source .venv/bin/activate
```

### 2. Install Dependencies:
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --upgrade "numpy>=2.0,<2.3"
```

### 3. Train Model on paysim.csv:
```powershell
python -m src.train
```

### 4. Start FastAPI Backend (Terminal 1):
```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### 5. Launch ShieldUPI Streamlit App (Terminal 2):
```powershell
python -m streamlit run app/streamlit_app.py
```

### 6. Run Automated Tests:
```powershell
python -m pytest -v
```
## API Reference

### `POST /score`

**Sample Request:**
```json
{
  "transaction_id": "UPI20261208001",
  "sender_id": "user_a@okaxis",
  "receiver_id": "merchant_x@ybl",
  "step": 2,
  "type": "TRANSFER",
  "amount": 95000.0,
  "oldbalanceOrg": 96000.0,
  "newbalanceOrig": 1000.0,
  "oldbalanceDest": 0.0,
  "newbalanceDest": 0.0
}
```
**Sample Response:**
```json
{
  "transaction_id": "UPI20261208001",
  "sender_hash": "8f3c9a12e4b701d9",
  "receiver_hash": "4a19d07c82ef53b1",
  "fraud_probability": 0.9642,
  "decision": "BLOCK",
  "latency_ms": 6.42,
  "explainer_mode": "lightgbm_contrib",
  "top_reasons": [
    {
      "feature": "amount_to_org_ratio",
      "description": "High ratio of amount to available balance",
      "shap_impact": 3.412,
      "value": 0.9896
    },
    {
      "feature": "dest_unchanged_flag",
      "description": "Receiver balance did not reflect credit",
      "shap_impact": 2.185,
      "value": 1.0
    },
    {
      "feature": "is_transfer_or_cashout",
      "description": "High-risk transfer/cash-out channel",
      "shap_impact": 1.64,
      "value": 1.0
    }
  ]
}
```

---

**Configuration(.env):**
```text
API_HOST=127.0.0.1
API_PORT=8000
API_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)
MODEL_PATH=models/fraud_model.joblib
HASH_SALT=alpha_coders_aihack26_salt
REVIEW_THRESHOLD=0.45
BLOCK_THRESHOLD=0.80
```





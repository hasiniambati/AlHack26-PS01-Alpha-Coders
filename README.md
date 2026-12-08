# AIHack26-PS01 — Real-Time UPI Fraud Detection Engine

## 1. Problem Statement
- **Problem ID:** `PS-01`
- **Problem Title:** Real-Time UPI Fraud Detection Engine
- **Theme:** Theme 1 — BFSI & FinTech

---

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
AlHack26-PS01-AlphaCoders/
├── app/
│   └── streamlit_app.py          # Analyst dashboard, threshold sliders & stream simulator
├── docs/
│   ├── architecture.md           # System architecture & data-flow notes
│   ├── test_report.md            # Held-out test metrics vs. baseline & CPU latency
│   ├── screenshots/              # Dashboard UI screenshots
│   └── pitch_deck.pdf            # 5-slide hackathon pitch deck
├── notebooks/
│   └── 01_eda_and_baseline.ipynb # Exploratory analysis & baseline experiments
├── src/
│   ├── config.py                 # Runtime thresholds (allow/review/block) & safe logger
│   ├── data.py                   # PaySim loader, stratified sampler & synthetic UPI stream
│   ├── features.py               # Leak-free feature engineering pipeline
│   ├── train.py                  # Baseline vs. LightGBM/XGBoost training & evaluation
│   ├── explain.py                # SHAP TreeExplainer top-3 reason code mapper
│   └── api.py                    # FastAPI scoring endpoints (/health, /score)
├── .env.example                  # Non-secret configuration template
├── .gitignore
├── README.md
└── requirements.txt              # Pinned CPU-compatible Python dependencies
```

---
## 6. Setup and Run Steps (CPU Laptop)
* **Requirements:** Python 3.10+ on a standard CPU laptop (no GPU or paid cloud services required).

1. **Clone & install dependencies:**
   ```bash
   git clone [https://github.com/hasiniambati/AlHack26-PS01-AlphaCoders.git](https://github.com/hasiniambati/AlHack26-PS01-AlphaCoders.git)
   cd AlHack26-PS01-AlphaCoders
   python -m venv .venv
   ```
2. **Configure environment:**
   ```bash
   copy .env.example .env
   ```

   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt

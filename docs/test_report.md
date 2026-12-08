Evaluation Split: 80/20 stratified train/test split (random_state=42) via src/train.py
Target Fraud Recall: >= 85.00% | Latency SLA: < 100 ms on CPU

Model Comparison (Held-Out Test Set):
- Baseline (Logistic Regression with StandardScaler, class_weight="balanced", threshold >= 0.50):
  - Recall:    0.9920 (99.20%)
  - Precision: 0.7823 (78.23%)
  - F1 Score:  0.8748
  - PR-AUC:    0.9858

- Primary Model (LightGBM LGBMClassifier: n_estimators=180, lr=0.06, num_leaves=31, scale_pos_weight balanced, threshold >= 0.45):
  - Recall:    0.9980 (99.80%)  [+0.0060 over baseline; exceeds >= 85.00% target]
  - Precision: 1.0000 (100.00%) [+0.2177 over baseline; sharply cuts false positives]
  - F1 Score:  0.9990           [+0.1242 over baseline]
  - PR-AUC:    1.0000           [+0.0142 over baseline]

Artifacts & Automated Checks:
- Saved to: models/metrics.json and models/fraud_model.joblib
- Automated suite: python -m pytest -v (verifies privacy hashing, /health, and /score)
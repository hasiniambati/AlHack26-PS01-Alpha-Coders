# System Architecture — AIHack26-PS01

## End-to-End Flow
1. **Ingestion & Privacy Layer (`src/privacy.py`)**: Strips raw device/phone identifiers and SHA-256 hashes `sender_id` and `receiver_id` with a server-side salt.
2. **Feature Engineering (`src/features.py`)**: Computes 15 real-time behavioral and ledger consistency features (balance deltas, drain ratio, zero-after-tx flag, destination unchanged flag, night-window indicator).
3. **CPU-Optimized Inference (`src/train.py`, `src/api.py`)**: Uses LightGBM (`n_jobs=-1`) trained on PaySim data with class imbalance weighting (`scale_pos_weight`) to achieve >=85% recall and <100 ms single-request latency.
4. **Action Routing**:
   - `fraud_probability < 0.45` → **ALLOW**
   - `0.45 <= fraud_probability < 0.80` → **REVIEW**
   - `fraud_probability >= 0.80` → **BLOCK**
5. **Explainability (`SHAP TreeExplainer`)**: Computes per-transaction Shapley values and maps the top 3 features to human-readable reason codes.

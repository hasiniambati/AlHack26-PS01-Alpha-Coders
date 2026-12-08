import os
import random
import time
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Alpha Coders | Real-Time UPI Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Real-Time UPI Fraud Detection Engine (AIHack26-PS01)")
st.caption("Team Alpha Coders — GPCET, Kurnool | CPU-First LightGBM + SHAP TreeExplainer (<100 ms)")

if "history" not in st.session_state:
    st.session_state.history = []


def generate_sample_tx(force_fraud: bool = False) -> dict:
    tx_id = f"UPI{random.randint(10000000, 99999999)}"
    sender = f"user_{random.randint(100, 999)}@okaxis"
    receiver = f"acct_{random.randint(100, 999)}@ybl"
    if force_fraud:
        old_org = round(random.uniform(25000, 180000), 2)
        amount = round(old_org * random.uniform(0.90, 1.0), 2)
        new_org = round(max(0.0, old_org - amount), 2)
        old_dest = 0.0
        new_dest = 0.0
        tx_type = random.choice(["TRANSFER", "CASH_OUT"])
        step = random.choice([1, 2, 3, 25, 26, 50])
    else:
        tx_type = random.choice(["PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"])
        amount = round(random.uniform(120, 8500), 2)
        old_org = round(amount + random.uniform(2000, 45000), 2)
        new_org = round(old_org - amount, 2)
        old_dest = round(random.uniform(500, 20000), 2)
        new_dest = round(old_dest + amount, 2)
        step = random.randint(8, 22)

    return {
        "transaction_id": tx_id,
        "sender_id": sender,
        "receiver_id": receiver,
        "step": step,
        "type": tx_type,
        "amount": amount,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
    }


def score_via_api(payload: dict):
    try:
        resp = requests.post(f"{API_URL}/score", json=payload, timeout=5)
        resp.raise_for_status()
        return resp.json(), None
    except Exception as exc:
        return None, str(exc)


with st.sidebar:
    st.header("System Status & Controls")
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        st.success(f"FastAPI Online ({health.get('model', 'LightGBM')})")
        metrics = health.get("metrics", {}).get("lightgbm", {})
        if metrics:
            st.metric("Model Fraud Recall", f"{metrics.get('recall', 0)*100:.1f}%")
            st.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.4f}")
    except Exception:
        st.error("FastAPI Offline — Run `uvicorn src.api:app --reload`")

    st.divider()
    sim_count = st.slider("Batch Stream Size", min_value=5, max_value=30, value=12)
    fraud_rate = st.slider("Simulated Fraud Ratio", min_value=0.0, max_value=0.5, value=0.2, step=0.05)
    if st.button("▶ Run Live Stream Batch", use_container_width=True, type="primary"):
        for _ in range(sim_count):
            is_f = random.random() < fraud_rate
            tx = generate_sample_tx(force_fraud=is_f)
            res, err = score_via_api(tx)
            if res:
                res["amount"] = tx["amount"]
                res["type"] = tx["type"]
                st.session_state.history.insert(0, res)
            else:
                st.warning(f"API error: {err}")
                break

    if st.button("Clear History", use_container_width=True):
        st.session_state.history = []

tab_live, tab_manual = st.tabs(["📡 Live Stream & Analytics", "🧪 Single Transaction Tester"])

with tab_live:
    if not st.session_state.history:
        st.info("Click **▶ Run Live Stream Batch** in the sidebar or test a single transaction to see real-time scoring.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Scored", len(hist_df))
        c2.metric("Blocked", int((hist_df["decision"] == "BLOCK").sum()))
        c3.metric("Under Review", int((hist_df["decision"] == "REVIEW").sum()))
        c4.metric("Avg Latency", f"{hist_df['latency_ms'].mean():.1f} ms")

        col_chart, col_latest = st.columns([1, 1])
        with col_chart:
            counts = hist_df["decision"].value_counts().reset_index()
            counts.columns = ["Decision", "Count"]
            fig = px.bar(
                counts,
                x="Decision",
                y="Count",
                color="Decision",
                color_discrete_map={"ALLOW": "#2ecc71", "REVIEW": "#f39c12", "BLOCK": "#e74c3c"},
                title="Decision Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_latest:
            latest = st.session_state.history[0]
            st.subheader(f"Latest Alert: `{latest['transaction_id']}` → **{latest['decision']}**")
            st.write(
                f"**Fraud Probability:** `{latest['fraud_probability']*100:.2f}%` | "
                f"**Latency:** `{latest['latency_ms']} ms` | "
                f"**Sender Hash:** `{latest['sender_hash']}`"
            )
            st.markdown("**Top-3 SHAP Reason Codes:**")
            for r in latest["top_reasons"]:
                st.write(f"- **{r['description']}** (`{r['feature']}` = `{r['value']}`, SHAP impact: `{r['shap_impact']:+.4f}`)")

        st.subheader("Recent Scored Transactions")
        display_cols = ["transaction_id", "type", "amount", "fraud_probability", "decision", "latency_ms", "sender_hash", "receiver_hash"]
        st.dataframe(hist_df[display_cols], use_container_width=True)

with tab_manual:
    with st.form("manual_tx_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tx_id = st.text_input("Transaction ID", value="UPI20261208999")
            sender_id = st.text_input("Sender UPI ID (will be hashed)", value="rahul.k@okicici")
            receiver_id = st.text_input("Receiver UPI ID (will be hashed)", value="unknown.merchant@ybl")
        with col2:
            tx_type = st.selectbox("Transaction Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"])
            amount = st.number_input("Amount (₹)", min_value=1.0, value=75000.0, step=500.0)
            step = st.number_input("Hour Step (1–744)", min_value=1, max_value=744, value=2)
        with col3:
            old_org = st.number_input("Sender Old Balance (₹)", min_value=0.0, value=76000.0, step=500.0)
            new_org = st.number_input("Sender New Balance (₹)", min_value=0.0, value=1000.0, step=500.0)
            old_dest = st.number_input("Receiver Old Balance (₹)", min_value=0.0, value=0.0, step=500.0)
            new_dest = st.number_input("Receiver New Balance (₹)", min_value=0.0, value=0.0, step=500.0)

        submitted = st.form_submit_button("Score Transaction", type="primary")
        if submitted:
            payload = {
                "transaction_id": tx_id,
                "sender_id": sender_id,
                "receiver_id": receiver_id,
                "step": int(step),
                "type": tx_type,
                "amount": float(amount),
                "oldbalanceOrg": float(old_org),
                "newbalanceOrig": float(new_org),
                "oldbalanceDest": float(old_dest),
                "newbalanceDest": float(new_dest),
            }
            res, err = score_via_api(payload)
            if err:
                st.error(f"Scoring failed: {err}")
            else:
                res["amount"] = payload["amount"]
                res["type"] = payload["type"]
                st.session_state.history.insert(0, res)
                st.success(f"Decision: **{res['decision']}** | Probability: **{res['fraud_probability']*100:.2f}%** | Latency: **{res['latency_ms']} ms**")
                st.json(res)

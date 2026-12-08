import os
import random
import re
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="ShieldUPI — Real-Time UPI Fraud Detection Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_HISTORY_ROWS = 48

DEFAULT_MODEL_METRICS = {
    "model_name": "LightGBM",
    "recall": 0.9250,
    "precision": 0.8447,
    "f1": 0.8831,
    "pr_auc": 0.9709,
    "latency_sla_ms": 100.0,
}

PAGE_DESCRIPTIONS = {
    "Dashboard": "Real-time graphs, batch replay, and stream log",
    "Analyst Dashboard": "Alert queue, risk trends, and model performance",
    "Single Transaction Tester": "Individual scoring and top 3 SHAP reason codes",
}

st.markdown(
    """
    <style>
        .stApp {
            background-color: #f4f7fb;
            color: #0f172a;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
            padding-bottom: 1.5rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .brand-lockup {
            background: #0f172a;
            color: #f8fafc;
            border-radius: 12px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.9rem;
        }
        .brand-eyebrow {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #60a5fa;
            margin-bottom: 0.2rem;
        }
        .brand-main {
            font-size: 1.2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.15;
            color: #ffffff;
        }
        .brand-sub {
            font-size: 0.76rem;
            color: #cbd5e1;
            margin-top: 0.25rem;
            line-height: 1.3;
        }

        .sb-section {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #475569;
            margin: 0.9rem 0 0.4rem 0.15rem;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 0.3rem;
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 9px;
            padding: 0.48rem 0.75rem !important;
            margin: 0 !important;
            color: #1e293b !important;
            font-weight: 500 !important;
            transition: all 0.14s ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label:hover {
            border-color: #93c5fd;
            background-color: #eff6ff;
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
            background-color: #2563eb;
            border-color: #2563eb;
            color: #ffffff !important;
            font-weight: 600 !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {
            color: #ffffff !important;
        }

        .sb-panel {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.65rem 0.75rem;
            margin-top: 0.75rem;
        }
        .sb-panel-title {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 0.2rem;
        }
        .sb-panel-body {
            font-size: 0.8rem;
            color: #334155;
            line-height: 1.35;
        }

        .live-dot-on {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.76rem;
            font-weight: 700;
            color: #166534;
            background: #dcfce7;
            border: 1px solid #86efac;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }
        .live-dot-off {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.76rem;
            font-weight: 700;
            color: #991b1b;
            background: #fee2e2;
            border: 1px solid #fca5a5;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }

        /* Main Canvas */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1200px;
        }

        .hero-banner {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1.35rem 1.75rem;
            margin-top: 2.4rem;
            margin-bottom: 1.15rem;
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            overflow: visible;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.85rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #ffffff;
            background-color: #1d4ed8;
            border: 1px solid #1e40af;
            padding: 0.35rem 0.85rem;
            border-radius: 8px;
            margin-top: 0.2rem;
            margin-bottom: 0.65rem;
            line-height: 1.2;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a;
            margin: 0;
            line-height: 1.25;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #475569;
            margin: 0.3rem 0 0 0;
            line-height: 1.4;
        }

        .stream-pill-active {
            background: #ecfdf5;
            color: #065f46;
            border: 1px solid #6ee7b7;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .stream-pill-idle {
            background: #f1f5f9;
            color: #475569;
            border: 1px solid #cbd5e1;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            white-space: nowrap;
        }

        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.85rem 1.05rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        [data-testid="stMetricLabel"] {
            color: #475569 !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] {
            color: #0f172a !important;
        }

        .result-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1.3rem 1.5rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .badge {
            display: inline-block;
            padding: 0.34rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .badge-allow {
            background-color: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
        }
        .badge-review {
            background-color: #fef3c7;
            color: #92400e;
            border: 1px solid #fcd34d;
        }
        .badge-block {
            background-color: #fee2e2;
            color: #991b1b;
            border: 1px solid #fca5a5;
        }
        .reason-item {
            background: #f8fafc;
            border-left: 3px solid #2563eb;
            padding: 0.58rem 0.88rem;
            border-radius: 8px;
            margin-bottom: 0.5rem;
            color: #1e293b;
            font-size: 0.9rem;
        }
        .reason-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.14rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_shap_reason(item: Dict[str, Any]) -> Dict[str, str]:
    raw_desc = str(item.get("description") or "").strip()
    feat = str(item.get("feature") or "signal").strip()
    impact = float(item.get("shap_impact", 0.0))
    val = item.get("value")

    friendly_map = {
        "amount": "Transaction amount",
        "oldbalanceOrg": "Sender initial balance",
        "newbalanceOrig": "Sender remaining balance",
        "oldbalanceDest": "Recipient initial balance",
        "newbalanceDest": "Recipient updated balance",
        "step": "Transaction hour step",
        "type": "Transaction type",
        "overdraft_amount": "Balance shortfall amount",
        "amount_to_balance_ratio": "Amount to sender balance ratio",
    }

    label = raw_desc
    if not label or label.lower() == feat.lower() or "_" in label:
        key_clean = re.sub(r"^(type_|is_|feat_)", "", feat)
        label = friendly_map.get(key_clean, key_clean.replace("_", " ").capitalize())

    effect = "Raises risk" if impact > 0 else "Lowers risk" if impact < 0 else "Neutral"
    val_part = f" | Value: {val}" if val is not None else ""

    return {
        "title": f"{label} ({effect})",
        "meta": f"SHAP: {impact:+.4f}{val_part}",
        "compact": f"{label} [{impact:+.4f}]",
    }


def build_transaction_payload(
    tx_type: str,
    amount: float,
    oldbalance_org: float,
    oldbalance_dest: float,
    step: int = 14,
    tx_index: int = 1,
    sender_vpa: Optional[str] = None,
    receiver_vpa: Optional[str] = None,
    newbalance_dest_override: Optional[float] = None,
) -> Dict[str, Any]:
    safe_amount = max(0.01, float(amount))
    safe_orig = max(0.0, float(oldbalance_org))
    safe_dest = max(0.0, float(oldbalance_dest))

    if tx_type == "CASH_IN":
        newbalance_org = round(safe_orig + safe_amount, 2)
        newbalance_dest = (
            round(max(0.0, float(newbalance_dest_override)), 2)
            if newbalance_dest_override is not None
            else round(max(0.0, safe_dest - safe_amount), 2)
        )
        default_receiver = "liquidity_pool@okicici"
    elif tx_type == "PAYMENT":
        newbalance_org = max(0.0, round(safe_orig - safe_amount, 2))
        newbalance_dest = (
            round(max(0.0, float(newbalance_dest_override)), 2)
            if newbalance_dest_override is not None
            else round(safe_dest, 2)
        )
        default_receiver = "merchant_pos@ybl"
    else:
        # TRANSFER, CASH_OUT, DEBIT
        newbalance_org = max(0.0, round(safe_orig - safe_amount, 2))
        newbalance_dest = (
            round(max(0.0, float(newbalance_dest_override)), 2)
            if newbalance_dest_override is not None
            else round(safe_dest + safe_amount, 2)
        )
        default_receiver = "peer_user@okhdfcbank"

    return {
        "transaction_id": f"UPI{time.strftime('%H%M%S')}{random.randint(100, 999)}{tx_index}",
        "sender_id": (sender_vpa or "").strip() or f"user_{random.randint(100, 999)}@okaxis",
        "receiver_id": (receiver_vpa or "").strip() or default_receiver,
        "step": max(1, int(step)),
        "type": tx_type,
        "amount": safe_amount,
        "oldbalanceOrg": safe_orig,
        "newbalanceOrig": newbalance_org,
        "oldbalanceDest": safe_dest,
        "newbalanceDest": newbalance_dest,
    }


def score_transaction(payload: Dict[str, Any]) -> Dict[str, Any]:
    start = time.perf_counter()
    response = requests.post(f"{API_URL}/score", json=payload, timeout=10)
    if response.status_code == 422:
        raise ValueError(f"422 Schema Validation Error: {response.text}")
    response.raise_for_status()
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    data = response.json()
    raw_reasons = (data.get("top_reasons") or [])[:3]
    parsed_reasons = [format_shap_reason(r) for r in raw_reasons]

    return {
        "transaction_id": data.get("transaction_id", payload["transaction_id"]),
        "decision": str(data.get("decision", "ALLOW")).upper(),
        "probability": float(data.get("fraud_probability", 0.0)),
        "latency_ms": float(data.get("latency_ms", elapsed_ms)),
        "reasons": parsed_reasons,
    }


def fetch_health_metrics() -> Dict[str, Any]:
    metrics = dict(DEFAULT_MODEL_METRICS)
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2)
        if resp.ok:
            payload = resp.json()
            remote_m = payload.get("metrics") or {}
            for k in ("recall", "precision", "f1", "pr_auc"):
                if k in remote_m and remote_m[k] is not None:
                    metrics[k] = float(remote_m[k])
            if payload.get("model"):
                metrics["model_name"] = str(payload["model"])
    except Exception:
        pass
    return metrics


def check_api_online() -> bool:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=1.5)
        return resp.ok
    except Exception:
        return False


def generate_stream_batch(batch_size: int = 6) -> List[Dict[str, Any]]:
    batch: List[Dict[str, Any]] = []
    for i in range(batch_size):
        roll = random.random()
        if roll < 0.22:
            tx_type = random.choice(["TRANSFER", "CASH_OUT"])
            bal = round(random.uniform(50000, 180000), 2)
            amt = bal
            dest_bal = 0.0
            hr = random.choice([1, 2, 3, 23, 14])
        elif roll < 0.36:
            tx_type = "TRANSFER"
            bal = round(random.uniform(20000, 75000), 2)
            amt = round(bal * random.uniform(0.45, 0.75), 2)
            dest_bal = round(random.uniform(0, 5000), 2)
            hr = random.randint(1, 24)
        else:
            tx_type = random.choice(["PAYMENT", "CASH_IN", "TRANSFER"])
            bal = round(random.uniform(15000, 90000), 2)
            amt = round(random.uniform(120, 4200), 2)
            dest_bal = round(random.uniform(1000, 25000), 2)
            hr = random.randint(8, 22)

        batch.append(
            build_transaction_payload(
                tx_type=tx_type,
                amount=amt,
                oldbalance_org=bal,
                oldbalance_dest=dest_bal,
                step=hr,
                tx_index=i + 1,
            )
        )
    return batch


def ingest_stream_events(batch_size: int = 6) -> None:
    st.session_state.setdefault("tick_counter", 0)
    st.session_state.setdefault("stream_events", [])

    new_rows: List[Dict[str, Any]] = []
    for tx in generate_stream_batch(batch_size):
        st.session_state["tick_counter"] += 1
        seq = st.session_state["tick_counter"]
        res = score_transaction(tx)
        decision = res["decision"]
        default_status = "Open" if decision in ("BLOCK", "REVIEW") else "Cleared"
        new_rows.append(
            {
                "Sequence": seq,
                "Timestamp": time.strftime("%H:%M:%S"),
                "Txn ID": res["transaction_id"],
                "Type": tx["type"],
                "Amount (INR)": tx["amount"],
                "Sender Balance (INR)": tx["oldbalanceOrg"],
                "Risk Score": round(res["probability"], 4),
                "Decision": decision,
                "Status": default_status,
                "Latency (ms)": round(res["latency_ms"], 2),
                "Top 3 SHAP Reasons": " | ".join(r["compact"] for r in res["reasons"])
                or "Baseline activity",
            }
        )

    combined = st.session_state["stream_events"] + new_rows
    st.session_state["stream_events"] = combined[-MAX_HISTORY_ROWS:]
    st.session_state["health_metrics"] = fetch_health_metrics()


st.session_state.setdefault("live_streaming", False)
st.session_state.setdefault("stream_interval", 2.0)
st.session_state.setdefault("stream_events", [])
st.session_state.setdefault("tick_counter", 0)

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-eyebrow">Real-Time Risk Platform</div>
            <div class="brand-main">ShieldUPI</div>
            <div class="brand-sub">Real-Time UPI Fraud Detection Engine</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state["live_streaming"] = st.toggle(
        "Live Stream Mode",
        value=st.session_state["live_streaming"],
    )
    st.session_state["stream_interval"] = st.select_slider(
        "Stream Cadence (sec)",
        options=[1.0, 2.0, 3.0, 5.0],
        value=st.session_state["stream_interval"],
    )

    if st.button("Push Live Tick Now", use_container_width=True):
        try:
            ingest_stream_events(batch_size=6)
            st.rerun()
        except Exception as exc:
            st.error(f"Stream tick failed: {exc}")

    st.markdown(
        '<div class="sb-section">Real-Time Monitoring & Live Stream & Analytics</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=["Dashboard", "Analyst Dashboard", "Single Transaction Tester"],
        label_visibility="collapsed",
    )

    st.markdown(
        f"""
        <div class="sb-panel">
            <div class="sb-panel-title">{page}</div>
            <div class="sb-panel-body">{PAGE_DESCRIPTIONS[page]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_ok = check_api_online()
    status_html = (
        '<span class="live-dot-on">Engine Online (:8000)</span>'
        if api_ok
        else '<span class="live-dot-off">Engine Offline (:8000)</span>'
    )
    st.markdown(
        f"""
        <div class="sb-panel">
            <div class="sb-panel-title">Scoring API</div>
            <div style="margin-top:0.25rem;">{status_html}</div>
            <div class="sb-panel-body" style="margin-top:0.35rem; font-family:monospace; font-size:0.74rem;">{API_URL}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Top Header Banner
# ---------------------------------------------------------------------------
stream_badge = (
    f'<div class="stream-pill-active">LIVE STREAM ({st.session_state["stream_interval"]}s)</div>'
    if st.session_state["live_streaming"]
    else '<div class="stream-pill-idle">STREAM PAUSED</div>'
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <div class="hero-badge">ShieldUPI</div>
            <h1 class="hero-title">Real-Time UPI Fraud Detection Engine</h1>
            <p class="hero-sub">Sub-100ms CPU Risk Scoring, Tiered Action Routing, and SHAP Explainability</p>
        </div>
        {stream_badge}
    </div>
    """,
    unsafe_allow_html=True,
)

# ===========================================================================
# PAGE 1: Dashboard
# ===========================================================================
if page == "Dashboard":
    st.markdown("### Real-Time Monitoring & Live Stream & Analytics")

    c_a, c_b, c_c = st.columns([1.3, 1.3, 2.4], vertical_alignment="center")
    with c_a:
        if st.button("Run Live Stream Batch", type="primary", use_container_width=True):
            try:
                ingest_stream_events(batch_size=8)
                st.rerun()
            except Exception as exc:
                st.error(f"Scoring request failed at `{API_URL}/score`: {exc}")
    with c_b:
        if st.button("Clear Stream Window", use_container_width=True):
            st.session_state["stream_events"] = []
            st.session_state["tick_counter"] = 0
            st.rerun()
    with c_c:
        st.caption(
            f"Streaming rolling window (up to {MAX_HISTORY_ROWS} events) against `{API_URL}/score`."
        )

    df = pd.DataFrame(st.session_state["stream_events"])

    if not df.empty:
        allow_cnt = int((df["Decision"] == "ALLOW").sum())
        review_cnt = int((df["Decision"] == "REVIEW").sum())
        block_cnt = int((df["Decision"] == "BLOCK").sum())
        avg_lat = round(float(df["Latency (ms)"].mean()), 2)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Window Events", len(df))
        m2.metric("Allowed", allow_cnt)
        m3.metric("Review", review_cnt)
        m4.metric("Blocked", block_cnt)
        m5.metric("Avg Latency", f"{avg_lat} ms")

        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("#### Real-Time Fraud Probability Stream")
            st.line_chart(df.set_index("Sequence")[["Risk Score"]], height=240)
        with g2:
            st.markdown("#### Real-Time Scoring Latency (ms)")
            st.bar_chart(df.set_index("Sequence")[["Latency (ms)"]], height=240)

        st.markdown("#### Live Stream Transaction Feed")
        st.dataframe(
            df.iloc[::-1].drop(columns=["Sequence"]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Amount (INR)": st.column_config.NumberColumn(format="INR %.2f"),
                "Sender Balance (INR)": st.column_config.NumberColumn(
                    format="INR %.2f"
                ),
                "Risk Score": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=1.0, format="%.2f"
                ),
            },
        )
    else:
        st.info(
            "Toggle **Live Stream Mode** in the sidebar or click **Run Live Stream Batch** to start real-time telemetry."
        )

    if st.session_state["live_streaming"]:
        time.sleep(float(st.session_state["stream_interval"]))
        try:
            ingest_stream_events(batch_size=3)
        except Exception:
            st.session_state["live_streaming"] = False
        st.rerun()

# ===========================================================================
# PAGE 2: Analyst Dashboard
# ===========================================================================
elif page == "Analyst Dashboard":
    st.markdown("### Analyst Dashboard")

    df = pd.DataFrame(st.session_state["stream_events"])
    metrics: Dict[str, Any] = st.session_state.get(
        "health_metrics", DEFAULT_MODEL_METRICS
    )

    if df.empty:
        st.info("No live events in memory yet. Push a batch to inspect alerts and trends.")
        if st.button("Run Live Stream Batch", type="primary"):
            try:
                ingest_stream_events(batch_size=8)
                st.rerun()
            except Exception as exc:
                st.error(f"Scoring request failed at `{API_URL}/score`: {exc}")
    else:
        avg_lat = round(float(df["Latency (ms)"].mean()), 2)

        st.markdown("#### Alert Queue")
        tier_filter = st.multiselect(
            "Filter Alert Tier",
            options=["BLOCK", "REVIEW"],
            default=["BLOCK", "REVIEW"],
        )
        alerts_df = df[df["Decision"].isin(tier_filter)].sort_values(
            by="Risk Score", ascending=False
        )
        if alerts_df.empty:
            st.success("No matching REVIEW or BLOCK alerts in the active window.")
        else:
            st.dataframe(
                alerts_df[
                    [
                        "Timestamp",
                        "Txn ID",
                        "Decision",
                        "Status",
                        "Risk Score",
                        "Type",
                        "Amount (INR)",
                        "Latency (ms)",
                        "Top 3 SHAP Reasons",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Amount (INR)": st.column_config.NumberColumn(format="INR %.2f"),
                    "Risk Score": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                },
            )

        st.markdown("#### Trends")
        t1, t2 = st.columns(2, gap="large")
        with t1:
            st.caption("Risk Score Trend Across Stream")
            st.line_chart(df.set_index("Sequence")[["Risk Score"]], height=220)
        with t2:
            st.caption("Transaction Amount Trend (INR)")
            st.area_chart(df.set_index("Sequence")[["Amount (INR)"]], height=220)

        st.markdown("#### Model Performance")
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Recall", f"{metrics.get('recall', 0.9250):.4f}")
        p2.metric("Precision", f"{metrics.get('precision', 0.8447):.4f}")
        p3.metric("F1 Score", f"{metrics.get('f1', 0.8831):.4f}")
        p4.metric("PR-AUC", f"{metrics.get('pr_auc', 0.9709):.4f}")
        sla_label = "PASS (<100ms)" if avg_lat < 100.0 else "ABOVE 100ms"
        p5.metric("Latency SLA", sla_label)

# ===========================================================================
# PAGE 3: Single Transaction Tester
# ===========================================================================
else:
    st.markdown("### Single Transaction Tester")
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.markdown("#### Transaction Parameters")
        with st.form("single_tx_form", border=True):
            tx_type = st.selectbox(
                "Transaction Type",
                options=["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
                index=1,
            )
            amount = st.number_input(
                "Transaction Amount (INR)",
                min_value=0.01,
                max_value=10_000_000.0,
                value=85000.0,
                step=500.0,
            )
            oldbalance_org = st.number_input(
                "Sender Initial Balance (INR)",
                min_value=0.0,
                max_value=50_000_000.0,
                value=85000.0,
                step=500.0,
            )
            oldbalance_dest = st.number_input(
                "Recipient Initial Balance (INR)",
                min_value=0.0,
                max_value=50_000_000.0,
                value=0.0,
                step=500.0,
            )
            step = st.slider(
                "Hour of Day (Step)",
                min_value=1,
                max_value=24,
                value=14,
            )

            with st.expander("Advanced UPI Metadata (Optional)", expanded=False):
                sender_vpa = st.text_input(
                    "Sender VPA / ID",
                    placeholder="e.g., customer@okaxis",
                )
                receiver_vpa = st.text_input(
                    "Recipient VPA / ID",
                    placeholder="e.g., merchant@ybl",
                )
                custom_dest_after = st.number_input(
                    "Recipient Post-Txn Balance Override (INR, 0 = auto)",
                    min_value=0.0,
                    max_value=50_000_000.0,
                    value=0.0,
                    step=500.0,
                )

            submitted = st.form_submit_button(
                "Evaluate Transaction",
                type="primary",
                use_container_width=True,
            )

    with right_col:
        st.markdown("#### Evaluation Output")
        if submitted:
            insufficient_balance = (
                tx_type in ("TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT")
                and float(amount) > float(oldbalance_org)
            )
            if insufficient_balance:
                st.warning(
                    f"Insufficient balance warning: Amount (INR {amount:,.2f}) exceeds sender balance (INR {oldbalance_org:,.2f})."
                )

            payload = build_transaction_payload(
                tx_type=tx_type,
                amount=amount,
                oldbalance_org=oldbalance_org,
                oldbalance_dest=oldbalance_dest,
                step=step,
                sender_vpa=sender_vpa,
                receiver_vpa=receiver_vpa,
                newbalance_dest_override=(
                    custom_dest_after if custom_dest_after > 0 else None
                ),
            )
            try:
                result = score_transaction(payload)
                decision = result["decision"]
                prob_pct = round(result["probability"] * 100, 2)
                latency = round(result["latency_ms"], 2)
                reasons = result["reasons"]

                if insufficient_balance:
                    decision = "BLOCK"
                    prob_pct = max(prob_pct, 95.0)
                    reasons = [
                        {
                            "title": "Balance shortfall amount (Raises risk)",
                            "meta": f"Shortfall: INR {(float(amount) - float(oldbalance_org)):,.2f}",
                        }
                    ] + reasons[:2]

                badge_class = {
                    "ALLOW": "badge-allow",
                    "REVIEW": "badge-review",
                    "BLOCK": "badge-block",
                }.get(decision, "badge-review")

                reasons_html = "".join(
                    f"""
                    <div class="reason-item">
                        <div><strong>{idx}. {r["title"]}</strong></div>
                        <div class="reason-sub">{r["meta"]}</div>
                    </div>
                    """
                    for idx, r in enumerate(reasons, start=1)
                ) or '<div class="reason-item">No elevated risk signals triggered.</div>'

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem;">
                            <span style="font-weight:600; color:#475569;">Risk Decision</span>
                            <span class="badge {badge_class}">{decision}</span>
                        </div>
                        <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem; margin-bottom:1.15rem;">
                            <div style="background:#f8fafc; padding:0.75rem; border-radius:8px; border:1px solid #e2e8f0;">
                                <div style="font-size:0.8rem; color:#64748b;">Fraud Probability</div>
                                <div style="font-size:1.35rem; font-weight:700; color:#0f172a;">{prob_pct}%</div>
                            </div>
                            <div style="background:#f8fafc; padding:0.75rem; border-radius:8px; border:1px solid #e2e8f0;">
                                <div style="font-size:0.8rem; color:#64748b;">Inference Latency</div>
                                <div style="font-size:1.35rem; font-weight:700; color:#0f172a;">{latency} ms</div>
                            </div>
                        </div>
                        <div style="font-weight:600; color:#334155; margin-bottom:0.5rem; font-size:0.9rem;">
                            Top 3 SHAP Reason Codes
                        </div>
                        {reasons_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Scoring request failed at `{API_URL}/score`: {exc}")
        else:
            st.markdown(
                """
                <div class="result-card" style="color:#64748b;">
                    Enter transaction details on the left and click <strong>Evaluate Transaction</strong> to view the risk decision, fraud probability, latency, and top 3 SHAP reason codes.
                </div>
                """,
                unsafe_allow_html=True,
            )
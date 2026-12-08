import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "hour_of_day",
    "is_night",
    "is_transfer_or_cashout",
    "type_code",
    "org_balance_delta",
    "dest_balance_delta",
    "amount_to_org_ratio",
    "org_zero_after_tx",
    "dest_unchanged_flag",
    "error_balance_org",
]

FEATURE_LABELS = {
    "amount": "High transaction amount",
    "oldbalanceOrg": "Sender pre-transaction balance",
    "newbalanceOrig": "Sender post-transaction balance",
    "oldbalanceDest": "Receiver pre-transaction balance",
    "newbalanceDest": "Receiver post-transaction balance",
    "hour_of_day": "Transaction hour of day",
    "is_night": "Late-night transaction window (00:00–05:00)",
    "is_transfer_or_cashout": "High-risk transfer/cash-out channel",
    "type_code": "Transaction channel category",
    "org_balance_delta": "Large sender balance depletion",
    "dest_balance_delta": "Unusual receiver balance change",
    "amount_to_org_ratio": "High ratio of amount to available balance",
    "org_zero_after_tx": "Sender account emptied to zero",
    "dest_unchanged_flag": "Receiver balance did not reflect credit",
    "error_balance_org": "Sender balance ledger discrepancy",
}

TYPE_MAP = {"PAYMENT": 0, "TRANSFER": 1, "CASH_OUT": 2, "DEBIT": 3, "CASH_IN": 4}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"].astype(float)
    out["oldbalanceOrg"] = df["oldbalanceOrg"].astype(float)
    out["newbalanceOrig"] = df["newbalanceOrig"].astype(float)
    out["oldbalanceDest"] = df["oldbalanceDest"].astype(float)
    out["newbalanceDest"] = df["newbalanceDest"].astype(float)

    step = df["step"].astype(int) if "step" in df.columns else 12
    out["hour_of_day"] = step % 24
    out["is_night"] = ((out["hour_of_day"] >= 0) & (out["hour_of_day"] <= 5)).astype(int)

    tx_type = df["type"].astype(str).str.upper()
    out["is_transfer_or_cashout"] = tx_type.isin(["TRANSFER", "CASH_OUT"]).astype(int)
    out["type_code"] = tx_type.map(TYPE_MAP).fillna(0).astype(int)

    out["org_balance_delta"] = out["oldbalanceOrg"] - out["newbalanceOrig"]
    out["dest_balance_delta"] = out["newbalanceDest"] - out["oldbalanceDest"]
    out["amount_to_org_ratio"] = np.where(
        out["oldbalanceOrg"] > 0,
        out["amount"] / (out["oldbalanceOrg"] + 1e-6),
        out["amount"] / 1000.0,
    )
    out["org_zero_after_tx"] = ((out["oldbalanceOrg"] > 0) & (out["newbalanceOrig"] == 0)).astype(int)
    out["dest_unchanged_flag"] = ((out["amount"] > 0) & (out["dest_balance_delta"] == 0)).astype(int)
    out["error_balance_org"] = out["newbalanceOrig"] + out["amount"] - out["oldbalanceOrg"]

    return out[FEATURE_COLUMNS]

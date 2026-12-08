import os
import numpy as np
import pandas as pd

TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


def generate_synthetic_paysim(n_samples: int = 25000, fraud_ratio: float = 0.04, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    legit_types = rng.choice(TX_TYPES, size=n_legit, p=[0.42, 0.12, 0.22, 0.04, 0.20])
    legit_amount = np.round(rng.lognormal(mean=8.2, sigma=1.3, size=n_legit), 2)
    legit_old_org = np.round(legit_amount + rng.lognormal(mean=9.0, sigma=1.4, size=n_legit), 2)
    legit_new_org = np.maximum(0.0, np.round(legit_old_org - legit_amount, 2))
    legit_old_dest = np.round(rng.lognormal(mean=8.8, sigma=1.5, size=n_legit), 2)
    legit_new_dest = np.round(legit_old_dest + legit_amount, 2)
    legit_step = rng.integers(1, 744, size=n_legit)

    fraud_types = rng.choice(["TRANSFER", "CASH_OUT"], size=n_fraud, p=[0.5, 0.5])
    fraud_old_org = np.round(rng.lognormal(mean=11.0, sigma=1.1, size=n_fraud), 2)
    drain_factor = rng.uniform(0.85, 1.0, size=n_fraud)
    fraud_amount = np.round(fraud_old_org * drain_factor, 2)
    fraud_new_org = np.maximum(0.0, np.round(fraud_old_org - fraud_amount, 2))
    fraud_old_dest = np.round(rng.exponential(scale=1500.0, size=n_fraud), 2)
    fraud_new_dest = np.where(
        rng.random(n_fraud) < 0.65,
        fraud_old_dest,
        np.round(fraud_old_dest + fraud_amount, 2),
    )
    fraud_step = rng.integers(1, 744, size=n_fraud)

    df_legit = pd.DataFrame({
        "step": legit_step,
        "type": legit_types,
        "amount": legit_amount,
        "oldbalanceOrg": legit_old_org,
        "newbalanceOrig": legit_new_org,
        "oldbalanceDest": legit_old_dest,
        "newbalanceDest": legit_new_dest,
        "isFraud": 0,
    })

    df_fraud = pd.DataFrame({
        "step": fraud_step,
        "type": fraud_types,
        "amount": fraud_amount,
        "oldbalanceOrg": fraud_old_org,
        "newbalanceOrig": fraud_new_org,
        "oldbalanceDest": fraud_old_dest,
        "newbalanceDest": fraud_new_dest,
        "isFraud": 1,
    })

    return pd.concat([df_legit, df_fraud], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _sample_dataframe(df: pd.DataFrame, n_samples: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n_samples:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    fraud_df = df[df["isFraud"] == 1]
    legit_df = df[df["isFraud"] == 0]
    n_fraud = min(len(fraud_df), max(1, int(n_samples * 0.1)))
    n_legit = max(1, n_samples - n_fraud)

    sampled_fraud = fraud_df.sample(n=n_fraud, random_state=seed) if len(fraud_df) > n_fraud else fraud_df
    sampled_legit = legit_df.sample(n=min(len(legit_df), n_legit), random_state=seed)
    return pd.concat([sampled_fraud, sampled_legit], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_or_create_dataset(
    csv_path: str = "data/paysim.csv",
    fallback_path: str = "data/paysim_sample.csv",
    n_samples: int = 25000,
) -> pd.DataFrame:
    # If paysim.csv was placed directly in the repo root, use it automatically
    candidate_paths = [csv_path, "paysim.csv", fallback_path]
    for path in candidate_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            return _sample_dataframe(df, n_samples=n_samples)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df = generate_synthetic_paysim(n_samples=n_samples)
    df.to_csv(fallback_path, index=False)
    return df


if __name__ == "__main__":
    data = load_or_create_dataset()
    print(f"Dataset ready: {len(data)} rows | Fraud count: {int(data['isFraud'].sum())}")

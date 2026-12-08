from fastapi.testclient import TestClient
from src.api import app
from src.privacy import sanitize_transaction

client = TestClient(app)


def test_privacy_hashing():
    raw = {"sender_id": "alice@okaxis", "receiver_id": "bob@ybl", "amount": 500.0}
    clean = sanitize_transaction(raw)
    assert "sender_id" not in clean
    assert "receiver_id" not in clean
    assert len(clean["sender_hash"]) == 16
    assert len(clean["receiver_hash"]) == 16


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["metrics"]["lightgbm"]["recall"] >= 0.85


def test_score_endpoint():
    payload = {
        "transaction_id": "UPI_TEST_01",
        "sender_id": "victim@okaxis",
        "receiver_id": "fraudster@ybl",
        "step": 2,
        "type": "TRANSFER",
        "amount": 95000.0,
        "oldbalanceOrg": 96000.0,
        "newbalanceOrig": 1000.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }
    resp = client.post("/score", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"] in {"ALLOW", "REVIEW", "BLOCK"}
    assert len(data["top_reasons"]) == 3
    assert data["latency_ms"] < 500

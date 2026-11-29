import random
import time
from pathlib import Path
import joblib
import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.data_loader import load_and_split_data


def _get_sample_rows():
    project_root = Path(__file__).resolve().parents[1]
    for path in [
        project_root / "data" / "creditcard.csv",
        project_root / "creditcard" / "creditcard.csv",
        project_root.parent / "creditcard.csv",
    ]:
        if path.exists():
            _, X_val, _, _, y_val, _ = load_and_split_data(str(path))
            artifact = joblib.load(project_root / "models" / "fraud_detector_v2.joblib")
            probs = artifact["model"].predict_proba(X_val)[:, 1]

            legit_row = X_val[probs < 0.001].iloc[0].to_dict()
            challenge_mask = (probs >= artifact["threshold"]) & (probs < 0.50)
            challenge_row = X_val[challenge_mask].iloc[0].to_dict()
            block_row = X_val[probs >= 0.50].iloc[0].to_dict()
            return legit_row, challenge_row, block_row
    raise FileNotFoundError("creditcard.csv not found")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def sample_payloads():
    return _get_sample_rows()


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["model_version"] == "2.0.0"


def test_routing_branches_and_shap(client, sample_payloads):
    legit_tx, challenge_tx, block_tx = sample_payloads

    # 1. APPROVE fast path: risk_factors must be empty
    res_approve = client.post("/predict", json=legit_tx).json()
    assert res_approve["decision"] == "APPROVE"
    assert res_approve["risk_factors"] == []

    # 2. CHALLENGE_OTP path: must emit 1-3 positive SHAP risk drivers
    res_challenge = client.post("/predict", json=challenge_tx).json()
    assert res_challenge["decision"] == "CHALLENGE_OTP"
    assert 1 <= len(res_challenge["risk_factors"]) <= 3
    assert all(rf["shap_contribution"] > 0 for rf in res_challenge["risk_factors"])

    # 3. BLOCK path: high probability + positive SHAP risk drivers
    res_block = client.post("/predict", json=block_tx).json()
    assert res_block["decision"] == "BLOCK"
    assert res_block["fraud_probability"] >= 0.50
    assert 1 <= len(res_block["risk_factors"]) <= 3


def test_key_order_permutation_invariance(client, sample_payloads):
    _, _, block_tx = sample_payloads
    baseline = client.post("/predict", json=block_tx).json()

    keys = list(block_tx.keys())
    rng = random.Random(42)
    rng.shuffle(keys)
    shuffled_tx = {k: block_tx[k] for k in keys}

    permuted = client.post("/predict", json=shuffled_tx).json()
    assert permuted["fraud_probability"] == baseline["fraud_probability"]
    assert permuted["decision"] == baseline["decision"]


def test_schema_validation_rejects_negative_amount(client, sample_payloads):
    legit_tx, _, _ = sample_payloads
    invalid_tx = {**legit_tx, "Amount": -10.0}
    res = client.post("/predict", json=invalid_tx)
    assert res.status_code == 422


def test_approve_latency_bound(client, sample_payloads):
    legit_tx, _, _ = sample_payloads
    # Warmup
    client.post("/predict", json=legit_tx)

    latencies_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        res = client.post("/predict", json=legit_tx)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.status_code == 200

    p95_ms = sorted(latencies_ms)[int(0.95 * len(latencies_ms))]
    assert p95_ms < 50.0, f"p95 latency too high: {p95_ms:.2f} ms"
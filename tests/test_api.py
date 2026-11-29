"""API tests. Model-dependent tests are skipped when trained artifacts are absent (e.g. in CI)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from changeguard.api import app

client = TestClient(app)
HAS_JIT = Path("artifacts/jit/checkpoints/changeguard_bigru_attn.pt").exists()
HAS_LOGS = Path("artifacts/logs/logkey_gru.pt").exists()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_validation_error():
    r = client.post("/v1/changes/score", json={"message": "x", "metrics": {"la": -5}})
    assert r.status_code == 422


@pytest.mark.skipif(not HAS_JIT, reason="trained JIT model not available")
def test_score_change():
    body = {"message": "HBASE-1 Rewrite region split and add retry",
            "metrics": {"la": 900, "ld": 300, "nf": 20, "nd": 8, "ns": 3, "ent": 3.5},
            "history": [{"la": 10, "ld": 2, "dt_hours": 3}]}
    r = client.post("/v1/changes/score", json=body)
    assert r.status_code == 200
    out = r.json()
    assert 0 <= out["probability"] <= 1 and out["level"] in {"LOW", "MEDIUM", "HIGH"}


@pytest.mark.skipif(not HAS_JIT, reason="trained JIT model not available")
def test_large_change_riskier_than_typo_fix():
    small = client.post("/v1/changes/score", json={
        "message": "Fix typo in javadoc", "metrics": {"la": 1, "ld": 1, "nf": 1, "aexp": 500}}).json()
    big = client.post("/v1/changes/score", json={
        "message": "Rewrite scheduler", "metrics": {"la": 2000, "ld": 800, "nf": 40, "nd": 12,
                                                    "ns": 4, "ent": 4.5, "aexp": 5}}).json()
    assert big["probability"] > small["probability"]


@pytest.mark.skipif(not HAS_LOGS, reason="trained log model not available")
def test_score_logs_normal_vs_truncated():
    normal = [5, 5, 5, 22, 11, 9, 11, 9, 11, 9, 26, 26, 26, 23, 23, 23, 21, 21, 21]
    assert client.post("/v1/logs/score", json={"keys": normal}).json()["anomalous"] is False
    truncated = client.post("/v1/logs/score", json={"keys": normal[:5]}).json()
    assert truncated["anomalous"] is True and truncated["abnormal_ending"] is True

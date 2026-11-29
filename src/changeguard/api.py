"""REST service exposing ChangeGuard.

    uvicorn changeguard.api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000/docs
"""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from changeguard import __version__
from changeguard.inference import ChangeRiskPredictor, LogAnomalyDetector

JIT_DIR = os.getenv("CHANGEGUARD_JIT_DIR", "artifacts/jit")
LOG_CKPT = os.getenv("CHANGEGUARD_LOG_CKPT", "artifacts/logs/logkey_gru.pt")

app = FastAPI(title="ChangeGuard API", version=__version__,
              description="GRU-based change risk scoring and log anomaly detection.")


class ChangeMetrics(BaseModel):
    la: float = Field(0, ge=0, description="lines added")
    ld: float = Field(0, ge=0, description="lines deleted")
    nf: float = Field(1, ge=0, description="files modified")
    nd: float = Field(1, ge=0, description="directories modified")
    ns: float = Field(1, ge=0, description="subsystems modified")
    ent: float = Field(0, ge=0, description="entropy of changes across files")
    ndev: float = Field(0, ge=0, description="developers who previously changed the files")
    age: float = Field(0, ge=0, description="mean days since last change of the files")
    nuc: float = Field(0, ge=0, description="unique previous changes to the files")
    aexp: float = Field(0, ge=0, description="author experience (commits)")
    arexp: float = Field(0, ge=0, description="recency-weighted author experience")
    asexp: float = Field(0, ge=0, description="author experience in the subsystems")
    fix: float = Field(0, ge=0, le=1, description="1 if the change is a bug fix")


class HistoryItem(ChangeMetrics):
    dt_hours: float = Field(0, ge=0, description="hours since the previous change")


class ChangeRequest(BaseModel):
    message: str = Field(..., examples=["HBASE-1234 Refactor region split logic and add retry"])
    metrics: ChangeMetrics
    history: list[HistoryItem] = Field(default_factory=list, max_length=64)


class LogRequest(BaseModel):
    keys: list[int] = Field(..., min_length=1, max_length=10_000, examples=[[5, 5, 22, 11, 9, 26]])


@lru_cache
def change_model() -> ChangeRiskPredictor:
    return ChangeRiskPredictor(JIT_DIR)


@lru_cache
def log_model() -> LogAnomalyDetector:
    return LogAnomalyDetector(LOG_CKPT)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/v1/changes/score")
def score_change(req: ChangeRequest) -> dict:
    try:
        report = change_model().predict(req.message, req.metrics.model_dump(),
                                        [h.model_dump() for h in req.history])
    except FileNotFoundError as e:
        raise HTTPException(503, f"Model artifacts not found: {e}") from e
    return report.to_dict()


@app.post("/v1/logs/score")
def score_logs(req: LogRequest) -> dict:
    try:
        return log_model().score(req.keys)
    except FileNotFoundError as e:
        raise HTTPException(503, f"Model artifacts not found: {e}") from e

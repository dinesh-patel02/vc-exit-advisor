"""
VC Exit Advisor - Backend
==========================
Serves:
  - GET  /                -> frontend (static/index.html)
  - GET  /api/metadata     -> category options + model performance info
  - POST /api/predict      -> real inference from the trained RandomForest pipeline
                               + a rule-based exit-strategy playbook recommendation

Run locally:
    uvicorn app:app --reload --port 8000
Then open http://localhost:8000
"""

import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="VC Exit Advisor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Load model + metadata once at startup ----------
MODEL = joblib.load("model/vc_exit_model.joblib")
with open("model/model_metadata.json") as f:
    METADATA = json.load(f)


class PredictRequest(BaseModel):
    founded_year: int = Field(..., ge=1990, le=2026)
    total_equity_funding_usd: float = Field(..., ge=0)
    company_age_at_last_funding: float = Field(..., ge=0, le=40)
    country: str
    sector_clean: str
    investor_type: str


@app.get("/api/metadata")
def get_metadata():
    return {
        "category_options": METADATA["category_options"],
        "model_name": METADATA["best_model"],
        "model_performance": METADATA["results"],
        "excluded_leakage_columns": METADATA["excluded_leakage_columns"],
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.country not in METADATA["category_options"]["country"]:
        raise HTTPException(400, f"Unknown country: {req.country}")
    if req.sector_clean not in METADATA["category_options"]["sector_clean"]:
        raise HTTPException(400, f"Unknown sector: {req.sector_clean}")
    if req.investor_type not in METADATA["category_options"]["investor_type"]:
        raise HTTPException(400, f"Unknown investor type: {req.investor_type}")

    import numpy as np
    log_funding = float(np.log1p(req.total_equity_funding_usd))

    row = pd.DataFrame([{
        "log_funding": log_funding,
        "company_age_at_last_funding": req.company_age_at_last_funding,
        "founded_year": req.founded_year,
        "country": req.country,
        "sector_clean": req.sector_clean,
        "investor_type": req.investor_type,
    }])

    prob = float(MODEL.predict_proba(row)[0, 1])
    playbook = build_playbook(req, prob)

    best_model_stats = next(r for r in METADATA["results"] if r["model"] == METADATA["best_model"])

    return {
        "high_outcome_probability": round(prob, 4),
        "confidence_band": confidence_band(prob),
        "playbook": playbook,
        "model_used": METADATA["best_model"],
        "model_cv_auc": best_model_stats["cv_mean_auc"],
    }


def confidence_band(prob: float) -> str:
    if prob >= 0.66:
        return "High likelihood"
    elif prob >= 0.4:
        return "Moderate likelihood"
    else:
        return "Low likelihood"


def build_playbook(req: PredictRequest, prob: float) -> dict:
    """
    Rule-based exit-strategy recommendation layer.
    This is NOT part of the ML model - it's a qualitative decision layer
    informed by the case-study research (3one4/Toddle, Souled Store, Urban
    Company) on top of the model's quantitative probability output.
    """
    age = req.company_age_at_last_funding
    funding = req.total_equity_funding_usd

    if prob >= 0.66 and funding >= 50_000_000 and age >= 7:
        primary = "IPO"
        reasoning = (
            "High predicted outcome probability, substantial capital raised, "
            "and enough operating history suggest the company has the scale "
            "and track record public markets look for. An IPO captures the "
            "most upside if market conditions are favorable."
        )
        alt = "Strategic M&A, if a market window for IPO is not currently favorable."
    elif prob >= 0.5 and funding < 50_000_000:
        primary = "Strategic Acquisition / M&A"
        reasoning = (
            "Solid fundamentals but funding scale is more moderate - a strategic "
            "acquirer can pay a premium for the technology, team, or market "
            "position without requiring IPO-scale metrics or public-market timing risk."
        )
        alt = "Secondary sale to another VC/PE firm if the acquirer market is thin."
    elif prob >= 0.3:
        primary = "Secondary Sale"
        reasoning = (
            "Moderate outlook - a secondary sale lets early investors realize "
            "partial liquidity without forcing an exit before the company is "
            "fully ready, similar to 3one4 Capital's exit from Toddle after its "
            "Series A."
        )
        alt = "Hold and reassess after the next funding round."
    else:
        primary = "Liquidation or Acquihire (last resort)"
        reasoning = (
            "Low predicted outcome probability given current scale and age. "
            "If growth doesn't materially improve, prioritizing an orderly "
            "liquidation or acquihire limits further capital loss and secures "
            "outcomes for the team."
        )
        alt = "Bridge financing to extend runway if there is a credible path to improved metrics."

    return {
        "primary_recommendation": primary,
        "reasoning": reasoning,
        "alternative": alt,
    }


# Serve the frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")

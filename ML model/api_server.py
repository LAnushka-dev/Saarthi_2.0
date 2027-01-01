"""
FastAPI Inference Server for Saarthi / AgriRoute ML Platform
============================================================
Unified inference layer serving all 5 AI/ML modules:
  Model 1: Hybrid Semantic Crop-State Knowledge Engine + Hinglish NLP Pipeline
  Model 2: PyTorch 2-Layer LSTM Production Forecasting Engine + Benchmarks
  Model 3: 15-Zone ICAR Agro-Climatic Surplus/Deficit Engine
  Model 4: CropGuard Biological Spoilage & Cold-Chain Risk Engine
  Model 5: Multi-Modal Road + Kisan Rail Route Optimizer (Spoilage-Aware Dijkstra)

Run with:
  uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path
from typing import Literal, Optional

# Ensure sibling imports work regardless of current working directory
THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from model1_crop_knowledge import CropKnowledgeEngine, parse_nlp_query
from model2_production_forecast import ProductionForecaster
from model3_surplus_deficit import SurplusDeficitModel, ZONES, DEFAULT_ZONE_PRODUCTION_KMT
from model4_spoilage import assess_spoilage, list_crops as list_spoilage_crops
from model5_route_optimizer import optimize_route, list_cities, network_stats

# ---------------------------------------------------------------------------
# Startup: initialize all models once in memory
# ---------------------------------------------------------------------------

knowledge_engine = CropKnowledgeEngine(use_embeddings=True)
forecaster = ProductionForecaster(epochs=90).fit_all()
surplus_model = SurplusDeficitModel()

# Pre-compute baseline zone balances & IR evaluation metrics
_BASELINE_SUMMARIES = surplus_model.compute_all_zones(DEFAULT_ZONE_PRODUCTION_KMT)
_MODEL1_METRICS = knowledge_engine.evaluate()
_MODEL2_METRICS = forecaster.summary_metrics()
_MODEL5_STATS = network_stats()

# ---------------------------------------------------------------------------
# Pydantic v2 Request Schemas
# ---------------------------------------------------------------------------

class CropQueryRequest(BaseModel):
    question: str
    current_month: Optional[int] = Field(default=None, ge=1, le=12)
    top_k: int = Field(default=5, ge=1, le=15)


class NLPParseRequest(BaseModel):
    text: str


class ForecastRequest(BaseModel):
    crop: str
    state: str
    target_year: Optional[int] = Field(default=2025, ge=2024, le=2028)
    rainfall_mm: Optional[float] = Field(default=None, ge=50, le=3500)
    temp_anomaly: Optional[float] = Field(default=None, ge=-3.0, le=5.0)


class ZoneBalanceRequest(BaseModel):
    zone_id: int = Field(ge=1, le=15)
    crop_productions: dict[str, float]


class AllZonesRequest(BaseModel):
    production_map: Optional[dict[int, dict[str, float]]] = None


class SpoilageRequest(BaseModel):
    crop: str
    transit_hours: float = Field(default=18.0, ge=0, le=240)
    ambient_temp_c: float = Field(default=30.0, ge=-5, le=55)
    humidity_pct: float = Field(default=75.0, ge=5, le=100)
    cargo_weight_mt: float = Field(default=10.0, gt=0, le=5000)


class RouteRequest(BaseModel):
    origin: str
    destination: str
    mode: Literal["road", "rail", "mixed"] = "mixed"
    optimize_by: Literal["time", "cost", "distance", "min_spoilage", "balanced"] = "balanced"
    crop: str = "tomato"
    cargo_weight_mt: float = Field(default=10.0, gt=0, le=5000)
    ambient_temp_c: float = Field(default=30.0, ge=-5, le=55)
    refrigerated: bool = False


class EndToEndPipelineRequest(BaseModel):
    query: str
    destination_city: str = "Mumbai"
    cargo_weight_mt: float = Field(default=10.0, gt=0, le=5000)
    ambient_temp_c: float = Field(default=30.0, ge=-5, le=55)
    refrigerated: bool = False


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Saarthi / AgriRoute ML Inference API",
    description="5-Model AI/ML stack for Indian agricultural supply-chain intelligence, forecasting, spoilage kinetics, and multimodal routing.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "https://saarthi.vercel.app",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_inference_latency_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Inference-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ---------------------------------------------------------------------------
# System & Metrics
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False, response_class=HTMLResponse)
def root():
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>SAARTHI · AI/ML Server</title>
  <style>
    body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
      background: radial-gradient(circle at 20% 10%, rgba(16,185,129,.18), transparent 40%), #060d09;
      font-family: system-ui, -apple-system, Segoe UI, sans-serif; color:#ecfdf5; padding:24px; }
    .card { max-width:560px; width:100%; background:#0b1710; border:1px solid rgba(52,211,153,.28);
      border-radius:22px; padding:34px; box-shadow:0 24px 60px rgba(0,0,0,.55); }
    .badge { display:inline-block; font-size:11px; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
      color:#6ee7b7; background:rgba(16,185,129,.15); border:1px solid rgba(52,211,153,.35);
      padding:4px 12px; border-radius:999px; margin-bottom:14px; }
    h1 { margin:0 0 8px; font-size:28px; color:#fff; }
    p { margin:0 0 22px; color:#94a3b8; line-height:1.55; font-size:14px; }
    .btn { display:block; text-align:center; text-decoration:none; font-weight:700; font-size:14px;
      padding:13px 18px; border-radius:12px; margin-bottom:10px; }
    .primary { background:linear-gradient(90deg,#10b981,#059669); color:#022c22; }
    .secondary { background:rgba(255,255,255,.06); color:#7dd3fc; border:1px solid rgba(56,189,248,.3); }
    .hint { margin-top:16px; font-size:12px; color:#64748b; }
    code { color:#6ee7b7; background:#030805; padding:2px 6px; border-radius:6px; }
  </style>
</head>
<body>
  <div class="card">
    <div class="badge">● 5 AI/ML Models Online</div>
    <h1>SAARTHI / AgriRoute</h1>
    <p>This port (<b>8000</b>) is the FastAPI inference engine. For the <b>attractive, easy-to-use visual dashboard</b>, open the Streamlit app below.</p>
    <a class="btn primary" href="http://127.0.0.1:8501">Open Visual AI/ML Dashboard (Streamlit :8501) →</a>
    <a class="btn secondary" href="/docs">Open Raw API Docs (Swagger /docs)</a>
    <div class="hint">Need to start the visual dashboard? Run in VS Code terminal:<br/><code>python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501</code></div>
  </div>
</body>
</html>"""


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "models_loaded": [
            "model1_crop_knowledge",
            "model2_production_forecaster",
            "model3_surplus_deficit",
            "model4_cropguard_spoilage",
            "model5_route_optimizer",
        ],
        "retrieval_backend": knowledge_engine.backend,
        "forecast_engine": _MODEL2_METRICS["active_engine"],
    }


@app.get("/api/metrics")
def get_metrics():
    """Real evaluation metrics & model cards for the AI/ML Engineer dashboard."""
    alerts = surplus_model.get_alerts(_BASELINE_SUMMARIES)
    return {
        "model1_knowledge": _MODEL1_METRICS,
        "model2_forecast": _MODEL2_METRICS,
        "model3_zones": {
            "total_zones": len(ZONES),
            "active_alerts": len(alerts),
            "surplus_zones": sum(1 for z in _BASELINE_SUMMARIES if z.alert_level.value == "SURPLUS"),
            "stable_zones": sum(1 for z in _BASELINE_SUMMARIES if z.alert_level.value == "STABLE"),
            "warning_zones": sum(1 for z in _BASELINE_SUMMARIES if z.alert_level.value == "WARNING"),
            "critical_zones": sum(1 for z in _BASELINE_SUMMARIES if z.alert_level.value == "CRITICAL"),
            "unit": "kMT (Thousand Metric Tonnes)",
        },
        "model4_spoilage": {
            "crops_profiled": len(list_spoilage_crops()),
            "kinetic_model": "Modified Q10 / Arrhenius Decay",
            "vehicle_classes": ["Refrigerated", "Insulated", "Ventilated", "Dry"],
        },
        "model5_routing": {
            **_MODEL5_STATS,
            "algorithm": "Multi-Objective Dijkstra (Spoilage + Mode-Switch Penalty)",
            "objectives": ["balanced", "min_spoilage", "time", "cost", "distance"],
        },
    }


@app.get("/api/overview")
def get_overview():
    """State/Zone intelligence snapshot for the interactive India map."""
    return {
        "zones": [z.to_dict() for z in _BASELINE_SUMMARIES],
        "alerts": surplus_model.get_alerts(_BASELINE_SUMMARIES),
        "cities": list_cities(),
        "forecast_pairs": forecaster.available_pairs(),
    }


# ---------------------------------------------------------------------------
# Model 1: Crop-State Knowledge Engine & Multilingual NLP
# ---------------------------------------------------------------------------

@app.post("/api/crop-query")
def crop_query(req: CropQueryRequest):
    month = req.current_month or datetime.datetime.now().month
    result = knowledge_engine.query(req.question, current_month=month, top_k=req.top_k)
    return result.to_dict()


@app.post("/api/nlp/parse")
def nlp_parse(req: NLPParseRequest):
    return parse_nlp_query(req.text)


@app.get("/api/available-crops")
def available_crops(month: Optional[int] = None):
    m = month or datetime.datetime.now().month
    crops = knowledge_engine.available_crops_now(m)
    return {"month": m, "crops": [c.to_dict() for c in crops], "count": len(crops)}


@app.get("/api/state-crops/{state}")
def state_crops(state: str):
    crops = knowledge_engine.crops_for_state(state)
    if not crops:
        raise HTTPException(status_code=404, detail=f"No crops found for state: {state}")
    return {
        "state": state,
        "grade_a_crops": [c.to_dict() for c in crops if c.grade == "A"],
        "all_crops": [c.to_dict() for c in crops],
        "count": len(crops),
    }


# ---------------------------------------------------------------------------
# Model 2: Production Forecasting (PyTorch LSTM + Benchmarks)
# ---------------------------------------------------------------------------

@app.get("/api/forecast/pairs")
def forecast_pairs():
    return {"pairs": forecaster.available_pairs()}


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    year = req.target_year or (datetime.datetime.now().year + 1)
    result = forecaster.predict(
        crop=req.crop,
        state=req.state,
        target_year=year,
        rainfall_mm=req.rainfall_mm,
        temp_anomaly=req.temp_anomaly,
    )
    return result.to_dict()


# ---------------------------------------------------------------------------
# Model 3: 15-Zone Surplus / Deficit
# ---------------------------------------------------------------------------

@app.post("/api/zone-balance")
def zone_balance(req: ZoneBalanceRequest):
    if req.zone_id not in ZONES:
        raise HTTPException(status_code=404, detail=f"Zone {req.zone_id} not found (valid: 1-15)")
    return surplus_model.compute_zone_balance(req.zone_id, req.crop_productions).to_dict()


@app.post("/api/zone-balance/all")
def all_zone_balances(req: AllZonesRequest):
    int_map = {int(k): v for k, v in req.production_map.items()} if req.production_map else DEFAULT_ZONE_PRODUCTION_KMT
    summaries = surplus_model.compute_all_zones(int_map)
    return {"zones": [s.to_dict() for s in summaries], "total_zones": len(summaries)}


@app.get("/api/alerts")
def get_alerts(production_map: Optional[str] = None):
    if production_map:
        try:
            pm = {int(k): v for k, v in json.loads(production_map).items()}
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid production_map JSON")
        summaries = surplus_model.compute_all_zones(pm)
    else:
        summaries = _BASELINE_SUMMARIES
    alerts = surplus_model.get_alerts(summaries)
    return {"alerts": alerts, "alert_count": len(alerts)}


# ---------------------------------------------------------------------------
# Model 4: CropGuard Spoilage & Cold-Chain Intelligence
# ---------------------------------------------------------------------------

@app.get("/api/spoilage/crops")
def spoilage_crops():
    crops = list_spoilage_crops()
    return {"crops": crops, "count": len(crops)}


@app.post("/api/spoilage/risk")
def spoilage_risk(req: SpoilageRequest):
    return assess_spoilage(
        crop=req.crop,
        transit_hours=req.transit_hours,
        ambient_temp_c=req.ambient_temp_c,
        humidity_pct=req.humidity_pct,
        cargo_weight_mt=req.cargo_weight_mt,
    )


# ---------------------------------------------------------------------------
# Model 5: Multi-Modal Road + Rail Route Optimizer
# ---------------------------------------------------------------------------

@app.get("/api/routes/cities")
def route_cities():
    return {"cities": list_cities(), "stats": _MODEL5_STATS}


@app.post("/api/routes/optimize")
def route_optimize(req: RouteRequest):
    result = optimize_route(
        origin=req.origin,
        destination=req.destination,
        mode=req.mode,
        optimize_by=req.optimize_by,
        crop=req.crop,
        cargo_weight_mt=req.cargo_weight_mt,
        ambient_temp_c=req.ambient_temp_c,
        refrigerated=req.refrigerated,
    )
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


# ---------------------------------------------------------------------------
# Combined Pipelines
# ---------------------------------------------------------------------------

@app.post("/api/pipeline/forecast-and-balance")
def forecast_and_balance(zone_id: int, crops: list[str]):
    if zone_id not in ZONES:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id} not found")
    zone = ZONES[zone_id]
    production_map: dict[str, float] = dict(DEFAULT_ZONE_PRODUCTION_KMT.get(zone_id, {}))
    forecasts_out = []
    for crop in crops:
        state = zone.states[0] if zone.states else "India"
        fc = forecaster.predict(crop, state, 2025)
        if fc.predicted_production_mt > 0:
            production_map[crop] = fc.predicted_production_mt
        forecasts_out.append(fc.to_dict())
    balance = surplus_model.compute_zone_balance(zone_id, production_map)
    return {"zone_id": zone_id, "forecasts": forecasts_out, "balance": balance.to_dict()}


@app.post("/api/pipeline/end-to-end")
def end_to_end_pipeline(req: EndToEndPipelineRequest):
    """
    Signature AI/ML Pipeline:
      NLP Parse -> Model 1 (Best Source Hub) -> Model 2 (Supply Forecast)
      -> Model 3 (Source Zone Balance) -> Model 4 (Spoilage Check)
      -> Model 5 (Optimal Multimodal Route)
    """
    t0 = time.perf_counter()
    knowledge = knowledge_engine.query(req.query, top_k=3)
    if not knowledge.matches:
        raise HTTPException(status_code=404, detail="Could not resolve a crop source from query.")

    top = knowledge.matches[0]
    forecast_res = forecaster.predict(top.crop, top.state, 2025)
    zone_bal = surplus_model.compute_zone_balance(
        top.zone_id, DEFAULT_ZONE_PRODUCTION_KMT.get(top.zone_id, {top.crop: 5000})
    )

    # Pick closest city node to the source hub (fallback to zone hub)
    available_city_names = {c["name"] for c in list_cities()}
    origin_city = top.hub if top.hub in available_city_names else ZONES[top.zone_id].hub_city
    if origin_city not in available_city_names:
        origin_city = "Nagpur"
    dest_city = req.destination_city if req.destination_city in available_city_names else "Mumbai"
    if dest_city == origin_city:
        dest_city = "Delhi" if origin_city != "Delhi" else "Mumbai"

    route_res = optimize_route(
        origin=origin_city,
        destination=dest_city,
        mode="mixed",
        optimize_by="balanced",
        crop=top.crop,
        cargo_weight_mt=req.cargo_weight_mt,
        ambient_temp_c=req.ambient_temp_c,
        refrigerated=req.refrigerated or top.cold_chain,
    )

    spoil_res = assess_spoilage(
        crop=top.crop,
        transit_hours=route_res["route"]["total_time_hours"],
        ambient_temp_c=req.ambient_temp_c,
        cargo_weight_mt=req.cargo_weight_mt,
    )

    return {
        "pipeline_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "query": req.query,
        "selected_source": top.to_dict(),
        "model1_knowledge": knowledge.to_dict(),
        "model2_forecast": forecast_res.to_dict(),
        "model3_zone": zone_bal.to_dict(),
        "model4_spoilage": spoil_res,
        "model5_route": route_res,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="127.0.0.1", port=8000, reload=True)

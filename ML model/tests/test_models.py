import sys
from pathlib import Path

ML_DIR = str(Path(__file__).resolve().parent.parent)
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from fastapi.testclient import TestClient
from api_server import app
from model1_crop_knowledge import CropKnowledgeEngine, parse_nlp_query
from model2_production_forecast import ProductionForecaster
from model3_surplus_deficit import SurplusDeficitModel, DEFAULT_ZONE_PRODUCTION_KMT
from model4_spoilage import assess_spoilage
from model5_route_optimizer import optimize_route

client = TestClient(app)


def test_nlp_hinglish_parsing():
    parsed = parse_nlp_query("10 ton tamatar kahan milega January mein urgent?")
    assert parsed["detected_language"] == "hinglish"
    assert "tomato" in parsed["entities"]["crops"]
    assert parsed["entities"]["month"] == 1
    assert parsed["entities"]["quantity_mt"] == 10.0
    assert parsed["sentiment"] == "urgent"


def test_model1_retrieval_metrics():
    eng = CropKnowledgeEngine(use_embeddings=True)
    m = eng.evaluate()
    assert m["corpus_records"] >= 40
    assert m["recall_at_3"] >= 0.8
    assert m["mrr"] >= 0.7
    # Regression test: 'price' must NOT match 'rice' on OOD queries
    ood = eng.query("bitcoin ethereum price forecast", current_month=1)
    assert ood.abstained is True and len(ood.matches) == 0
    # Regression test: plural 'tomatoes' must normalize to 'tomato'
    pl = eng.query("Where can I source tomatoes in January?", current_month=1)
    assert pl.matches and pl.matches[0].crop == "tomato"


def test_model2_weather_override_changes_prediction():
    fc = ProductionForecaster(epochs=40).fit_all()
    normal = fc.predict("wheat", "Punjab", 2025, rainfall_mm=615, temp_anomaly=0.2)
    drought = fc.predict("wheat", "Punjab", 2025, rainfall_mm=320, temp_anomaly=2.2)
    assert normal.predicted_production_mt > drought.predicted_production_mt
    assert len(normal.history) == 9
    assert len(normal.benchmarks) == 3
    assert len(normal.sensitivity) == 5


def test_model3_unit_fix_and_cotton_safe():
    m = SurplusDeficitModel()
    all_z = {z.zone_id: z for z in m.compute_all_zones(DEFAULT_ZONE_PRODUCTION_KMT)}
    assert len(all_z) == 15
    # Punjab (Zone 6) should be realistic SURPLUS, not 0% CRITICAL!
    assert all_z[6].alert_level.value == "SURPLUS"
    assert all_z[6].caloric_sufficiency_pct > 150
    # Cotton (0 kcal/kg) must not raise ZeroDivisionError
    res = m.compute_zone_balance(13, {"cotton": 1740, "groundnut": 3950, "wheat": 4100})
    assert res.zone_id == 13


def test_model4_spoilage_physics():
    hot = assess_spoilage("spinach", transit_hours=18, ambient_temp_c=35)
    cold = assess_spoilage("spinach", transit_hours=18, ambient_temp_c=2)
    assert hot["ambient_spoilage_pct"] > cold["ambient_spoilage_pct"]
    assert hot["recommended_truck"] == "Refrigerated"


def test_model5_multimodal_route():
    r = optimize_route("Delhi", "Mumbai", mode="mixed", optimize_by="balanced", crop="tomato", cargo_weight_mt=10)
    assert r["route"]["path_nodes"][0] == "Delhi"
    assert r["route"]["path_nodes"][-1] == "Mumbai"
    assert r["comparisons"]["road"] is not None
    assert r["comparisons"]["rail"] is not None


def test_fastapi_endpoints():
    assert client.get("/health").status_code == 200
    assert client.get("/api/metrics").status_code == 200
    assert client.get("/api/overview").status_code == 200
    assert client.post("/api/crop-query", json={"question": "Grade A basmati Punjab", "current_month": 10}).status_code == 200
    assert client.post("/api/forecast", json={"crop": "wheat", "state": "Punjab", "target_year": 2025, "rainfall_mm": 610}).status_code == 200
    assert client.post("/api/zone-balance/all", json={}).status_code == 200
    assert client.post("/api/spoilage/risk", json={"crop": "tomato", "transit_hours": 16, "ambient_temp_c": 32}).status_code == 200
    assert client.post("/api/routes/optimize", json={"origin": "Nashik", "destination": "Mumbai", "mode": "mixed"}).status_code == 200
    e2e = client.post("/api/pipeline/end-to-end", json={"query": "10 ton Grade A tomato", "destination_city": "Delhi"})
    assert e2e.status_code == 200
    assert "model5_route" in e2e.json()

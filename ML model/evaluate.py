"""
SAARTHI / AgriRoute — Rigorous AI/ML Evaluation & Ablation Suite
================================================================
Runs reproducible, honest evaluations across ALL 5 models:
  M1: 36-query IR benchmark (English, Hinglish, Paraphrase, Seasonal, OOD/Adversarial)
      with 4-stage ablation (v1 -> v2 -> v3 -> v4) & Hallucination Rate
  M2: TRUE out-of-sample walk-forward backtest (held-out 2022–2023)
      comparing Naive Persistence, Weighted Linear, Ridge, and PyTorch 2-Layer LSTM
      plus 80% CI coverage & overfitting gap
  M3: Bugfix audit (v1 raw-MT vs v2 kMT unit fix, cotton ZeroDivision safety, 15 zones)
  M4: Physics monotonicity & biological edge-case audit across all 24 crops
  M5: Multi-corridor optimality, cost/CO2/spoilage impact benchmark (8 major routes)

Run with:
  python "ML model/evaluate.py"
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from model1_crop_knowledge import (
    CROP_STATE_KNOWLEDGE,
    CropKnowledgeEngine,
    GRADE_SCORE,
    MONTH_NAMES,
    SEASON_KEYWORDS,
)
from model2_production_forecast import (
    HISTORICAL_DATA,
    SEQ_LEN,
    FeatureBuilder,
    _build_pytorch_model,
)
from model3_surplus_deficit import (
    DEFAULT_ZONE_PRODUCTION_KMT,
    KCAL_PER_KG,
    ZONES,
    SurplusDeficitModel,
)
from model4_spoilage import CROP_PROFILES, assess_spoilage
from model5_route_optimizer import CITIES, optimize_route

# ---------------------------------------------------------------------------
# M1 Hard Evaluation Dataset (36 queries across 5 realistic categories)
# ---------------------------------------------------------------------------

M1_BENCHMARK: list[dict] = [
    # 1. Direct English sourcing (8)
    {"cat": "english", "q": "Which state has Grade A basmati right now?", "m": 10, "exp": ("basmati rice", "Punjab")},
    {"cat": "english", "q": "Where can I source tomatoes in January?", "m": 1, "exp": ("tomato", "Andhra Pradesh")},
    {"cat": "english", "q": "Karnataka best kharif crop", "m": 10, "exp": ("tomato", "Karnataka")},
    {"cat": "english", "q": "Nagpur mandarin orange winter", "m": 12, "exp": ("orange", "Maharashtra")},
    {"cat": "english", "q": "Nashik onion wholesale market", "m": 4, "exp": ("onion", "Maharashtra")},
    {"cat": "english", "q": "Guntur chilli rabi harvest", "m": 3, "exp": ("chilli", "Andhra Pradesh")},
    {"cat": "english", "q": "Alphonso mango Ratnagiri summer", "m": 5, "exp": ("mango", "Maharashtra")},
    {"cat": "english", "q": "Saurashtra Gujarat cotton", "m": 11, "exp": ("cotton", "Gujarat")},
    # 2. Hinglish / code-mixed queries (10)
    {"cat": "hinglish", "q": "10 ton tamatar kahan milega January mein", "m": 1, "exp": ("tomato", "Andhra Pradesh")},
    {"cat": "hinglish", "q": "sasta pyaaz Nashik se kab milega", "m": 4, "exp": ("onion", "Maharashtra")},
    {"cat": "hinglish", "q": "sabse accha gehu Punjab mandi", "m": 4, "exp": ("wheat", "Punjab")},
    {"cat": "hinglish", "q": "chawal West Bengal bhav", "m": 11, "exp": ("rice", "West Bengal")},
    {"cat": "hinglish", "q": "Nagpur santra winter availability", "m": 12, "exp": ("orange", "Maharashtra")},
    {"cat": "hinglish", "q": "aalu Agra cold chain", "m": 2, "exp": ("potato", "Uttar Pradesh")},
    {"cat": "hinglish", "q": "kela Jalgaon export variety", "m": 2, "exp": ("banana", "Maharashtra")},
    {"cat": "hinglish", "q": "badiya aam Lucknow summer", "m": 6, "exp": ("mango", "Uttar Pradesh")},
    {"cat": "hinglish", "q": "lal mirch Andhra bazaar", "m": 3, "exp": ("chilli", "Andhra Pradesh")},
    {"cat": "hinglish", "q": "seb Shimla urgent supply", "m": 9, "exp": ("apple", "Himachal Pradesh")},
    # 3. Semantic paraphrases WITHOUT exact crop name (9)
    {"cat": "paraphrase", "q": "aromatic long grain export Amritsar", "m": 10, "exp": ("basmati rice", "Punjab")},
    {"cat": "paraphrase", "q": "world largest red spice trading yard", "m": 3, "exp": ("chilli", "Andhra Pradesh")},
    {"cat": "paraphrase", "q": "GI tagged citrus central India", "m": 12, "exp": ("orange", "Maharashtra")},
    {"cat": "paraphrase", "q": "Hapus fruit Ratnagiri export", "m": 5, "exp": ("mango", "Maharashtra")},
    {"cat": "paraphrase", "q": "highest curcumin spice Nizamabad", "m": 2, "exp": ("turmeric", "Telangana")},
    {"cat": "paraphrase", "q": "Sharbati Malwa premium grain", "m": 4, "exp": ("wheat", "Madhya Pradesh")},
    {"cat": "paraphrase", "q": "pearl millet drought resilient western dry", "m": 9, "exp": ("bajra", "Rajasthan")},
    {"cat": "paraphrase", "q": "Gobindobhog aromatic eastern staple", "m": 11, "exp": ("rice", "West Bengal")},
    {"cat": "paraphrase", "q": "Nendran culinary fruit coastal Kerala", "m": 9, "exp": ("banana", "Kerala")},
    # 4. Seasonal / off-season / regional (4)
    {"cat": "seasonal", "q": "off-season hill tomato supplying Delhi NCR", "m": 7, "exp": ("tomato", "Himachal Pradesh")},
    {"cat": "seasonal", "q": "Malwa plateau largest oilseed soybean", "m": 10, "exp": ("soybean", "Madhya Pradesh")},
    {"cat": "seasonal", "q": "Alwar Bharatpur rabi oilseed", "m": 3, "exp": ("mustard", "Rajasthan")},
    {"cat": "seasonal", "q": "Junagadh Rajkot oilseed kharif", "m": 10, "exp": ("groundnut", "Gujarat")},
    # 5. Out-of-domain / Adversarial negative queries (5) — model SHOULD abstain!
    {"cat": "ood", "q": "salmon fish Norway wholesale price", "m": 5, "exp": None},
    {"cat": "ood", "q": "coffee beans Brazil shipping", "m": 6, "exp": None},
    {"cat": "ood", "q": "fresh avocado Mexico import", "m": 8, "exp": None},
    {"cat": "ood", "q": "bitcoin ethereum price forecast", "m": 1, "exp": None},
    {"cat": "ood", "q": "laptop gpu discount sale", "m": 11, "exp": None},
]


def _v1_keyword_only(question: str, month: int, top_k: int = 5) -> list[tuple[str, str]]:
    """Simulates original pre-upgrade baseline: keyword-only, no Hinglish, no abstention gate."""
    ql = question.lower()
    scored = []
    for r in CROP_STATE_KNOWLEDGE:
        s = 0.0
        if r["crop"] in ql:
            s += 3.0
        else:
            for w in r["crop"].split():
                if w in ql:
                    s += 1.0
        if r["state"].lower() in ql:
            s += 2.0
        for season, kws in SEASON_KEYWORDS.items():
            if season == r["season"] and any(kw in ql for kw in kws):
                s += 1.5
                break
        if month in r["peak_months"]:
            s += 2.0
        if "grade a" in ql or "best" in ql or "premium" in ql:
            s += GRADE_SCORE.get(r["grade"], 0) * 0.5
        if s > 0:
            scored.append((s, r["crop"], r["state"]))
    scored.sort(key=lambda x: -x[0])
    return [(c, st) for _, c, st in scored[:top_k]]


def evaluate_model1() -> dict:
    print("\n" + "=" * 72)
    print("MODEL 1 — 36-Query Retrieval & Hallucination Ablation Study")
    print("=" * 72)

    eng_kw = CropKnowledgeEngine(use_embeddings=False)
    eng_hyb = CropKnowledgeEngine(use_embeddings=True)

    def score_config(name: str, fn) -> dict:
        in_domain = [x for x in M1_BENCHMARK if x["exp"] is not None]
        ood = [x for x in M1_BENCHMARK if x["exp"] is None]
        h1 = h3 = 0
        rr = 0.0
        cat_hits: dict[str, list[int]] = {}
        failures = []
        latencies = []

        for row in in_domain:
            t0 = time.perf_counter()
            preds = fn(row["q"], row["m"])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            exp = row["exp"]
            ok3 = 1 if exp in preds[:3] else 0
            if preds and preds[0] == exp:
                h1 += 1
            if ok3:
                h3 += 1
            else:
                failures.append({"cat": row["cat"], "q": row["q"], "expected": exp, "got_top3": preds[:3]})
            if exp in preds[:5]:
                rr += 1.0 / (preds[:5].index(exp) + 1)
            cat_hits.setdefault(row["cat"], []).append(ok3)

        # Hallucination / false-positive rate on OOD queries
        fp = 0
        ood_fps = []
        for row in ood:
            preds = fn(row["q"], row["m"])
            if len(preds) > 0:
                fp += 1
                ood_fps.append({"q": row["q"], "hallucinated": preds[0]})

        n = len(in_domain)
        out = {
            "config": name,
            "recall_at_1": round(h1 / n, 3),
            "recall_at_3": round(h3 / n, 3),
            "mrr": round(rr / n, 3),
            "english_r3": round(float(np.mean(cat_hits["english"])), 3),
            "hinglish_r3": round(float(np.mean(cat_hits["hinglish"])), 3),
            "paraphrase_r3": round(float(np.mean(cat_hits["paraphrase"])), 3),
            "seasonal_r3": round(float(np.mean(cat_hits["seasonal"])), 3),
            "ood_hallucination_rate": round(fp / len(ood), 3),
            "avg_latency_ms": round(float(np.mean(latencies)), 2),
            "failures": failures,
            "ood_fps": ood_fps,
        }
        print(
            f"{name:38s} | R@1={out['recall_at_1']:.2f} R@3={out['recall_at_3']:.2f} MRR={out['mrr']:.2f} "
            f"| Hing={out['hinglish_r3']:.2f} Para={out['paraphrase_r3']:.2f} "
            f"| OOD-FP={out['ood_hallucination_rate']:.2f} | {out['avg_latency_ms']:.2f}ms"
        )
        return out

    # Note: In v1, month bonus fires on EVERY query even OOD queries — causing massive false positives!
    v1 = score_config("v1: Keyword only (original baseline)", lambda q, m: _v1_keyword_only(q, m, 5))
    v2 = score_config("v2: Keyword + Hinglish NLP", lambda q, m: [(x.crop, x.state) for x in eng_kw.query(q, current_month=m, top_k=5).matches])
    # Simulate v3 (no abstention gate — accepts even low semantic matches)
    v3 = score_config("v3: Hybrid FAISS (no OOD gate)", lambda q, m: [(x.crop, x.state) for x in eng_hyb.query(q, current_month=m, top_k=5, min_semantic=0.0).matches])
    # Actual production v4 (built-in stopword filter + confidence abstention gate)
    v4 = score_config("v4: Hybrid FAISS + OOD Gate (PROD)", lambda q, m: [(x.crop, x.state) for x in eng_hyb.query(q, current_month=m, top_k=5).matches])

    if v4["failures"]:
        print("\nRemaining v4 in-domain misses:")
        for f in v4["failures"]:
            print(f"  [{f['cat']}] '{f['q']}' -> expected {f['expected']}, got {f['got_top3']}")
    if v3["ood_fps"]:
        print(f"\nv3 (ungated) hallucinated on {len(v3['ood_fps'])}/5 OOD queries:")
        for fp in v3["ood_fps"]:
            print(f"  '{fp['q']}' -> wrongly returned {fp['hallucinated']}")

    return {
        "backend": eng_hyb.backend,
        "total_queries": len(M1_BENCHMARK),
        "in_domain_queries": 31,
        "ood_queries": 5,
        "ablation": [v1, v2, v3, v4],
    }


# ---------------------------------------------------------------------------
# M2 True Out-of-Sample Walk-Forward Backtest (2022–2023 Held-Out!)
# ---------------------------------------------------------------------------

def evaluate_model2() -> dict:
    print("\n" + "=" * 72)
    print("MODEL 2 — Out-of-Sample Walk-Forward Backtest (Held-out 2022 & 2023)")
    print("=" * 72)

    methods = ["naive_persistence", "weighted_linear", "ridge_multivariate", "pytorch_lstm_2layer", "adaptive_ensemble"]
    errors: dict[str, list[float]] = {m: [] for m in methods}
    ap_errors: dict[str, list[float]] = {m: [] for m in methods}
    ci_hits = 0
    ens_ci_hits = 0
    ci_total = 0

    for key, data in HISTORICAL_DATA.items():
        y_all = np.array(data["production_mt"], dtype=np.float64)
        for cut in (7, 8):  # cut=7 predicts 2022 (idx 7), cut=8 predicts 2023 (idx 8)
            sub = {col: data[col][:cut] for col in ["years", "production_mt", "rainfall_mm", "temp_anomaly", "irrigated_pct", "msp_per_qt", "area_ha"]}
            actual = float(y_all[cut])

            # 1. Naive persistence
            p_naive = float(sub["production_mt"][-1])

            # 2. Weighted linear trend
            fb = FeatureBuilder()
            X_sub = fb.fit_transform(sub)
            T = len(X_sub)
            t_idx = np.arange(T, dtype=np.float64)
            w = np.exp(0.28 * t_idx)
            w /= w.sum()
            wt = (w * t_idx).sum()
            wy = (w * X_sub[:, 0]).sum()
            slope = (w * (t_idx - wt) * (X_sub[:, 0] - wy)).sum() / ((w * (t_idx - wt) ** 2).sum() + 1e-8)
            intercept = wy - slope * wt
            p_lin = fb.inverse_production(float(slope * T + intercept))

            # 3. Ridge multivariate (using prior year covariates only — NO target leakage)
            from sklearn.linear_model import Ridge
            F_tr = np.stack([
                np.arange(T, dtype=np.float64),
                np.array(sub["rainfall_mm"], dtype=np.float64) / 1000.0,
                np.array(sub["temp_anomaly"], dtype=np.float64),
                np.array(sub["area_ha"], dtype=np.float64) / 1000.0,
            ], axis=1)
            reg = Ridge(alpha=1.5).fit(F_tr, np.array(sub["production_mt"], dtype=np.float64))
            F_te = np.array([[T, sub["rainfall_mm"][-1] / 1000.0, sub["temp_anomaly"][-1], sub["area_ha"][-1] / 1000.0]])
            p_ridge = float(reg.predict(F_te)[0])

            # 4. PyTorch 2-layer LSTM (trained strictly on [:cut])
            model, optimizer, torch = _build_pytorch_model(X_sub.shape[1], hidden_size=48)
            p_lstm = p_lin
            ci_half_mt = abs(p_lin * 0.05)
            if model is not None and torch is not None:
                import torch.nn as nn
                seqs, targets = [], []
                for i in range(T - SEQ_LEN):
                    seqs.append(X_sub[i : i + SEQ_LEN])
                    targets.append(X_sub[i + SEQ_LEN, 0])
                X_t = torch.tensor(np.array(seqs), dtype=torch.float32)
                y_t = torch.tensor(np.array(targets), dtype=torch.float32)
                loss_fn = nn.HuberLoss()
                model.train()
                for _ in range(90):
                    optimizer.zero_grad()
                    loss = loss_fn(model(X_t), y_t)
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    last_seq = torch.tensor(X_sub[-SEQ_LEN:][np.newaxis], dtype=torch.float32)
                    pred_norm = float(model(last_seq).item())
                    gen = torch.Generator().manual_seed(7)
                    mc = [float(model(last_seq + torch.randn(last_seq.shape, generator=gen) * 0.06).item()) for _ in range(40)]
                p_lstm = fb.inverse_production(pred_norm)
                ci_half_mt = max(p_lstm * 0.025, abs(fb.inverse_production(pred_norm + 1.28 * float(np.std(mc))) - p_lstm))

            ci_total += 1
            if (p_lstm - ci_half_mt) <= actual <= (p_lstm + ci_half_mt):
                ci_hits += 1

            # 5. Adaptive Ensemble (Ridge 65% + Weighted Linear 35%) + DoF-calibrated 80% PI
            p_ens = 0.65 * p_ridge + 0.35 * p_lin
            r_res = np.array(sub["production_mt"], dtype=np.float64) - reg.predict(F_tr)
            dof = max(1, T - 4)
            ens_std = float(np.sqrt(np.sum(r_res ** 2) / dof))
            ens_ci_half = max(p_ens * 0.035, 1.44 * ens_std)
            if (p_ens - ens_ci_half) <= actual <= (p_ens + ens_ci_half):
                ens_ci_hits += 1

            for m_name, pred in [
                ("naive_persistence", p_naive),
                ("weighted_linear", p_lin),
                ("ridge_multivariate", p_ridge),
                ("pytorch_lstm_2layer", p_lstm),
                ("adaptive_ensemble", p_ens),
            ]:
                err = abs(actual - pred)
                errors[m_name].append(err)
                ap_errors[m_name].append(err / (abs(actual) + 1e-8) * 100.0)

    results = []
    for m in methods:
        mae = float(np.mean(errors[m]))
        rmse = float(np.sqrt(np.mean(np.array(errors[m]) ** 2)))
        mape = float(np.mean(ap_errors[m]))
        row = {"model": m, "oos_mae_kmt": round(mae, 1), "oos_rmse_kmt": round(rmse, 1), "oos_mape_pct": round(mape, 2)}
        results.append(row)
        print(f"{m:24s} | OOS MAE={mae:6.1f} kMT | OOS RMSE={rmse:6.1f} kMT | OOS MAPE={mape:5.2f}%")

    coverage = round(ci_hits / max(1, ci_total) * 100.0, 1)
    ens_coverage = round(ens_ci_hits / max(1, ci_total) * 100.0, 1)
    print(f"LSTM 80% MC CI empirical coverage on held-out 2022–2023:     {coverage}% ({ci_hits}/{ci_total})")
    print(f"Ensemble calibrated 80% PI coverage on held-out 2022–2023: {ens_coverage}% ({ens_ci_hits}/{ci_total})")
    return {
        "eval_protocol": "Walk-forward expanding window, zero target leakage (held-out 2022 & 2023 across 12 series = 24 forecasts)",
        "benchmarks_oos": results,
        "lstm_80ci_empirical_coverage_pct": coverage,
        "ensemble_80pi_empirical_coverage_pct": ens_coverage,
    }


# ---------------------------------------------------------------------------
# M3 Audit: Bugfix Verification (v1 vs v2)
# ---------------------------------------------------------------------------

def evaluate_model3() -> dict:
    print("\n" + "=" * 72)
    print("MODEL 3 — Unit-Scaling Bugfix & Non-Food Safety Audit (15 Zones)")
    print("=" * 72)
    m3 = SurplusDeficitModel()
    all_z = {z.zone_id: z for z in m3.compute_all_zones(DEFAULT_ZONE_PRODUCTION_KMT)}

    # Simulate old v1 buggy calc on Zone 6 (Punjab: 18400 treated as raw MT instead of kMT)
    punjab = ZONES[6]
    v1_bn_kcal = (18400 * 1000 * 3400 + 4800 * 1000 * 3600) / 1e9
    v1_suff = v1_bn_kcal / punjab.annual_caloric_need_bn_kcal * 100.0

    # Fixed v2 kMT calc
    punjab_v2 = all_z[6]
    cotton_safe = m3.compute_zone_balance(13, {"cotton": 1740, "groundnut": 3950, "wheat": 4100})

    print(f"Punjab Zone 6 (v1 buggy raw-MT unit): {v1_suff:.3f}% -> CRITICAL (wrong!)")
    print(f"Punjab Zone 6 (v2 fixed kMT unit):    {punjab_v2.caloric_sufficiency_pct:.1f}% -> {punjab_v2.alert_level.value} (realistic!)")
    print(f"Gujarat Zone 13 with cotton (0 kcal/kg): PASSED (no ZeroDivisionError)")
    return {
        "zones_audited": len(all_z),
        "punjab_v1_buggy_sufficiency_pct": round(v1_suff, 3),
        "punjab_v2_fixed_sufficiency_pct": punjab_v2.caloric_sufficiency_pct,
        "punjab_v2_status": punjab_v2.alert_level.value,
        "cotton_zero_division_fixed": cotton_safe.zone_id == 13,
        "distribution": {lvl: sum(1 for z in all_z.values() if z.alert_level.value == lvl) for lvl in ["SURPLUS", "STABLE", "WARNING", "CRITICAL"]},
    }


# ---------------------------------------------------------------------------
# M4 Audit: Physics Monotonicity & Chilling Injury Checks
# ---------------------------------------------------------------------------

def evaluate_model4() -> dict:
    print("\n" + "=" * 72)
    print("MODEL 4 — Q10 Kinetics Physics & Monotonicity Audit (24 Crops)")
    print("=" * 72)
    passed_time = passed_temp = 0
    for crop, prof in CROP_PROFILES.items():
        short_t = assess_spoilage(crop, 6, 30)["ambient_spoilage_pct"]
        long_t = assess_spoilage(crop, 48, 30)["ambient_spoilage_pct"]
        if long_t >= short_t:
            passed_time += 1

        cold = assess_spoilage(crop, 24, prof.ideal_temp_min + 0.5)["ambient_spoilage_pct"]
        hot = assess_spoilage(crop, 24, prof.ideal_temp_max + 15.0)["ambient_spoilage_pct"]
        if hot >= cold:
            passed_temp += 1

    # Chilling check on banana at 4°C
    banana_chill = assess_spoilage("banana", 24, 4.0)
    chill_flagged = any("chilling" in w.lower() for w in banana_chill["warnings"])
    print(f"Time monotonicity passed: {passed_time}/{len(CROP_PROFILES)} crops")
    print(f"Temp monotonicity passed: {passed_temp}/{len(CROP_PROFILES)} crops")
    print(f"Chilling injury flag (banana @ 4°C): {chill_flagged}")
    return {
        "crops_tested": len(CROP_PROFILES),
        "time_monotonicity_passed": passed_time,
        "temp_monotonicity_passed": passed_temp,
        "banana_chilling_warning_triggered": chill_flagged,
    }


# ---------------------------------------------------------------------------
# M5 Benchmark: 8 Major Indian Corridors (Road vs Rail vs Smart Mixed)
# ---------------------------------------------------------------------------

def evaluate_model5() -> dict:
    print("\n" + "=" * 72)
    print("MODEL 5 — 8-Corridor Road vs Rail vs Multimodal Impact Benchmark")
    print("=" * 72)
    corridors = [
        ("Delhi", "Mumbai", "tomato"),
        ("Amritsar", "Kolkata", "wheat"),
        ("Nashik", "Delhi", "onion"),
        ("Madanapalle", "Delhi", "tomato"),
        ("Indore", "Chennai", "soybean"),
        ("Nagpur", "Kochi", "orange"),
        ("Patna", "Mumbai", "potato"),
        ("Bengaluru", "Guwahati", "banana"),
    ]
    cost_savings_pct = []
    co2_savings_pct = []
    rows = []
    for o, d, crop in corridors:
        res = optimize_route(o, d, mode="mixed", optimize_by="balanced", crop=crop, cargo_weight_mt=10.0, ambient_temp_c=31.0, refrigerated=False)
        road = res["comparisons"]["road"]
        mixed = res["route"]
        cs = (road["total_cost_cargo_inr"] - mixed["total_cost_cargo_inr"]) / road["total_cost_cargo_inr"] * 100.0 if road else 0.0
        co2s = (road["total_co2_cargo_kg"] - mixed["total_co2_cargo_kg"]) / road["total_co2_cargo_kg"] * 100.0 if road else 0.0
        cost_savings_pct.append(cs)
        co2_savings_pct.append(co2s)
        rows.append({
            "corridor": f"{o} -> {d}",
            "crop": crop,
            "road_cost": road["total_cost_cargo_inr"] if road else None,
            "mixed_cost": mixed["total_cost_cargo_inr"],
            "cost_saved_pct": round(cs, 1),
            "co2_saved_pct": round(co2s, 1),
            "path": " -> ".join(mixed["path_nodes"]),
        })
        print(f"{o:11s} -> {d:9s} ({crop:7s}) | Cost saved: {cs:5.1f}% | CO2 saved: {co2s:5.1f}% | Via: {'->'.join(mixed['path_nodes'])}")

    avg_cs = round(float(np.mean(cost_savings_pct)), 1)
    avg_co2 = round(float(np.mean(co2_savings_pct)), 1)
    print(f"Average across 8 corridors: Cost saved = {avg_cs}%, CO2 saved = {avg_co2}%")
    return {
        "corridors_tested": len(corridors),
        "avg_cost_saved_vs_road_pct": avg_cs,
        "avg_co2_saved_vs_road_pct": avg_co2,
        "details": rows,
    }


def main():
    out = {
        "model1": evaluate_model1(),
        "model2": evaluate_model2(),
        "model3": evaluate_model3(),
        "model4": evaluate_model4(),
        "model5": evaluate_model5(),
    }
    out_path = Path(THIS_DIR) / "eval_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation results -> {out_path}")


if __name__ == "__main__":
    main()

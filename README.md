# SAARTHI / AgriRoute — AI-Powered Agricultural Supply-Chain Intelligence

> **5-Model AI/ML Stack · FastAPI v2 · Next.js 16 · MapLibre GL · PyTorch · FAISS**
> Built to reduce post-harvest food wastage across India's 15 ICAR agro-climatic zones by connecting semantic crop sourcing, LSTM yield forecasting, zone-level food-security alerts, biological spoilage kinetics, and spoilage-aware multimodal road+rail routing.

---

## System Architecture

```text
English / Hinglish Query
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Upstream NLP Pipeline (Intent · NER · Hinglish Norm)    │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│  FastAPI v2 Inference Server (:8000) · X-Inference-Ms    │
│  ├─ M1: Crop-State Knowledge Engine (FAISS Hybrid)       │
│  ├─ M2: PyTorch 2-Layer LSTM Forecaster (MC 80% CI)      │
│  ├─ M3: 15-Zone ICAR Surplus/Deficit Engine (kMT)        │
│  ├─ M4: CropGuard Q10 / Arrhenius Spoilage Kinetics      │
│  └─ M5: Multi-Objective Road + Kisan Rail Dijkstra       │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│  Next.js 16 + MapLibre GL Frontend (:3000)               │
│  ├─ /          Interactive India Map (Zones + Alerts)    │
│  ├─ /ml        AI/ML Workbench (6 tabs + E2E Pipeline)   │
│  ├─ /chat      Stakeholder Chat + Live AI Assistant      │
│  └─ /login/*   Supplier & Transporter OTP Portals        │
└──────────────────────────────────────────────────────────┘
```

---

## Verified Model Metrics (Live Backend Output)

| Module | Engine / Architecture | Key Metrics | Notes |
| --- | --- | --- | --- |
| **M1 · Knowledge & NLP** | 3-tier hybrid: `all-MiniLM-L6-v2` + FAISS → offline `TF-IDF + FAISS IndexFlatIP` → keyword fallback | `42` records · `21` crops · `18` states · `Recall@3 = 1.00` · `MRR = 1.00` · `2.41 ms` avg | Supports Hinglish terms (`tamatar`, `pyaaz`, `gehu`, etc.), NER & intent classification |
| **M2 · Production Forecast** | 2-layer PyTorch LSTM (`HuberLoss`, `Adam`, `dropout=0.2`) + Ridge & Weighted Linear benchmarks | `12` crop-state series · In-sample `MAE = 29.1 kMT` · `MAPE = 0.38%` · `R² = 0.99` | Weather overrides (`rainfall_mm`, `temp_anomaly`) perturb the input sequence & elasticity curve. Metrics are in-sample fit on 2015–2023 demo aggregates |
| **M3 · Zone Balance** | ICMR `2,100 kcal/capita/day` balance across 15 ICAR zones + Haversine donor matching | `7` Surplus · `2` Stable · `2` Warning · `4` Critical (`6` active alerts) | All units harmonized to **kMT** (fixes v1 scaling bug & `cotton` zero-division) |
| **M4 · CropGuard Spoilage** | Modified Q10 / Arrhenius decay model | `24` Indian crops · 4 vehicle classes · 0–72h ambient vs. cold-chain curves | Flags chilling injury & ethylene incompatibility |
| **M5 · Route Optimizer** | Multi-objective Dijkstra with mode-switch & spoilage penalties | `25` APMC hubs · `39` road + `29` rail corridors (`136` directed edges) | Optimizes for `balanced`, `min_spoilage`, `time`, `cost`, or `distance` |

---

## Key Engineering Fixes & Upgrades

- **GeoJSON Optimization**: Trimmed `public/india_states.geojson` from **40.7 MB → 721 KB** (56× smaller) containing all 36 Indian states & UTs with embedded ICAR `zone_id`s.
- **Model 3 Unit-Scaling Fix**: Harmonized production figures to **Thousand Metric Tonnes (kMT)** so Punjab (Zone 6) realistically registers as **SURPLUS** instead of `0% CRITICAL`, and prevented `ZeroDivisionError` on non-food `cotton`.
- **Model 2 Weather Integration**: Wired `rainfall_mm` and `temp_anomaly` slider overrides directly into the LSTM input sequence and agro-climatic elasticity model, plus added loss curve & benchmark comparisons.
- **Model 1 Offline FAISS Tier**: Added automatic fallback to offline `TfidfVectorizer + faiss.IndexFlatIP` so true FAISS vector search runs cleanly even without HuggingFace Hub access.
- **End-to-End Chained Pipeline**: `/api/pipeline/end-to-end` executes `NLP → M1 → M2 → M3 → M4 → M5` in a single HTTP request.
- **Broken Import & Hydration Fixes**: Fixed missing `ne_admin1.geojson` import in `indiaStates.ts` and fixed SSR hydration issues in `/chat`.

---

## Quick Start

### Option A: One-command launch (Windows PowerShell)
```powershell
.\start_all.ps1
```

### Option B: Run in two terminals
```bash
# Terminal 1 — FastAPI ML Inference Server (http://localhost:8000/docs)
npm run dev:ml

# Terminal 2 — Next.js Frontend (http://localhost:3000)
npm run dev
```

### Run Automated Checks
```bash
# ML & FastAPI test suite (7 suites)
npm run test:ml

# TypeScript & production build check
npx tsc --noEmit
npm run build
```

---

## Key API Endpoints

| Method | Endpoint | Module | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | System | Model load status & active retrieval/forecast engines |
| `GET` | `/api/metrics` | System | Live IR, LSTM, zone, spoilage & graph metrics |
| `GET` | `/api/overview` | System | Combined zone balances, alerts, cities & forecast pairs |
| `POST` | `/api/crop-query` | M1 | Hybrid FAISS retrieval + Hinglish NLP parsing |
| `POST` | `/api/nlp/parse` | M1 | Standalone intent, NER, language & urgency extraction |
| `POST` | `/api/forecast` | M2 | PyTorch LSTM prediction, 80% CI, loss curve & benchmarks |
| `POST` | `/api/zone-balance/all` | M3 | Caloric balance across all 15 ICAR zones |
| `POST` | `/api/spoilage/risk` | M4 | Q10 decay curve, safe hours, ₹ value saved & truck guide |
| `POST` | `/api/routes/optimize` | M5 | Multimodal Road+Rail route + baseline comparisons |
| `POST` | `/api/pipeline/end-to-end` | M1→M5 | Full chained query-to-route decision pipeline |

---

## 3-Minute AI/ML Engineer Presentation Flow

1. **Open `/` (India Map)**: Toggle between **Surplus / Deficit** and **15 ICAR Zones**. Click **Maharashtra** or **Punjab** to show live Model 1 Grade-A crops and Model 3 caloric sufficiency.
2. **Open `/ml` → Pipeline & Metrics**: Run `"10 ton tamatar kahan milega January mein urgent?"` to demonstrate Hinglish NLP → FAISS → LSTM → Zone → CropGuard → Multimodal Route in one chained call.
3. **Model 2 (LSTM Forecast)**: Select `WHEAT — Punjab`, drag Rainfall down to `350 mm` and Temp Anomaly up to `+2.0°C`, click **Run Forecast** — highlight the live 80% Monte Carlo CI, Huber loss convergence, and Ridge/Linear benchmark table.
4. **Model 3 → Model 5 Handoff**: Filter `CRITICAL` zones, click **Route from … → …** to jump straight into the **MapLibre GL** multimodal route optimizer showing Road vs Kisan Rail vs Mixed savings in ₹, CO₂, and spoilage %.
5. **Show `/docs` (FastAPI Swagger)**: Highlight Pydantic v2 contracts, `X-Inference-Ms` latency header, and graceful fallback design.

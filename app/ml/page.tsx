"use client";

import React, { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import TopNav from "../components/TopNav";
import RouteMap from "../components/RouteMap";
import { DecayCurveChart, ForecastChart, LossCurveChart, SensitivityChart } from "../components/Charts";
import {
  assessSpoilageRisk,
  cropQuery,
  forecastProduction,
  getAllZoneBalances,
  getAvailableCrops,
  getForecastPairs,
  getMetrics,
  getRouteCities,
  getSpoilageCrops,
  optimizeRoute,
  runEndToEndPipeline,
  CropBioProfile,
  CropMatch,
  CropQueryResult,
  EndToEndPipelineResponse,
  ForecastPair,
  ForecastResult,
  MetricsResponse,
  ML_API_URL,
  RouteCity,
  RouteOptimizeResponse,
  SpoilageAssessment,
  ZoneSummary,
} from "../lib/mlApi";

type TabId = "overview" | "knowledge" | "forecast" | "zones" | "spoilage" | "routing";

const TABS: { id: TabId; badge: string; label: string }[] = [
  { id: "overview", badge: "AI", label: "Pipeline & Metrics" },
  { id: "knowledge", badge: "M1", label: "Knowledge & NLP" },
  { id: "forecast", badge: "M2", label: "LSTM Forecast" },
  { id: "zones", badge: "M3", label: "15-Zone Balance" },
  { id: "spoilage", badge: "M4", label: "CropGuard Spoilage" },
  { id: "routing", badge: "M5", label: "Route Optimizer" },
];

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const ALERT_BADGE: Record<string, string> = {
  SURPLUS: "bg-emerald-500/20 text-emerald-300 border-emerald-400/30",
  STABLE: "bg-sky-500/20 text-sky-300 border-sky-400/30",
  WARNING: "bg-amber-500/20 text-amber-300 border-amber-400/30",
  CRITICAL: "bg-rose-500/20 text-rose-300 border-rose-400/30",
  HIGH: "bg-orange-500/20 text-orange-300 border-orange-400/30",
  MODERATE: "bg-amber-500/20 text-amber-300 border-amber-400/30",
  LOW: "bg-emerald-500/20 text-emerald-300 border-emerald-400/30",
};

function WorkbenchContent() {
  const searchParams = useSearchParams();
  const initialTab = (searchParams.get("tab") as TabId) || "overview";
  const paramOrigin = searchParams.get("origin");
  const paramDest = searchParams.get("dest");

  const [tab, setTab] = useState<TabId>(TABS.some((t) => t.id === initialTab) ? initialTab : "overview");
  const [apiError, setApiError] = useState<string | null>(null);

  // Overview / Metrics / End-to-End Pipeline
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [e2eQuery, setE2eQuery] = useState("10 ton tamatar kahan milega January mein urgent?");
  const [e2eDest, setE2eDest] = useState("Delhi");
  const [e2eTemp, setE2eTemp] = useState(32);
  const [e2eResult, setE2eResult] = useState<EndToEndPipelineResponse | null>(null);
  const [e2eLoading, setE2eLoading] = useState(false);

  // Model 1
  const [qText, setQText] = useState("Which state has Grade A basmati right now?");
  const [qMonth, setQMonth] = useState(10);
  const [qResult, setQResult] = useState<CropQueryResult | null>(null);
  const [qLoading, setQLoading] = useState(false);
  const [peakCrops, setPeakCrops] = useState<CropMatch[]>([]);

  // Model 2
  const [pairs, setPairs] = useState<ForecastPair[]>([]);
  const [selectedPairKey, setSelectedPairKey] = useState("wheat_Punjab");
  const [fcYear, setFcYear] = useState(2025);
  const [fcRain, setFcRain] = useState<number>(610);
  const [fcTemp, setFcTemp] = useState<number>(0.3);
  const [fcResult, setFcResult] = useState<ForecastResult | null>(null);
  const [fcLoading, setFcLoading] = useState(false);

  // Model 3
  const [zones, setZones] = useState<ZoneSummary[]>([]);
  const [zoneFilter, setZoneFilter] = useState<"ALL" | "CRITICAL" | "WARNING" | "STABLE" | "SURPLUS">("ALL");

  // Model 4
  const [bioCrops, setBioCrops] = useState<CropBioProfile[]>([]);
  const [bioSearch, setBioSearch] = useState("");
  const [spoilCrop, setSpoilCrop] = useState("tomato");
  const [spoilHours, setSpoilHours] = useState(18);
  const [spoilTemp, setSpoilTemp] = useState(30);
  const [spoilHumidity, setSpoilHumidity] = useState(72);
  const [spoilWeight, setSpoilWeight] = useState(10);
  const [spoilResult, setSpoilResult] = useState<SpoilageAssessment | null>(null);

  // Model 5
  const [cities, setCities] = useState<RouteCity[]>([]);
  const [origin, setOrigin] = useState(paramOrigin || "Delhi");
  const [destination, setDestination] = useState(paramDest || "Mumbai");
  const [routeMode, setRouteMode] = useState<"mixed" | "road" | "rail">("mixed");
  const [optimizeBy, setOptimizeBy] = useState<"balanced" | "min_spoilage" | "time" | "cost" | "distance">("balanced");
  const [routeCrop, setRouteCrop] = useState("tomato");
  const [routeWeight, setRouteWeight] = useState(10);
  const [routeTemp, setRouteTemp] = useState(31);
  const [routeReefer, setRouteReefer] = useState(false);
  const [routeResult, setRouteResult] = useState<RouteOptimizeResponse | null>(null);
  const [routeLoading, setRouteLoading] = useState(false);

  // Initial bootstrap
  useEffect(() => {
    Promise.all([
      getMetrics(),
      getForecastPairs(),
      getAllZoneBalances(),
      getSpoilageCrops(),
      getRouteCities(),
      getAvailableCrops(10),
    ])
      .then(([m, fp, zb, sc, rc, ac]) => {
        setMetrics(m);
        setPairs(fp.pairs);
        setZones(zb.zones);
        setBioCrops(sc.crops);
        setCities(rc.cities);
        setPeakCrops(ac.crops);
        setApiError(null);
      })
      .catch((err) => {
        setApiError(err instanceof Error ? err.message : "Failed to connect to ML API");
      });
  }, []);

  // Auto-run initial demos once connected
  useEffect(() => {
    if (!metrics) return;
    runM1Query(qText, qMonth);
    runForecast("wheat", "Punjab", 2025, 610, 0.3);
    runSpoilage("tomato", 18, 30, 72, 10);
    runRoute(origin, destination, routeMode, optimizeBy, routeCrop, routeWeight, routeTemp, routeReefer);
    runPipeline();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [metrics]);

  // Sync sliders when switching crop-state pair
  useEffect(() => {
    const found = pairs.find((p) => p.key === selectedPairKey);
    if (found) {
      setFcRain(found.last_rainfall_mm);
      setFcTemp(found.last_temp_anomaly);
    }
  }, [selectedPairKey, pairs]);

  const runM1Query = async (question: string, month: number) => {
    setQLoading(true);
    try {
      const res = await cropQuery({ question, currentMonth: month, topK: 5 });
      setQResult(res);
      const avail = await getAvailableCrops(month);
      setPeakCrops(avail.crops);
    } catch {
      /* handled globally */
    } finally {
      setQLoading(false);
    }
  };

  const runForecast = async (crop: string, state: string, year: number, rain: number, temp: number) => {
    setFcLoading(true);
    try {
      const res = await forecastProduction({
        crop,
        state,
        targetYear: year,
        rainfallMm: rain,
        tempAnomaly: temp,
      });
      setFcResult(res);
    } finally {
      setFcLoading(false);
    }
  };

  const runSpoilage = async (crop: string, hours: number, temp: number, hum: number, wt: number) => {
    try {
      const res = await assessSpoilageRisk({
        crop,
        transitHours: hours,
        ambientTempC: temp,
        humidityPct: hum,
        cargoWeightMt: wt,
      });
      setSpoilResult(res);
    } catch {
      /* ignore */
    }
  };

  const runRoute = async (
    orig: string,
    dest: string,
    mode: "mixed" | "road" | "rail",
    opt: "balanced" | "min_spoilage" | "time" | "cost" | "distance",
    crop: string,
    wt: number,
    temp: number,
    reefer: boolean
  ) => {
    if (orig === dest) return;
    setRouteLoading(true);
    try {
      const res = await optimizeRoute({
        origin: orig,
        destination: dest,
        mode,
        optimizeBy: opt,
        crop,
        cargoWeightMt: wt,
        ambientTempC: temp,
        refrigerated: reefer,
      });
      setRouteResult(res);
    } finally {
      setRouteLoading(false);
    }
  };

  const runPipeline = async () => {
    setE2eLoading(true);
    try {
      const res = await runEndToEndPipeline({
        query: e2eQuery,
        destinationCity: e2eDest,
        cargoWeightMt: 10,
        ambientTempC: e2eTemp,
        refrigerated: false,
      });
      setE2eResult(res);
    } finally {
      setE2eLoading(false);
    }
  };

  const handleZoneRouteHandoff = (donorHub: string, targetHub: string) => {
    setOrigin(donorHub);
    setDestination(targetHub);
    setTab("routing");
    runRoute(donorHub, targetHub, "mixed", "balanced", "wheat", 20, 28, false);
  };

  const filteredZones = zoneFilter === "ALL" ? zones : zones.filter((z) => z.alert_level === zoneFilter);
  const filteredBioCrops = bioCrops.filter(
    (c) =>
      c.crop.toLowerCase().includes(bioSearch.toLowerCase()) ||
      c.category.toLowerCase().includes(bioSearch.toLowerCase()) ||
      c.truck_type.toLowerCase().includes(bioSearch.toLowerCase())
  );

  return (
    <div className="min-h-screen bg-[#050b07] text-emerald-50">
      <TopNav />

      <main className="mx-auto max-w-[1600px] px-4 py-6 sm:px-6">
        {/* Offline Banner */}
        {apiError && (
          <div className="mb-5 rounded-2xl border border-amber-400/40 bg-amber-500/10 p-4 text-sm text-amber-200">
            <div className="font-semibold">ML Inference Server Offline</div>
            <p className="mt-1 text-xs text-amber-100/80">
              Start the FastAPI backend at <span className="mono">{ML_API_URL}</span> by running{" "}
              <code className="rounded bg-black/50 px-1.5 py-0.5 mono text-emerald-300">npm run dev:ml</code> in a terminal,
              then refresh this page.
            </p>
          </div>
        )}

        {/* Executive Header */}
        <div className="mb-6 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-widest text-emerald-400">
              AI/ML Engineering Workbench · Live FastAPI Inference
            </div>
            <h1 className="mt-1 text-2xl sm:text-3xl font-bold tracking-tight text-white">
              SAARTHI / AgriRoute Intelligence Suite
            </h1>
            <p className="mt-1 text-sm text-slate-400 max-w-3xl">
              End-to-end agricultural AI platform connecting multilingual NLP, FAISS hybrid retrieval, PyTorch LSTM yield
              forecasting, ICAR 15-zone food balance, Arrhenius/Q10 spoilage kinetics, and spoilage-aware multimodal routing.
            </p>
          </div>

          {/* Live Telemetry Pills */}
          {metrics && (
            <div className="flex flex-wrap gap-2">
              <span className="rounded-full border border-emerald-400/25 bg-emerald-500/10 px-3 py-1 text-[11px] mono text-emerald-300">
                M1 MRR: {metrics.model1_knowledge.mrr.toFixed(2)} · {metrics.model1_knowledge.avg_latency_ms}ms
              </span>
              <span className="rounded-full border border-sky-400/25 bg-sky-500/10 px-3 py-1 text-[11px] mono text-sky-300">
                M2 {metrics.model2_forecast.active_engine.split(" ")[0]} R²: {metrics.model2_forecast.avg_r2.toFixed(2)}
              </span>
              <span className="rounded-full border border-amber-400/25 bg-amber-500/10 px-3 py-1 text-[11px] mono text-amber-300">
                M3 Alerts: {metrics.model3_zones.active_alerts}/15 Zones
              </span>
              <span className="rounded-full border border-purple-400/25 bg-purple-500/10 px-3 py-1 text-[11px] mono text-purple-300">
                M5 Graph: {metrics.model5_routing.nodes} Hubs · {metrics.model5_routing.total_directed_edges} Edges
              </span>
            </div>
          )}
        </div>

        {/* Tab Bar */}
        <div
          role="tablist"
          aria-label="ML Models"
          className="mb-6 flex gap-2 overflow-x-auto pb-1"
        >
          {TABS.map((t) => {
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                role="tab"
                aria-selected={active}
                onClick={() => setTab(t.id)}
                className={`flex items-center gap-2 shrink-0 rounded-xl border px-4 py-2.5 text-xs font-semibold transition ${
                  active
                    ? "border-emerald-400/50 bg-emerald-500/15 text-white shadow-lg shadow-emerald-950/50"
                    : "border-emerald-500/15 bg-black/40 text-slate-300 hover:border-emerald-400/30 hover:text-white"
                }`}
              >
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] mono font-bold ${
                    active ? "bg-emerald-400 text-black" : "bg-white/10 text-emerald-300"
                  }`}
                >
                  {t.badge}
                </span>
                {t.label}
              </button>
            );
          })}
        </div>

        {/* ==================== OVERVIEW / END-TO-END PIPELINE ==================== */}
        {tab === "overview" && (
          <div className="space-y-6">
            {/* End-to-End Chained Pipeline Runner */}
            <section className="glass-panel rounded-2xl p-6">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <div className="text-[10px] font-semibold uppercase tracking-widest text-emerald-400">
                    Signature Live Demo · Chained 5-Model Inference
                  </div>
                  <h2 className="text-xl font-bold text-white mt-0.5">
                    Natural Language → Source → Forecast → Balance → Spoilage → Optimal Route
                  </h2>
                </div>
                {e2eResult && (
                  <span className="rounded-full border border-emerald-400/30 bg-emerald-500/10 px-3 py-1 text-xs mono text-emerald-300">
                    End-to-End: {e2eResult.pipeline_latency_ms} ms
                  </span>
                )}
              </div>

              <div className="mt-4 grid gap-3 lg:grid-cols-[1fr_200px_140px_auto]">
                <input
                  value={e2eQuery}
                  onChange={(e) => setE2eQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && runPipeline()}
                  placeholder="Try Hinglish: 10 ton pyaaz kahan milega Nashik ke paas?"
                  className="rounded-xl border border-emerald-500/25 bg-black/60 px-4 py-3 text-sm text-white outline-none focus:border-emerald-400"
                />
                <select
                  value={e2eDest}
                  onChange={(e) => setE2eDest(e.target.value)}
                  className="rounded-xl border border-emerald-500/25 bg-black/60 px-3 py-3 text-sm text-white outline-none focus:border-emerald-400"
                >
                  {(cities.length ? cities.map((c) => c.name) : ["Delhi", "Mumbai", "Bengaluru", "Kolkata", "Chennai"]).map(
                    (c) => (
                      <option key={c} value={c}>
                        Deliver to: {c}
                      </option>
                    )
                  )}
                </select>
                <div className="flex items-center gap-2 rounded-xl border border-emerald-500/25 bg-black/60 px-3 py-2">
                  <span className="text-[11px] text-slate-400">Temp</span>
                  <input
                    type="number"
                    value={e2eTemp}
                    onChange={(e) => setE2eTemp(Number(e.target.value))}
                    className="w-12 bg-transparent text-sm mono text-white outline-none"
                  />
                  <span className="text-[11px] text-slate-400">°C</span>
                </div>
                <button
                  onClick={runPipeline}
                  disabled={e2eLoading}
                  className="rounded-xl bg-gradient-to-r from-emerald-500 to-green-600 px-5 py-3 text-sm font-semibold text-black hover:from-emerald-400 hover:to-green-500 disabled:opacity-50 transition"
                >
                  {e2eLoading ? "Running..." : "Run Pipeline"}
                </button>
              </div>

              <div className="mt-2.5 flex flex-wrap gap-2 text-[11px]">
                {[
                  "10 ton tamatar kahan milega January mein urgent?",
                  "Grade A basmati rice Punjab October",
                  "Nashik onion wholesale market March",
                  "Alphonso mango Ratnagiri summer",
                ].map((sample) => (
                  <button
                    key={sample}
                    onClick={() => setE2eQuery(sample)}
                    className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-slate-300 hover:border-emerald-400/40 hover:text-emerald-200 transition"
                  >
                    {sample}
                  </button>
                ))}
              </div>

              {e2eResult && (
                <div className="mt-5 grid gap-3 md:grid-cols-5">
                  <div className="rounded-xl border border-emerald-500/20 bg-black/45 p-3.5">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-emerald-400">1 · NLP + Retrieval</div>
                    <div className="mt-1 text-sm font-bold text-white capitalize">{e2eResult.selected_source.crop}</div>
                    <div className="text-xs text-emerald-200">{e2eResult.selected_source.hub}, {e2eResult.selected_source.state}</div>
                    <div className="mt-2 text-[10px] mono text-slate-400">
                      Lang: {e2eResult.model1_knowledge.nlp.detected_language} · Intent: {e2eResult.model1_knowledge.nlp.intent}
                    </div>
                  </div>
                  <div className="rounded-xl border border-sky-500/20 bg-black/45 p-3.5">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-sky-400">2 · LSTM Forecast</div>
                    <div className="mt-1 text-sm font-bold mono text-white">
                      {e2eResult.model2_forecast.predicted_production_mt > 0
                        ? `${e2eResult.model2_forecast.predicted_production_mt.toLocaleString()} kMT`
                        : "N/A (No series)"}
                    </div>
                    <div className="text-xs text-sky-200">
                      {e2eResult.model2_forecast.predicted_production_mt > 0
                        ? `YoY ${e2eResult.model2_forecast.yoy_change_pct > 0 ? "+" : ""}${e2eResult.model2_forecast.yoy_change_pct}%`
                        : "Uses baseline zone supply"}
                    </div>
                    <div className="mt-2 text-[10px] mono text-slate-400">Target 2025</div>
                  </div>
                  <div className="rounded-xl border border-amber-500/20 bg-black/45 p-3.5">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-amber-400">3 · Zone Balance</div>
                    <div className="mt-1 text-sm font-bold text-white">Zone {e2eResult.model3_zone.zone_id}</div>
                    <div className="text-xs text-amber-200">
                      {e2eResult.model3_zone.caloric_sufficiency_pct}% · {e2eResult.model3_zone.alert_level}
                    </div>
                    <div className="mt-2 text-[10px] mono text-slate-400">{e2eResult.model3_zone.hub_city} Hub</div>
                  </div>
                  <div className="rounded-xl border border-rose-500/20 bg-black/45 p-3.5">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-rose-400">4 · CropGuard</div>
                    <div className="mt-1 text-sm font-bold text-white">{e2eResult.model4_spoilage.recommended_truck}</div>
                    <div className="text-xs text-rose-200">
                      Ambient loss: {e2eResult.model4_spoilage.ambient_spoilage_pct}%
                    </div>
                    <div className="mt-2 text-[10px] mono text-emerald-300">
                      Reefer: {e2eResult.model4_spoilage.cold_chain_spoilage_pct}%
                    </div>
                  </div>
                  <div className="rounded-xl border border-cyan-500/20 bg-black/45 p-3.5">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-cyan-400">5 · Route Engine</div>
                    <div className="mt-1 text-sm font-bold text-white">
                      {e2eResult.model5_route.route.total_distance_km.toLocaleString()} km · {e2eResult.model5_route.route.total_time_hours}h
                    </div>
                    <div className="text-xs text-cyan-200">
                      ₹{e2eResult.model5_route.route.total_cost_cargo_inr.toLocaleString()} (10 MT)
                    </div>
                    <div className="mt-2 text-[10px] mono text-slate-400 truncate">
                      {e2eResult.model5_route.route.path_nodes.join(" → ")}
                    </div>
                  </div>
                </div>
              )}
            </section>

            {/* 5 Model Cards */}
            {metrics && (
              <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                <ModelCard
                  badge="MODEL 1"
                  title="Crop-State Knowledge & NLP"
                  accent="emerald"
                  stats={[
                    ["Backend", metrics.model1_knowledge.backend],
                    ["Corpus", `${metrics.model1_knowledge.corpus_records} records / ${metrics.model1_knowledge.unique_crops} crops`],
                    ["Recall@3 / MRR", `${metrics.model1_knowledge.recall_at_3.toFixed(2)} / ${metrics.model1_knowledge.mrr.toFixed(2)}`],
                    ["Avg Latency", `${metrics.model1_knowledge.avg_latency_ms} ms`],
                  ]}
                  note="3-tier graceful fallback: Sentence-Transformers + FAISS → Offline TF-IDF + FAISS IndexFlatIP → Keyword scorer. Includes Hinglish entity normalization."
                  onOpen={() => setTab("knowledge")}
                />
                <ModelCard
                  badge="MODEL 2"
                  title="Production Forecasting"
                  accent="sky"
                  stats={[
                    ["Engine", metrics.model2_forecast.active_engine],
                    ["Series Trained", `${metrics.model2_forecast.series_count} crop-state pairs`],
                    ["In-Sample MAPE", `${metrics.model2_forecast.avg_mape_pct}%`],
                    ["Avg R² / MAE", `${metrics.model2_forecast.avg_r2} / ${metrics.model2_forecast.avg_mae_kmt} kMT`],
                  ]}
                  note="2-layer PyTorch LSTM (HuberLoss, Adam, dropout=0.2) with Monte Carlo 80% CI. Metrics are in-sample fit on 2015–2023 demo aggregates, benchmarked vs Ridge & Linear."
                  onOpen={() => setTab("forecast")}
                />
                <ModelCard
                  badge="MODEL 3"
                  title="15-Zone Surplus / Deficit"
                  accent="amber"
                  stats={[
                    ["Zones Covered", `${metrics.model3_zones.total_zones} ICAR Zones`],
                    ["Surplus / Stable", `${metrics.model3_zones.surplus_zones} / ${metrics.model3_zones.stable_zones}`],
                    ["Warning / Critical", `${metrics.model3_zones.warning_zones} / ${metrics.model3_zones.critical_zones}`],
                    ["Units", "kMT (ICAR-aligned)"],
                  ]}
                  note="ICMR 2,100 kcal/day baseline. Fixed unit-scaling & non-food cotton ZeroDivision bugs. Computes Haversine nearest surplus donor corridors."
                  onOpen={() => setTab("zones")}
                />
                <ModelCard
                  badge="MODEL 4"
                  title="CropGuard Spoilage Kinetics"
                  accent="rose"
                  stats={[
                    ["Crops Profiled", `${metrics.model4_spoilage.crops_profiled} Indian crops`],
                    ["Kinetic Model", metrics.model4_spoilage.kinetic_model],
                    ["Fleet Classes", "4 (Reefer / Ins. / Vent. / Dry)"],
                    ["Extra Checks", "Chilling & Ethylene flags"],
                  ]}
                  note="Arrhenius/Q10 biological decay simulator computing transit spoilage %, safe window hours, ₹ value at risk, and ambient vs cold-chain curves."
                  onOpen={() => setTab("spoilage")}
                />
                <ModelCard
                  badge="MODEL 5"
                  title="Multimodal Route Optimizer"
                  accent="cyan"
                  stats={[
                    ["Graph Nodes", `${metrics.model5_routing.nodes} APMC hubs`],
                    ["Road / Rail Links", `${metrics.model5_routing.road_corridors} road · ${metrics.model5_routing.rail_corridors} rail`],
                    ["Directed Edges", `${metrics.model5_routing.total_directed_edges}`],
                    ["Objectives", "5 (incl. Min Spoilage)"],
                  ]}
                  note="Multi-objective Dijkstra coupling CropGuard decay directly into edge weights with transshipment penalties, CO₂ accounting, and mode comparison."
                  onOpen={() => setTab("routing")}
                />
                <div className="glass-panel rounded-2xl p-5 flex flex-col justify-between">
                  <div>
                    <div className="text-[10px] font-bold uppercase tracking-widest text-purple-400">MLOps & Architecture</div>
                    <h3 className="mt-1 text-lg font-bold text-white">Engineering Rigor</h3>
                    <ul className="mt-3 space-y-1.5 text-xs text-slate-300">
                      <li>• FastAPI v2 + Pydantic v2 strict schemas</li>
                      <li>• <span className="mono text-emerald-300">X-Inference-Ms</span> latency middleware</li>
                      <li>• Automated test suite (7/7 passing)</li>
                      <li>• GeoJSON trimmed 40.7 MB → 721 KB (56×)</li>
                      <li>• Graceful fallbacks for zero-downtime demos</li>
                    </ul>
                  </div>
                  <a
                    href={`${ML_API_URL}/docs`}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-4 block rounded-xl border border-purple-400/30 bg-purple-500/10 py-2 text-center text-xs font-semibold text-purple-200 hover:bg-purple-500/20 transition"
                  >
                    Open Interactive Swagger /docs ↗
                  </a>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ==================== MODEL 1: KNOWLEDGE & NLP ==================== */}
        {tab === "knowledge" && (
          <div className="grid gap-6 lg:grid-cols-[400px_1fr]">
            <div className="space-y-4">
              <div className="glass-panel rounded-2xl p-5">
                <h2 className="text-lg font-bold text-white">Query Crop Knowledge Base</h2>
                <p className="mt-1 text-xs text-slate-400">
                  English or Hinglish natural language. Parsed via NER + Intent + FAISS hybrid vector retrieval.
                </p>

                <textarea
                  rows={3}
                  value={qText}
                  onChange={(e) => setQText(e.target.value)}
                  className="mt-3 w-full rounded-xl border border-emerald-500/25 bg-black/60 p-3 text-sm text-white outline-none focus:border-emerald-400"
                />

                <div className="mt-3 flex items-center gap-3">
                  <label className="flex-1 text-xs text-slate-400">
                    Harvest Month
                    <select
                      value={qMonth}
                      onChange={(e) => setQMonth(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-emerald-500/25 bg-black/60 px-2.5 py-2 text-xs text-white"
                    >
                      {MONTHS.map((m, i) => (
                        <option key={m} value={i + 1}>
                          {m} (Month {i + 1})
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    onClick={() => runM1Query(qText, qMonth)}
                    disabled={qLoading}
                    className="mt-4 rounded-xl bg-emerald-500 px-5 py-2 text-xs font-bold text-black hover:bg-emerald-400 transition"
                  >
                    {qLoading ? "Searching..." : "Search"}
                  </button>
                </div>

                <div className="mt-4">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Quick Queries</div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {[
                      ["Which state has Grade A basmati right now?", 10],
                      ["10 ton tamatar kahan milega January mein?", 1],
                      ["Nagpur orange winter premium", 12],
                      ["Where to source pyaaz in April?", 4],
                      ["Best apple cold chain India", 9],
                    ].map(([q, m]) => (
                      <button
                        key={String(q)}
                        onClick={() => {
                          setQText(String(q));
                          setQMonth(Number(m));
                          runM1Query(String(q), Number(m));
                        }}
                        className="rounded-lg border border-white/10 bg-white/5 px-2.5 py-1 text-[11px] text-slate-300 hover:border-emerald-400/40 hover:text-emerald-200 transition"
                      >
                        {String(q)}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* NLP Pipeline Debug Box */}
              {qResult?.nlp && (
                <div className="glass-panel rounded-2xl p-5">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-emerald-300">Upstream NLP Parse</h3>
                    <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] mono text-emerald-200">
                      {qResult.nlp.detected_language.toUpperCase()}
                    </span>
                  </div>
                  <div className="mt-3 space-y-2 text-xs">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Intent</span>
                      <span className="mono text-sky-300">{qResult.nlp.intent}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Sentiment / Urgency</span>
                      <span className="mono text-amber-300">
                        {qResult.nlp.sentiment} ({qResult.nlp.urgency_score})
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400">Extracted Entities:</span>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {qResult.nlp.entities.crops.map((c) => (
                          <span key={c} className="rounded bg-emerald-500/20 px-2 py-0.5 text-[10px] text-emerald-200">
                            CROP: {c}
                          </span>
                        ))}
                        {qResult.nlp.entities.states.map((s) => (
                          <span key={s} className="rounded bg-sky-500/20 px-2 py-0.5 text-[10px] text-sky-200">
                            STATE: {s}
                          </span>
                        ))}
                        {qResult.nlp.entities.grade && (
                          <span className="rounded bg-purple-500/20 px-2 py-0.5 text-[10px] text-purple-200">
                            GRADE: {qResult.nlp.entities.grade}
                          </span>
                        )}
                        {qResult.nlp.entities.month && (
                          <span className="rounded bg-amber-500/20 px-2 py-0.5 text-[10px] text-amber-200">
                            MONTH: {MONTHS[qResult.nlp.entities.month - 1]}
                          </span>
                        )}
                        {qResult.nlp.entities.quantity_mt && (
                          <span className="rounded bg-rose-500/20 px-2 py-0.5 text-[10px] text-rose-200">
                            QTY: {qResult.nlp.entities.quantity_mt} MT
                          </span>
                        )}
                      </div>
                    </div>
                    {Object.keys(qResult.nlp.translations).length > 0 && (
                      <div className="rounded-lg bg-black/40 p-2 text-[11px] mono text-emerald-200/90">
                        Normalized: {Object.entries(qResult.nlp.translations).map(([k, v]) => `${k}→${v}`).join(", ")}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="space-y-4">
              {qResult && (
                <div className="glass-panel rounded-2xl p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-0.5 text-[10px] mono text-emerald-300">
                      Backend: {qResult.backend} · {qResult.latency_ms} ms
                    </span>
                    <span className="text-xs mono text-sky-300">
                      Confidence: {(qResult.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                  <p className="mt-3 text-sm leading-relaxed text-white">{qResult.answer_summary}</p>

                  <div className="mt-4 space-y-2.5">
                    {qResult.matches.map((m, idx) => (
                      <div
                        key={`${m.crop}-${m.state}-${idx}`}
                        className="rounded-xl border border-emerald-500/15 bg-black/45 p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3"
                      >
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="mono text-xs text-slate-500">#{idx + 1}</span>
                            <span className="font-bold capitalize text-white">{m.crop}</span>
                            <span className="text-emerald-300 font-medium">{m.state}</span>
                            <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-bold text-emerald-300">
                              Gr. {m.grade}
                            </span>
                            {m.cold_chain && (
                              <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] text-sky-300">
                                Cold-Chain
                              </span>
                            )}
                          </div>
                          <p className="mt-1 text-xs text-slate-400">
                            {m.note} · Hub: <span className="text-white">{m.hub}</span> · Peak:{" "}
                            {m.peak_months.map((pm) => MONTHS[pm - 1]).join(", ")}
                          </p>
                        </div>
                        <div className="text-right shrink-0">
                          <div className="mono text-sm font-bold text-emerald-300">
                            ₹{m.avg_price_inr_qtl.toLocaleString()}/qtl
                          </div>
                          <div className="mt-0.5 text-[10px] mono text-slate-400">
                            Score {m.relevance_score.toFixed(2)} (sem {m.semantic_score.toFixed(2)} · kw {m.keyword_score.toFixed(1)})
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="glass-panel rounded-2xl p-5">
                <h3 className="text-sm font-bold text-white">
                  Peak Harvest Snapshot — {MONTHS[qMonth - 1]} ({peakCrops.length} crops)
                </h3>
                <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                  {peakCrops.slice(0, 9).map((c) => (
                    <div key={`${c.crop}-${c.state}`} className="rounded-lg bg-black/40 border border-white/5 px-3 py-2 text-xs">
                      <div className="flex justify-between">
                        <span className="font-semibold capitalize text-white">{c.crop}</span>
                        <span className="text-emerald-300">Gr.{c.grade}</span>
                      </div>
                      <div className="text-[10px] text-slate-400">{c.state} · {c.hub}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ==================== MODEL 2: PYTORCH LSTM FORECAST ==================== */}
        {tab === "forecast" && (
          <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
            <div className="glass-panel rounded-2xl p-5 h-fit space-y-4">
              <div>
                <h2 className="text-lg font-bold text-white">Scenario Configuration</h2>
                <p className="text-xs text-slate-400">
                  Weather overrides directly perturb the PyTorch LSTM input sequence & yield elasticity curve.
                </p>
              </div>

              <label className="block text-xs text-slate-300">
                Crop & State Pair (12 real-scale series)
                <select
                  value={selectedPairKey}
                  onChange={(e) => setSelectedPairKey(e.target.value)}
                  className="mt-1.5 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-3 py-2.5 text-sm text-white"
                >
                  {pairs.map((p) => (
                    <option key={p.key} value={p.key}>
                      {p.crop.toUpperCase()} — {p.state} ({p.last_production_kmt.toLocaleString()} kMT)
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-xs text-slate-300">
                Target Year
                <select
                  value={fcYear}
                  onChange={(e) => setFcYear(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-3 py-2.5 text-sm text-white"
                >
                  {[2024, 2025, 2026].map((y) => (
                    <option key={y} value={y}>{y}</option>
                  ))}
                </select>
              </label>

              <div>
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300">Rainfall Scenario</span>
                  <span className="mono font-bold text-sky-300">{fcRain} mm</span>
                </div>
                <input
                  type="range"
                  min={250}
                  max={2200}
                  step={10}
                  value={fcRain}
                  onChange={(e) => setFcRain(Number(e.target.value))}
                  className="mt-1.5 w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300">Temperature Anomaly</span>
                  <span className="mono font-bold text-amber-300">
                    {fcTemp > 0 ? `+${fcTemp.toFixed(1)}` : fcTemp.toFixed(1)}°C
                  </span>
                </div>
                <input
                  type="range"
                  min={-1.5}
                  max={3.0}
                  step={0.1}
                  value={fcTemp}
                  onChange={(e) => setFcTemp(Number(e.target.value))}
                  className="mt-1.5 w-full"
                />
              </div>

              <button
                onClick={() => {
                  const p = pairs.find((x) => x.key === selectedPairKey);
                  if (p) runForecast(p.crop, p.state, fcYear, fcRain, fcTemp);
                }}
                disabled={fcLoading}
                className="w-full rounded-xl bg-gradient-to-r from-sky-500 to-emerald-500 py-3 text-sm font-bold text-black hover:opacity-90 transition"
              >
                {fcLoading ? "Running LSTM Inference..." : "Run Forecast"}
              </button>
            </div>

            {fcResult && (
              <div className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-4">
                  <div className="glass-panel rounded-2xl p-4">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">Predicted ({fcResult.target_year})</div>
                    <div className="mt-1 mono text-2xl font-bold text-sky-300">
                      {fcResult.predicted_production_mt.toLocaleString()}
                    </div>
                    <div className="text-[10px] text-slate-400">Thousand MT (kMT)</div>
                  </div>
                  <div className="glass-panel rounded-2xl p-4">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">80% Monte Carlo CI</div>
                    <div className="mt-1 mono text-sm font-bold text-white">
                      [{fcResult.lower_bound_mt.toLocaleString()} – {fcResult.upper_bound_mt.toLocaleString()}]
                    </div>
                    <div className="text-[10px] text-slate-400">40 stochastic passes</div>
                  </div>
                  <div className="glass-panel rounded-2xl p-4">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">vs. 2023 Actual</div>
                    <div
                      className={`mt-1 mono text-2xl font-bold ${
                        fcResult.yoy_change_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {fcResult.yoy_change_pct >= 0 ? "+" : ""}
                      {fcResult.yoy_change_pct}%
                    </div>
                    <div className="text-[10px] text-slate-400">Weather shift: {String(fcResult.input_features.weather_elasticity_pct ?? 0)}%</div>
                  </div>
                  <div className="glass-panel rounded-2xl p-4">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">Fit Metrics</div>
                    <div className="mt-1 mono text-lg font-bold text-amber-300">R² {fcResult.metrics.r2}</div>
                    <div className="text-[10px] mono text-slate-400">
                      MAPE {fcResult.metrics.mape}% · MAE {fcResult.metrics.mae}
                    </div>
                  </div>
                </div>

                <div className="glass-panel rounded-2xl p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                    <div>
                      <h3 className="text-sm font-bold text-white capitalize">
                        {fcResult.crop} Production Trajectory — {fcResult.state}
                      </h3>
                      <p className="text-[11px] text-slate-400">{fcResult.note}</p>
                    </div>
                    <span className="rounded-full border border-sky-400/30 bg-sky-500/10 px-2.5 py-0.5 text-[10px] mono text-sky-300">
                      {fcResult.model_type}
                    </span>
                  </div>
                  <ForecastChart
                    history={fcResult.history}
                    targetYear={fcResult.target_year}
                    predicted={fcResult.predicted_production_mt}
                    lower={fcResult.lower_bound_mt}
                    upper={fcResult.upper_bound_mt}
                    unit={fcResult.unit}
                  />
                </div>

                <div className="grid gap-4 md:grid-cols-2">
                  <div className="glass-panel rounded-2xl p-5">
                    <h3 className="text-sm font-bold text-white mb-2">Training Loss Convergence</h3>
                    <LossCurveChart lossCurve={fcResult.loss_curve} />
                  </div>
                  <div className="glass-panel rounded-2xl p-5">
                    <h3 className="text-sm font-bold text-white">Rainfall Sensitivity (kMT)</h3>
                    <p className="text-[10px] text-slate-400">Predicted output from −30% drought to +30% excess rain</p>
                    <SensitivityChart data={fcResult.sensitivity} />
                  </div>
                </div>

                <div className="glass-panel rounded-2xl p-5 overflow-x-auto">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-bold text-white">Model Benchmark Comparison</h3>
                    <span className="text-[10px] text-slate-400">In-sample fit on 2015–2023 demo series</span>
                  </div>
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-emerald-500/15 text-slate-400">
                      <tr>
                        <th className="pb-2">Architecture</th>
                        <th className="pb-2">MAE (kMT)</th>
                        <th className="pb-2">RMSE (kMT)</th>
                        <th className="pb-2">MAPE (%)</th>
                        <th className="pb-2">R²</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/5 mono">
                      {fcResult.benchmarks.map((b, i) => (
                        <tr key={b.model} className={i === 0 ? "text-emerald-300 font-semibold" : "text-slate-300"}>
                          <td className="py-2 font-sans">{b.model}</td>
                          <td className="py-2">{b.mae}</td>
                          <td className="py-2">{b.rmse}</td>
                          <td className="py-2">{b.mape}%</td>
                          <td className="py-2">{b.r2}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ==================== MODEL 3: 15-ZONE BALANCE ==================== */}
        {tab === "zones" && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-bold text-white">India&apos;s 15 ICAR Agro-Climatic Zones</h2>
                <p className="text-xs text-slate-400">
                  ICMR 2,100 kcal/capita/day baseline · Units in kMT (fixed scaling bug from v1) · Click any deficit zone to launch route optimization.
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {(["ALL", "CRITICAL", "WARNING", "STABLE", "SURPLUS"] as const).map((f) => (
                  <button
                    key={f}
                    onClick={() => setZoneFilter(f)}
                    className={`rounded-full border px-3 py-1 text-[11px] font-semibold transition ${
                      zoneFilter === f
                        ? "border-emerald-400 bg-emerald-500/20 text-white"
                        : "border-white/10 bg-black/40 text-slate-400 hover:text-white"
                    }`}
                  >
                    {f}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
              {filteredZones.map((z) => (
                <div key={z.zone_id} className="glass-panel rounded-2xl p-5 flex flex-col justify-between">
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <span className="text-[10px] mono text-slate-400">ZONE {z.zone_id} · {z.hub_city}</span>
                        <h3 className="text-base font-bold text-white">{z.zone_name}</h3>
                        <p className="text-[11px] text-slate-400">{z.states.slice(0, 3).join(", ")} · {z.population_m}M pop</p>
                      </div>
                      <span className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold ${ALERT_BADGE[z.alert_level]}`}>
                        {z.alert_level}
                      </span>
                    </div>

                    <div className="mt-4">
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-400">Caloric Sufficiency</span>
                        <span className="mono font-bold text-white">{z.caloric_sufficiency_pct}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            z.alert_level === "SURPLUS"
                              ? "bg-emerald-400"
                              : z.alert_level === "STABLE"
                              ? "bg-sky-400"
                              : z.alert_level === "WARNING"
                              ? "bg-amber-400"
                              : "bg-rose-500"
                          }`}
                          style={{ width: `${Math.min(100, z.caloric_sufficiency_pct)}%` }}
                        />
                      </div>
                    </div>

                    <div className="mt-4 space-y-1.5">
                      {z.crop_balances.slice(0, 4).map((cb) => (
                        <div key={cb.crop} className="flex items-center justify-between text-xs">
                          <span className="capitalize text-slate-300">{cb.crop}</span>
                          <span className={`mono ${cb.surplus_deficit_mt >= 0 ? "text-emerald-300" : "text-rose-300"}`}>
                            {cb.surplus_deficit_mt >= 0 ? "+" : ""}
                            {Math.round(cb.surplus_deficit_mt).toLocaleString()} kMT
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {z.recommended_donor && (
                    <button
                      onClick={() => handleZoneRouteHandoff(z.recommended_donor!.hub_city, z.hub_city)}
                      className="mt-4 w-full rounded-xl border border-amber-400/30 bg-amber-500/10 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-500/20 transition"
                    >
                      Route from {z.recommended_donor.hub_city} → {z.hub_city} (~{z.recommended_donor.distance_km_est} km)
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ==================== MODEL 4: CROPGUARD SPOILAGE ==================== */}
        {tab === "spoilage" && (
          <div className="space-y-6">
            <div className="grid gap-6 lg:grid-cols-[380px_1fr]">
              <div className="glass-panel rounded-2xl p-5 space-y-4 h-fit">
                <div>
                  <h2 className="text-lg font-bold text-white">Spoilage Risk Calculator</h2>
                  <p className="text-xs text-slate-400">Modified Q10 / Arrhenius biological decay engine</p>
                </div>

                <label className="block text-xs text-slate-300">
                  Crop Commodity
                  <select
                    value={spoilCrop}
                    onChange={(e) => setSpoilCrop(e.target.value)}
                    className="mt-1.5 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-3 py-2.5 text-sm text-white capitalize"
                  >
                    {bioCrops.map((c) => (
                      <option key={c.crop} value={c.crop}>
                        {c.crop} ({c.spoilage_risk} risk · {c.truck_type})
                      </option>
                    ))}
                  </select>
                </label>

                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">Transit Duration</span>
                    <span className="mono text-white font-bold">{spoilHours} hours</span>
                  </div>
                  <input type="range" min={2} max={72} value={spoilHours} onChange={(e) => setSpoilHours(Number(e.target.value))} className="mt-1 w-full" />
                </div>

                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">Ambient Temperature</span>
                    <span className="mono text-rose-300 font-bold">{spoilTemp}°C</span>
                  </div>
                  <input type="range" min={0} max={46} value={spoilTemp} onChange={(e) => setSpoilTemp(Number(e.target.value))} className="mt-1 w-full" />
                </div>

                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">Relative Humidity</span>
                    <span className="mono text-sky-300 font-bold">{spoilHumidity}%</span>
                  </div>
                  <input type="range" min={10} max={98} value={spoilHumidity} onChange={(e) => setSpoilHumidity(Number(e.target.value))} className="mt-1 w-full" />
                </div>

                <label className="block text-xs text-slate-300">
                  Cargo Weight (MT)
                  <input
                    type="number"
                    min={1}
                    max={500}
                    value={spoilWeight}
                    onChange={(e) => setSpoilWeight(Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-3 py-2 text-sm mono text-white"
                  />
                </label>

                <button
                  onClick={() => runSpoilage(spoilCrop, spoilHours, spoilTemp, spoilHumidity, spoilWeight)}
                  className="w-full rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 py-3 text-sm font-bold text-black hover:opacity-90 transition"
                >
                  Simulate Biological Decay
                </button>
              </div>

              {spoilResult && (
                <div className="space-y-4">
                  <div className="grid gap-3 sm:grid-cols-4">
                    <div className="glass-panel rounded-2xl p-4">
                      <div className="text-[10px] uppercase text-slate-400">Ambient Loss</div>
                      <div className="mt-1 mono text-2xl font-bold text-rose-400">{spoilResult.ambient_spoilage_pct}%</div>
                      <span className={`mt-1 inline-block rounded border px-1.5 py-0.5 text-[10px] font-bold ${ALERT_BADGE[spoilResult.risk_level]}`}>
                        {spoilResult.risk_level}
                      </span>
                    </div>
                    <div className="glass-panel rounded-2xl p-4">
                      <div className="text-[10px] uppercase text-slate-400">Cold-Chain Loss</div>
                      <div className="mt-1 mono text-2xl font-bold text-emerald-400">{spoilResult.cold_chain_spoilage_pct}%</div>
                      <div className="text-[10px] text-slate-400">Saves {spoilResult.spoilage_saved_pct}% cargo</div>
                    </div>
                    <div className="glass-panel rounded-2xl p-4">
                      <div className="text-[10px] uppercase text-slate-400">Value Saved</div>
                      <div className="mt-1 mono text-xl font-bold text-amber-300">
                        ₹{spoilResult.estimated_value_saved_inr.toLocaleString()}
                      </div>
                      <div className="text-[10px] text-slate-400">for {spoilResult.cargo_weight_mt} MT load</div>
                    </div>
                    <div className="glass-panel rounded-2xl p-4">
                      <div className="text-[10px] uppercase text-slate-400">Recommended Fleet</div>
                      <div className="mt-1 text-lg font-bold text-sky-300">{spoilResult.recommended_truck}</div>
                      <div className="text-[10px] text-slate-400">Safe window: {spoilResult.safe_window_hours}h</div>
                    </div>
                  </div>

                  <div className="glass-panel rounded-2xl p-5">
                    <div className="flex items-center justify-between mb-2">
                      <h3 className="text-sm font-bold text-white capitalize">
                        {spoilResult.crop} Decay Curve — Ambient vs. Cold Chain
                      </h3>
                      <div className="flex gap-3 text-[11px]">
                        <span className="text-rose-400">● Ambient ({spoilResult.ambient_temp_c}°C)</span>
                        <span className="text-emerald-400">● Ideal Cold Chain</span>
                      </div>
                    </div>
                    <DecayCurveChart curve={spoilResult.decay_curve} transitHours={spoilResult.transit_hours} />
                  </div>

                  <div className="grid gap-4 md:grid-cols-2">
                    <div className="glass-panel rounded-2xl p-4">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-amber-300">Biological Warnings</h4>
                      <ul className="mt-2 space-y-1.5 text-xs text-slate-300">
                        {spoilResult.warnings.length ? (
                          spoilResult.warnings.map((w) => <li key={w}>• {w}</li>)
                        ) : (
                          <li className="text-emerald-300">No acute biological hazard flags at these conditions.</li>
                        )}
                      </ul>
                    </div>
                    <div className="glass-panel rounded-2xl p-4">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-emerald-300">Recommended Actions</h4>
                      <ul className="mt-2 space-y-1.5 text-xs text-slate-300">
                        {spoilResult.actions.map((a) => <li key={a}>• {a}</li>)}
                      </ul>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Crop Database */}
            <div className="glass-panel rounded-2xl p-5 overflow-x-auto">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                <h3 className="text-sm font-bold text-white">Crop Biological Reference Database ({filteredBioCrops.length})</h3>
                <input
                  value={bioSearch}
                  onChange={(e) => setBioSearch(e.target.value)}
                  placeholder="Filter crop, category, or truck..."
                  className="rounded-lg border border-emerald-500/25 bg-black/60 px-3 py-1.5 text-xs text-white outline-none focus:border-emerald-400"
                />
              </div>
              <table className="w-full text-left text-xs">
                <thead className="border-b border-emerald-500/15 text-slate-400">
                  <tr>
                    <th className="pb-2">Crop</th>
                    <th className="pb-2">Category</th>
                    <th className="pb-2">Shelf Life</th>
                    <th className="pb-2">Ideal Temp</th>
                    <th className="pb-2">Q10</th>
                    <th className="pb-2">Risk</th>
                    <th className="pb-2">Fleet</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {filteredBioCrops.map((c) => (
                    <tr
                      key={c.crop}
                      onClick={() => {
                        setSpoilCrop(c.crop);
                        runSpoilage(c.crop, spoilHours, spoilTemp, spoilHumidity, spoilWeight);
                      }}
                      className="cursor-pointer hover:bg-emerald-500/5 transition"
                    >
                      <td className="py-2 font-semibold capitalize text-white">{c.crop}</td>
                      <td className="py-2 text-slate-400">{c.category}</td>
                      <td className="py-2 mono text-slate-300">{c.shelf_life_days_min}–{c.shelf_life_days_max}d</td>
                      <td className="py-2 mono text-sky-300">{c.ideal_temp_min}–{c.ideal_temp_max}°C</td>
                      <td className="py-2 mono text-slate-300">{c.q10}</td>
                      <td className="py-2">
                        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${ALERT_BADGE[c.spoilage_risk]}`}>
                          {c.spoilage_risk}
                        </span>
                      </td>
                      <td className="py-2 text-emerald-300">{c.truck_type}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* ==================== MODEL 5: MULTIMODAL ROUTE OPTIMIZER ==================== */}
        {tab === "routing" && (
          <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
            <div className="glass-panel rounded-2xl p-5 space-y-4 h-fit">
              <div>
                <h2 className="text-lg font-bold text-white">Multimodal Route Builder</h2>
                <p className="text-xs text-slate-400">
                  Spoilage-aware Dijkstra across 25 Indian APMC hubs (NHAI Road + Kisan Rail).
                </p>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <label className="text-xs text-slate-300">
                  Origin
                  <select
                    value={origin}
                    onChange={(e) => setOrigin(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-2.5 py-2 text-xs text-white"
                  >
                    {cities.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
                  </select>
                </label>
                <label className="text-xs text-slate-300">
                  Destination
                  <select
                    value={destination}
                    onChange={(e) => setDestination(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-2.5 py-2 text-xs text-white"
                  >
                    {cities.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-3 gap-1.5">
                {(["mixed", "road", "rail"] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => setRouteMode(m)}
                    className={`rounded-lg border py-2 text-xs font-semibold capitalize transition ${
                      routeMode === m
                        ? "border-emerald-400 bg-emerald-500/20 text-white"
                        : "border-white/10 bg-black/40 text-slate-400"
                    }`}
                  >
                    {m === "mixed" ? "Road+Rail" : m}
                  </button>
                ))}
              </div>

              <label className="block text-xs text-slate-300">
                Optimization Objective
                <select
                  value={optimizeBy}
                  onChange={(e) => setOptimizeBy(e.target.value as typeof optimizeBy)}
                  className="mt-1 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-3 py-2 text-xs text-white"
                >
                  <option value="balanced">Balanced (Time + Cost + Spoilage + CO₂)</option>
                  <option value="min_spoilage">Minimize Food Spoilage</option>
                  <option value="time">Fastest Transit (Time)</option>
                  <option value="cost">Lowest Freight Cost (₹)</option>
                  <option value="distance">Shortest Distance (km)</option>
                </select>
              </label>

              <div className="grid grid-cols-2 gap-3">
                <label className="text-xs text-slate-300">
                  Cargo Crop
                  <select
                    value={routeCrop}
                    onChange={(e) => setRouteCrop(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-2.5 py-2 text-xs text-white capitalize"
                  >
                    {["tomato", "spinach", "mango", "banana", "apple", "onion", "potato", "wheat", "rice", "orange"].map((c) => (
                      <option key={c} value={c}>{c}</option>
                    ))}
                  </select>
                </label>
                <label className="text-xs text-slate-300">
                  Weight (MT)
                  <input
                    type="number"
                    min={1}
                    max={500}
                    value={routeWeight}
                    onChange={(e) => setRouteWeight(Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-emerald-500/25 bg-black/60 px-2.5 py-2 text-xs mono text-white"
                  />
                </label>
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300">Ambient Temp</span>
                  <span className="mono text-amber-300">{routeTemp}°C</span>
                </div>
                <input type="range" min={10} max={45} value={routeTemp} onChange={(e) => setRouteTemp(Number(e.target.value))} className="mt-1 w-full" />
              </div>

              <label className="flex items-center gap-2.5 rounded-xl border border-sky-500/20 bg-sky-500/5 px-3 py-2.5 text-xs text-sky-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={routeReefer}
                  onChange={(e) => setRouteReefer(e.target.checked)}
                  className="rounded accent-sky-400"
                />
                Enable Refrigerated / Cold-Chain Fleet
              </label>

              <button
                onClick={() => runRoute(origin, destination, routeMode, optimizeBy, routeCrop, routeWeight, routeTemp, routeReefer)}
                disabled={routeLoading}
                className="w-full rounded-xl bg-gradient-to-r from-emerald-500 to-sky-500 py-3 text-sm font-bold text-black hover:opacity-90 transition"
              >
                {routeLoading ? "Computing..." : "Compute Optimal Route"}
              </button>
            </div>

            <div className="space-y-4">
              <RouteMap cities={cities} result={routeResult} />

              {routeResult && (
                <>
                  <div className="glass-panel rounded-2xl p-4">
                    <p className="text-xs leading-relaxed text-emerald-100">{routeResult.rationale}</p>
                    {routeResult.alerts.length > 0 && (
                      <div className="mt-2 space-y-1">
                        {routeResult.alerts.map((a) => (
                          <div key={a} className="text-[11px] text-amber-300">⚠ {a}</div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Mode Comparison Table */}
                  <div className="grid gap-3 md:grid-cols-3">
                    {(["road", "rail", "mixed"] as const).map((m) => {
                      const cmp = routeResult.comparisons[m];
                      if (!cmp) return null;
                      const isActive = routeResult.route.mode === m;
                      return (
                        <div
                          key={m}
                          className={`rounded-2xl border p-4 ${
                            isActive ? "border-emerald-400/50 bg-emerald-500/10" : "border-white/10 bg-black/45"
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold uppercase tracking-wider text-white">
                              {m === "mixed" ? "Multimodal (Road+Rail)" : `${m} Only`}
                            </span>
                            {isActive && <span className="text-[10px] font-bold text-emerald-300">SELECTED</span>}
                          </div>
                          <div className="mt-3 grid grid-cols-2 gap-2 text-xs mono">
                            <div><span className="text-slate-400 block font-sans text-[10px]">Distance</span>{cmp.total_distance_km} km</div>
                            <div><span className="text-slate-400 block font-sans text-[10px]">Time</span>{cmp.total_time_hours} h</div>
                            <div><span className="text-slate-400 block font-sans text-[10px]">Cost</span>₹{cmp.total_cost_cargo_inr.toLocaleString()}</div>
                            <div><span className="text-slate-400 block font-sans text-[10px]">Spoilage</span>{cmp.estimated_spoilage_pct}%</div>
                          </div>
                          <div className="mt-2 text-[10px] text-slate-400 truncate">
                            CO₂: {cmp.total_co2_cargo_kg.toLocaleString()} kg · {cmp.path_nodes.join(" → ")}
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {/* Segments Table */}
                  <div className="glass-panel rounded-2xl p-5 overflow-x-auto">
                    <h3 className="text-sm font-bold text-white mb-3">Corridor Segment Breakdown</h3>
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-emerald-500/15 text-slate-400">
                        <tr>
                          <th className="pb-2">Mode</th>
                          <th className="pb-2">Corridor</th>
                          <th className="pb-2">From → To</th>
                          <th className="pb-2">Distance</th>
                          <th className="pb-2">Time</th>
                          <th className="pb-2">Rate / MT</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/5 mono">
                        {routeResult.route.segments.map((s) => (
                          <tr key={s.edge_id}>
                            <td className="py-2 font-sans">
                              <span
                                className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                                  s.edge_type === "rail" ? "bg-sky-500/20 text-sky-300" : "bg-emerald-500/20 text-emerald-300"
                                }`}
                              >
                                {s.edge_type}
                              </span>
                            </td>
                            <td className="py-2 font-sans text-slate-300">{s.label}</td>
                            <td className="py-2 font-sans text-white">{s.from_city} → {s.to_city}</td>
                            <td className="py-2 text-slate-300">{s.distance_km} km</td>
                            <td className="py-2 text-slate-300">{s.time_hours} h</td>
                            <td className="py-2 text-emerald-300">₹{s.cost_inr_per_mt.toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

function ModelCard({
  badge,
  title,
  accent,
  stats,
  note,
  onOpen,
}: {
  badge: string;
  title: string;
  accent: "emerald" | "sky" | "amber" | "rose" | "cyan";
  stats: [string, string][];
  note: string;
  onOpen: () => void;
}) {
  const accentMap = {
    emerald: "text-emerald-400 border-emerald-400/30 bg-emerald-500/10",
    sky: "text-sky-400 border-sky-400/30 bg-sky-500/10",
    amber: "text-amber-400 border-amber-400/30 bg-amber-500/10",
    rose: "text-rose-400 border-rose-400/30 bg-rose-500/10",
    cyan: "text-cyan-400 border-cyan-400/30 bg-cyan-500/10",
  }[accent];

  return (
    <div className="glass-panel rounded-2xl p-5 flex flex-col justify-between">
      <div>
        <span className={`rounded border px-2 py-0.5 text-[10px] font-bold mono ${accentMap}`}>{badge}</span>
        <h3 className="mt-2 text-lg font-bold text-white">{title}</h3>
        <div className="mt-3 space-y-1.5 text-xs">
          {stats.map(([k, v]) => (
            <div key={k} className="flex justify-between gap-2">
              <span className="text-slate-400">{k}</span>
              <span className="mono text-white text-right">{v}</span>
            </div>
          ))}
        </div>
        <p className="mt-3 text-[11px] leading-relaxed text-slate-400">{note}</p>
      </div>
      <button
        onClick={onOpen}
        className="mt-4 w-full rounded-xl border border-emerald-500/25 bg-black/45 py-2 text-xs font-semibold text-emerald-200 hover:border-emerald-400/50 hover:text-white transition"
      >
        Explore {badge} →
      </button>
    </div>
  );
}

export default function MLWorkbenchPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-[#050b07] text-emerald-300 flex items-center justify-center">Loading AI/ML Workbench...</div>}>
      <WorkbenchContent />
    </Suspense>
  );
}

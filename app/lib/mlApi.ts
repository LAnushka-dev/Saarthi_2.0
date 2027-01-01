/**
 * Saarthi / AgriRoute — Typed ML API Client (All 5 Models + NLP + Pipelines)
 */

const ML_API_BASE = process.env.NEXT_PUBLIC_ML_API_URL ?? "http://localhost:8000";

export interface HealthResponse {
  status: string;
  version: string;
  models_loaded: string[];
  retrieval_backend: string;
  forecast_engine: string;
}

export interface NLPParseResult {
  original_query: string;
  normalized_query: string;
  detected_language: "english" | "hinglish";
  translations: Record<string, string>;
  intent: string;
  sentiment: "urgent" | "negative" | "neutral" | "positive";
  urgency_score: number;
  entities: {
    crops: string[];
    states: string[];
    grade: string | null;
    month: number | null;
    quantity_mt: number | null;
  };
}

export interface CropMatch {
  crop: string;
  state: string;
  zone_id: number;
  grade: "A" | "B" | "C";
  season: string;
  peak_months: number[];
  avg_price_inr_qtl: number;
  cold_chain: boolean;
  hub: string;
  note: string;
  relevance_score: number;
  semantic_score: number;
  keyword_score: number;
}

export interface CropQueryResult {
  query: string;
  answer_summary: string;
  confidence: number;
  backend: string;
  latency_ms: number;
  nlp: NLPParseResult;
  matches: CropMatch[];
}

export interface ForecastPair {
  key: string;
  crop: string;
  state: string;
  last_year: number;
  last_production_kmt: number;
  last_rainfall_mm: number;
  last_temp_anomaly: number;
  unit: string;
}

export interface ForecastResult {
  crop: string;
  state: string;
  target_year: number;
  predicted_production_mt: number;
  lower_bound_mt: number;
  upper_bound_mt: number;
  yoy_change_pct: number;
  input_features: Record<string, number | null>;
  model_type: string;
  unit: string;
  note: string;
  history: { year: number; production_mt: number; rainfall_mm: number; temp_anomaly: number }[];
  metrics: { mae: number; rmse: number; mape: number; r2: number };
  loss_curve: number[];
  benchmarks: { model: string; mae: number; rmse: number; mape: number; r2: number }[];
  sensitivity: { rainfall_pct: number; rainfall_mm: number; predicted_mt: number }[];
}

export interface ZoneCropBalance {
  zone_id: number;
  zone_name: string;
  crop: string;
  predicted_production_mt: number;
  consumption_need_mt: number;
  surplus_deficit_mt: number;
  surplus_deficit_pct: number;
  caloric_contribution_bn_kcal: number;
  alert_level: "CRITICAL" | "WARNING" | "STABLE" | "SURPLUS";
  procurement_recommendation: string;
  unit: string;
}

export interface DonorHint {
  zone_id: number;
  zone_name: string;
  hub_city: string;
  distance_km_est: number;
  key_crops: string[];
}

export interface ZoneSummary {
  zone_id: number;
  zone_name: string;
  states: string[];
  hub_city: string;
  lat: number;
  lon: number;
  population_m: number;
  overall_caloric_need_bn_kcal: number;
  total_caloric_production_bn_kcal: number;
  caloric_balance_bn_kcal: number;
  caloric_sufficiency_pct: number;
  alert_level: "CRITICAL" | "WARNING" | "STABLE" | "SURPLUS";
  unit: string;
  crop_balances: ZoneCropBalance[];
  inter_zone_recommendations: string[];
  recommended_donor: DonorHint | null;
}

export interface ZoneAlert {
  zone_id: number;
  zone_name: string;
  hub_city: string;
  states: string[];
  alert_level: "CRITICAL" | "WARNING";
  caloric_sufficiency_pct: number;
  recommended_donor: DonorHint | null;
  deficient_crops: { crop: string; deficit_mt: number; deficit_pct: number }[];
  recommendations: string[];
}

export interface CropBioProfile {
  crop: string;
  category: string;
  shelf_life_days_min: number;
  shelf_life_days_max: number;
  ideal_temp_min: number;
  ideal_temp_max: number;
  chilling_temp_c: number;
  ideal_humidity_min: number;
  ideal_humidity_max: number;
  q10: number;
  spoilage_risk: "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
  truck_type: string;
  ethylene_emitter: boolean;
  ethylene_sensitive: boolean;
  value_per_kg_inr: number;
  note: string;
}

export interface SpoilageAssessment {
  crop: string;
  category: string;
  transit_hours: number;
  ambient_temp_c: number;
  humidity_pct: number;
  cargo_weight_mt: number;
  risk_level: "CRITICAL" | "HIGH" | "MODERATE" | "LOW";
  ambient_spoilage_pct: number;
  cold_chain_spoilage_pct: number;
  spoilage_saved_pct: number;
  safe_window_hours: number;
  estimated_loss_value_inr: number;
  estimated_value_saved_inr: number;
  recommended_truck: string;
  profile: CropBioProfile;
  warnings: string[];
  actions: string[];
  decay_curve: { hours: number; ambient_loss_pct: number; cold_chain_loss_pct: number }[];
}

export interface RouteCity {
  name: string;
  state: string;
  zone_id: number;
  lat: number;
  lon: number;
  hub_role: string;
}

export interface RouteSegment {
  edge_id: string;
  from_city: string;
  to_city: string;
  edge_type: "road" | "rail";
  label: string;
  distance_km: number;
  time_hours: number;
  cost_inr_per_mt: number;
  co2_kg_per_mt: number;
  from_coord: [number, number];
  to_coord: [number, number];
}

export interface RoutePathResult {
  mode: string;
  path_nodes: string[];
  coordinates: [number, number][];
  segments: RouteSegment[];
  mode_switches: number;
  total_distance_km: number;
  total_time_hours: number;
  total_cost_inr: number;
  total_cost_cargo_inr: number;
  total_co2_kg: number;
  total_co2_cargo_kg: number;
  estimated_spoilage_pct: number;
  objective_weight: number;
  cargo_weight_mt: number;
}

export interface RouteOptimizeResponse {
  origin: string;
  destination: string;
  crop: string;
  cargo_weight_mt: number;
  optimize_by: string;
  refrigerated: boolean;
  ambient_temp_c: number;
  route: RoutePathResult;
  comparisons: {
    road: RoutePathResult | null;
    rail: RoutePathResult | null;
    mixed: RoutePathResult | null;
  };
  savings_vs_road: {
    cost_inr: number;
    co2_kg: number;
    hours: number;
    spoilage_pct: number;
  };
  alerts: string[];
  cargo_intelligence: {
    recommended_truck: string;
    risk_level: string;
    cold_chain_spoilage_pct: number;
    ambient_spoilage_pct: number;
    value_saved_inr: number;
    warnings: string[];
  };
  rationale: string;
}

export interface MetricsResponse {
  model1_knowledge: {
    backend: string;
    corpus_records: number;
    unique_crops: number;
    unique_states: number;
    eval_queries: number;
    recall_at_3: number;
    recall_at_5: number;
    mrr: number;
    avg_latency_ms: number;
  };
  model2_forecast: {
    active_engine: string;
    series_count: number;
    avg_mae_kmt: number;
    avg_mape_pct: number;
    avg_r2: number;
  };
  model3_zones: {
    total_zones: number;
    active_alerts: number;
    surplus_zones: number;
    stable_zones: number;
    warning_zones: number;
    critical_zones: number;
    unit: string;
  };
  model4_spoilage: {
    crops_profiled: number;
    kinetic_model: string;
    vehicle_classes: string[];
  };
  model5_routing: {
    nodes: number;
    road_corridors: number;
    rail_corridors: number;
    total_directed_edges: number;
    algorithm: string;
    objectives: string[];
  };
}

export interface OverviewResponse {
  zones: ZoneSummary[];
  alerts: ZoneAlert[];
  cities: RouteCity[];
  forecast_pairs: ForecastPair[];
}

export interface EndToEndPipelineResponse {
  pipeline_latency_ms: number;
  query: string;
  selected_source: CropMatch;
  model1_knowledge: CropQueryResult;
  model2_forecast: ForecastResult;
  model3_zone: ZoneSummary;
  model4_spoilage: SpoilageAssessment;
  model5_route: RouteOptimizeResponse;
}

async function mlFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${ML_API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`ML API ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const getHealth = () => mlFetch<HealthResponse>("/health");
export const getMetrics = () => mlFetch<MetricsResponse>("/api/metrics");
export const getOverview = () => mlFetch<OverviewResponse>("/api/overview");

export const cropQuery = (params: { question: string; currentMonth?: number; topK?: number }) =>
  mlFetch<CropQueryResult>("/api/crop-query", {
    method: "POST",
    body: JSON.stringify({
      question: params.question,
      current_month: params.currentMonth,
      top_k: params.topK ?? 5,
    }),
  });

export const getAvailableCrops = (month?: number) =>
  mlFetch<{ month: number; crops: CropMatch[]; count: number }>(
    `/api/available-crops${month ? `?month=${month}` : ""}`
  );

export const getStateCrops = (state: string) =>
  mlFetch<{ state: string; grade_a_crops: CropMatch[]; all_crops: CropMatch[]; count: number }>(
    `/api/state-crops/${encodeURIComponent(state)}`
  );

export const getForecastPairs = () =>
  mlFetch<{ pairs: ForecastPair[] }>("/api/forecast/pairs");

export const forecastProduction = (params: {
  crop: string;
  state: string;
  targetYear?: number;
  rainfallMm?: number | null;
  tempAnomaly?: number | null;
}) =>
  mlFetch<ForecastResult>("/api/forecast", {
    method: "POST",
    body: JSON.stringify({
      crop: params.crop,
      state: params.state,
      target_year: params.targetYear ?? 2025,
      rainfall_mm: params.rainfallMm ?? null,
      temp_anomaly: params.tempAnomaly ?? null,
    }),
  });

export const getAllZoneBalances = () =>
  mlFetch<{ zones: ZoneSummary[]; total_zones: number }>("/api/zone-balance/all", {
    method: "POST",
    body: JSON.stringify({}),
  });

export const getSpoilageCrops = () =>
  mlFetch<{ crops: CropBioProfile[]; count: number }>("/api/spoilage/crops");

export const assessSpoilageRisk = (params: {
  crop: string;
  transitHours: number;
  ambientTempC: number;
  humidityPct: number;
  cargoWeightMt: number;
}) =>
  mlFetch<SpoilageAssessment>("/api/spoilage/risk", {
    method: "POST",
    body: JSON.stringify({
      crop: params.crop,
      transit_hours: params.transitHours,
      ambient_temp_c: params.ambientTempC,
      humidity_pct: params.humidityPct,
      cargo_weight_mt: params.cargoWeightMt,
    }),
  });

export const getRouteCities = () =>
  mlFetch<{ cities: RouteCity[]; stats: { nodes: number; road_corridors: number; rail_corridors: number } }>(
    "/api/routes/cities"
  );

export const optimizeRoute = (params: {
  origin: string;
  destination: string;
  mode: "road" | "rail" | "mixed";
  optimizeBy: "time" | "cost" | "distance" | "min_spoilage" | "balanced";
  crop: string;
  cargoWeightMt: number;
  ambientTempC: number;
  refrigerated: boolean;
}) =>
  mlFetch<RouteOptimizeResponse>("/api/routes/optimize", {
    method: "POST",
    body: JSON.stringify({
      origin: params.origin,
      destination: params.destination,
      mode: params.mode,
      optimize_by: params.optimizeBy,
      crop: params.crop,
      cargo_weight_mt: params.cargoWeightMt,
      ambient_temp_c: params.ambientTempC,
      refrigerated: params.refrigerated,
    }),
  });

export const runEndToEndPipeline = (params: {
  query: string;
  destinationCity: string;
  cargoWeightMt: number;
  ambientTempC: number;
  refrigerated: boolean;
}) =>
  mlFetch<EndToEndPipelineResponse>("/api/pipeline/end-to-end", {
    method: "POST",
    body: JSON.stringify({
      query: params.query,
      destination_city: params.destinationCity,
      cargo_weight_mt: params.cargoWeightMt,
      ambient_temp_c: params.ambientTempC,
      refrigerated: params.refrigerated,
    }),
  });

export const ML_API_URL = ML_API_BASE;

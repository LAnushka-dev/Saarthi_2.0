"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import Map, { Source, Layer, Marker, MapRef } from "react-map-gl/maplibre";
import "maplibre-gl/dist/maplibre-gl.css";
import TopNav from "./TopNav";
import stateData from "../data/stateData";
import { getZoneForState, ICAR_ZONES } from "./indiaStates";
import {
  getOverview,
  getStateCrops,
  CropMatch,
  OverviewResponse,
  ZoneSummary,
} from "../lib/mlApi";

type MapViewMode = "status" | "zones";

const ALERT_COLORS: Record<string, string> = {
  SURPLUS: "#10b981",
  STABLE: "#38bdf8",
  WARNING: "#f59e0b",
  CRITICAL: "#ef4444",
};

export default function IndiaMap() {
  const mapRef = useRef<MapRef | null>(null);
  const router = useRouter();

  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [hoveredState, setHoveredState] = useState<{ name: string; x: number; y: number } | null>(null);
  const [activeState, setActiveState] = useState<string>("Maharashtra");
  const [viewMode, setViewMode] = useState<MapViewMode>("status");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [stateCrops, setStateCrops] = useState<CropMatch[]>([]);
  const [loadingCrops, setLoadingCrops] = useState(false);

  useEffect(() => {
    getOverview()
      .then((res) => setOverview(res))
      .catch(() => setOverview(null));
  }, []);

  useEffect(() => {
    if (!activeState) return;
    setLoadingCrops(true);
    getStateCrops(activeState)
      .then((res) => setStateCrops(res.all_crops))
      .catch(() => setStateCrops([]))
      .finally(() => setLoadingCrops(false));
  }, [activeState]);

  const zoneById = useMemo(() => {
    const map: Record<number, ZoneSummary> = {};
    overview?.zones.forEach((z) => {
      map[z.zone_id] = z;
    });
    return map;
  }, [overview]);

  const fillColorExpression = useMemo(() => {
    if (viewMode === "zones") {
      const pairs: (string | number)[] = [];
      Object.values(ICAR_ZONES).forEach((z) => {
        pairs.push(z.zone_id, z.color);
      });
      return ["match", ["get", "zone_id"], ...pairs, "#10b981"] as any;
    }
    const pairs: (string | number)[] = [];
    Object.values(ICAR_ZONES).forEach((z) => {
      const live = zoneById[z.zone_id];
      const color = live ? ALERT_COLORS[live.alert_level] ?? "#10b981" : "#15803d";
      pairs.push(z.zone_id, color);
    });
    return ["match", ["get", "zone_id"], ...pairs, "#15803d"] as any;
  }, [viewMode, zoneById]);

  const activeZoneMeta = getZoneForState(activeState);
  const activeZoneLive = zoneById[activeZoneMeta.zone_id] ?? null;
  const fallbackInfo = stateData[activeState];

  const surplusCount = overview?.zones.filter((z) => z.alert_level === "SURPLUS").length ?? 7;
  const alertCount = overview?.alerts.length ?? 6;
  const cityCount = overview?.cities.length ?? 25;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#050b07]">
      <TopNav compact />

      <div className="relative flex flex-1 overflow-hidden">
        {/* Main Map Area */}
        <div className="relative flex-1 overflow-hidden">
          <Map
            ref={mapRef}
            initialViewState={{
              longitude: 79.4,
              latitude: 22.0,
              zoom: 4.35,
            }}
            style={{ width: "100%", height: "100%" }}
            mapStyle="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
            interactiveLayerIds={["states-fill"]}
            onMouseMove={(e) => {
              const map = mapRef.current?.getMap();
              const feature = e.features?.[0];
              if (!map) return;

              if (hoveredId !== null) {
                map.setFeatureState({ source: "india", id: hoveredId }, { hover: false });
              }

              if (feature?.id !== undefined && feature?.properties?.name) {
                setHoveredId(feature.id as number);
                map.setFeatureState({ source: "india", id: feature.id }, { hover: true });
                setHoveredState({
                  name: String(feature.properties.name),
                  x: e.point.x,
                  y: e.point.y,
                });
              } else {
                setHoveredState(null);
              }
            }}
            onMouseLeave={() => {
              const map = mapRef.current?.getMap();
              if (map && hoveredId !== null) {
                map.setFeatureState({ source: "india", id: hoveredId }, { hover: false });
              }
              setHoveredId(null);
              setHoveredState(null);
            }}
            onClick={(e) => {
              const feature = e.features?.[0];
              if (feature?.properties?.name) {
                setActiveState(String(feature.properties.name));
              }
            }}
          >
            <Source id="india" type="geojson" data="/india_states.geojson" generateId>
              <Layer
                id="states-fill"
                type="fill"
                paint={{
                  "fill-color": fillColorExpression,
                  "fill-opacity": [
                    "case",
                    ["==", ["get", "name"], activeState],
                    0.38,
                    ["boolean", ["feature-state", "hover"], false],
                    0.28,
                    0.14,
                  ],
                }}
              />
              <Layer
                id="states-outline"
                type="line"
                paint={{
                  "line-color": [
                    "case",
                    ["==", ["get", "name"], activeState],
                    "#34d399",
                    ["boolean", ["feature-state", "hover"], false],
                    "#6ee7b7",
                    "rgba(52, 211, 153, 0.35)",
                  ],
                  "line-width": [
                    "case",
                    ["==", ["get", "name"], activeState],
                    2.6,
                    ["boolean", ["feature-state", "hover"], false],
                    2.0,
                    1.0,
                  ],
                }}
              />
            </Source>

            {/* Live APMC City Hub Markers */}
            {overview?.cities.map((c) => {
              const z = zoneById[c.zone_id];
              const dotColor = z ? ALERT_COLORS[z.alert_level] ?? "#10b981" : "#10b981";
              return (
                <Marker key={c.name} longitude={c.lon} latitude={c.lat} anchor="center">
                  <button
                    onClick={(ev) => {
                      ev.stopPropagation();
                      setActiveState(c.state);
                    }}
                    title={`${c.name} — ${c.hub_role}`}
                    className="group relative flex items-center justify-center"
                  >
                    <span
                      className="h-2.5 w-2.5 rounded-full border border-black/80 shadow transition group-hover:scale-150"
                      style={{ backgroundColor: dotColor }}
                    />
                  </button>
                </Marker>
              );
            })}
          </Map>

          {/* Floating Hero Strip */}
          <div className="pointer-events-none absolute top-4 left-4 right-4 lg:right-auto flex flex-col gap-3 max-w-md">
            <div className="pointer-events-auto glass-panel rounded-2xl p-4 shadow-2xl">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <div className="text-[10px] font-semibold uppercase tracking-widest text-emerald-400">
                    National Agro-Intelligence Grid
                  </div>
                  <h1 className="mt-0.5 text-lg font-bold text-white leading-snug">
                    Reduce Post-Harvest Loss with AI
                  </h1>
                </div>
              </div>
              <div className="mt-3 grid grid-cols-3 gap-2">
                <div className="rounded-xl bg-black/40 border border-emerald-500/15 px-2.5 py-2">
                  <div className="mono text-base font-bold text-emerald-400">{surplusCount}</div>
                  <div className="text-[10px] text-slate-400">Surplus Zones</div>
                </div>
                <div className="rounded-xl bg-black/40 border border-amber-500/20 px-2.5 py-2">
                  <div className="mono text-base font-bold text-amber-400">{alertCount}</div>
                  <div className="text-[10px] text-slate-400">Active Alerts</div>
                </div>
                <div className="rounded-xl bg-black/40 border border-sky-500/20 px-2.5 py-2">
                  <div className="mono text-base font-bold text-sky-400">{cityCount}</div>
                  <div className="text-[10px] text-slate-400">APMC Hubs</div>
                </div>
              </div>
              <div className="mt-3 flex items-center gap-2">
                <Link
                  href="/ml"
                  className="flex-1 rounded-xl bg-gradient-to-r from-emerald-500 to-green-600 px-3 py-2 text-center text-xs font-semibold text-black shadow-lg shadow-emerald-950 hover:from-emerald-400 hover:to-green-500 transition"
                >
                  Open AI/ML Workbench →
                </Link>
                <Link
                  href="/ml?tab=overview"
                  className="rounded-xl border border-emerald-500/25 bg-emerald-950/60 px-3 py-2 text-xs font-medium text-emerald-200 hover:border-emerald-400/50 hover:text-white transition"
                >
                  Pipeline Demo
                </Link>
              </div>
            </div>
          </div>

          {/* Hover Tooltip */}
          {hoveredState && (
            <div
              className="pointer-events-none absolute z-20 rounded-lg border border-emerald-400/30 bg-black/90 px-3 py-1.5 text-xs shadow-xl backdrop-blur"
              style={{
                left: Math.min(hoveredState.x + 14, 700),
                top: Math.max(hoveredState.y - 42, 12),
              }}
            >
              <div className="font-semibold text-white">{hoveredState.name}</div>
              <div className="text-[10px] text-emerald-300">
                Zone {getZoneForState(hoveredState.name).zone_id}: {getZoneForState(hoveredState.name).shortName}
                {zoneById[getZoneForState(hoveredState.name).zone_id] && (
                  <span className="ml-1.5 text-slate-300">
                    ({zoneById[getZoneForState(hoveredState.name).zone_id].caloric_sufficiency_pct}%)
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Bottom Controls / Legend */}
          <div className="absolute bottom-4 left-4 flex flex-wrap items-center gap-3 rounded-xl glass-panel px-3 py-2 text-[11px]">
            <div className="flex items-center gap-1 rounded-lg bg-black/50 p-0.5">
              <button
                onClick={() => setViewMode("status")}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  viewMode === "status" ? "bg-emerald-500/25 text-emerald-200" : "text-slate-400 hover:text-white"
                }`}
              >
                Surplus / Deficit
              </button>
              <button
                onClick={() => setViewMode("zones")}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  viewMode === "zones" ? "bg-emerald-500/25 text-emerald-200" : "text-slate-400 hover:text-white"
                }`}
              >
                15 ICAR Zones
              </button>
            </div>

            {viewMode === "status" ? (
              <div className="flex items-center gap-3 text-[10px] text-slate-300">
                {Object.entries(ALERT_COLORS).map(([label, color]) => (
                  <span key={label} className="flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: color }} />
                    {label}
                  </span>
                ))}
              </div>
            ) : (
              <span className="text-[10px] text-slate-300">Click any state to inspect zone ML data</span>
            )}
          </div>
        </div>

        {/* Right Intelligence Sidebar */}
        <aside className="hidden lg:flex w-[370px] shrink-0 flex-col border-l border-emerald-500/15 bg-[#07110b] overflow-y-auto">
          {/* Active State Panel */}
          <div className="border-b border-emerald-500/15 p-5">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="text-[10px] font-semibold uppercase tracking-widest text-emerald-400">
                  Zone {activeZoneMeta.zone_id} · {activeZoneMeta.name}
                </div>
                <h2 className="mt-0.5 text-xl font-bold text-white">{activeState}</h2>
              </div>
              {activeZoneLive && (
                <span
                  className="rounded-full px-2.5 py-1 text-[10px] font-bold tracking-wide text-black"
                  style={{ backgroundColor: ALERT_COLORS[activeZoneLive.alert_level] ?? "#10b981" }}
                >
                  {activeZoneLive.alert_level}
                </span>
              )}
            </div>

            {/* Live Zone Sufficiency Bar */}
            {activeZoneLive ? (
              <div className="mt-4 rounded-xl border border-emerald-500/15 bg-black/40 p-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-400">Caloric Self-Sufficiency</span>
                  <span className="mono font-bold text-white">
                    {activeZoneLive.caloric_sufficiency_pct.toFixed(1)}%
                  </span>
                </div>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{
                      width: `${Math.min(100, activeZoneLive.caloric_sufficiency_pct)}%`,
                      backgroundColor: ALERT_COLORS[activeZoneLive.alert_level],
                    }}
                  />
                </div>
                <div className="mt-2.5 grid grid-cols-2 gap-2 text-[11px] text-slate-300">
                  <div>
                    Pop: <span className="mono text-white">{activeZoneLive.population_m}M</span>
                  </div>
                  <div>
                    Hub: <span className="text-emerald-300">{activeZoneLive.hub_city}</span>
                  </div>
                </div>
                {activeZoneLive.recommended_donor && (
                  <div className="mt-2.5 rounded-lg border border-amber-400/25 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
                    Suggested Donor: <strong>{activeZoneLive.recommended_donor.hub_city}</strong> (~
                    {activeZoneLive.recommended_donor.distance_km_est} km)
                  </div>
                )}
              </div>
            ) : fallbackInfo ? (
              <div className="mt-4 grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg bg-black/40 border border-white/5 p-2">
                  <div className="text-[10px] text-slate-400">Demand</div>
                  <div className="font-semibold text-white">{fallbackInfo.demand}</div>
                </div>
                <div className="rounded-lg bg-black/40 border border-white/5 p-2">
                  <div className="text-[10px] text-slate-400">Supply</div>
                  <div className="font-semibold text-emerald-300">{fallbackInfo.supply}</div>
                </div>
                <div className="rounded-lg bg-black/40 border border-white/5 p-2">
                  <div className="text-[10px] text-slate-400">Fleet Trucks</div>
                  <div className="mono font-semibold text-white">{fallbackInfo.trucks}</div>
                </div>
                <div className="rounded-lg bg-black/40 border border-white/5 p-2">
                  <div className="text-[10px] text-slate-400">Cold Storage</div>
                  <div className="font-semibold text-sky-300">{fallbackInfo.coldStorage}</div>
                </div>
              </div>
            ) : (
              <p className="mt-3 text-xs text-slate-400">
                Start the FastAPI backend (<span className="mono text-emerald-300">npm run dev:ml</span>) to stream live Model 1–5 metrics.
              </p>
            )}

            {/* State Crops from Model 1 */}
            <div className="mt-4">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Key Produce (Model 1)
                </h3>
                {loadingCrops && <span className="text-[10px] text-emerald-400">Loading...</span>}
              </div>

              {stateCrops.length > 0 ? (
                <div className="mt-2 space-y-1.5">
                  {stateCrops.slice(0, 4).map((c) => (
                    <div
                      key={`${c.crop}-${c.hub}`}
                      className="flex items-center justify-between rounded-lg border border-emerald-500/10 bg-black/35 px-3 py-2 text-xs"
                    >
                      <div>
                        <div className="font-medium capitalize text-white">{c.crop}</div>
                        <div className="text-[10px] text-slate-400">
                          {c.hub} hub · {c.season} · {c.cold_chain ? "Cold-Chain" : "Ambient"}
                        </div>
                      </div>
                      <div className="text-right">
                        <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-bold text-emerald-300">
                          Gr. {c.grade}
                        </span>
                        <div className="mt-0.5 mono text-[10px] text-slate-400">
                          ₹{c.avg_price_inr_qtl.toLocaleString()}/q
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {(fallbackInfo?.topCrops ?? ["Wheat", "Rice"]).map((crop) => (
                    <span
                      key={crop}
                      className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] text-emerald-200"
                    >
                      {crop}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Deep-link Action Buttons */}
            <div className="mt-4 grid grid-cols-2 gap-2">
              <Link
                href={`/ml?tab=routing&origin=${encodeURIComponent(
                  activeZoneLive?.hub_city ?? fallbackInfo?.primaryHub ?? "Nagpur"
                )}&dest=Mumbai`}
                className="rounded-lg border border-sky-400/30 bg-sky-500/10 px-3 py-2 text-center text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition"
              >
                Optimize Route
              </Link>
              <Link
                href={`/ml?tab=forecast`}
                className="rounded-lg border border-emerald-400/30 bg-emerald-500/10 px-3 py-2 text-center text-xs font-medium text-emerald-200 hover:bg-emerald-500/20 transition"
              >
                Forecast Yield
              </Link>
            </div>
          </div>

          {/* Role Access */}
          <div className="p-5">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-3">
              Stakeholder Portals
            </h3>
            <div className="space-y-2.5">
              <button
                onClick={() => router.push("/login/supplier")}
                className="w-full rounded-xl border border-emerald-500/25 bg-gradient-to-r from-emerald-900/60 to-green-950/60 px-4 py-3 text-left hover:border-emerald-400/50 transition"
              >
                <div className="text-sm font-semibold text-white">Supplier Portal</div>
                <div className="text-[11px] text-emerald-200/70">Farmers · Mandis · Warehouses</div>
              </button>
              <button
                onClick={() => router.push("/login/transporter")}
                className="w-full rounded-xl border border-sky-500/25 bg-gradient-to-r from-sky-900/50 to-blue-950/60 px-4 py-3 text-left hover:border-sky-400/50 transition"
              >
                <div className="text-sm font-semibold text-white">Transporter Portal</div>
                <div className="text-[11px] text-sky-200/70">Trucks · Kisan Rail · Cold Fleet</div>
              </button>
            </div>

            <div className="mt-5 rounded-xl border border-emerald-500/15 bg-black/40 p-3.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-emerald-400">
                ML Stack Active
              </div>
              <ul className="mt-2 space-y-1 text-[11px] text-slate-300">
                <li>• M1: Hybrid FAISS + Hinglish NLP</li>
                <li>• M2: PyTorch 2-Layer LSTM + MC CI</li>
                <li>• M3: 15 ICAR Agro-Climatic Zones</li>
                <li>• M4: CropGuard Q10 Spoilage Kinetics</li>
                <li>• M5: Spoilage-Aware Road+Rail Dijkstra</li>
              </ul>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}

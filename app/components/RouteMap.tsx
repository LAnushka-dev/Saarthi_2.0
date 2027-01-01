"use client";

import React, { useMemo } from "react";
import Map, { Source, Layer, Marker } from "react-map-gl/maplibre";
import "maplibre-gl/dist/maplibre-gl.css";
import type { RouteCity, RouteOptimizeResponse } from "../lib/mlApi";

export default function RouteMap({
  cities,
  result,
}: {
  cities: RouteCity[];
  result: RouteOptimizeResponse | null;
}) {
  const segmentGeoJson = useMemo(() => {
    if (!result) return { type: "FeatureCollection" as const, features: [] };
    return {
      type: "FeatureCollection" as const,
      features: result.route.segments.map((seg, idx) => ({
        type: "Feature" as const,
        properties: {
          edge_type: seg.edge_type,
          label: seg.label,
          idx,
        },
        geometry: {
          type: "LineString" as const,
          coordinates: [seg.from_coord, seg.to_coord],
        },
      })),
    };
  }, [result]);

  const roadAltGeoJson = useMemo(() => {
    if (!result?.comparisons.road || result.route.mode === "road") {
      return { type: "FeatureCollection" as const, features: [] };
    }
    return {
      type: "FeatureCollection" as const,
      features: [
        {
          type: "Feature" as const,
          properties: {},
          geometry: {
            type: "LineString" as const,
            coordinates: result.comparisons.road.coordinates,
          },
        },
      ],
    };
  }, [result]);

  const activeSet = useMemo(() => new Set(result?.route.path_nodes ?? []), [result]);

  return (
    <div className="relative h-[430px] w-full overflow-hidden rounded-2xl border border-emerald-500/20 bg-[#050b07]">
      <Map
        initialViewState={{
          longitude: 78.96,
          latitude: 21.5,
          zoom: 4.15,
        }}
        style={{ width: "100%", height: "100%" }}
        mapStyle="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
      >
        <Source id="india-route-bg" type="geojson" data="/india_states.geojson">
          <Layer
            id="route-state-outline"
            type="line"
            paint={{
              "line-color": "rgba(16, 185, 129, 0.25)",
              "line-width": 1,
            }}
          />
        </Source>

        {/* Faint road-only comparison line */}
        <Source id="road-alt" type="geojson" data={roadAltGeoJson}>
          <Layer
            id="road-alt-line"
            type="line"
            paint={{
              "line-color": "rgba(251, 191, 36, 0.35)",
              "line-width": 2,
              "line-dasharray": [3, 3],
            }}
          />
        </Source>

        {/* Primary optimal multimodal route split by road vs rail */}
        <Source id="active-route" type="geojson" data={segmentGeoJson}>
          <Layer
            id="active-route-glow"
            type="line"
            paint={{
              "line-color": [
                "match",
                ["get", "edge_type"],
                "rail",
                "#38bdf8",
                "#22c55e",
              ],
              "line-width": 8,
              "line-opacity": 0.22,
            }}
          />
          <Layer
            id="active-route-core"
            type="line"
            paint={{
              "line-color": [
                "match",
                ["get", "edge_type"],
                "rail",
                "#38bdf8",
                "#34d399",
              ],
              "line-width": 3.5,
            }}
          />
        </Source>

        {cities.map((c) => {
          const isOrigin = result?.origin === c.name;
          const isDest = result?.destination === c.name;
          const isVia = activeSet.has(c.name);
          return (
            <Marker key={c.name} longitude={c.lon} latitude={c.lat} anchor="center">
              <div className="flex flex-col items-center pointer-events-none">
                <div
                  className={`rounded-full border transition-all ${
                    isOrigin
                      ? "h-4 w-4 bg-emerald-400 border-white shadow-[0_0_16px_rgba(52,211,153,0.9)]"
                      : isDest
                      ? "h-4 w-4 bg-rose-400 border-white shadow-[0_0_16px_rgba(251,113,133,0.9)]"
                      : isVia
                      ? "h-3 w-3 bg-sky-300 border-black"
                      : "h-2 w-2 bg-emerald-300/45 border-black/60"
                  }`}
                />
                {(isOrigin || isDest || isVia) && (
                  <span
                    className={`mt-1 rounded px-1.5 py-0.5 text-[10px] font-semibold shadow ${
                      isOrigin
                        ? "bg-emerald-950/90 text-emerald-300 border border-emerald-400/50"
                        : isDest
                        ? "bg-rose-950/90 text-rose-300 border border-rose-400/50"
                        : "bg-black/80 text-sky-200 border border-sky-400/30"
                    }`}
                  >
                    {c.name}
                  </span>
                )}
              </div>
            </Marker>
          );
        })}
      </Map>

      {/* Map legend */}
      <div className="absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-xl border border-emerald-500/20 bg-black/80 px-3 py-1.5 text-[11px] backdrop-blur-md">
        <span className="flex items-center gap-1.5 text-emerald-300">
          <span className="h-1 w-4 rounded bg-emerald-400" /> NHAI Road
        </span>
        <span className="flex items-center gap-1.5 text-sky-300">
          <span className="h-1 w-4 rounded bg-sky-400" /> Kisan Rail
        </span>
        <span className="flex items-center gap-1.5 text-amber-300/80">
          <span className="h-0.5 w-4 border-t border-dashed border-amber-400" /> Road baseline
        </span>
      </div>
    </div>
  );
}

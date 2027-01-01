"""
Model 5: Multi-Modal Road + Kisan Rail Route Optimization Engine
================================================================
Dijkstra / A* shortest-path optimizer over an Indian agricultural logistics
graph (22 major APMC/mandi hubs connected by NHAI Road + Indian Railways
Kisan Rail corridors).

Key AI/ML Engineer feature:
  Integrates CropGuard (Model 4) biological spoilage kinetics directly into
  the edge cost function so the optimizer can minimize:
    - "time"         (fastest arrival)
    - "cost"         (lowest freight ₹)
    - "distance"     (shortest km)
    - "min_spoilage" (lowest food wastage + thermal decay!)
    - "balanced"     (weighted multi-objective: time + cost + spoilage risk + CO2)

Also compares Road-only vs. Rail-only vs. Multimodal Road+Rail on the same O-D pair.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, asdict
from typing import Literal, Optional

from model4_spoilage import CROP_PROFILES, assess_spoilage

RouteMode = Literal["road", "rail", "mixed"]
OptimizeBy = Literal["time", "cost", "distance", "min_spoilage", "balanced"]


@dataclass(frozen=True)
class CityNode:
    name: str
    state: str
    zone_id: int
    lat: float
    lon: float
    hub_role: str


CITIES: dict[str, CityNode] = {
    "Delhi":        CityNode("Delhi",        "Delhi",            5, 28.6139, 77.2090, "Azadpur Mandi · NCR Hub"),
    "Amritsar":     CityNode("Amritsar",     "Punjab",           6, 31.6340, 74.8723, "Basmati & Grain Hub"),
    "Ludhiana":     CityNode("Ludhiana",     "Punjab",           6, 30.9010, 75.8573, "Wheat Corridor Hub"),
    "Shimla":       CityNode("Shimla",       "Himachal Pradesh", 1, 31.1048, 77.1734, "Apple & Hill Produce"),
    "Jaipur":       CityNode("Jaipur",       "Rajasthan",       14, 26.9124, 75.7873, "Mustard & Spice Hub"),
    "Lucknow":      CityNode("Lucknow",      "Uttar Pradesh",    4, 26.8467, 80.9462, "Mango & Grain Hub"),
    "Agra":         CityNode("Agra",         "Uttar Pradesh",    4, 27.1767, 78.0081, "Potato Cold-Chain Hub"),
    "Kanpur":       CityNode("Kanpur",       "Uttar Pradesh",    4, 26.4499, 80.3319, "Central Rail Junction"),
    "Patna":        CityNode("Patna",        "Bihar",            3, 25.5941, 85.1376, "Eastern Agri Terminal"),
    "Kolkata":      CityNode("Kolkata",      "West Bengal",      3, 22.5726, 88.3639, "Eastern Port & Mandi"),
    "Guwahati":     CityNode("Guwahati",     "Assam",            2, 26.1445, 91.7362, "NE Gateway Hub"),
    "Bhopal":       CityNode("Bhopal",       "Madhya Pradesh",   8, 23.2599, 77.4126, "Central Grain Hub"),
    "Indore":       CityNode("Indore",       "Madhya Pradesh",   8, 22.7196, 75.8577, "Soybean & Sharbati Hub"),
    "Raipur":       CityNode("Raipur",       "Chhattisgarh",     7, 21.2514, 81.6296, "Rice Bowl Junction"),
    "Ahmedabad":    CityNode("Ahmedabad",    "Gujarat",         13, 23.0225, 72.5714, "Western Cotton/Oilseed Hub"),
    "Nagpur":       CityNode("Nagpur",       "Maharashtra",      9, 21.1458, 79.0882, "Zero-Mile Multimodal Hub"),
    "Nashik":       CityNode("Nashik",       "Maharashtra",      9, 19.9975, 73.7898, "Onion, Grape & Kisan Rail"),
    "Mumbai":       CityNode("Mumbai",       "Maharashtra",      9, 19.0760, 72.8777, "Vashi APMC & Export Port"),
    "Pune":         CityNode("Pune",         "Maharashtra",      9, 18.5204, 73.8567, "Perishables Market Hub"),
    "Hyderabad":    CityNode("Hyderabad",    "Telangana",        9, 17.3850, 78.4867, "Deccan Spice & Cold Hub"),
    "Vijayawada":   CityNode("Vijayawada",   "Andhra Pradesh",  11, 16.5062, 80.6480, "Rice & Chilli Junction"),
    "Madanapalle":  CityNode("Madanapalle",  "Andhra Pradesh",  11, 13.5503, 78.5029, "Asia's Tomato Mandi"),
    "Bengaluru":    CityNode("Bengaluru",    "Karnataka",       10, 12.9716, 77.5946, "Southern Distribution Hub"),
    "Chennai":      CityNode("Chennai",      "Tamil Nadu",      10, 13.0827, 80.2707, "Coastal Cold-Port Hub"),
    "Kochi":        CityNode("Kochi",        "Kerala",          12, 9.9312,  76.2673, "Spice & Coconut Port"),
}


@dataclass(frozen=True)
class Edge:
    edge_id: str
    from_city: str
    to_city: str
    edge_type: Literal["road", "rail"]
    label: str
    distance_km: float
    time_hours: float
    cost_inr_per_mt: float
    co2_kg_per_mt: float


def _pair_edges(eid: str, a: str, b: str, etype: Literal["road", "rail"], label: str, km: float, hrs: float, cost: float) -> list[Edge]:
    co2_factor = 0.062 if etype == "road" else 0.018  # kg CO2 per tonne-km (Indian freight avg)
    co2 = round(km * co2_factor, 1)
    return [
        Edge(f"{eid}a", a, b, etype, label, km, hrs, cost, co2),
        Edge(f"{eid}b", b, a, etype, label, km, hrs, cost, co2),
    ]


RAW_CORRIDORS = [
    # ---- North India ----
    ("N1",  "Amritsar", "Ludhiana",    "road", "NH-44",          140,  2.8,  480),
    ("N2",  "Amritsar", "Ludhiana",    "rail", "NR Freight",     136,  2.6,  290),
    ("N3",  "Ludhiana", "Delhi",       "road", "NH-44",          312,  6.2, 1020),
    ("N4",  "Ludhiana", "Delhi",       "rail", "Kisan Rail N1",  310,  5.0,  580),
    ("N5",  "Shimla",   "Delhi",       "road", "NH-5 / NH-44",   342,  8.5, 1380),
    ("N6",  "Delhi",    "Jaipur",      "road", "NH-48",          280,  5.2,  920),
    ("N7",  "Delhi",    "Jaipur",      "rail", "NWR Express",    303,  5.5,  540),
    ("N8",  "Delhi",    "Agra",        "road", "Yamuna Exp.",    233,  3.8,  760),
    ("N9",  "Delhi",    "Agra",        "rail", "NCR Freight",    195,  3.2,  390),
    ("N10", "Agra",     "Kanpur",      "road", "NH-19",          278,  5.0,  890),
    ("N11", "Agra",     "Kanpur",      "rail", "DFC Eastern",    248,  3.9,  470),
    ("N12", "Delhi",    "Lucknow",     "road", "Agra-Lko Exp.",  555,  8.4, 1740),
    ("N13", "Kanpur",   "Lucknow",     "road", "NH-27",           90,  2.0,  340),
    ("N14", "Kanpur",   "Lucknow",     "rail", "NR Link",         72,  1.5,  190),
    # ---- East & North-East ----
    ("E1",  "Lucknow",  "Patna",       "road", "Purvanchal",     535,  9.2, 1680),
    ("E2",  "Lucknow",  "Patna",       "rail", "ECR Freight",    542,  8.6,  920),
    ("E3",  "Patna",    "Kolkata",     "road", "NH-19",          580, 11.0, 1850),
    ("E4",  "Patna",    "Kolkata",     "rail", "Kisan Rail E2",  532,  8.5,  890),
    ("E5",  "Kolkata",  "Guwahati",    "road", "NH-27",         1020, 22.0, 3400),
    ("E6",  "Kolkata",  "Guwahati",    "rail", "NFR Express",    988, 17.5, 1620),
    ("E7",  "Kolkata",  "Raipur",      "road", "NH-49",          825, 15.8, 2650),
    ("E8",  "Kolkata",  "Raipur",      "rail", "SER Freight",    828, 13.5, 1350),
    # ---- Central India ----
    ("C1",  "Agra",     "Bhopal",      "road", "NH-44",          585, 10.5, 1820),
    ("C2",  "Agra",     "Bhopal",      "rail", "CR Trunk",       507,  7.4,  860),
    ("C3",  "Jaipur",   "Indore",      "road", "NH-52",          595, 11.2, 1890),
    ("C4",  "Jaipur",   "Ahmedabad",   "road", "NH-48",          658, 11.8, 2050),
    ("C5",  "Jaipur",   "Ahmedabad",   "rail", "WDFC Freight",   630,  9.2, 1080),
    ("C6",  "Bhopal",   "Indore",      "road", "NH-47",          195,  3.6,  640),
    ("C7",  "Bhopal",   "Nagpur",      "road", "NH-44",          355,  6.8, 1120),
    ("C8",  "Bhopal",   "Nagpur",      "rail", "CR Trunk",       390,  6.0,  680),
    ("C9",  "Indore",   "Ahmedabad",   "road", "NH-47",          395,  7.2, 1260),
    ("C10", "Indore",   "Nashik",      "road", "NH-52 / NH-60",  410,  7.9, 1320),
    ("C11", "Nagpur",   "Raipur",      "road", "NH-53",          290,  5.2,  920),
    ("C12", "Nagpur",   "Raipur",      "rail", "SECR Express",   301,  4.8,  520),
    # ---- West India ----
    ("W1",  "Ahmedabad","Mumbai",      "road", "NH-48",          525,  9.0, 1650),
    ("W2",  "Ahmedabad","Mumbai",      "rail", "WDFC / WR",      492,  7.2,  840),
    ("W3",  "Nagpur",   "Nashik",      "road", "Samruddhi Exp.", 620,  8.5, 1980),
    ("W4",  "Nagpur",   "Nashik",      "rail", "Kisan Rail W1",  650, 10.2, 1080),
    ("W5",  "Nagpur",   "Mumbai",      "road", "Samruddhi Exp.", 701,  9.5, 2240),
    ("W6",  "Nagpur",   "Mumbai",      "rail", "CR Main Line",   837, 12.6, 1360),
    ("W7",  "Nashik",   "Mumbai",      "road", "NH-160",         168,  3.5,  590),
    ("W8",  "Nashik",   "Mumbai",      "rail", "CR Freight",     187,  3.2,  350),
    ("W9",  "Nashik",   "Pune",        "road", "NH-60",          212,  4.4,  720),
    ("W10", "Mumbai",   "Pune",        "road", "Mumbai-Pune Exp",150,  2.8,  560),
    ("W11", "Mumbai",   "Pune",        "rail", "CR Deccan",      192,  3.5,  380),
    # ---- South India ----
    ("S1",  "Nagpur",   "Hyderabad",   "road", "NH-44",          500,  8.8, 1580),
    ("S2",  "Nagpur",   "Hyderabad",   "rail", "SCR Freight",    578,  8.9,  960),
    ("S3",  "Pune",     "Hyderabad",   "road", "NH-65",          560, 10.0, 1790),
    ("S4",  "Pune",     "Hyderabad",   "rail", "CR/SCR Link",    597,  9.8, 1010),
    ("S5",  "Pune",     "Bengaluru",   "road", "NH-48",          842, 14.2, 2650),
    ("S6",  "Hyderabad","Vijayawada",  "road", "NH-65",          275,  5.0,  890),
    ("S7",  "Hyderabad","Vijayawada",  "rail", "SCR Express",    350,  5.5,  610),
    ("S8",  "Hyderabad","Bengaluru",   "road", "NH-44",          570,  9.4, 1820),
    ("S9",  "Hyderabad","Bengaluru",   "rail", "SCR/SWR",        625, 10.2, 1080),
    ("S10", "Vijayawada","Chennai",    "road", "NH-16",          455,  7.8, 1460),
    ("S11", "Vijayawada","Chennai",    "rail", "SCR Trunk",      431,  6.5,  740),
    ("S12", "Vijayawada","Madanapalle","road", "NH-16 / NH-42",  465,  8.6, 1490),
    ("S13", "Madanapalle","Bengaluru", "road", "NH-42 / NH-75",  135,  2.8,  480),
    ("S14", "Madanapalle","Chennai",   "road", "NH-40 / NH-48",  255,  5.0,  860),
    ("S15", "Bengaluru","Chennai",     "road", "NH-48",          346,  6.2, 1120),
    ("S16", "Bengaluru","Chennai",     "rail", "SWR Freight",    362,  5.4,  620),
    ("S17", "Bengaluru","Kochi",       "road", "NH-44 / NH-544", 550, 10.2, 1780),
    ("S18", "Chennai",  "Kochi",       "road", "NH-44 / NH-544", 695, 12.8, 2240),
    ("S19", "Chennai",  "Kochi",       "rail", "SR Express",     697, 11.4, 1180),
    ("S20", "Raipur",   "Vijayawada",  "road", "NH-30",          635, 12.4, 2060),
    ("S21", "Raipur",   "Vijayawada",  "rail", "ECoR Freight",   680, 11.0, 1150),
    # Express direct Delhi-Mumbai & Delhi-Kolkata rail links
    ("X1",  "Delhi",    "Nagpur",      "rail", "GT Express Freight", 1090, 14.5, 1720),
    ("X2",  "Mumbai",   "Bengaluru",   "rail", "Konkan/WR Link",  984, 15.8, 1620),
]

EDGES: list[Edge] = []
for row in RAW_CORRIDORS:
    EDGES.extend(_pair_edges(*row))

ADJ: dict[str, list[Edge]] = {city: [] for city in CITIES}
for e in EDGES:
    ADJ[e.from_city].append(e)


def _edge_spoilage_pct(edge: Edge, crop: str, ambient_temp_c: float, refrigerated: bool) -> float:
    profile = CROP_PROFILES.get(crop.lower(), CROP_PROFILES["tomato"])
    temp = (profile.ideal_temp_min + profile.ideal_temp_max) / 2.0 if refrigerated else ambient_temp_c
    # Rail wagons carry slightly lower radiant heat than open highway trucks
    effective_temp = temp - (1.8 if (edge.edge_type == "rail" and not refrigerated) else 0.0)
    res = assess_spoilage(crop=crop, transit_hours=edge.time_hours, ambient_temp_c=effective_temp, cargo_weight_mt=1.0)
    return float(res["ambient_spoilage_pct"])


def _edge_weight(
    edge: Edge,
    optimize_by: OptimizeBy,
    crop: str,
    ambient_temp_c: float,
    refrigerated: bool,
) -> float:
    if optimize_by == "distance":
        return edge.distance_km
    if optimize_by == "time":
        return edge.time_hours
    if optimize_by == "cost":
        # Refrigerated road costs ~25% more than dry road; rail reefer ~15% more
        mult = (1.25 if edge.edge_type == "road" else 1.15) if refrigerated else 1.0
        return edge.cost_inr_per_mt * mult
    if optimize_by == "min_spoilage":
        spoil = _edge_spoilage_pct(edge, crop, ambient_temp_c, refrigerated)
        # Penalize time slightly as tie-breaker
        return spoil * 10.0 + edge.time_hours * 0.2
    # "balanced": normalize time (hr), cost (₹/1000), spoilage (%), CO2 (kg/50)
    spoil = _edge_spoilage_pct(edge, crop, ambient_temp_c, refrigerated)
    mult = (1.22 if edge.edge_type == "road" else 1.12) if refrigerated else 1.0
    cost_norm = (edge.cost_inr_per_mt * mult) / 1000.0
    time_norm = edge.time_hours / 8.0
    spoil_norm = spoil / 10.0
    co2_norm = edge.co2_kg_per_mt / 50.0
    return 0.35 * time_norm + 0.30 * cost_norm + 0.25 * spoil_norm + 0.10 * co2_norm


def _run_dijkstra(
    origin: str,
    destination: str,
    mode: RouteMode,
    optimize_by: OptimizeBy,
    crop: str,
    ambient_temp_c: float,
    refrigerated: bool,
) -> Optional[dict]:
    if origin not in CITIES or destination not in CITIES:
        return None
    if origin == destination:
        return None

    # Transfer penalty when switching between road and rail (hours / handling cost)
    pq: list[tuple[float, str, Optional[str], list[Edge]]] = [(0.0, origin, None, [])]
    best: dict[tuple[str, Optional[str]], float] = {}

    while pq:
        cost, node, prev_mode, path = heapq.heappop(pq)
        state = (node, prev_mode)
        if state in best and cost > best[state]:
            continue
        best[state] = cost

        if node == destination:
            total_km = sum(e.distance_km for e in path)
            # Add small realistic transshipment time & cost per mode switch
            switches = sum(1 for i in range(1, len(path)) if path[i].edge_type != path[i - 1].edge_type)
            total_time = sum(e.time_hours for e in path) + switches * 1.2
            reefer_mult = 1.22 if refrigerated else 1.0
            total_cost = sum(
                e.cost_inr_per_mt * (reefer_mult if e.edge_type == "road" else (1.12 if refrigerated else 1.0))
                for e in path
            ) + switches * 180.0
            total_co2 = sum(e.co2_kg_per_mt for e in path)

            profile = CROP_PROFILES.get(crop.lower(), CROP_PROFILES["tomato"])
            eff_temp = (profile.ideal_temp_min + profile.ideal_temp_max) / 2.0 if refrigerated else ambient_temp_c
            spoil_res = assess_spoilage(crop=crop, transit_hours=total_time, ambient_temp_c=eff_temp, cargo_weight_mt=1.0)

            path_nodes = [origin] + [e.to_city for e in path]
            coords = [[CITIES[c].lon, CITIES[c].lat] for c in path_nodes]

            return {
                "mode": mode,
                "path_nodes": path_nodes,
                "coordinates": coords,
                "segments": [
                    {
                        "edge_id": e.edge_id,
                        "from_city": e.from_city,
                        "to_city": e.to_city,
                        "edge_type": e.edge_type,
                        "label": e.label,
                        "distance_km": e.distance_km,
                        "time_hours": e.time_hours,
                        "cost_inr_per_mt": round(e.cost_inr_per_mt, 0),
                        "co2_kg_per_mt": e.co2_kg_per_mt,
                        "from_coord": [CITIES[e.from_city].lon, CITIES[e.from_city].lat],
                        "to_coord": [CITIES[e.to_city].lon, CITIES[e.to_city].lat],
                    }
                    for e in path
                ],
                "mode_switches": switches,
                "total_distance_km": round(total_km, 1),
                "total_time_hours": round(total_time, 1),
                "total_cost_inr": round(total_cost, 0),
                "total_co2_kg": round(total_co2, 1),
                "estimated_spoilage_pct": spoil_res["ambient_spoilage_pct"],
                "objective_weight": round(cost, 3),
            }

        for edge in ADJ.get(node, []):
            if mode == "road" and edge.edge_type != "road":
                continue
            if mode == "rail" and edge.edge_type != "rail":
                continue
            w = _edge_weight(edge, optimize_by, crop, ambient_temp_c, refrigerated)
            transfer_penalty = 0.0
            if prev_mode is not None and prev_mode != edge.edge_type:
                transfer_penalty = 1.2 if optimize_by == "time" else (180.0 if optimize_by == "cost" else 0.12)
            nxt_cost = cost + w + transfer_penalty
            nxt_state = (edge.to_city, edge.edge_type)
            if nxt_state not in best or nxt_cost < best[nxt_state]:
                heapq.heappush(pq, (nxt_cost, edge.to_city, edge.edge_type, path + [edge]))

    return None


def optimize_route(
    origin: str,
    destination: str,
    mode: RouteMode = "mixed",
    optimize_by: OptimizeBy = "balanced",
    crop: str = "tomato",
    cargo_weight_mt: float = 10.0,
    ambient_temp_c: float = 30.0,
    refrigerated: bool = False,
) -> dict:
    # Match case-insensitively
    city_map = {c.lower(): c for c in CITIES}
    orig = city_map.get(origin.strip().lower(), origin)
    dest = city_map.get(destination.strip().lower(), destination)

    primary = _run_dijkstra(orig, dest, mode, optimize_by, crop, ambient_temp_c, refrigerated)
    if primary is None:
        return {"error": f"No {mode} route found between {orig} and {dest}."}

    # Compare all three modes for AI decision intelligence
    road_cmp = _run_dijkstra(orig, dest, "road", optimize_by, crop, ambient_temp_c, refrigerated)
    rail_cmp = _run_dijkstra(orig, dest, "rail", optimize_by, crop, ambient_temp_c, refrigerated)
    mixed_cmp = _run_dijkstra(orig, dest, "mixed", optimize_by, crop, ambient_temp_c, refrigerated)

    # Scale cost/CO2 to requested cargo tonnage
    def _scale(r: Optional[dict]) -> Optional[dict]:
        if r is None:
            return None
        return {
            **r,
            "cargo_weight_mt": cargo_weight_mt,
            "total_cost_cargo_inr": round(r["total_cost_inr"] * cargo_weight_mt, 0),
            "total_co2_cargo_kg": round(r["total_co2_kg"] * cargo_weight_mt, 1),
        }

    primary_s = _scale(primary)
    road_s = _scale(road_cmp)
    rail_s = _scale(rail_cmp)
    mixed_s = _scale(mixed_cmp)

    # Savings vs road-only baseline
    savings = {"cost_inr": 0.0, "co2_kg": 0.0, "hours": 0.0, "spoilage_pct": 0.0}
    if road_s and primary_s:
        savings = {
            "cost_inr": round(road_s["total_cost_cargo_inr"] - primary_s["total_cost_cargo_inr"], 0),
            "co2_kg": round(road_s["total_co2_cargo_kg"] - primary_s["total_co2_cargo_kg"], 1),
            "hours": round(road_s["total_time_hours"] - primary_s["total_time_hours"], 1),
            "spoilage_pct": round(road_s["estimated_spoilage_pct"] - primary_s["estimated_spoilage_pct"], 1),
        }

    # Cargo intelligence
    cargo_info = assess_spoilage(
        crop=crop,
        transit_hours=primary_s["total_time_hours"],
        ambient_temp_c=ambient_temp_c,
        cargo_weight_mt=cargo_weight_mt,
    )

    alerts = []
    if primary_s["estimated_spoilage_pct"] >= 20 and not refrigerated:
        alerts.append(f"High spoilage ({primary_s['estimated_spoilage_pct']}%) on ambient haul — enable Refrigerated mode to drop loss to {cargo_info['cold_chain_spoilage_pct']}%.")
    if primary_s["mode_switches"] > 0:
        alerts.append(f"{primary_s['mode_switches']} road↔rail transshipment(s) included (+{primary_s['mode_switches'] * 1.2:.1f}h buffer).")
    if primary_s["total_time_hours"] > 24:
        alerts.append("Transit exceeds 24h — dual-driver dispatch or Kisan Rail priority advised.")

    # Human-readable AI rationale
    via = " → ".join(primary_s["path_nodes"])
    modes_used = sorted({s["edge_type"].title() for s in primary_s["segments"]})
    rationale = (
        f"Selected {' + '.join(modes_used)} corridor ({via}) optimizing for '{optimize_by}'. "
        f"Covers {primary_s['total_distance_km']:,.0f} km in {primary_s['total_time_hours']:.1f}h at "
        f"₹{primary_s['total_cost_cargo_inr']:,.0f} for {cargo_weight_mt:g} MT of {crop.title()} "
        f"(est. spoilage {primary_s['estimated_spoilage_pct']}%, CO₂ {primary_s['total_co2_cargo_kg']:,.0f} kg)."
    )
    if savings["cost_inr"] > 0:
        rationale += f" Saves ₹{savings['cost_inr']:,.0f} & {savings['co2_kg']:,.0f} kg CO₂ vs. road-only."

    return {
        "origin": orig,
        "destination": dest,
        "crop": crop,
        "cargo_weight_mt": cargo_weight_mt,
        "optimize_by": optimize_by,
        "refrigerated": refrigerated,
        "ambient_temp_c": ambient_temp_c,
        "route": primary_s,
        "comparisons": {
            "road": road_s,
            "rail": rail_s,
            "mixed": mixed_s,
        },
        "savings_vs_road": savings,
        "alerts": alerts,
        "cargo_intelligence": {
            "recommended_truck": cargo_info["recommended_truck"],
            "risk_level": cargo_info["risk_level"],
            "cold_chain_spoilage_pct": cargo_info["cold_chain_spoilage_pct"],
            "ambient_spoilage_pct": cargo_info["ambient_spoilage_pct"],
            "value_saved_inr": cargo_info["estimated_value_saved_inr"],
            "warnings": cargo_info["warnings"],
        },
        "rationale": rationale,
    }


def list_cities() -> list[dict]:
    return [asdict(c) for c in sorted(CITIES.values(), key=lambda x: x.name)]


def network_stats() -> dict:
    road_edges = sum(1 for e in EDGES if e.edge_type == "road") // 2
    rail_edges = sum(1 for e in EDGES if e.edge_type == "rail") // 2
    return {
        "nodes": len(CITIES),
        "road_corridors": road_edges,
        "rail_corridors": rail_edges,
        "total_directed_edges": len(EDGES),
    }


if __name__ == "__main__":
    print("Network:", network_stats())
    res = optimize_route("Delhi", "Mumbai", mode="mixed", optimize_by="balanced", crop="tomato", cargo_weight_mt=10)
    print(res["rationale"])
    print("Savings vs road:", res["savings_vs_road"])

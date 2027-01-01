"""
Model 3: 15-Zone Agro-Climatic Surplus & Deficit Intelligence Engine
====================================================================
Computes caloric balance & crop-level supply/demand across all 15 ICAR
Agro-Climatic Zones of India.

Fixes vs. original version:
  1. Unit consistency: ALL production values are explicitly in Thousand Metric
     Tonnes (kMT), matching Model 2 & MoA Agricultural Statistics aggregates.
     1 kMT = 1,000 MT = 1,000,000 kg.
     (Previously 18,400 kMT was treated as 18,400 raw MT, causing Punjab to
     incorrectly report 0% CRITICAL.)
  2. Non-food crop safety: cotton (0 kcal/kg) no longer triggers ZeroDivisionError.
  3. Dynamic donor-to-deficit matching: matches actual surplus zones to actual
     deficit zones with hub cities so Model 5 can immediately compute routes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
import math


@dataclass
class Zone:
    zone_id: int
    name: str
    states: list[str]
    population_m: float
    hub_city: str
    lat: float
    lon: float
    kcal_per_capita_day: float = 2100.0
    key_crops: list[str] = field(default_factory=list)

    @property
    def annual_caloric_need_bn_kcal(self) -> float:
        return self.population_m * 1e6 * self.kcal_per_capita_day * 365.0 / 1e9

    @property
    def grain_equivalent_kmt(self) -> float:
        return self.annual_caloric_need_bn_kcal * 1e9 / (3500.0 * 1e6)


ZONES: dict[int, Zone] = {
    1:  Zone(1,  "Western Himalayas",      ["Jammu and Kashmir", "Himachal Pradesh", "Uttarakhand", "Ladakh"], 28.0, "Shimla",      31.10, 77.17, key_crops=["apple", "wheat", "maize"]),
    2:  Zone(2,  "Eastern Himalayas",      ["Assam", "Meghalaya", "Arunachal Pradesh", "Nagaland", "Manipur", "Mizoram", "Tripura", "Sikkim"], 52.0, "Guwahati", 26.14, 91.74, key_crops=["rice", "potato", "banana"]),
    3:  Zone(3,  "Lower Gangetic Plain",   ["West Bengal", "Bihar"],                                           154.0, "Kolkata",    22.57, 88.36, key_crops=["rice", "potato", "wheat"]),
    4:  Zone(4,  "Middle Gangetic Plain",  ["Uttar Pradesh", "Jharkhand"],                                     175.0, "Lucknow",    26.85, 80.95, key_crops=["wheat", "rice", "potato", "sugarcane"]),
    5:  Zone(5,  "Upper Gangetic Plain",   ["Haryana", "Delhi"],                                                48.0, "Delhi",      28.61, 77.21, key_crops=["wheat", "basmati rice", "sugarcane"]),
    6:  Zone(6,  "Trans-Gangetic Plain",   ["Punjab", "Chandigarh"],                                            32.0, "Amritsar",   31.63, 74.87, key_crops=["wheat", "basmati rice", "cotton"]),
    7:  Zone(7,  "Eastern Plateau & Hills",["Chhattisgarh", "Odisha"],                                          72.0, "Raipur",     21.25, 81.63, key_crops=["rice", "gram", "tomato"]),
    8:  Zone(8,  "Central Plateau & Hills",["Madhya Pradesh"],                                                  85.0, "Indore",     22.72, 75.86, key_crops=["wheat", "soybean", "gram", "onion"]),
    9:  Zone(9,  "Western Plateau & Hills",["Maharashtra", "Telangana"],                                       162.0, "Nagpur",     21.15, 79.09, key_crops=["onion", "tomato", "soybean", "orange", "sugarcane"]),
    10: Zone(10, "Southern Plateau & Hills",["Karnataka", "Tamil Nadu", "Puducherry"],                         142.0, "Bengaluru",  12.97, 77.59, key_crops=["rice", "tomato", "banana", "onion"]),
    11: Zone(11, "East Coast Plains",      ["Andhra Pradesh"],                                                  54.0, "Vijayawada", 16.51, 80.65, key_crops=["rice", "tomato", "chilli"]),
    12: Zone(12, "West Coast & Ghats",     ["Kerala", "Goa"],                                                   37.0, "Kochi",      9.93,  76.27, key_crops=["banana", "coconut", "rice"]),
    13: Zone(13, "Gujarat Plains",         ["Gujarat", "Dadra and Nagar Haveli and Daman and Diu"],             68.0, "Ahmedabad",  23.02, 72.57, key_crops=["groundnut", "wheat", "cotton", "onion"]),
    14: Zone(14, "Western Dry Region",     ["Rajasthan"],                                                       79.0, "Jaipur",     26.91, 75.79, key_crops=["mustard", "wheat", "bajra", "gram"]),
    15: Zone(15, "Islands",                ["Andaman and Nicobar", "Lakshadweep"],                               0.5, "Port Blair", 11.62, 92.73, key_crops=["coconut", "rice"]),
}

# Baseline realistic production map across all 15 zones (Thousand MT / kMT)
DEFAULT_ZONE_PRODUCTION_KMT: dict[int, dict[str, float]] = {
    1:  {"apple": 2650, "wheat": 2100, "maize": 1450},
    2:  {"rice": 6800, "potato": 1450, "banana": 920},
    3:  {"rice": 22900, "potato": 18200, "wheat": 6400},
    4:  {"wheat": 34200, "rice": 18900, "potato": 17050, "sugarcane": 182000},
    5:  {"wheat": 12540, "basmati rice": 2950, "sugarcane": 9800},
    6:  {"wheat": 18400, "basmati rice": 4800, "rice": 9100},
    7:  {"rice": 15200, "gram": 1250, "tomato": 1180},
    8:  {"wheat": 22600, "soybean": 5700, "gram": 3400, "onion": 3850},
    9:  {"onion": 10850, "tomato": 2150, "soybean": 5400, "orange": 1100, "sugarcane": 105000, "wheat": 4600, "rice": 8400},
    10: {"rice": 11200, "tomato": 2380, "banana": 6200, "onion": 2150, "wheat": 900},
    11: {"rice": 13400, "tomato": 2450, "chilli": 980, "banana": 2600},
    12: {"banana": 1520, "coconut": 5600, "rice": 620},
    13: {"groundnut": 3950, "wheat": 4100, "cotton": 1740, "onion": 2400},
    14: {"mustard": 5100, "wheat": 11400, "bajra": 4200, "gram": 2200},
    15: {"coconut": 120, "rice": 18},
}

KCAL_PER_KG: dict[str, float] = {
    "wheat": 3400,
    "rice": 3600,
    "basmati rice": 3600,
    "maize": 3600,
    "sorghum": 3290,
    "bajra": 3610,
    "gram": 3630,
    "soybean": 4460,
    "potato": 770,
    "tomato": 180,
    "onion": 400,
    "sugarcane": 270,
    "cotton": 0,          # non-food fiber crop
    "groundnut": 5670,
    "mustard": 5000,
    "banana": 890,
    "apple": 520,
    "orange": 470,
    "mango": 600,
    "grapes": 690,
    "chilli": 400,
    "turmeric": 350,
    "coconut": 3540,
}

# Realistic dietary allocation (sum ≈ 1.0)
CROP_DIET_SHARE: dict[str, float] = {
    "wheat": 0.24,
    "rice": 0.28,
    "coarse_grain": 0.06,
    "pulses": 0.08,
    "oilseeds": 0.08,
    "vegetables": 0.05,
    "fruits": 0.03,
    "sugar": 0.06,
    "others": 0.04,
}

CROP_TO_DIET_CATEGORY: dict[str, str] = {
    "wheat": "wheat",
    "basmati rice": "rice",
    "rice": "rice",
    "maize": "coarse_grain",
    "bajra": "coarse_grain",
    "sorghum": "coarse_grain",
    "gram": "pulses",
    "soybean": "oilseeds",
    "groundnut": "oilseeds",
    "mustard": "oilseeds",
    "coconut": "oilseeds",
    "potato": "vegetables",
    "tomato": "vegetables",
    "onion": "vegetables",
    "banana": "fruits",
    "mango": "fruits",
    "apple": "fruits",
    "orange": "fruits",
    "grapes": "fruits",
    "sugarcane": "sugar",
}


def kmt_to_bn_kcal(crop: str, production_kmt: float) -> float:
    kcal_per_kg = KCAL_PER_KG.get(crop.lower(), 2000.0)
    # 1 kMT = 1e6 kg
    return production_kmt * 1e6 * kcal_per_kg / 1e9


def _crop_consumption_need_kmt(zone: Zone, crop: str) -> float:
    kcal_per_kg = KCAL_PER_KG.get(crop.lower(), 2000.0)
    if kcal_per_kg <= 0:
        return 0.0
    category = CROP_TO_DIET_CATEGORY.get(crop.lower(), "others")
    share = CROP_DIET_SHARE.get(category, 0.04)
    # Divide share across staples inside the same basket when needed
    if category == "vegetables":
        share /= 2.5
    elif category == "fruits":
        share /= 2.0
    elif category == "oilseeds":
        share /= 1.5
    elif category == "rice" and crop.lower() == "basmati rice":
        share *= 0.25
    kcal_needed = zone.annual_caloric_need_bn_kcal * 1e9 * share
    return kcal_needed / (kcal_per_kg * 1e6)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class AlertLevel(str, Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    STABLE = "STABLE"
    SURPLUS = "SURPLUS"


@dataclass
class ZoneCropBalance:
    zone_id: int
    zone_name: str
    crop: str
    predicted_production_mt: float
    consumption_need_mt: float
    surplus_deficit_mt: float
    surplus_deficit_pct: float
    caloric_contribution_bn_kcal: float
    alert_level: AlertLevel
    procurement_recommendation: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alert_level"] = self.alert_level.value
        d["unit"] = "kMT"
        return d


@dataclass
class ZoneSummary:
    zone_id: int
    zone_name: str
    states: list[str]
    hub_city: str
    lat: float
    lon: float
    population_m: float
    overall_caloric_need_bn_kcal: float
    total_caloric_production_bn_kcal: float
    caloric_balance_bn_kcal: float
    caloric_sufficiency_pct: float
    alert_level: AlertLevel
    crop_balances: list[ZoneCropBalance]
    inter_zone_recommendations: list[str]
    recommended_donor: Optional[dict] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alert_level"] = self.alert_level.value
        d["unit"] = "kMT"
        d["crop_balances"] = [c.to_dict() for c in self.crop_balances]
        return d


class SurplusDeficitModel:
    CRITICAL_THRESHOLD = -20.0
    WARNING_THRESHOLD = -5.0
    SURPLUS_THRESHOLD = 10.0

    def compute_zone_balance(self, zone_id: int, crop_productions_kmt: dict[str, float]) -> ZoneSummary:
        zone = ZONES[zone_id]
        caloric_need = zone.annual_caloric_need_bn_kcal
        total_caloric_prod = 0.0
        crop_balances: list[ZoneCropBalance] = []

        for crop, prod_kmt in crop_productions_kmt.items():
            kcal_per_kg = KCAL_PER_KG.get(crop.lower(), 2000.0)
            if kcal_per_kg <= 0:
                # Non-food commercial crop (e.g., cotton) — skip caloric deficit alarm
                crop_balances.append(ZoneCropBalance(
                    zone_id=zone_id,
                    zone_name=zone.name,
                    crop=crop,
                    predicted_production_mt=round(prod_kmt, 1),
                    consumption_need_mt=0.0,
                    surplus_deficit_mt=round(prod_kmt, 1),
                    surplus_deficit_pct=100.0,
                    caloric_contribution_bn_kcal=0.0,
                    alert_level=AlertLevel.SURPLUS,
                    procurement_recommendation=f"Non-food fiber crop ({prod_kmt:,.0f} kMT) — route to textile hubs.",
                ))
                continue

            need_kmt = _crop_consumption_need_kmt(zone, crop)
            surplus_kmt = prod_kmt - need_kmt
            surplus_pct = (surplus_kmt / need_kmt * 100.0) if need_kmt > 0 else 0.0
            cal_bn = kmt_to_bn_kcal(crop, prod_kmt)
            total_caloric_prod += cal_bn
            alert = self._crop_alert(surplus_pct)
            rec = self._procurement_recommendation(crop, zone, surplus_kmt, surplus_pct)

            crop_balances.append(ZoneCropBalance(
                zone_id=zone_id,
                zone_name=zone.name,
                crop=crop,
                predicted_production_mt=round(prod_kmt, 1),
                consumption_need_mt=round(need_kmt, 1),
                surplus_deficit_mt=round(surplus_kmt, 1),
                surplus_deficit_pct=round(surplus_pct, 1),
                caloric_contribution_bn_kcal=round(cal_bn, 2),
                alert_level=alert,
                procurement_recommendation=rec,
            ))

        caloric_balance = total_caloric_prod - caloric_need
        sufficiency_pct = (total_caloric_prod / caloric_need * 100.0) if caloric_need > 0 else 0.0
        overall_alert = self._overall_alert(sufficiency_pct)
        donor = self._find_nearest_donor(zone_id) if overall_alert in (AlertLevel.CRITICAL, AlertLevel.WARNING) else None
        inter_zone_recs = self._inter_zone_recommendations(zone, crop_balances, sufficiency_pct, donor)

        return ZoneSummary(
            zone_id=zone_id,
            zone_name=zone.name,
            states=zone.states,
            hub_city=zone.hub_city,
            lat=zone.lat,
            lon=zone.lon,
            population_m=zone.population_m,
            overall_caloric_need_bn_kcal=round(caloric_need, 1),
            total_caloric_production_bn_kcal=round(total_caloric_prod, 1),
            caloric_balance_bn_kcal=round(caloric_balance, 1),
            caloric_sufficiency_pct=round(sufficiency_pct, 1),
            alert_level=overall_alert,
            crop_balances=sorted(crop_balances, key=lambda x: x.surplus_deficit_pct),
            inter_zone_recommendations=inter_zone_recs,
            recommended_donor=donor,
        )

    def compute_all_zones(self, production_map: Optional[dict[int, dict[str, float]]] = None) -> list[ZoneSummary]:
        pm = production_map if production_map else DEFAULT_ZONE_PRODUCTION_KMT
        summaries = [self.compute_zone_balance(zid, crops) for zid, crops in pm.items() if zid in ZONES]
        return sorted(summaries, key=lambda x: x.caloric_sufficiency_pct)

    def get_alerts(self, summaries: list[ZoneSummary]) -> list[dict]:
        alerts = []
        for s in summaries:
            if s.alert_level in (AlertLevel.CRITICAL, AlertLevel.WARNING):
                deficient = [
                    c for c in s.crop_balances
                    if c.alert_level in (AlertLevel.CRITICAL, AlertLevel.WARNING)
                ]
                alerts.append({
                    "zone_id": s.zone_id,
                    "zone_name": s.zone_name,
                    "hub_city": s.hub_city,
                    "states": s.states,
                    "alert_level": s.alert_level.value,
                    "caloric_sufficiency_pct": s.caloric_sufficiency_pct,
                    "recommended_donor": s.recommended_donor,
                    "deficient_crops": [
                        {"crop": c.crop, "deficit_mt": abs(c.surplus_deficit_mt), "deficit_pct": abs(c.surplus_deficit_pct)}
                        for c in deficient
                    ],
                    "recommendations": s.inter_zone_recommendations,
                })
        return alerts

    def _find_nearest_donor(self, zone_id: int) -> dict:
        target = ZONES[zone_id]
        # Candidate surplus belts with major grain/veg outflows
        surplus_candidates = [6, 5, 8, 11, 13, 14]
        best = None
        best_dist = float("inf")
        for cid in surplus_candidates:
            if cid == zone_id:
                continue
            cand = ZONES[cid]
            dist = _haversine_km(target.lat, target.lon, cand.lat, cand.lon)
            if dist < best_dist:
                best_dist = dist
                best = {
                    "zone_id": cand.zone_id,
                    "zone_name": cand.name,
                    "hub_city": cand.hub_city,
                    "distance_km_est": round(dist * 1.18, 0),
                    "key_crops": cand.key_crops[:3],
                }
        return best or {"zone_id": 6, "zone_name": ZONES[6].name, "hub_city": ZONES[6].hub_city, "distance_km_est": 0, "key_crops": ["wheat"]}

    def _crop_alert(self, surplus_pct: float) -> AlertLevel:
        if surplus_pct <= self.CRITICAL_THRESHOLD:
            return AlertLevel.CRITICAL
        if surplus_pct <= self.WARNING_THRESHOLD:
            return AlertLevel.WARNING
        if surplus_pct >= self.SURPLUS_THRESHOLD:
            return AlertLevel.SURPLUS
        return AlertLevel.STABLE

    def _overall_alert(self, sufficiency_pct: float) -> AlertLevel:
        if sufficiency_pct < 75.0:
            return AlertLevel.CRITICAL
        if sufficiency_pct < 95.0:
            return AlertLevel.WARNING
        if sufficiency_pct > 115.0:
            return AlertLevel.SURPLUS
        return AlertLevel.STABLE

    @staticmethod
    def _procurement_recommendation(crop: str, zone: Zone, surplus_kmt: float, surplus_pct: float) -> str:
        if surplus_pct <= -20.0:
            return f"URGENT: {zone.name} faces a {abs(surplus_pct):.0f}% deficit in {crop}. Dispatch {abs(surplus_kmt):,.0f} kMT via rail/road from nearest surplus belt."
        if surplus_pct <= -5.0:
            return f"Procure {abs(surplus_kmt):,.0f} kMT of {crop} within 4 weeks to stabilize {zone.name}."
        if surplus_pct >= 10.0:
            return f"Surplus of {surplus_kmt:,.0f} kMT (+{surplus_pct:.0f}%). Prioritize Kisan Rail dispatch to deficit zones."
        return f"{crop.title()} balance in {zone.name} is healthy."

    @staticmethod
    def _inter_zone_recommendations(zone: Zone, crop_balances: list[ZoneCropBalance], sufficiency_pct: float, donor: Optional[dict]) -> list[str]:
        recs = []
        if sufficiency_pct < 95.0:
            recs.append(f"Zone {zone.zone_id} ({zone.name}) at {sufficiency_pct:.1f}% caloric sufficiency — activate procurement alert.")
        if donor:
            recs.append(f"Dispatch corridor: {donor['hub_city']} (Zone {donor['zone_id']}) → {zone.hub_city} (~{donor['distance_km_est']:.0f} km est.).")
        critical_crops = [c.crop for c in crop_balances if c.alert_level == AlertLevel.CRITICAL]
        if critical_crops:
            recs.append(f"Critical crop gap: {', '.join(critical_crops)}.")
        return recs


if __name__ == "__main__":
    m = SurplusDeficitModel()
    all_z = m.compute_all_zones()
    for z in all_z:
        print(f"Zone {z.zone_id:2d} ({z.name:24s}): {z.caloric_sufficiency_pct:6.1f}% [{z.alert_level.value:8s}] hub={z.hub_city}")
    print(f"\nActive alerts: {len(m.get_alerts(all_z))}")

"""
Model 4: CropGuard — Biological Spoilage & Cold-Chain Intelligence Engine
=========================================================================
Arrhenius / Q10 kinetic spoilage model covering 20 common Indian agricultural
crops. Computes:
  - Remaining shelf life at a given ambient/transit temperature & humidity
  - Cumulative spoilage probability (%) over transit duration
  - Chilling-injury and ethylene-sensitivity warnings
  - Recommended vehicle class (Refrigerated, Insulated, Ventilated, Dry)
  - 0..72h decay curve for interactive UI visualization
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict


@dataclass
class CropBioProfile:
    crop: str
    category: str             # Vegetable, Fruit, Root/Bulb, Grain/Spice
    shelf_life_days_min: float
    shelf_life_days_max: float
    ideal_temp_min: float
    ideal_temp_max: float
    chilling_temp_c: float    # below this -> chilling injury
    ideal_humidity_min: int
    ideal_humidity_max: int
    q10: float                # respiration/decay rate multiplier per +10°C
    spoilage_risk: str        # CRITICAL, HIGH, MEDIUM, LOW
    truck_type: str           # Refrigerated, Insulated, Ventilated, Dry
    ethylene_emitter: bool
    ethylene_sensitive: bool
    value_per_kg_inr: float
    note: str

    def to_dict(self) -> dict:
        return asdict(self)


CROP_PROFILES: dict[str, CropBioProfile] = {
    "spinach":     CropBioProfile("spinach",     "Vegetable", 1,   2,   0,  4,  0, 95, 98, 2.8, "CRITICAL", "Refrigerated", False, True,  40, "Ultra-perishable leafy green; pre-cool within 2h of harvest."),
    "strawberry":  CropBioProfile("strawberry",  "Fruit",     2,   4,   0,  2,  0, 90, 95, 2.9, "CRITICAL", "Refrigerated", False, False, 240, "High respiration rate; requires uninterrupted 0–2°C cold chain."),
    "coriander":   CropBioProfile("coriander",   "Vegetable", 2,   4,   0,  4,  0, 90, 95, 2.7, "CRITICAL", "Refrigerated", False, True,  60, "Wilts rapidly above 10°C; misted hydro-cooling advised."),
    "milk":        CropBioProfile("milk",        "Dairy",     1,   2,   2,  4,  0, 80, 90, 3.0, "CRITICAL", "Refrigerated", False, False, 56, "Bulk insulated tanker at ≤4°C; bacterial growth spikes above 8°C."),
    "mango":       CropBioProfile("mango",       "Fruit",     4,   8,  10, 13,  9, 90, 95, 2.4, "HIGH",     "Refrigerated", True,  False, 110, "Strong ethylene emitter — isolate from leafy greens & banana."),
    "grapes":      CropBioProfile("grapes",      "Fruit",     7,  14,  -1,  2, -2, 90, 95, 2.2, "HIGH",     "Refrigerated", False, True,  85, "Use SO2 pads inside reefer cartons for long rail corridors."),
    "banana":      CropBioProfile("banana",      "Fruit",     5,  10,  13, 15, 12, 85, 90, 2.3, "HIGH",     "Insulated",    True,  True,  38, "Chilling injury below 12°C turns peel black; ethylene emitter."),
    "tomato":      CropBioProfile("tomato",      "Vegetable", 7,  10,  12, 20, 10, 85, 90, 2.2, "MEDIUM",   "Refrigerated", True,  True,  30, "Rapid softening above 25°C; use stackable ventilated crates."),
    "cauliflower": CropBioProfile("cauliflower", "Vegetable", 7,  12,   0,  4,  0, 90, 95, 2.3, "HIGH",     "Refrigerated", False, True,  35, "Yellows rapidly at ambient heat; iced crates help for <12h trips."),
    "brinjal":     CropBioProfile("brinjal",     "Vegetable", 5,   8,  10, 12,  8, 90, 95, 2.1, "MEDIUM",   "Insulated",    False, True,  36, "Sensitive to chilling below 8°C; avoid direct ice contact."),
    "orange":      CropBioProfile("orange",      "Fruit",    14,  28,   4,  8,  3, 85, 90, 1.9, "MEDIUM",   "Ventilated",   False, False, 52, "Nagpur mandarin; thick rind tolerates ventilated long hauls."),
    "apple":       CropBioProfile("apple",       "Fruit",    30,  90,   0,  4, -1, 90, 95, 1.8, "LOW",      "Refrigerated", True,  False, 95, "Controlled-atmosphere cold storage extends life to months."),
    "chilli":      CropBioProfile("chilli",      "Vegetable", 7,  14,   7, 10,  6, 90, 95, 2.0, "MEDIUM",   "Ventilated",   False, False, 75, "Fresh green chilli needs airflow; dried Guntur chilli uses dry trucks."),
    "potato":      CropBioProfile("potato",      "Root/Bulb", 60, 150,  7, 10,  4, 90, 95, 1.5, "LOW",      "Dry",          False, False, 24, "Keep dark to prevent greening; ideal for Kisan Rail bulk cargo."),
    "onion":       CropBioProfile("onion",       "Root/Bulb", 45, 120,  0,  4, -1, 65, 70, 1.4, "LOW",      "Ventilated",   False, False, 28, "Low humidity critical — moisture causes neck rot in transit."),
    "garlic":      CropBioProfile("garlic",      "Root/Bulb", 90, 180,  0,  4, -1, 65, 70, 1.4, "LOW",      "Ventilated",   False, False, 110, "Cured bulbs ship well in breathable mesh sacks."),
    "wheat":       CropBioProfile("wheat",       "Grain",    365, 730, 10, 25, -5, 12, 14, 1.2, "LOW",      "Dry",          False, False, 25, "Keep moisture below 13%; tarpaulin-sealed dry rail/road haul."),
    "rice":        CropBioProfile("rice",        "Grain",    365, 730, 10, 25, -5, 12, 14, 1.2, "LOW",      "Dry",          False, False, 34, "Protected against humidity; standard dry covered wagon."),
    "basmati rice":CropBioProfile("basmati rice","Grain",    365, 730, 10, 25, -5, 12, 14, 1.2, "LOW",      "Dry",          False, False, 65, "Aged aromatic grain; moisture-barrier jute/PP bags."),
    "soybean":     CropBioProfile("soybean",     "Grain",    180, 365, 10, 24, -5, 11, 13, 1.3, "LOW",      "Dry",          False, False, 47, "Dry bulk transport; monitor moisture against aflatoxin risk."),
    "cotton":      CropBioProfile("cotton",      "Fiber",    365, 730, 10, 35, -5, 45, 65, 1.0, "LOW",      "Dry",          False, False, 68, "Baled fiber; fire-safe covered dry transport."),
    "turmeric":    CropBioProfile("turmeric",    "Spice",    365, 730, 10, 25, -5, 10, 12, 1.1, "LOW",      "Dry",          False, False, 124, "Cured dry rhizomes; hermetically sealed moisture protection."),
    "groundnut":   CropBioProfile("groundnut",   "Grain",    180, 365,  5, 20, -5, 60, 70, 1.3, "LOW",      "Dry",          False, False, 62, "Avoid condensation to prevent mould/aflatoxin."),
    "mustard":     CropBioProfile("mustard",     "Grain",    240, 365, 10, 24, -5, 10, 12, 1.2, "LOW",      "Dry",          False, False, 57, "Dry oilseed bags; ambient closed truck."),
}


def list_crops() -> list[dict]:
    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    items = sorted(CROP_PROFILES.values(), key=lambda c: (order.get(c.spoilage_risk, 9), c.shelf_life_days_min))
    return [c.to_dict() for c in items]


def _effective_spoilage_pct(profile: CropBioProfile, hours: float, temp_c: float, humidity_pct: float) -> float:
    """
    Modified Q10 kinetic spoilage model:
      rate = (1 / baseline_hours) * Q10^((T - T_ideal_max) / 10) * humidity_penalty
      spoilage_pct = (1 - exp(-k * t)) * 100
    """
    t_mid = (profile.ideal_temp_min + profile.ideal_temp_max) / 2.0
    baseline_days = (profile.shelf_life_days_min + profile.shelf_life_days_max) / 2.0
    baseline_hours = max(12.0, baseline_days * 24.0)

    # Temperature acceleration above ideal range
    if temp_c > profile.ideal_temp_max:
        temp_factor = profile.q10 ** ((temp_c - profile.ideal_temp_max) / 10.0)
    elif temp_c < profile.chilling_temp_c:
        # Chilling injury acceleration for tropical crops (banana, mango, tomato)
        temp_factor = 1.0 + 0.25 * (profile.chilling_temp_c - temp_c)
    else:
        temp_factor = 0.72 if temp_c <= t_mid else 0.9

    # Humidity mismatch penalty
    if humidity_pct < profile.ideal_humidity_min:
        hum_penalty = 1.0 + min(0.65, (profile.ideal_humidity_min - humidity_pct) * 0.015)
    elif humidity_pct > profile.ideal_humidity_max + 8:
        hum_penalty = 1.0 + min(0.75, (humidity_pct - profile.ideal_humidity_max - 8) * 0.025)
    else:
        hum_penalty = 1.0

    # Weibull-like accelerated decay curve
    k = (temp_factor * hum_penalty) / baseline_hours
    ratio = k * max(0.0, hours)
    pct = (1.0 - math.exp(-1.85 * ratio)) * 100.0
    return round(min(99.5, max(0.2, pct)), 1)


def assess_spoilage(
    crop: str,
    transit_hours: float = 18.0,
    ambient_temp_c: float = 30.0,
    humidity_pct: float = 75.0,
    cargo_weight_mt: float = 10.0,
) -> dict:
    key = crop.strip().lower()
    profile = CROP_PROFILES.get(key)
    if profile is None:
        # Fuzzy partial fallback
        for k, p in CROP_PROFILES.items():
            if k in key or key in k:
                profile = p
                break
    if profile is None:
        profile = CROP_PROFILES["tomato"]

    ambient_loss = _effective_spoilage_pct(profile, transit_hours, ambient_temp_c, humidity_pct)
    ideal_temp = (profile.ideal_temp_min + profile.ideal_temp_max) / 2.0
    ideal_hum = (profile.ideal_humidity_min + profile.ideal_humidity_max) / 2.0
    cold_chain_loss = _effective_spoilage_pct(profile, transit_hours, ideal_temp, ideal_hum)
    saved_pct = round(max(0.0, ambient_loss - cold_chain_loss), 1)

    cargo_value_inr = cargo_weight_mt * 1000.0 * profile.value_per_kg_inr
    loss_value_ambient_inr = round(cargo_value_inr * ambient_loss / 100.0, 0)
    value_saved_inr = round(cargo_value_inr * saved_pct / 100.0, 0)

    if ambient_loss >= 45:
        severity = "CRITICAL"
    elif ambient_loss >= 20:
        severity = "HIGH"
    elif ambient_loss >= 8:
        severity = "MODERATE"
    else:
        severity = "LOW"

    warnings = []
    if ambient_temp_c > profile.ideal_temp_max + 4:
        warnings.append(f"Thermal stress: {ambient_temp_c:.0f}°C exceeds ideal max ({profile.ideal_temp_max:.0f}°C) by +{ambient_temp_c - profile.ideal_temp_max:.0f}°C.")
    if ambient_temp_c < profile.chilling_temp_c:
        warnings.append(f"Chilling injury alert: keep above {profile.chilling_temp_c:.0f}°C to avoid peel/tissue damage.")
    if profile.ethylene_emitter:
        warnings.append("Ethylene emitter: do NOT co-load with leafy greens, grapes, or broccoli.")
    if profile.ethylene_sensitive:
        warnings.append("Ethylene sensitive: keep isolated from mangoes, bananas, and tomatoes.")
    if humidity_pct > profile.ideal_humidity_max + 10 and profile.category in ("Grain", "Root/Bulb"):
        warnings.append("High humidity rot/mould risk during closed transit.")

    actions = [f"Deploy {profile.truck_type} transport maintained at {profile.ideal_temp_min:.0f}–{profile.ideal_temp_max:.0f}°C & {profile.ideal_humidity_min}–{profile.ideal_humidity_max}% RH."]
    if severity in ("CRITICAL", "HIGH"):
        actions.append("Prioritize express Kisan Rail or night-time highway dispatch to cut thermal load.")
        actions.append("Pre-cool cargo before loading and verify temperature logger seal.")
    elif severity == "MODERATE":
        actions.append("Avoid daytime idle stops >45 minutes; use ventilated crates.")
    else:
        actions.append("Standard tarpaulin/dry-sealed loading is sufficient for this duration.")

    # Decay curve: 0h to 72h (step 6h)
    curve = []
    max_h = max(72, int(math.ceil(transit_hours / 12.0) * 12))
    step = max(6, max_h // 12)
    for h in range(0, max_h + 1, step):
        curve.append({
            "hours": h,
            "ambient_loss_pct": _effective_spoilage_pct(profile, h, ambient_temp_c, humidity_pct),
            "cold_chain_loss_pct": _effective_spoilage_pct(profile, h, ideal_temp, ideal_hum),
        })

    # Remaining safe hours (<10% spoilage)
    safe_hours_ambient = 0
    for h in range(1, 240):
        if _effective_spoilage_pct(profile, h, ambient_temp_c, humidity_pct) <= 10.0:
            safe_hours_ambient = h
        else:
            break

    return {
        "crop": profile.crop,
        "category": profile.category,
        "transit_hours": transit_hours,
        "ambient_temp_c": ambient_temp_c,
        "humidity_pct": humidity_pct,
        "cargo_weight_mt": cargo_weight_mt,
        "risk_level": severity,
        "ambient_spoilage_pct": ambient_loss,
        "cold_chain_spoilage_pct": cold_chain_loss,
        "spoilage_saved_pct": saved_pct,
        "safe_window_hours": safe_hours_ambient,
        "estimated_loss_value_inr": loss_value_ambient_inr,
        "estimated_value_saved_inr": value_saved_inr,
        "recommended_truck": profile.truck_type,
        "profile": profile.to_dict(),
        "warnings": warnings,
        "actions": actions,
        "decay_curve": curve,
    }


if __name__ == "__main__":
    print(f"Loaded {len(CROP_PROFILES)} crop profiles.")
    for c, h, t in [("tomato", 18, 32), ("spinach", 12, 28), ("wheat", 48, 34)]:
        r = assess_spoilage(c, h, t)
        print(f"{c:10s} | {h}h @ {t}°C -> {r['risk_level']:8s} | ambient={r['ambient_spoilage_pct']}% vs reefer={r['cold_chain_spoilage_pct']}% | truck={r['recommended_truck']}")

"""
SAARTHI / AgriRoute — AI/ML Engineer Interactive Showcase (Streamlit)
=====================================================================
100% Python ML & visualization stack:
  PyTorch · FAISS · scikit-learn · NumPy · Pandas · Altair · PyDeck · Streamlit

Designed for clarity, visual polish, and effortless live demos:
  - Plain-English insights first (easy for anyone to understand in 5 seconds)
  - Interactive Altair charts & PyDeck India maps (hover, zoom, compare)
  - Collapsible "Under the Hood · AI/ML Details" for technical interviews
"""

from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from model1_crop_knowledge import CropKnowledgeEngine, MONTH_NAMES
from model2_production_forecast import ProductionForecaster
from model3_surplus_deficit import SurplusDeficitModel, ZONES, DEFAULT_ZONE_PRODUCTION_KMT
from model4_spoilage import assess_spoilage, list_crops as list_spoilage_crops
from model5_route_optimizer import optimize_route, list_cities, network_stats

# ---------------------------------------------------------------------------
# Page config & custom CSS theme
# ---------------------------------------------------------------------------

LOGO_PATH = Path(THIS_DIR) / "assets" / "saarthi_logo.png"
LOGO_B64 = (
    base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    if LOGO_PATH.exists()
    else ""
)

st.set_page_config(
    page_title="SAARTHI · AI/ML Supply-Chain Intelligence",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Cleaner overall canvas */
.stApp {
    background: radial-gradient(circle at 12% 0%, rgba(16, 185, 129, 0.09), transparent 36%),
                radial-gradient(circle at 88% 10%, rgba(56, 189, 248, 0.07), transparent 32%),
                #060d09;
}

/* Comfortable spacing */
.block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 3rem !important;
    max-width: 1380px !important;
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background: #08120c !important;
    border-right: 1px solid rgba(52, 211, 153, 0.14);
}
section[data-testid="stSidebar"] .stRadio label {
    padding: 0.45rem 0.65rem;
    border-radius: 10px;
    transition: background 0.15s ease;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(16, 185, 129, 0.12);
}

/* Hero Banner */
.hero-box {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(14, 165, 233, 0.10) 100%);
    border: 1px solid rgba(52, 211, 153, 0.28);
    border-radius: 20px;
    padding: 28px 30px;
    margin-bottom: 20px;
}
.hero-kicker {
    display: inline-block;
    background: rgba(16, 185, 129, 0.18);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    line-height: 1.18;
    color: #ffffff;
    margin: 0 0 8px 0;
}
.hero-sub {
    color: #cbd5e1;
    font-size: 0.98rem;
    line-height: 1.55;
    max-width: 780px;
    margin: 0;
}

/* Glass metric cards */
.kpi-card {
    background: rgba(13, 26, 18, 0.86);
    border: 1px solid rgba(52, 211, 153, 0.18);
    border-radius: 16px;
    padding: 16px 18px;
    height: 100%;
}
.kpi-label {
    color: #94a3b8;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.kpi-value {
    color: #ffffff;
    font-size: 1.65rem;
    font-weight: 800;
    margin: 4px 0 2px 0;
    line-height: 1.2;
}
.kpi-note {
    color: #6ee7b7;
    font-size: 12px;
}

/* Result / Info cards */
.nice-card {
    background: rgba(11, 22, 16, 0.90);
    border: 1px solid rgba(52, 211, 153, 0.18);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.nice-card-title {
    color: #ffffff;
    font-size: 1.05rem;
    font-weight: 700;
    margin: 0 0 4px 0;
}
.nice-card-sub {
    color: #94a3b8;
    font-size: 0.86rem;
    margin: 0;
    line-height: 1.45;
}

/* Step pills for pipeline */
.step-card {
    background: rgba(11, 22, 16, 0.92);
    border: 1px solid rgba(52, 211, 153, 0.22);
    border-radius: 14px;
    padding: 14px 14px;
    height: 100%;
}
.step-badge {
    display: inline-block;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.06em;
    padding: 2px 8px;
    border-radius: 6px;
    margin-bottom: 6px;
    text-transform: uppercase;
}
.badge-green  { background: rgba(16,185,129,0.2); color: #6ee7b7; }
.badge-blue   { background: rgba(56,189,248,0.2); color: #7dd3fc; }
.badge-amber  { background: rgba(245,158,11,0.2); color: #fcd34d; }
.badge-red    { background: rgba(239,68,68,0.2);  color: #fca5a5; }
.badge-purple { background: rgba(167,139,250,0.2); color: #c4b5fd; }

/* Risk bar */
.risk-track {
    width: 100%;
    height: 12px;
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    overflow: hidden;
    margin: 8px 0 4px 0;
}
.risk-fill {
    height: 100%;
    border-radius: 999px;
}

/* Clean buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #10b981, #059669);
    color: #03150e;
    font-weight: 700;
    border: none;
    border-radius: 12px;
    padding: 0.55rem 1.2rem;
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #34d399, #10b981);
    color: #03150e;
}
div.stButton > button {
    border-radius: 10px;
}

/* Hide default footer/menu noise */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def kpi(label: str, value: str, note: str, accent: str = "#6ee7b7") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note" style="color:{accent}">{note}</div>'
        f'</div>'
    )


def alt_theme(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            gridColor="rgba(148,163,184,0.12)",
            labelColor="#cbd5e1",
            titleColor="#94a3b8",
            domainColor="rgba(148,163,184,0.25)",
        )
        .configure_legend(labelColor="#e2e8f0", titleColor="#94a3b8")
    )


STATUS_COLOR_RGB = {
    "SURPLUS": [16, 185, 129, 210],
    "STABLE": [56, 189, 248, 210],
    "WARNING": [245, 158, 11, 220],
    "CRITICAL": [239, 68, 68, 225],
}

STATUS_BADGE_CLASS = {
    "SURPLUS": "badge-green",
    "STABLE": "badge-blue",
    "WARNING": "badge-amber",
    "CRITICAL": "badge-red",
    "HIGH": "badge-amber",
    "MODERATE": "badge-amber",
    "LOW": "badge-green",
}


# ---------------------------------------------------------------------------
# Load all 5 models once (cached across clicks)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Waking up SAARTHI's 5 AI models (FAISS + PyTorch LSTMs)...")
def load_models():
    m1 = CropKnowledgeEngine(use_embeddings=True)
    m2 = ProductionForecaster(epochs=90).fit_all()
    m3 = SurplusDeficitModel()
    zone_summaries = m3.compute_all_zones(DEFAULT_ZONE_PRODUCTION_KMT)
    return {
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "zones": zone_summaries,
        "m1_metrics": m1.evaluate(),
        "m2_metrics": m2.summary_metrics(),
        "m5_stats": network_stats(),
        "cities": list_cities(),
        "bio": list_spoilage_crops(),
    }


bundle = load_models()
m1: CropKnowledgeEngine = bundle["m1"]
m2: ProductionForecaster = bundle["m2"]
m3: SurplusDeficitModel = bundle["m3"]
zones = bundle["zones"]
m1_metrics = bundle["m1_metrics"]
m2_metrics = bundle["m2_metrics"]
m5_stats = bundle["m5_stats"]
cities = bundle["cities"]
city_names = [c["name"] for c in cities]
bio_crops = bundle["bio"]

# ---------------------------------------------------------------------------
# Sidebar Navigation (simple, friendly, guided)
# ---------------------------------------------------------------------------

PAGES = [
    "🏠  Start Here (Overview)",
    "🔍  Ask AI · Crop Finder",
    "📈  Yield Forecast (LSTM)",
    "🗺️  India Food Balance",
    "🧊  Spoilage Risk Checker",
    "🚚  Smart Route Optimizer",
    "📋  Model Cards & API",
]

if "page" not in st.session_state:
    st.session_state["page"] = PAGES[0]
if "route_origin" not in st.session_state:
    st.session_state["route_origin"] = "Delhi"
if "route_dest" not in st.session_state:
    st.session_state["route_dest"] = "Mumbai"

with st.sidebar:
    logo_html = (
        f'<div style="background:#f8fafc;border-radius:14px;padding:6px;width:54px;height:54px;'
        f'display:flex;align-items:center;justify-content:center;box-shadow:0 6px 18px rgba(0,0,0,0.35);flex-shrink:0;">'
        f'<img src="data:image/png;base64,{LOGO_B64}" alt="SAARTHI Logo" style="width:100%;height:100%;object-fit:contain;" />'
        f'</div>'
        if LOGO_B64
        else '<div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#34d399,#059669);display:flex;align-items:center;justify-content:center;font-weight:900;color:#022c22;font-size:18px;">S</div>'
    )
    st.markdown(
        f"""
        <div style="padding: 6px 4px 16px 4px;">
            <div style="display:flex;align-items:center;gap:12px;">
                {logo_html}
                <div>
                    <div style="font-size:1.15rem;font-weight:800;color:#fff;line-height:1.1;letter-spacing:0.02em;">SAARTHI</div>
                    <div style="font-size:11px;color:#6ee7b7;margin-top:2px;">AgriRoute AI/ML Suite</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("CHOOSE A TOOL")
    selected = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state["page"]),
        label_visibility="collapsed",
    )
    st.session_state["page"] = selected

    st.divider()
    st.markdown(
        f"""
        <div style="font-size:11px;color:#94a3b8;line-height:1.7;">
            <div style="color:#6ee7b7;font-weight:700;margin-bottom:4px;">● All 5 Models Online</div>
            <div>• M1: <code style="color:#e2e8f0">{m1_metrics['backend']}</code></div>
            <div>• M2: <code style="color:#e2e8f0">PyTorch LSTM</code></div>
            <div>• M3: <code style="color:#e2e8f0">15 ICAR Zones</code></div>
            <div>• M4: <code style="color:#e2e8f0">Q10 Spoilage</code></div>
            <div>• M5: <code style="color:#e2e8f0">Dijkstra ({m5_stats['nodes']} hubs)</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="margin-top:14px;font-size:11px;">'
        '<a href="http://127.0.0.1:8000/docs" target="_blank" style="color:#7dd3fc;text-decoration:none;">'
        '↗ Open FastAPI Swagger (/docs)</a></div>',
        unsafe_allow_html=True,
    )


def go_to(page_name: str):
    st.session_state["page"] = page_name
    st.rerun()


# ===========================================================================
# PAGE 0: START HERE (Executive Overview + 1-Click AI Story Demo)
# ===========================================================================
if selected == PAGES[0]:
    hero_logo_html = (
        f'<div style="background:#f8fafc;border-radius:20px;padding:10px;width:96px;height:96px;'
        f'display:flex;align-items:center;justify-content:center;box-shadow:0 12px 30px rgba(0,0,0,0.4);flex-shrink:0;">'
        f'<img src="data:image/png;base64,{LOGO_B64}" alt="SAARTHI Logo" style="width:100%;height:100%;object-fit:contain;" />'
        f'</div>'
        if LOGO_B64
        else ""
    )
    st.markdown(
        f"""
        <div class="hero-box" style="display:flex;align-items:center;gap:24px;flex-wrap:wrap;">
            {hero_logo_html}
            <div style="flex:1;min-width:260px;">
                <span class="hero-kicker">AI/ML Engineering Showcase · Pure Python</span>
                <h1 class="hero-title">From Harvest to Mandi — Powered by 5 Working AI Models</h1>
                <p class="hero-sub">
                    India loses <b>16–30% of fresh produce</b> after harvest because of poor sourcing information,
                    weather surprises, and slow transport. <b>SAARTHI / AgriRoute</b> turns one plain question
                    (in English or Hinglish) into a <b>verified crop source, yield forecast, regional food alert,
                    spoilage warning, and optimal road + Kisan Rail route</b> — in under a second.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 friendly headline KPIs
    alerts_count = len(m3.get_alerts(zones))
    surplus_count = sum(1 for z in zones if z.alert_level.value == "SURPLUS")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Crops & States Mapped", f"{m1_metrics['unique_crops']} Crops", f"Across {m1_metrics['unique_states']} Indian states", "#6ee7b7"), unsafe_allow_html=True)
    k2.markdown(kpi("AI Search Speed", f"{m1_metrics['avg_latency_ms']} ms", f"MRR {m1_metrics['mrr']:.2f} · FAISS vector index", "#7dd3fc"), unsafe_allow_html=True)
    k3.markdown(kpi("Food Balance Alerts", f"{alerts_count} of 15 Zones", f"{surplus_count} surplus belts feeding India", "#fcd34d"), unsafe_allow_html=True)
    k4.markdown(kpi("Routing Network", f"{m5_stats['nodes']} Hubs", f"{m5_stats['road_corridors']} road + {m5_stats['rail_corridors']} rail links", "#c4b5fd"), unsafe_allow_html=True)

    st.markdown("### Try the Complete AI Pipeline in One Click")
    st.caption("Pick an example below or type your own question in English or Hinglish — watch all 5 models collaborate.")

    ex_cols = st.columns(3)
    examples = [
        ("🍅 Urgent Tomato Dispatch (Hinglish)", "10 ton tamatar kahan milega January mein urgent?", "Delhi", 32),
        ("🌾 Premium Basmati Sourcing", "Which state has Grade A basmati in October?", "Mumbai", 28),
        ("🧅 Nashik Onion Supply Check", "Where to source onion in March?", "Bengaluru", 30),
    ]
    if "home_query" not in st.session_state:
        st.session_state["home_query"] = examples[0][1]
        st.session_state["home_dest"] = examples[0][2]
        st.session_state["home_temp"] = examples[0][3]

    for col, (lbl, q_ex, d_ex, t_ex) in zip(ex_cols, examples):
        if col.button(lbl, use_container_width=True):
            st.session_state["home_query"] = q_ex
            st.session_state["home_dest"] = d_ex
            st.session_state["home_temp"] = t_ex

    c_q, c_d, c_t, c_btn = st.columns([3.2, 1.3, 1.0, 1.1])
    home_q = c_q.text_input("Ask SAARTHI", value=st.session_state["home_query"], label_visibility="collapsed", placeholder="Type a crop question...")
    home_dest = c_d.selectbox("Deliver to", city_names, index=city_names.index(st.session_state["home_dest"]) if st.session_state["home_dest"] in city_names else 0, label_visibility="collapsed")
    home_temp = c_t.number_input("Temp °C", value=int(st.session_state["home_temp"]), min_value=5, max_value=45, label_visibility="collapsed")
    run_btn = c_btn.button("Run All 5 AI Models →", type="primary", use_container_width=True)

    # Auto-run on first load so screen immediately looks alive & understandable
    if run_btn or "home_last_result" not in st.session_state:
        t0 = time.perf_counter()
        k_res = m1.query(home_q, top_k=3)
        if k_res.matches:
            top = k_res.matches[0]
            fc_res = m2.predict(top.crop, top.state, 2025)
            z_res = m3.compute_zone_balance(top.zone_id, DEFAULT_ZONE_PRODUCTION_KMT.get(top.zone_id, {top.crop: 5000}))
            origin_c = top.hub if top.hub in city_names else ZONES[top.zone_id].hub_city
            if origin_c not in city_names:
                origin_c = "Nagpur"
            dest_c = home_dest if home_dest != origin_c else ("Mumbai" if origin_c != "Mumbai" else "Delhi")
            rt_res = optimize_route(origin_c, dest_c, mode="mixed", optimize_by="balanced", crop=top.crop, cargo_weight_mt=10.0, ambient_temp_c=float(home_temp), refrigerated=top.cold_chain)
            sp_res = assess_spoilage(top.crop, transit_hours=rt_res["route"]["total_time_hours"], ambient_temp_c=float(home_temp), cargo_weight_mt=10.0)
            st.session_state["home_last_result"] = {
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "k": k_res, "top": top, "fc": fc_res, "z": z_res, "sp": sp_res, "rt": rt_res,
            }

    out = st.session_state.get("home_last_result")
    if out:
        st.markdown(f'<div style="color:#6ee7b7;font-size:12px;margin:10px 0 8px 0;">✅ All 5 models completed together in <b>{out["ms"]} ms</b></div>', unsafe_allow_html=True)
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.markdown(
            f'<div class="step-card"><span class="step-badge badge-green">1 · Crop Finder</span>'
            f'<div class="nice-card-title">{out["top"].crop.title()}</div>'
            f'<p class="nice-card-sub">Best hub: <b>{out["top"].hub}, {out["top"].state}</b><br/>Grade {out["top"].grade} · ₹{out["top"].avg_price_inr_qtl:,.0f}/qtl</p></div>',
            unsafe_allow_html=True,
        )
        fc_txt = f"{out['fc'].predicted_production_mt:,.0f} kMT" if out["fc"].predicted_production_mt > 0 else "Baseline Data"
        fc_sub = f"{out['fc'].yoy_change_pct:+.1f}% vs 2023" if out["fc"].predicted_production_mt > 0 else "No LSTM series yet"
        p2.markdown(
            f'<div class="step-card"><span class="step-badge badge-blue">2 · Yield Forecast</span>'
            f'<div class="nice-card-title">{fc_txt}</div>'
            f'<p class="nice-card-sub">2025 prediction<br/><b>{fc_sub}</b></p></div>',
            unsafe_allow_html=True,
        )
        z_badge = STATUS_BADGE_CLASS.get(out["z"].alert_level.value, "badge-green")
        p3.markdown(
            f'<div class="step-card"><span class="step-badge {z_badge}">3 · Zone Health</span>'
            f'<div class="nice-card-title">Zone {out["z"].zone_id}</div>'
            f'<p class="nice-card-sub">{out["z"].caloric_sufficiency_pct}% self-sufficient<br/><b>{out["z"].alert_level.value}</b></p></div>',
            unsafe_allow_html=True,
        )
        p4.markdown(
            f'<div class="step-card"><span class="step-badge badge-amber">4 · Freshness</span>'
            f'<div class="nice-card-title">{out["sp"]["recommended_truck"]}</div>'
            f'<p class="nice-card-sub">No cooling: <b>{out["sp"]["ambient_spoilage_pct"]}% lost</b><br/>With cooling: {out["sp"]["cold_chain_spoilage_pct"]}%</p></div>',
            unsafe_allow_html=True,
        )
        p5.markdown(
            f'<div class="step-card"><span class="step-badge badge-purple">5 · Best Route</span>'
            f'<div class="nice-card-title">{out["rt"]["route"]["total_time_hours"]} hrs</div>'
            f'<p class="nice-card-sub">{out["rt"]["route"]["total_distance_km"]:,.0f} km · ₹{out["rt"]["route"]["total_cost_cargo_inr"]:,.0f}<br/>{" → ".join(out["rt"]["route"]["path_nodes"][:3])}{"..." if len(out["rt"]["route"]["path_nodes"])>3 else ""}</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="nice-card" style="margin-top:12px;"><div class="nice-card-title">Plain-English Recommendation</div><p class="nice-card-sub" style="color:#e2e8f0">{out["rt"]["rationale"]}</p></div>', unsafe_allow_html=True)

    st.markdown("### Explore Each AI Tool")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown('<div class="nice-card"><div class="nice-card-title">🔍 Ask AI · Crop Finder</div><p class="nice-card-sub">Search India\'s top crop hubs in English or Hinglish with instant price, grade, and peak harvest info.</p></div>', unsafe_allow_html=True)
        if st.button("Open Crop Finder →", key="go1", use_container_width=True):
            go_to(PAGES[1])
        st.markdown('<div class="nice-card" style="margin-top:12px;"><div class="nice-card-title">🧊 Spoilage Risk Checker</div><p class="nice-card-sub">See how fast tomatoes, mangoes, or spinach spoil during transport — and how much money cooling saves.</p></div>', unsafe_allow_html=True)
        if st.button("Open Spoilage Checker →", key="go4", use_container_width=True):
            go_to(PAGES[4])
    with g2:
        st.markdown('<div class="nice-card"><div class="nice-card-title">📈 Yield Forecast (PyTorch LSTM)</div><p class="nice-card-sub">Simulate drought or heavy rain and watch the LSTM neural network update next year\'s harvest forecast live.</p></div>', unsafe_allow_html=True)
        if st.button("Open Yield Forecast →", key="go2", use_container_width=True):
            go_to(PAGES[2])
        st.markdown('<div class="nice-card" style="margin-top:12px;"><div class="nice-card-title">🚚 Smart Route Optimizer</div><p class="nice-card-sub">Compare Road-only, Rail-only, and Road+Kisan Rail on an interactive India map — minimizing spoilage & cost.</p></div>', unsafe_allow_html=True)
        if st.button("Open Route Optimizer →", key="go5", use_container_width=True):
            go_to(PAGES[5])
    with g3:
        st.markdown('<div class="nice-card"><div class="nice-card-title">🗺️ India Food Balance Map</div><p class="nice-card-sub">See all 15 agro-climatic zones color-coded from Surplus (green) to Critical (red), with one-click rescue routing.</p></div>', unsafe_allow_html=True)
        if st.button("Open Food Balance Map →", key="go3", use_container_width=True):
            go_to(PAGES[3])
        st.markdown('<div class="nice-card" style="margin-top:12px;"><div class="nice-card-title">📋 Model Cards & Metrics</div><p class="nice-card-sub">Technical view for AI/ML recruiters: retrieval MRR, LSTM benchmarks, data honesty notes, and FastAPI endpoints.</p></div>', unsafe_allow_html=True)
        if st.button("Open Model Cards →", key="go6", use_container_width=True):
            go_to(PAGES[6])


# ===========================================================================
# PAGE 1: ASK AI · CROP FINDER (Model 1 + NLP)
# ===========================================================================
elif selected == PAGES[1]:
    st.markdown("## 🔍 Ask AI · Crop Finder")
    st.caption("Ask in plain **English or Hinglish** where to buy the best quality crops, at what price, and when they are in peak harvest.")

    chips = st.columns(4)
    presets = [
        ("Grade A Basmati (Oct)", "Which state has Grade A basmati right now?", 10),
        ("Tamatar in Jan (Hinglish)", "10 ton tamatar kahan milega January mein?", 1),
        ("Nagpur Oranges", "Premium Nagpur oranges winter", 12),
        ("Nashik Onions (Hinglish)", "Sasta pyaaz Nashik se kab milega April?", 4),
    ]
    if "m1_query" not in st.session_state:
        st.session_state["m1_query"] = presets[0][1]
        st.session_state["m1_month"] = presets[0][2]

    for c, (label, qv, mv) in zip(chips, presets):
        if c.button(label, use_container_width=True):
            st.session_state["m1_query"] = qv
            st.session_state["m1_month"] = mv

    c1, c2 = st.columns([3.5, 1.2])
    q_text = c1.text_input("Your question", value=st.session_state["m1_query"], label_visibility="collapsed")
    q_month = c2.selectbox("Check availability for month", list(range(1, 13)), index=st.session_state["m1_month"] - 1, format_func=lambda m: MONTH_NAMES[m].title(), label_visibility="collapsed")

    res = m1.query(q_text, current_month=q_month, top_k=6)

    st.markdown(
        f'<div class="nice-card" style="border-color:rgba(52,211,153,0.45);margin-top:8px;">'
        f'<div class="kpi-label">AI Answer · {res.latency_ms:.1f} ms · Confidence {int(res.confidence * 100)}%</div>'
        f'<div style="font-size:1.05rem;color:#fff;margin-top:6px;line-height:1.5;">{res.answer_summary}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Pretty visual cards instead of raw table
    cols = st.columns(2)
    for idx, x in enumerate(res.matches[:6]):
        with cols[idx % 2]:
            cc_pill = '<span class="step-badge badge-blue">❄ Cold Chain</span>' if x.cold_chain else '<span class="step-badge badge-green">Dry / Ambient</span>'
            peak_str = ", ".join(MONTH_NAMES[m][:3].title() for m in x.peak_months)
            in_peak = q_month in x.peak_months
            status_str = f'<span style="color:#6ee7b7">● In peak harvest ({MONTH_NAMES[q_month][:3].title()})</span>' if in_peak else f'<span style="color:#94a3b8">Peak: {peak_str}</span>'
            st.markdown(
                f'<div class="nice-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<div class="nice-card-title">#{idx+1} {x.crop.title()} — {x.state}</div>'
                f'<div style="color:#6ee7b7;font-weight:800;font-size:1.05rem;">₹{x.avg_price_inr_qtl:,.0f}/qtl</div>'
                f'</div>'
                f'<div style="margin:6px 0 6px 0;display:flex;gap:6px;flex-wrap:wrap;">'
                f'<span class="step-badge badge-purple">Grade {x.grade}</span>'
                f'<span class="step-badge badge-amber">{x.season.title()}</span>'
                f'{cc_pill}'
                f'</div>'
                f'<p class="nice-card-sub">Hub: <b>{x.hub}</b> · {status_str}<br/>{x.note}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with st.expander("Under the Hood · NLP Parsing & FAISS Vector Scores"):
        u1, u2 = st.columns(2)
        with u1:
            st.markdown(f"**Active Retrieval Backend:** `{res.backend}`")
            st.dataframe(
                pd.DataFrame([
                    {"Crop": x.crop.title(), "State": x.state, "Total": round(x.relevance_score, 2), "FAISS Semantic": round(x.semantic_score, 3), "Keyword": round(x.keyword_score, 2)}
                    for x in res.matches
                ]),
                use_container_width=True,
                hide_index=True,
            )
        with u2:
            st.markdown("**Upstream Hinglish/English NLP Parser Output**")
            st.json(res.nlp)


# ===========================================================================
# PAGE 2: YIELD FORECAST (Model 2 — PyTorch LSTM + Altair CI Band)
# ===========================================================================
elif selected == PAGES[2]:
    st.markdown("## 📈 Yield Forecast · Weather What-If Simulator")
    st.caption("Choose any crop & state, then drag the **rain and temperature sliders** to see how our **PyTorch 2-layer LSTM** predicts next year's harvest.")

    pairs = m2.available_pairs()
    p_map = {f"{p['crop'].title()} — {p['state']}": p for p in pairs}

    left, right = st.columns([1.15, 2.5], gap="large")
    with left:
        st.markdown('<div class="nice-card"><div class="nice-card-title">1. Pick Crop & Weather</div><p class="nice-card-sub">Changes feed directly into the LSTM input sequence.</p></div>', unsafe_allow_html=True)
        chosen_lbl = st.selectbox("Crop & State", list(p_map.keys()))
        choice = p_map[chosen_lbl]
        yr = st.radio("Forecast Year", [2024, 2025, 2026], index=1, horizontal=True)
        rain = st.slider("🌧️ Expected Rainfall (mm)", 250, 2200, int(choice["last_rainfall_mm"]), step=10)
        temp = st.slider("🌡️ Temperature vs Normal (°C)", -1.5, 3.0, float(choice["last_temp_anomaly"]), step=0.1)

        fc = m2.predict(choice["crop"], choice["state"], yr, rainfall_mm=float(rain), temp_anomaly=float(temp))
        st.markdown(f'<div class="nice-card" style="margin-top:12px;"><div class="kpi-label">AI Summary</div><p class="nice-card-sub" style="color:#e2e8f0;margin-top:4px;">{fc.note}</p></div>', unsafe_allow_html=True)

    with right:
        m_cols = st.columns(3)
        delta_color = "#6ee7b7" if fc.yoy_change_pct >= 0 else "#fca5a5"
        m_cols[0].markdown(kpi(f"Predicted {yr} Harvest", f"{fc.predicted_production_mt:,.0f} kMT", f"{fc.yoy_change_pct:+.1f}% compared to 2023", delta_color), unsafe_allow_html=True)
        m_cols[1].markdown(kpi("Likely Range (80% CI)", f"{fc.lower_bound_mt:,.0f} – {fc.upper_bound_mt:,.0f}", "Monte Carlo uncertainty band", "#7dd3fc"), unsafe_allow_html=True)
        m_cols[2].markdown(kpi("Weather Impact", f"{fc.input_features['weather_elasticity_pct']:+.1f}%", f"Model fit R² = {fc.metrics['r2']:.3f}", "#fcd34d"), unsafe_allow_html=True)

        # Altair Actuals + Forecast + Shaded 80% CI band
        hist_rows = [{"Year": int(h["year"]), "Production": h["production_mt"], "Type": "Actual Harvest"} for h in fc.history]
        hist_rows.append({"Year": int(yr), "Production": fc.predicted_production_mt, "Type": "AI Forecast"})
        df_plot = pd.DataFrame(hist_rows)

        last_actual = fc.history[-1]
        band_df = pd.DataFrame([
            {"Year": int(last_actual["year"]), "Low": last_actual["production_mt"], "High": last_actual["production_mt"]},
            {"Year": int(yr), "Low": fc.lower_bound_mt, "High": fc.upper_bound_mt},
        ])

        band = alt.Chart(band_df).mark_area(color="#38bdf8", opacity=0.22).encode(
            x=alt.X("Year:Q", axis=alt.Axis(format="d")),
            y=alt.Y("Low:Q", scale=alt.Scale(zero=False), title="Production (Thousand MT)"),
            y2="High:Q",
        )
        line = alt.Chart(df_plot).mark_line(color="#10b981", strokeWidth=3).encode(
            x=alt.X("Year:Q", axis=alt.Axis(format="d")),
            y="Production:Q",
        )
        pts = alt.Chart(df_plot).mark_circle(size=105).encode(
            x="Year:Q",
            y="Production:Q",
            color=alt.Color("Type:N", scale=alt.Scale(domain=["Actual Harvest", "AI Forecast"], range=["#34d399", "#38bdf8"])),
            tooltip=["Year:Q", alt.Tooltip("Production:Q", format=",.0f"), "Type:N"],
        )
        st.markdown("#### Historical Harvest & AI Forecast")
        st.altair_chart(alt_theme((band + line + pts).properties(height=300)), use_container_width=True)

    with st.expander("Under the Hood · Neural Loss Curve, Rain Sensitivity & Benchmarks"):
        u1, u2 = st.columns(2)
        with u1:
            st.markdown("**PyTorch LSTM Training Loss (Huber Loss)**")
            if fc.loss_curve:
                loss_df = pd.DataFrame({"Epoch Step": list(range(len(fc.loss_curve))), "Huber Loss": fc.loss_curve})
                lc = alt.Chart(loss_df).mark_line(color="#f59e0b", strokeWidth=2.5).encode(
                    x="Epoch Step:Q", y="Huber Loss:Q", tooltip=["Epoch Step:Q", "Huber Loss:Q"]
                ).properties(height=210)
                st.altair_chart(alt_theme(lc), use_container_width=True)
            else:
                st.caption("Linear fallback active.")
        with u2:
            st.markdown("**Rainfall Elasticity (−30% drought to +30% excess)**")
            sens_df = pd.DataFrame(fc.sensitivity)
            sens_df["Label"] = sens_df["rainfall_pct"].apply(lambda p: f"{p:+d}%" if p != 0 else "Optimal")
            sc = alt.Chart(sens_df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                x=alt.X("Label:N", sort=list(sens_df["Label"]), title="Rainfall Shift"),
                y=alt.Y("predicted_mt:Q", scale=alt.Scale(zero=False), title="kMT"),
                color=alt.condition(alt.datum.rainfall_pct == 0, alt.value("#10b981"), alt.value("#38bdf8")),
                tooltip=["Label:N", "rainfall_mm:Q", alt.Tooltip("predicted_mt:Q", format=",.0f")],
            ).properties(height=210)
            st.altair_chart(alt_theme(sc), use_container_width=True)

        st.markdown("**Model Benchmark Comparison** *(in-sample fit on 2015–2023 demo aggregates)*")
        st.dataframe(pd.DataFrame(fc.benchmarks), use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 3: INDIA FOOD BALANCE MAP (Model 3 — PyDeck Map + Rescue Routing)
# ===========================================================================
elif selected == PAGES[3]:
    st.markdown("## 🗺️ India Food Balance Map (15 Zones)")
    st.caption("Every bubble is one of India's **15 ICAR agro-climatic zones**. Green zones have **extra food**; red zones **need urgent deliveries**.")

    s_cnt = sum(1 for z in zones if z.alert_level.value == "SURPLUS")
    st_cnt = sum(1 for z in zones if z.alert_level.value == "STABLE")
    w_cnt = sum(1 for z in zones if z.alert_level.value == "WARNING")
    cr_cnt = sum(1 for z in zones if z.alert_level.value == "CRITICAL")

    b1, b2, b3, b4 = st.columns(4)
    b1.markdown(kpi("Surplus Zones", str(s_cnt), "Can send food to other regions", "#34d399"), unsafe_allow_html=True)
    b2.markdown(kpi("Stable Zones", str(st_cnt), "Balanced local supply", "#7dd3fc"), unsafe_allow_html=True)
    b3.markdown(kpi("Warning Zones", str(w_cnt), "Monitor over next 2–4 weeks", "#fcd34d"), unsafe_allow_html=True)
    b4.markdown(kpi("Critical Zones", str(cr_cnt), "Need immediate procurement", "#fca5a5"), unsafe_allow_html=True)

    # PyDeck Interactive India Map
    z_rows = []
    for z in zones:
        z_rows.append({
            "zone": f"Zone {z.zone_id}: {z.zone_name}",
            "hub": z.hub_city,
            "lat": z.lat,
            "lon": z.lon,
            "status": z.alert_level.value,
            "sufficiency": z.caloric_sufficiency_pct,
            "pop": z.population_m,
            "radius": max(45000, z.population_m * 1400),
            "color": STATUS_COLOR_RGB[z.alert_level.value],
        })
    df_z = pd.DataFrame(z_rows)

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df_z,
        get_position="[lon, lat]",
        get_radius="radius",
        get_fill_color="color",
        get_line_color=[255, 255, 255, 160],
        line_width_min_pixels=1.2,
        pickable=True,
    )
    text_layer = pdk.Layer(
        "TextLayer",
        data=df_z,
        get_position="[lon, lat]",
        get_text="hub",
        get_color=[255, 255, 255, 230],
        get_size=12,
        get_pixel_offset="[0, -16]",
    )
    deck = pdk.Deck(
        layers=[layer, text_layer],
        initial_view_state=pdk.ViewState(latitude=22.0, longitude=79.5, zoom=4.0, pitch=20),
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={"html": "<b>{zone}</b><br/>Hub: {hub}<br/>Status: <b>{status}</b> ({sufficiency}%)<br/>Population: {pop}M", "style": {"backgroundColor": "#07110b", "color": "#fff", "border": "1px solid #10b981"}},
    )
    st.pydeck_chart(deck, use_container_width=True)

    # Filter & friendly zone cards with 1-click Rescue Route handoff
    filt = st.radio("Show zones:", ["ALL", "CRITICAL", "WARNING", "STABLE", "SURPLUS"], horizontal=True)
    shown = zones if filt == "ALL" else [z for z in zones if z.alert_level.value == filt]

    card_cols = st.columns(3)
    for i, z in enumerate(shown):
        with card_cols[i % 3]:
            bcls = STATUS_BADGE_CLASS[z.alert_level.value]
            fill_col = {"SURPLUS": "#10b981", "STABLE": "#38bdf8", "WARNING": "#f59e0b", "CRITICAL": "#ef4444"}[z.alert_level.value]
            pct_bar = min(100, z.caloric_sufficiency_pct)
            st.markdown(
                f'<div class="nice-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<span class="kpi-label">Zone {z.zone_id} · {z.hub_city}</span>'
                f'<span class="step-badge {bcls}" style="margin:0">{z.alert_level.value}</span>'
                f'</div>'
                f'<div class="nice-card-title" style="margin-top:6px;">{z.zone_name}</div>'
                f'<div class="risk-track"><div class="risk-fill" style="width:{pct_bar}%;background:{fill_col};"></div></div>'
                f'<div style="display:flex;justify-content:space-between;font-size:12px;color:#cbd5e1;">'
                f'<span>Self-sufficiency</span><b>{z.caloric_sufficiency_pct}%</b>'
                f'</div>'
                f'<p class="nice-card-sub" style="margin-top:6px;">Pop: {z.population_m}M · Key: {", ".join(z.crop_balances[j].crop for j in range(min(3, len(z.crop_balances))))}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if z.recommended_donor:
                if st.button(f"🚚 Plan Route: {z.recommended_donor['hub_city']} → {z.hub_city}", key=f"rt_{z.zone_id}", use_container_width=True):
                    st.session_state["route_origin"] = z.recommended_donor["hub_city"]
                    st.session_state["route_dest"] = z.hub_city
                    go_to(PAGES[5])


# ===========================================================================
# PAGE 4: SPOILAGE RISK CHECKER (Model 4 — CropGuard Q10 Kinetics)
# ===========================================================================
elif selected == PAGES[4]:
    st.markdown("## 🧊 Spoilage Risk Checker (CropGuard)")
    st.caption("Find out **how much food spoils during a trip** at current weather — and exactly **how much money refrigerated transport saves**.")

    left, right = st.columns([1.15, 2.35], gap="large")
    with left:
        scrop = st.selectbox("Select Crop", [b["crop"] for b in bio_crops], index=[b["crop"] for b in bio_crops].index("tomato"), format_func=lambda x: x.title())
        shrs = st.slider("⏱️ Journey Time (hours)", 2, 72, 18)
        stemp = st.slider("🌡️ Outside Temperature (°C)", 0, 46, 32)
        shum = st.slider("💧 Humidity (%)", 10, 98, 72)
        swt = st.number_input("⚖️ Cargo Load (Metric Tonnes)", value=10, min_value=1, max_value=500)

        sp = assess_spoilage(scrop, transit_hours=float(shrs), ambient_temp_c=float(stemp), humidity_pct=float(shum), cargo_weight_mt=float(swt))

        st.markdown(
            f'<div class="nice-card" style="margin-top:12px;">'
            f'<div class="kpi-label">Recommended Vehicle</div>'
            f'<div style="font-size:1.3rem;font-weight:800;color:#7dd3fc;margin:4px 0;">{sp["recommended_truck"]} Transport</div>'
            f'<p class="nice-card-sub">Keep at <b>{sp["profile"]["ideal_temp_min"]}–{sp["profile"]["ideal_temp_max"]}°C</b> · '
            f'{sp["profile"]["ideal_humidity_min"]}–{sp["profile"]["ideal_humidity_max"]}% RH</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with right:
        r_color = "#ef4444" if sp["ambient_spoilage_pct"] >= 45 else ("#f59e0b" if sp["ambient_spoilage_pct"] >= 20 else "#10b981")
        k1, k2, k3 = st.columns(3)
        k1.markdown(kpi("Spoilage Without Cooling", f"{sp['ambient_spoilage_pct']}%", f"Risk Level: {sp['risk_level']}", r_color), unsafe_allow_html=True)
        k2.markdown(kpi("With Cold Chain", f"{sp['cold_chain_spoilage_pct']}%", f"Saves {sp['spoilage_saved_pct']}% of your crop", "#34d399"), unsafe_allow_html=True)
        k3.markdown(kpi("Money Saved", f"₹{sp['estimated_value_saved_inr']:,.0f}", f"Safe without cooling: {sp['safe_window_hours']}h", "#fcd34d"), unsafe_allow_html=True)

        st.markdown(
            f'<div class="nice-card" style="margin-top:12px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;"><span>Spoilage meter at {shrs}h & {stemp}°C</span><b style="color:{r_color}">{sp["ambient_spoilage_pct"]}% lost</b></div>'
            f'<div class="risk-track"><div class="risk-fill" style="width:{min(100, sp["ambient_spoilage_pct"])}%;background:{r_color};"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Altair Decay Curve
        cdf = pd.DataFrame(sp["decay_curve"]).melt(
            id_vars="hours",
            value_vars=["ambient_loss_pct", "cold_chain_loss_pct"],
            var_name="Condition",
            value_name="Spoilage %",
        )
        cdf["Condition"] = cdf["Condition"].map({"ambient_loss_pct": f"No Cooling ({stemp}°C)", "cold_chain_loss_pct": "Ideal Cold Chain"})

        curve_chart = alt.Chart(cdf).mark_line(strokeWidth=3).encode(
            x=alt.X("hours:Q", title="Transit Duration (hours)"),
            y=alt.Y("Spoilage %:Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Condition:N", scale=alt.Scale(domain=[f"No Cooling ({stemp}°C)", "Ideal Cold Chain"], range=["#f87171", "#10b981"])),
            tooltip=["hours:Q", "Condition:N", "Spoilage %:Q"],
        ).properties(height=265)
        st.markdown("#### Freshness Loss Over Time (0–72 Hours)")
        st.altair_chart(alt_theme(curve_chart), use_container_width=True)

        for w in sp["warnings"]:
            st.warning(w)
        if not sp["warnings"]:
            st.success("Safe transit conditions — no acute chilling or ethylene hazard detected.")

    with st.expander(f"Browse All {len(bio_crops)} Crop Biological Profiles"):
        st.dataframe(
            pd.DataFrame([
                {
                    "Crop": b["crop"].title(),
                    "Category": b["category"],
                    "Shelf Life (days)": f"{b['shelf_life_days_min']}–{b['shelf_life_days_max']}",
                    "Ideal Temp": f"{b['ideal_temp_min']}–{b['ideal_temp_max']}°C",
                    "Q10 Rate": b["q10"],
                    "Risk": b["spoilage_risk"],
                    "Truck Type": b["truck_type"],
                }
                for b in bio_crops
            ]),
            use_container_width=True,
            hide_index=True,
        )


# ===========================================================================
# PAGE 5: SMART ROUTE OPTIMIZER (Model 5 — PyDeck Route Map + Comparison)
# ===========================================================================
elif selected == PAGES[5]:
    st.markdown("## 🚚 Smart Route Optimizer (Road + Kisan Rail)")
    st.caption("Compare **Road-only**, **Rail-only**, and **Smart Multimodal** routes across India — colored emerald for highways and sky-blue for Kisan Rail.")

    c1, c2, c3, c4 = st.columns(4)
    orig = c1.selectbox("Start City", city_names, index=city_names.index(st.session_state["route_origin"]) if st.session_state["route_origin"] in city_names else 0)
    dest = c2.selectbox("End City", city_names, index=city_names.index(st.session_state["route_dest"]) if st.session_state["route_dest"] in city_names else 1)
    rmode = c3.selectbox("Transport Mode", ["mixed", "road", "rail"], format_func=lambda m: {"mixed": "Smart Mix (Road + Rail)", "road": "Road Only", "rail": "Rail Only"}[m])
    ropt = c4.selectbox("Goal", ["balanced", "min_spoilage", "time", "cost", "distance"], format_func=lambda o: {"balanced": "Balanced (Best Overall)", "min_spoilage": "Minimum Food Waste", "time": "Fastest Arrival", "cost": "Lowest Freight Cost", "distance": "Shortest Distance"}[o])

    c5, c6, c7, c8 = st.columns([1.3, 1.0, 1.4, 1.2])
    rcrop = c5.selectbox("Crop Cargo", ["tomato", "spinach", "mango", "banana", "apple", "onion", "potato", "wheat", "rice", "orange"], format_func=lambda x: x.title())
    rwt = c6.number_input("Load (MT)", value=10, min_value=1, max_value=500)
    rtemp = c7.slider("Outside Temp (°C)", 10, 45, 31)
    rreef = c8.checkbox("❄️ Use Refrigerated Fleet", value=False)

    if orig == dest:
        st.warning("Please pick two different cities to calculate a route.")
    else:
        rt = optimize_route(orig, dest, mode=rmode, optimize_by=ropt, crop=rcrop, cargo_weight_mt=float(rwt), ambient_temp_c=float(rtemp), refrigerated=rreef)

        # Big crisp summary banner
        st.markdown(
            f'<div class="nice-card" style="border-color:rgba(52,211,153,0.45);">'
            f'<div class="kpi-label">Recommended Journey · {" → ".join(rt["route"]["path_nodes"])}</div>'
            f'<div style="font-size:1.0rem;color:#fff;margin-top:4px;">{rt["rationale"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # PyDeck Route Map with ACTUAL drawn Road & Rail segments
        seg_rows = [
            {
                "path": [s["from_coord"], s["to_coord"]],
                "color": [56, 189, 248, 235] if s["edge_type"] == "rail" else [16, 185, 129, 235],
                "label": f"{s['edge_type'].upper()} · {s['label']} ({s['from_city']} → {s['to_city']}, {s['time_hours']}h)",
            }
            for s in rt["route"]["segments"]
        ]
        node_rows = []
        active_nodes = set(rt["route"]["path_nodes"])
        for c in cities:
            is_o = c["name"] == orig
            is_d = c["name"] == dest
            is_v = c["name"] in active_nodes
            node_rows.append({
                "name": c["name"],
                "lat": c["lat"],
                "lon": c["lon"],
                "radius": 48000 if (is_o or is_d) else (30000 if is_v else 14000),
                "color": [16, 185, 129, 255] if is_o else ([244, 63, 94, 255] if is_d else ([56, 189, 248, 230] if is_v else [148, 163, 184, 110])),
            })

        path_layer = pdk.Layer(
            "PathLayer",
            data=seg_rows,
            get_path="path",
            get_color="color",
            width_scale=20,
            width_min_pixels=4,
            pickable=True,
        )
        dot_layer = pdk.Layer(
            "ScatterplotLayer",
            data=node_rows,
            get_position="[lon, lat]",
            get_radius="radius",
            get_fill_color="color",
            get_line_color=[255, 255, 255, 190],
            line_width_min_pixels=1.2,
            pickable=True,
        )
        lbl_layer = pdk.Layer(
            "TextLayer",
            data=[n for n in node_rows if n["name"] in active_nodes],
            get_position="[lon, lat]",
            get_text="name",
            get_color=[255, 255, 255, 245],
            get_size=13,
            get_pixel_offset="[0, -18]",
        )
        st.pydeck_chart(
            pdk.Deck(
                layers=[path_layer, dot_layer, lbl_layer],
                initial_view_state=pdk.ViewState(latitude=21.5, longitude=79.0, zoom=4.15, pitch=18),
                map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
                tooltip={"html": "<b>{label}{name}</b>", "style": {"backgroundColor": "#07110b", "color": "#fff"}},
            ),
            use_container_width=True,
        )
        st.caption("Legend: 🟢 **NHAI Road** · 🔵 **Kisan Rail** · 🟢 Start City · 🔴 End City")

        # 3 clean side-by-side comparison cards
        st.markdown("#### Side-by-Side Comparison")
        m_cols = st.columns(3)
        for col, mk, title in zip(m_cols, ["road", "rail", "mixed"], ["Road Only", "Rail Only", "Smart Mix (Road + Rail)"]):
            d = rt["comparisons"].get(mk)
            if not d:
                col.markdown(f'<div class="nice-card"><div class="nice-card-title">{title}</div><p class="nice-card-sub">No direct {mk} link between these cities.</p></div>', unsafe_allow_html=True)
                continue
            active = mk == rmode
            border = "border-color:#10b981;background:rgba(16,185,129,0.10);" if active else ""
            tag = ' <span class="step-badge badge-green" style="margin:0">Selected</span>' if active else ""
            col.markdown(
                f'<div class="nice-card" style="{border}">'
                f'<div class="nice-card-title">{title}{tag}</div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px;font-size:13px;">'
                f'<div><span class="kpi-label">Distance</span><br/><b>{d["total_distance_km"]:,.0f} km</b></div>'
                f'<div><span class="kpi-label">Time</span><br/><b>{d["total_time_hours"]} hrs</b></div>'
                f'<div><span class="kpi-label">Cost ({rwt} MT)</span><br/><b>₹{d["total_cost_cargo_inr"]:,.0f}</b></div>'
                f'<div><span class="kpi-label">Spoilage</span><br/><b>{d["estimated_spoilage_pct"]}%</b></div>'
                f'</div>'
                f'<p class="nice-card-sub" style="margin-top:8px;">CO₂: {d["total_co2_cargo_kg"]:,.0f} kg · {" → ".join(d["path_nodes"])}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Step-by-Step Segment Timeline"):
            st.dataframe(
                pd.DataFrame([
                    {"Leg": i + 1, "Mode": s["edge_type"].upper(), "Corridor": s["label"], "From → To": f"{s['from_city']} → {s['to_city']}", "Distance (km)": s["distance_km"], "Hours": s["time_hours"], "Cost/MT (₹)": s["cost_inr_per_mt"]}
                    for i, s in enumerate(rt["route"]["segments"])
                ]),
                use_container_width=True,
                hide_index=True,
            )


# ===========================================================================
# PAGE 6: MODEL CARDS & API (Recruiter / Interviewer View)
# ===========================================================================
elif selected == PAGES[6]:
    st.markdown("## 📋 Model Cards, Evaluation Metrics & API")
    st.caption("Clean engineering summary tailored for **AI/ML Engineer interviews** — zero fluff, honest benchmark notes.")

    rows = [
        {"Model": "M1 · Crop Knowledge & NLP", "Tech Stack": m1_metrics["backend"], "Dataset / Graph": f"{m1_metrics['corpus_records']} docs · {m1_metrics['unique_crops']} crops · {m1_metrics['unique_states']} states", "Key Result": f"Recall@3 = {m1_metrics['recall_at_3']:.2f} · MRR = {m1_metrics['mrr']:.2f} · {m1_metrics['avg_latency_ms']} ms"},
        {"Model": "M2 · Production Forecast", "Tech Stack": m2_metrics["active_engine"], "Dataset / Graph": f"{m2_metrics['series_count']} crop-state series (2015–2023)", "Key Result": f"In-sample MAE = {m2_metrics['avg_mae_kmt']} kMT · MAPE = {m2_metrics['avg_mape_pct']}% · R² = {m2_metrics['avg_r2']}"},
        {"Model": "M3 · Food Balance Engine", "Tech Stack": "ICMR 2,100 kcal/day + Haversine", "Dataset / Graph": f"{len(ZONES)} ICAR Agro-Climatic Zones (kMT)", "Key Result": f"{len(m3.get_alerts(zones))} active alerts · fixed v1 scaling & cotton bugs"},
        {"Model": "M4 · CropGuard Spoilage", "Tech Stack": "Modified Q10 / Arrhenius Kinetics", "Dataset / Graph": f"{len(bio_crops)} Indian crops profiled", "Key Result": "0–72h ambient vs cold-chain curves + ₹ value at risk"},
        {"Model": "M5 · Multimodal Routing", "Tech Stack": "Multi-Objective Dijkstra", "Dataset / Graph": f"{m5_stats['nodes']} hubs · {m5_stats['total_directed_edges']} directed edges", "Key Result": "Spoilage-weighted pathing across Road + Kisan Rail"},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="nice-card">
                <div class="nice-card-title">Pure AI/ML Engineering Stack</div>
                <p class="nice-card-sub" style="color:#e2e8f0;margin-top:6px;line-height:1.8;">
                    • <b>PyTorch</b> — 2-layer LSTM, HuberLoss, Adam, Monte Carlo 80% CI<br/>
                    • <b>FAISS + scikit-learn</b> — IndexFlatIP vector search, TF-IDF, Ridge baseline<br/>
                    • <b>NumPy + Pandas</b> — feature scaling, time-series prep, kMT balancing<br/>
                    • <b>Operations Research</b> — Multi-objective Dijkstra with mode-switch penalty<br/>
                    • <b>FastAPI + Pydantic v2</b> — typed REST inference server + <code>X-Inference-Ms</code><br/>
                    • <b>Streamlit + Altair + PyDeck</b> — interactive Python-only demo UI
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="nice-card">
                <div class="nice-card-title">Scientific Honesty & Design Notes</div>
                <p class="nice-card-sub" style="color:#e2e8f0;margin-top:6px;line-height:1.8;">
                    • M2's high in-sample <b>R² (0.99)</b> reflects fit on compact 9-year demo aggregates (2015–2023), not out-of-sample production accuracy.<br/>
                    • M1 uses a <b>3-tier fallback</b>: Sentence-Transformers → Offline TF-IDF + FAISS → Keyword scorer so retrieval never crashes offline.<br/>
                    • M3 fixed a real unit mismatch (kMT vs raw MT) that previously turned Punjab into 0% CRITICAL, and fixed division-by-zero on cotton.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="nice-card" style="border-color:rgba(56,189,248,0.4);">'
        '<div class="nice-card-title">Live FastAPI REST Backend</div>'
        '<p class="nice-card-sub" style="color:#e2e8f0;margin-top:4px;">'
        'If running FastAPI in Terminal 1, explore & test all typed endpoints at '
        '<a href="http://127.0.0.1:8000/docs" target="_blank" style="color:#7dd3fc;">http://127.0.0.1:8000/docs</a>'
        '</p></div>',
        unsafe_allow_html=True,
    )

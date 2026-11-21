"""
AgriVision AI - Module 6: Real-Time Weather Disease Risk Assessment (Enhanced UI)
================================================================================
Live Open-Meteo meteorological surveillance:
- 1-Click agricultural location presets (Ludhiana, Nashik, Karnal, Shimla, Varanasi)
- Interactive Plotly microclimate disease risk gauge
- Real-time temperature, humidity, rainfall probability & wind speed metrics
- Per-pathogen epidemiological favorability breakdowns
- Strict academic distinction: Weather Favorability != Physical Diagnosis
"""

import sys
from pathlib import Path
import streamlit as st

# Setup Root Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.weather_service import get_weather_service
from services.recommendation_service import get_knowledge_service
from services.translation_service import get_translation_service

ws = get_weather_service()
ks = get_knowledge_service()
ts = get_translation_service()
lang = st.session_state.get("language", "en")

st.title("🌤️ " + ts.t("weather_heading", lang))
st.caption("Check whether current weather may favor common crop diseases.")

st.info("Weather reflects outdoor conditions; it cannot tell whether a plant is infected.")

# Top Controls: Preset Locations & Crop Selector
st.markdown("### Choose your crop and location")

# Input Row
col_loc, col_crop = st.columns([1.5, 1])

with col_crop:
    supported_crops = ks.get_supported_crops()
    selected_crop = st.selectbox("Your crop", options=supported_crops, index=0)

with col_loc:
    city_choices = ["Ludhiana", "Nashik", "Karnal", "Shimla", "Varanasi", "Enter another place"]
    previous_city = st.session_state.get("last_searched_city", "Ludhiana")
    city_index = city_choices.index(previous_city) if previous_city in city_choices else len(city_choices) - 1
    selected_city = st.selectbox("Your location", options=city_choices, index=city_index)
    if selected_city == "Enter another place":
        loc_query = st.text_input("City or district", value=previous_city if previous_city not in city_choices else "", placeholder="For example, Pune")
    else:
        loc_query = selected_city

with st.expander("📍 Advanced: Manual Latitude & Longitude"):
    manual_coords = st.checkbox("Specify exact coordinates manually")
    man_lat = st.number_input("Latitude", value=30.9010, format="%.4f")
    man_lon = st.number_input("Longitude", value=75.8573, format="%.4f")

search_clicked = st.button("Check weather", type="primary", width="stretch")

# Process Weather & Risk Assessment
if search_clicked:
    latitude, longitude, display_location = None, None, None

    if manual_coords:
        latitude, longitude = man_lat, man_lon
        display_location = f"Custom Coordinates ({latitude:.4f}, {longitude:.4f})"
    else:
        active_query = loc_query
        with st.spinner(f"Finding weather for {active_query}…"):
            geo_ok, geo_results, geo_err = ws.geocode_location(active_query)

            if not geo_ok:
                st.error(f"❌ Geocoding Error: {geo_err}")
            elif geo_results:
                best_match = geo_results[0]
                latitude = best_match["latitude"]
                longitude = best_match["longitude"]
                display_location = best_match["display_name"]
                st.session_state["last_searched_city"] = active_query

    if latitude is not None and longitude is not None:
        with st.spinner(f"Loading local weather…"):
            wx_ok, wx_data, wx_err = ws.fetch_current_weather(latitude, longitude)

            if not wx_ok:
                st.error(f"❌ Weather Service Unavailable: {wx_err}")
                st.warning("AgriVision AI strictly prohibits fabricating fake weather data when the external API is unreachable.")
            else:
                st.session_state["last_weather_data"] = wx_data
                st.session_state["last_crop"] = selected_crop
                st.session_state["last_loc_name"] = display_location

# Render Weather Results if available
if "last_weather_data" in st.session_state:
    wx_data = st.session_state["last_weather_data"]
    eval_crop = st.session_state.get("last_crop", selected_crop)
    loc_name = st.session_state.get("last_loc_name", "Selected Region")

    st.markdown("---")
    st.markdown(f"### 📍 Real-Time Observation: {loc_name}")

    # Weather KPI Row
    w1, w2, w3, w4 = st.columns(4)
    w1.metric(ts.t("weather_temp", lang), f"{wx_data['temperature']:.1f}°C", f"Max: {wx_data['temp_max']}°C | Min: {wx_data['temp_min']}°C")
    w2.metric(ts.t("weather_humidity", lang), f"{wx_data['relative_humidity']:.0f}%")
    w3.metric(ts.t("weather_rain", lang), f"{wx_data['daily_rain_sum']:.1f} mm", f"Rain Prob: {wx_data['rain_probability']}%")
    w4.metric(ts.t("weather_wind", lang), f"{wx_data['wind_speed']:.1f} km/h")

    cond_text = wx_data.get("weather_desc_hi" if lang == "hi" else "weather_desc_en")
    st.caption(f"Current Sky Condition: **{cond_text}** | Observation Time: **{wx_data['observed_time']}**")

    # Evaluate Disease Risk
    risk_report = ws.evaluate_disease_risk(eval_crop, wx_data, language=lang)
    overall_risk = risk_report["overall_risk"]

    st.markdown(f"### Weather risk for {eval_crop}")
    if overall_risk == "HIGH":
        st.error(f"### Conditions may favor disease\n{risk_report['overall_summary']}")
    elif overall_risk == "MODERATE":
        st.warning(f"### Some conditions may favor disease\n{risk_report['overall_summary']}")
    else:
        st.success(f"### Conditions are less favorable right now\n{risk_report['overall_summary']}")
    st.caption("Weather risk is not a diagnosis. Look for symptoms and confirm with a local expert.")

    with st.expander("See weather factors by disease"):
        for d in risk_report["disease_evaluations"]:
            with st.expander(f"{d['disease_name']} · {d['risk_level']} risk"):
                st.markdown(f"**Favorability:** {d['score']} of {d['max_score']}")
                if d["factors_favorable"]:
                    st.markdown("**Conditions that may favor it**")
                    for factor in d["factors_favorable"]:
                        st.markdown(f"- {factor}")
                if d["factors_unfavorable"]:
                    st.markdown("**Conditions that may limit it**")
                    for factor in d["factors_unfavorable"]:
                        st.markdown(f"- {factor}")
    st.info(risk_report["disclaimer"])

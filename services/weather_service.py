"""
AgriVision AI - Weather Service & Environmental Disease Risk Assessment
========================================================================
Integrates the Open-Meteo API (free, open-access, no API key required)
to retrieve real-time and forecasted agrometeorological parameters:
- Ambient 2m Temperature (°C)
- Relative Humidity 2m (%)
- Precipitation / Rainfall (mm)
- Wind Speed (km/h)
- Surface Wetness / Weather Conditions code

Combines meteorological observations with crop-disease microclimate profiles
from `services.recommendation_service` to evaluate environmental disease risk.

CRITICAL ACADEMIC & SAFETY POLICIES:
1. Environmental risk assessment evaluates ONLY ambient atmospheric favorability
   for pathogen sporulation, germination, and spread.
2. It NEVER diagnoses or confirms actual pathogen presence in the field.
3. If the external weather API is unreachable or fails, NO synthetic or fake
   weather data is fabricated; an explicit error state is returned.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
import requests
from services.recommendation_service import get_knowledge_service, DISEASE_KNOWLEDGE_BASE

logger = logging.getLogger(__name__)

# Open-Meteo API Endpoints
GEOCODING_API_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"

# WMO Weather interpretation codes
WMO_WEATHER_CODES = {
    0: ("Clear sky", "साफ आसमान"),
    1: ("Mainly clear", "मुख्यतः साफ"),
    2: ("Partly cloudy", "आंशिक रूप से बादल"),
    3: ("Overcast", "घने बादल"),
    45: ("Foggy", "कोहरा"),
    48: ("Depositing rime fog", "घना कोहरा"),
    51: ("Light drizzle", "हल्की बूंदाबांदी"),
    53: ("Moderate drizzle", "मध्यम बूंदाबांदी"),
    55: ("Dense drizzle", "तेज बूंदाबांदी"),
    61: ("Slight rain", "हल्की बारिश"),
    63: ("Moderate rain", "मध्यम बारिश"),
    65: ("Heavy rain", "भारी बारिश"),
    71: ("Slight snow fall", "हल्की बर्फबारी"),
    73: ("Moderate snow fall", "मध्यम बर्फबारी"),
    75: ("Heavy snow fall", "भारी बर्फबारी"),
    80: ("Slight rain showers", "हल्की बारिश की बौछारें"),
    81: ("Moderate rain showers", "मध्यम बारिश की बौछारें"),
    82: ("Violent rain showers", "तेज मूसलाधार बारिश"),
    95: ("Thunderstorm", "गरज के साथ तूफान"),
    96: ("Thunderstorm with slight hail", "ओलावृष्टि के साथ तूफान"),
    99: ("Thunderstorm with heavy hail", "भारी ओलावृष्टि के साथ तूफान"),
}


class WeatherService:
    """Service to fetch real-time weather and compute epidemiological risk."""

    def __init__(self, timeout_sec: int = 8):
        self.timeout_sec = timeout_sec
        self.knowledge_service = get_knowledge_service()

    def geocode_location(self, query: str) -> Tuple[bool, Optional[List[Dict[str, Any]]], Optional[str]]:
        """
        Geocodes a location name to geographic coordinates using Open-Meteo Geocoding API.
        
        Returns:
            (success: bool, results: List[Dict], error_message: Optional[str])
        """
        if not query or len(query.strip()) < 2:
            return False, None, "Location search query must be at least 2 characters."

        params = {
            "name": query.strip(),
            "count": 5,
            "language": "en",
            "format": "json"
        }

        try:
            resp = requests.get(GEOCODING_API_URL, params=params, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            
            results = data.get("results", [])
            if not results:
                return False, None, f"No geographic matches found for '{query}'. Please check the spelling."
            
            formatted_results = []
            for item in results:
                formatted_results.append({
                    "name": item.get("name"),
                    "latitude": item.get("latitude"),
                    "longitude": item.get("longitude"),
                    "country": item.get("country", ""),
                    "admin1": item.get("admin1", ""), # State / Province
                    "elevation": item.get("elevation", 0),
                    "timezone": item.get("timezone", "UTC"),
                    "display_name": f"{item.get('name')}, {item.get('admin1', '')} ({item.get('country', '')})".replace(",  ", ", ")
                })
            return True, formatted_results, None

        except requests.exceptions.Timeout:
            logger.error("Geocoding request timed out.")
            return False, None, "Weather geocoding service timed out. Please verify internet connection."
        except requests.exceptions.RequestException as e:
            logger.error(f"Geocoding request failed: {e}")
            return False, None, f"Geocoding connection error: {str(e)}"
        except Exception as e:
            logger.error(f"Unexpected error in geocoding: {e}")
            return False, None, f"Unexpected error during geocoding: {str(e)}"

    def fetch_current_weather(self, latitude: float, longitude: float) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Fetches current weather observations and today's agricultural conditions from Open-Meteo.
        
        Returns:
            (success: bool, weather_data: Dict, error_message: Optional[str])
        """
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": ["temperature_2m", "relative_humidity_2m", "precipitation", "weather_code", "wind_speed_10m"],
            "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "precipitation_probability_max"],
            "timezone": "auto"
        }

        try:
            resp = requests.get(FORECAST_API_URL, params=params, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()

            current = data.get("current", {})
            daily = data.get("daily", {})

            if not current:
                return False, None, "Weather service returned empty current observation records."

            weather_code = current.get("weather_code", 0)
            desc_en, desc_hi = WMO_WEATHER_CODES.get(weather_code, ("Variable Conditions", "परिवर्तनशील मौसम"))

            max_temp = daily.get("temperature_2m_max", [current.get("temperature_2m")])[0]
            min_temp = daily.get("temperature_2m_min", [current.get("temperature_2m")])[0]
            precip_sum = daily.get("precipitation_sum", [current.get("precipitation", 0.0)])[0]
            precip_prob = daily.get("precipitation_probability_max", [0])[0]

            weather_record = {
                "latitude": latitude,
                "longitude": longitude,
                "timezone": data.get("timezone", "UTC"),
                "elevation": data.get("elevation", 0),
                "temperature": current.get("temperature_2m"),
                "relative_humidity": current.get("relative_humidity_2m"),
                "precipitation_current": current.get("precipitation", 0.0),
                "wind_speed": current.get("wind_speed_10m"),
                "weather_code": weather_code,
                "weather_desc_en": desc_en,
                "weather_desc_hi": desc_hi,
                "temp_max": max_temp,
                "temp_min": min_temp,
                "daily_rain_sum": precip_sum if precip_sum is not None else 0.0,
                "rain_probability": precip_prob if precip_prob is not None else 0,
                "observed_time": current.get("time")
            }
            return True, weather_record, None

        except requests.exceptions.Timeout:
            logger.error("Weather forecast request timed out.")
            return False, None, "Open-Meteo weather service connection timed out. Please try again."
        except requests.exceptions.RequestException as e:
            logger.error(f"Weather forecast request failed: {e}")
            return False, None, f"Weather API error: {str(e)}"
        except Exception as e:
            logger.error(f"Unexpected error fetching weather: {e}")
            return False, None, f"Failed to parse weather observations: {str(e)}"

    def evaluate_disease_risk(self, crop: str, weather_data: Dict[str, Any], language: str = "en") -> Dict[str, Any]:
        """
        Evaluates potential microclimate favorability for diseases affecting the specified crop.
        
        Args:
            crop: Target crop name (e.g. 'Tomato', 'Potato', 'Wheat', 'Rice', 'Corn', 'Apple')
            weather_data: Dictionary returned by fetch_current_weather
            language: 'en' for English, 'hi' for Hindi
            
        Returns:
            Dictionary containing:
            - crop: Crop evaluated
            - overall_crop_risk: 'LOW', 'MODERATE', or 'HIGH'
            - disease_evaluations: List of per-disease risk evaluations
            - weather_summary: Key parameters driving assessment
            - disclaimer: Strict agronomic disclaimer
        """
        temp = weather_data.get("temperature", 20.0)
        rh = weather_data.get("relative_humidity", 50.0)
        daily_rain = weather_data.get("daily_rain_sum", 0.0)
        rain_prob = weather_data.get("rain_probability", 0)
        is_raining = (daily_rain > 0.5) or (rain_prob >= 60) or (weather_data.get("precipitation_current", 0.0) > 0.0)

        # Retrieve all disease classes for this crop
        evaluations = []
        highest_score = 0

        for class_name, info in DISEASE_KNOWLEDGE_BASE.items():
            if info["crop"].lower() != crop.lower() or "healthy" in class_name.lower():
                continue

            fav = info.get("favorable_conditions", {})
            temp_range_str = fav.get("temperature_range", "")
            rh_min = fav.get("relative_humidity_min", 80)
            leaf_wet_hours = fav.get("leaf_wetness_hours", 6)

            # Parse temperature range (e.g. '15°C - 24°C' or '24°C - 30°C')
            t_min, t_max = self._parse_temp_range(temp_range_str)

            # Evaluate suitability factors
            score = 0
            factors_favorable_en = []
            factors_favorable_hi = []
            factors_unfavorable_en = []
            factors_unfavorable_hi = []

            # 1. Temperature suitability
            if t_min <= temp <= t_max:
                score += 3
                factors_favorable_en.append(f"Ambient temperature ({temp:.1f}°C) is within ideal pathogen range ({t_min}°C - {t_max}°C).")
                factors_favorable_hi.append(f"वर्तमान तापमान ({temp:.1f}°C) रोगजनक की वृद्धि के अनुकूल सीमा ({t_min}°C - {t_max}°C) में है।")
            elif (t_min - 3.0) <= temp <= (t_max + 3.0):
                score += 1
                factors_unfavorable_en.append(f"Temperature ({temp:.1f}°C) is slightly outside optimum range ({t_min}°C - {t_max}°C).")
                factors_unfavorable_hi.append(f"तापमान ({temp:.1f}°C) इष्टतम सीमा ({t_min}°C - {t_max}°C) से थोड़ा बाहर है।")
            else:
                factors_unfavorable_en.append(f"Temperature ({temp:.1f}°C) inhibits rapid spore development ({t_min}°C - {t_max}°C required).")
                factors_unfavorable_hi.append(f"तापमान ({temp:.1f}°C) रोगजनक फैलाव को रोकता है ({t_min}°C - {t_max}°C आवश्यक)।")

            # 2. Relative Humidity suitability
            if rh >= rh_min:
                score += 3
                factors_favorable_en.append(f"High relative humidity ({rh:.0f}%) exceeds infection threshold (≥{rh_min}%).")
                factors_favorable_hi.append(f"उच्च सापेक्ष आर्द्रता ({rh:.0f}%) संक्रमण सीमा (≥{rh_min}%) से अधिक है।")
            elif rh >= (rh_min - 15):
                score += 1
                factors_unfavorable_en.append(f"Relative humidity ({rh:.0f}%) is moderate; borderline for fungal germination (needs ≥{rh_min}%).")
                factors_unfavorable_hi.append(f"सापेक्ष आर्द्रता ({rh:.0f}%) मध्यम है (कवक अंकुरण के लिए ≥{rh_min}% आवश्यक)।")
            else:
                factors_unfavorable_en.append(f"Relative humidity ({rh:.0f}%) is dry, unfavorable for fungal sporulation (needs ≥{rh_min}%).")
                factors_unfavorable_hi.append(f"सापेक्ष आर्द्रता ({rh:.0f}%) शुष्क है, जो संक्रमण को रोकती है (≥{rh_min}% चाहिए)।")

            # 3. Moisture / Precipitation factor
            if is_raining:
                score += 2
                factors_favorable_en.append(f"Precipitation or high rain probability provides necessary leaf wetness ({leaf_wet_hours}+ hours required).")
                factors_favorable_hi.append(f"बारिश या वर्षा की संभावना पत्तियों में नमी पैदा करती है ({leaf_wet_hours}+ घंटे आवश्यक)।")
            else:
                factors_unfavorable_en.append(f"No significant rainfall detected; dry leaf canopy reduces infection risk.")
                factors_unfavorable_hi.append(f"कोई उल्लेखनीय बारिश नहीं; सूखी पत्तियां संक्रमण के जोखिम को घटाती हैं।")

            # Determine Risk Level
            if score >= 6:
                risk_level = "HIGH"
                risk_color = "#e53935" # Red
                risk_text_en = "High Environmental Risk"
                risk_text_hi = "उच्च पर्यावरणीय जोखिम"
            elif score >= 3:
                risk_level = "MODERATE"
                risk_color = "#fb8c00" # Orange
                risk_text_en = "Moderate Environmental Risk"
                risk_text_hi = "मध्यम पर्यावरणीय जोखिम"
            else:
                risk_level = "LOW"
                risk_color = "#43a047" # Green
                risk_text_en = "Low Environmental Risk"
                risk_text_hi = "कम पर्यावरणीय जोखिम"

            if score > highest_score:
                highest_score = score

            disease_title = info["hindi_name"] if language == "hi" else info["disease_name"]
            factors_fav = factors_favorable_hi if language == "hi" else factors_favorable_en
            factors_unfav = factors_unfavorable_hi if language == "hi" else factors_unfavorable_en
            risk_label = risk_text_hi if language == "hi" else risk_text_en

            evaluations.append({
                "class_name": class_name,
                "disease_name": disease_title,
                "scientific_name": info["scientific_name"],
                "score": score,
                "max_score": 8,
                "risk_level": risk_level,
                "risk_label": risk_label,
                "risk_color": risk_color,
                "factors_favorable": factors_fav,
                "factors_unfavorable": factors_unfav,
                "thresholds": fav
            })

        # Overall crop risk summary
        if highest_score >= 6:
            overall_risk = "HIGH"
            overall_color = "#e53935"
            overall_desc_en = "Current weather conditions strongly favor development or spread of one or more fungal/bacterial diseases in this crop."
            overall_desc_hi = "वर्तमान मौसमी परिस्थितियां इस फसल में फंगल या जीवाणु रोगों के पनपने के लिए अत्यधिक अनुकूल हैं।"
        elif highest_score >= 3:
            overall_risk = "MODERATE"
            overall_color = "#fb8c00"
            overall_desc_en = "Marginal microclimate favorability. Monitor fields for early visible symptoms, especially after rain or irrigation."
            overall_desc_hi = "मध्यम मौसमी अनुकूलता। विशेषकर बारिश या सिंचाई के बाद खेत में शुरुआती लक्षणों की निगरानी करें।"
        else:
            overall_risk = "LOW"
            overall_color = "#43a047"
            overall_desc_en = "Weather is currently dry or unfavorable for major foliar epidemics. Routine crop scouting is recommended."
            overall_desc_hi = "मौसम वर्तमान में सूखा और प्रमुख पर्ण रोगों के लिए प्रतिकूल है। नियमित फसल निरीक्षण जारी रखें।"

        disclaimer_en = (
            "IMPORTANT SCIENTIFIC DISTINCTION: This weather assessment measures atmospheric and microclimate "
            "FAVORABILITY for disease development. It DOES NOT detect or confirm the actual physical presence of pathogens "
            "in your field. For confirmed physical diagnosis, use the Image-Based Disease Detection module with leaf photographs."
        )
        disclaimer_hi = (
            "महत्वपूर्ण वैज्ञानिक अंतर: यह मौसम विश्लेषण केवल रोग विकास के लिए वायुमंडलीय और मौसमी 'अनुकूलता' का "
            "मूल्यांकन करता है। यह आपके खेत में रोगजनक की वास्तविक उपस्थिति की पुष्टि नहीं करता है। "
            "पुष्ट भौतिक निदान के लिए, पत्तियों की तस्वीर के साथ 'छवि-आधारित रोग पहचान' मॉड्यूल का उपयोग करें।"
        )

        return {
            "crop": crop,
            "overall_risk": overall_risk,
            "overall_color": overall_color,
            "overall_summary": overall_desc_hi if language == "hi" else overall_desc_en,
            "disease_evaluations": sorted(evaluations, key=lambda x: x["score"], reverse=True),
            "weather_snapshot": {
                "temperature": f"{temp:.1f}°C",
                "humidity": f"{rh:.0f}%",
                "condition": weather_data.get("weather_desc_hi" if language == "hi" else "weather_desc_en"),
                "rainfall_today": f"{daily_rain:.1f} mm",
                "wind_speed": f"{weather_data.get('wind_speed', 0.0):.1f} km/h"
            },
            "disclaimer": disclaimer_hi if language == "hi" else disclaimer_en
        }

    def _parse_temp_range(self, range_str: str) -> Tuple[float, float]:
        """Parses strings like '15°C - 24°C' into (15.0, 24.0)."""
        try:
            parts = range_str.replace("°C", "").split("-")
            if len(parts) == 2:
                return float(parts[0].strip()), float(parts[1].strip())
        except Exception:
            pass
        return 18.0, 28.0 # Default temperate crop pathogen range


# Singleton instance
_GLOBAL_WEATHER_SERVICE = None


def get_weather_service() -> WeatherService:
    """Returns singleton WeatherService instance."""
    global _GLOBAL_WEATHER_SERVICE
    if _GLOBAL_WEATHER_SERVICE is None:
        _GLOBAL_WEATHER_SERVICE = WeatherService()
    return _GLOBAL_WEATHER_SERVICE


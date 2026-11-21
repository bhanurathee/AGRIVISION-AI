"""
AgriVision AI - Multilingual Translation Service (English & Hindi)
===================================================================
Provides verified, phytopathologically and agriculturally accurate
translations for all UI elements, labels, buttons, navigation items,
status badges, and safety disclaimers.

Standardized Hindi Terminology:
- Crop -> फसल (Fasal)
- Disease Detection -> रोग पहचान (Rog Pehchaan)
- Severity Estimation -> रोग तीव्रता आकलन (Rog Teevrata Aakalan)
- Weather Risk -> मौसमी जोखिम (Mausami Jokhim)
- Healthy -> स्वस्थ (Swasth)
- Diseased -> रोगग्रस्त / संक्रमित (Sankramit)
- Confidence -> विश्वसनीयता / सटीकता (Vishwasniyata)
- Affected Area -> प्रभावित क्षेत्र (Prabhavit Kshetra)
"""

from typing import Dict, Any

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    # App Header & Branding
    "app_title": {
        "en": "AgriVision AI",
        "hi": "एग्रीविज़न एआई (AgriVision AI)"
    },
    "app_tagline": {
        "en": "AI-Based Crop Disease Detection & Agricultural Decision Support System",
        "hi": "एआई-आधारित फसल रोग पहचान एवं कृषि निर्णय सहायता प्रणाली"
    },
    "academic_note": {
        "en": "College Semester Project in Machine Learning | Academic Decision Support System",
        "hi": "मशीन लर्निंग सेमेस्टर प्रोजेक्ट | शैक्षणिक निर्णय सहायता प्रणाली"
    },

    # Navigation Menu
    "nav_detection": {
        "en": "Check a leaf",
        "hi": "पत्ती जाँचें"
    },
    "nav_comparison": {
        "en": "Model benchmark",
        "hi": "मॉडल बेंचमार्क"
    },
    "nav_severity": {
        "en": "Leaf damage",
        "hi": "पत्ती की क्षति"
    },
    "nav_weather": {
        "en": "Weather Risk",
        "hi": "मौसमी जोखिम (Weather Risk)"
    },
    "nav_history": {
        "en": "My scans",
        "hi": "मेरे स्कैन"
    },
    "nav_dashboard": {
        "en": "Usage insights",
        "hi": "उपयोग सारांश"
    },
    "nav_about": {
        "en": "About AgriVision",
        "hi": "AgriVision के बारे में"
    },

    # Language Selector
    "select_language": {
        "en": "Language / भाषा",
        "hi": "भाषा / Language"
    },

    # Common UI Actions
    "btn_detect": {
        "en": "Check this leaf",
        "hi": "इस पत्ती की जाँच करें"
    },
    "btn_clear": {
        "en": "Clear",
        "hi": "साफ़ करें"
    },
    "btn_delete": {
        "en": "Delete Record",
        "hi": "रिकॉर्ड हटाएं"
    },
    "btn_submit_feedback": {
        "en": "Submit Feedback",
        "hi": "प्रतिक्रिया दर्ज करें"
    },
    "btn_refresh": {
        "en": "Refresh",
        "hi": "ताज़ा करें"
    },
    "btn_download": {
        "en": "Download Report",
        "hi": "रिपोर्ट डाउनलोड करें"
    },

    # Detection Page
    "upload_heading": {
        "en": "Your leaf photo",
        "hi": "आपकी पत्ती की तस्वीर"
    },
    "upload_help": {
        "en": "Upload a close, clear photo of one leaf (JPG, JPEG, PNG).",
        "hi": "एक पत्ती की साफ़ और नज़दीक से ली गई तस्वीर अपलोड करें (JPG, JPEG, PNG)।"
    },
    "select_model": {
        "en": "Select Machine Learning Model",
        "hi": "मशीन लर्निंग मॉडल चुनें"
    },
    "select_crop_hint": {
        "en": "Select Crop Type (Optional filter)",
        "hi": "फसल का प्रकार चुनें (वैकल्पिक)"
    },
    "model_mobilenet": {
        "en": "MobileNetV2 (Transfer Learning - Best Overall)",
        "hi": "मोबाइलनेट V2 (ट्रांसफर लर्निंग - सर्वश्रेष्ठ)"
    },
    "model_cnn": {
        "en": "Custom Deep CNN (Convolutional Neural Network)",
        "hi": "कस्टम डीप सीएनएन (कनवल्शनल न्यूरल नेटवर्क)"
    },
    "model_rf": {
        "en": "Random Forest (Color Histogram + HOG Features)",
        "hi": "रैंडम फॉरेस्ट (कलर हिस्टोग्राम + एचओजी)"
    },
    "model_svm": {
        "en": "Support Vector Machine (SVM - RBF Kernel)",
        "hi": "सपोर्ट वेक्टर मशीन (SVM)"
    },

    # Results & Status Badges
    "diagnosis_result": {
        "en": "Your result",
        "hi": "आपका परिणाम"
    },
    "detected_condition": {
        "en": "Detected Condition",
        "hi": "पहचाना गया रोग / स्थिति"
    },
    "confidence_score": {
        "en": "Confidence Score",
        "hi": "विश्वसनीयता स्कोर"
    },
    "crop_label": {
        "en": "Target Crop",
        "hi": "लक्षित फसल"
    },
    "status_healthy": {
        "en": "HEALTHY LEAF",
        "hi": "स्वस्थ पत्ती"
    },
    "status_diseased": {
        "en": "DISEASE DETECTED",
        "hi": "रोग के लक्षण मिले"
    },
    "top3_title": {
        "en": "Top-3 Model Predictions",
        "hi": "शीर्ष-3 मॉडल भविष्यवाणियां"
    },

    # Severity Module
    "severity_heading": {
        "en": "Visible Damage Severity",
        "hi": "दिखाई देने वाली क्षति की गंभीरता"
    },
    "severity_metric": {
        "en": "Estimated Affected Area",
        "hi": "अनुमानित प्रभावित पत्ती क्षेत्र"
    },
    "severity_category": {
        "en": "Severity Category",
        "hi": "रोग की गंभीरता श्रेणी"
    },
    "severity_low": {
        "en": "Low Severity (< 10%)",
        "hi": "कम गंभीरता (< 10%)"
    },
    "severity_mod": {
        "en": "Moderate Severity (10% - 25%)",
        "hi": "मध्यम गंभीरता (10% - 25%)"
    },
    "severity_high": {
        "en": "High Severity (> 25%)",
        "hi": "उच्च / गंभीर (> 25%)"
    },
    "severity_disclaimer": {
        "en": "NOTE: Severity is estimated using computer vision color segmentation and is subject to shadows, glare, and leaf angle. It does not replace lab pathology tests.",
        "hi": "ध्यान दें: रोग की गंभीरता कंप्यूटर विज़न रंग विभाजन द्वारा अनुमानित है। प्रकाश और छाया से इसमें अंतर हो सकता है।"
    },

    # Explainable AI (Grad-CAM)
    "gradcam_heading": {
        "en": "Explainable AI: Why Did AI Make This Prediction? (Grad-CAM)",
        "hi": "व्याख्यात्मक एआई: एआई ने यह निर्णय क्यों लिया? (Grad-CAM हीटमैप)"
    },
    "gradcam_desc": {
        "en": "The gradient-weighted class activation map (Grad-CAM) highlights the specific pixel regions in the leaf that most strongly activated the neural network's final convolutional layer.",
        "hi": "Grad-CAM हीटमैप पत्ती के उन विशिष्ट क्षेत्रों को लाल और पीले रंगों में उजागर करता है जिन्होंने एआई मॉडल के निर्णय को सर्वाधिक प्रभावित किया।"
    },
    "original_image": {
        "en": "Original Leaf Image",
        "hi": "मूल पत्ती की तस्वीर"
    },
    "gradcam_overlay": {
        "en": "Grad-CAM Attention Heatmap",
        "hi": "Grad-CAM अटेंशन हीटमैप"
    },

    # Agronomic Knowledge
    "symptoms_title": {
        "en": "Characteristic Visible Symptoms",
        "hi": "दिखने वाले प्रमुख लक्षण"
    },
    "causes_title": {
        "en": "Causal Pathogen & Favorable Conditions",
        "hi": "कारक रोगजनक और अनुकूल परिस्थितियां"
    },
    "preventive_title": {
        "en": "Preventive Cultural Practices",
        "hi": "रोकथाम के पारंपरिक व वैज्ञानिक उपाय"
    },
    "management_title": {
        "en": "General Integrated Pest Management (IPM)",
        "hi": "एकीकृत रोग प्रबंधन सुझाव (IPM)"
    },

    # Feedback Module
    "feedback_heading": {
        "en": "Farmer Verification & Feedback",
        "hi": "किसान प्रतिक्रिया एवं सत्यापन"
    },
    "feedback_prompt": {
        "en": "Is this disease diagnosis accurate according to your field observations?",
        "hi": "क्या आपके अवलोकन के अनुसार यह रोग पहचान सही है?"
    },
    "feedback_correct": {
        "en": "Correct Prediction",
        "hi": "सही पहचान (Correct)"
    },
    "feedback_incorrect": {
        "en": "Incorrect Prediction",
        "hi": "गलत पहचान (Incorrect)"
    },
    "feedback_notsure": {
        "en": "Not Sure",
        "hi": "सुनिश्चित नहीं (Not Sure)"
    },
    "feedback_notes": {
        "en": "Additional field notes (e.g., crop age, weather, symptoms)",
        "hi": "अतिरिक्त टिप्पणियाँ (जैसे फसल की उम्र, मौसम, अन्य लक्षण)"
    },
    "feedback_success": {
        "en": "Thank you! Your feedback has been safely logged in the SQLite repository for agronomic review.",
        "hi": "धन्यवाद! आपकी प्रतिक्रिया कृषि समीक्षा के लिए डेटाबेस में सुरक्षित दर्ज कर ली गई है।"
    },

    # Weather Risk Page
    "weather_heading": {
        "en": "Weather Risk Assessment",
        "hi": "मौसम जोखिम आकलन"
    },
    "location_input": {
        "en": "Enter City or Region Name (e.g., Ludhiana, Nashik, Karnal)",
        "hi": "शहर या क्षेत्र का नाम दर्ज करें (उदा. करनाल, नासिक, लुधियाना)"
    },
    "weather_temp": {
        "en": "Temperature",
        "hi": "तापमान"
    },
    "weather_humidity": {
        "en": "Relative Humidity",
        "hi": "सापेक्ष आर्द्रता"
    },
    "weather_rain": {
        "en": "Rainfall Today",
        "hi": "आज की बारिश"
    },
    "weather_wind": {
        "en": "Wind Speed",
        "hi": "हवा की गति"
    },
    "weather_risk_level": {
        "en": "Environmental Risk Level",
        "hi": "पर्यावरणीय जोखिम स्तर"
    },

    # Model Comparison Page
    "comparison_heading": {
        "en": "Model Benchmark",
        "hi": "मॉडल बेंचमार्क"
    },
    "comparison_sub": {
        "en": "Compare accuracy, macro F1, and speed across the four trained models.",
        "hi": "चार प्रशिक्षित मॉडलों की सटीकता, मैक्रो F1 और गति की तुलना करें।"
    },

    # History Page
    "history_heading": {
        "en": "Scan History",
        "hi": "स्कैन इतिहास"
    },
    "filter_by_crop": {
        "en": "Filter by Crop",
        "hi": "फसल अनुसार छांटें"
    },
    "no_records": {
        "en": "No prediction records found in the database. Analyze some leaf images to populate history!",
        "hi": "डेटाबेस में कोई रिकॉर्ड नहीं मिला। इतिहास देखने के लिए पत्ती की फोटो का विश्लेषण करें!"
    },

    # Global Disclaimer
    "global_disclaimer": {
        "en": "ACADEMIC ADVISORY: AgriVision AI is an educational decision-support project developed for the Machine Learning semester curriculum. It does NOT substitute certified agricultural extension officers or lab phytopathology tests. Always consult your nearest Krishi Vigyan Kendra (KVK) before applying agrochemicals.",
        "hi": "शैक्षणिक सूचना: एग्रीविज़न एआई मशीन लर्निंग विषय के तहत विकसित एक निर्णय-सहायता परियोजना है। यह प्रमाणित कृषि वैज्ञानिकों अथवा प्रयोगशाला परीक्षणों का विकल्प नहीं है। किसी भी कीटनाशक के छिड़काव से पूर्व निकटतम कृषि विज्ञान केंद्र (KVK) से परामर्श अवश्य लें।"
    }
}


class TranslationService:
    """Provides bilingual English and Hindi localization."""

    @staticmethod
    def t(key: str, lang: str = "en") -> str:
        """Retrieves localized text string for key in requested language."""
        lang_code = lang.lower() if lang else "en"
        if lang_code not in ("en", "hi"):
            lang_code = "en"
        entry = TRANSLATIONS.get(key)
        if not entry:
            return key
        return entry.get(lang_code, entry.get("en", key))

    @staticmethod
    def get_supported_languages() -> Dict[str, str]:
        """Returns map of language codes to display names."""
        return {
            "en": "English",
            "hi": "हिन्दी (Hindi)"
        }


# Singleton helper
_GLOBAL_TRANSLATION_SERVICE = None


def get_translation_service() -> TranslationService:
    global _GLOBAL_TRANSLATION_SERVICE
    if _GLOBAL_TRANSLATION_SERVICE is None:
        _GLOBAL_TRANSLATION_SERVICE = TranslationService()
    return _GLOBAL_TRANSLATION_SERVICE


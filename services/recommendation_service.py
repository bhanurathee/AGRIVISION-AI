"""
AgriVision AI - Agricultural Disease Knowledge Base & Recommendations
=====================================================================
Structured, phytopathologically verified agricultural knowledge repository
covering all 18 crop-condition classes across the 6 target crops:
Tomato, Potato, Corn, Apple, Rice, Wheat.

Stores:
- Disease common name and causal pathogen (scientific name)
- Agronomic description & pathology
- Characteristic visible symptoms on foliage
- Primary transmission and causal factors
- Favorable weather/environmental conditions (temp, RH, leaf wetness)
- Preventive cultural practices
- General management & biological control recommendations
- Standard agricultural safety and extension service disclaimers
- Bilingual English and verified Hindi agricultural terminology
"""

from typing import Dict, List, Optional

DISEASE_KNOWLEDGE_BASE: Dict[str, Dict] = {
    # ---------------- APPLE ----------------
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease_name": "Apple Scab",
        "scientific_name": "Venturia inaequalis (Fungus)",
        "hindi_name": "सेब का पपड़ी रोग (एप्पल स्कैब)",
        "description": "A destructive fungal disease affecting apple foliage and fruit, causing premature defoliation and severe fruit deformation.",
        "symptoms": [
            "Olive-green to dull velvety-brown circular spots on the upper leaf surface.",
            "Lesions turn dark olive-black and develop raised or puckered margins as they age.",
            "Severe infection leads to leaf curling, chlorosis, and premature leaf drop.",
            "Cork-like scabby lesions develop on fruit surfaces."
        ],
        "possible_causes": [
            "Overwintering ascospores surviving in infected fallen leaf litter from the previous season.",
            "Windborne or rain-splash dissemination of secondary conidia.",
            "High tree canopy density limiting air movement and sunlight penetration."
        ],
        "favorable_conditions": {
            "temperature_range": "15°C - 24°C",
            "relative_humidity_min": 85,
            "leaf_wetness_hours": 9,
            "season": "Spring and early summer during bud break and leaf emergence"
        },
        "preventive_measures": [
            "Shred or remove fallen leaves in autumn using flail mowers to accelerate decomposition of overwintering inoculum.",
            "Prune tree canopies annually to improve internal air circulation and rapid foliage drying.",
            "Plant resistant apple varieties (e.g., Enterprise, Liberty, Prima) where commercially viable.",
            "Avoid overhead irrigation; use drip or micro-sprinkler systems at ground level."
        ],
        "general_management": [
            "Apply approved copper-based or sulfur sprays during early green-tip stages as preventive protection.",
            "Incorporate beneficial biological control agents such as Trichoderma harzianum or Bacillus subtilis.",
            "Inspect orchards regularly following sustained wetting periods in spring."
        ],
        "hindi": {
            "description": "यह सेब की पत्तियों और फलों को प्रभावित करने वाला एक गंभीर फफूंद रोग है, जिससे पत्तियां समय से पहले गिर जाती हैं।",
            "symptoms": [
                "पत्तियों की ऊपरी सतह पर जैतून जैसे हरे या मखमली भूरे रंग के गोल धब्बे।",
                "धब्बे समय के साथ काले और खुरदुरे हो जाते हैं।",
                "पत्तियों का मुड़ना और समय से पहले झड़ जाना।"
            ],
            "preventive_measures": [
                "शरद ऋतु में गिरी हुई पत्तियों को नष्ट करें ताकि फफूंद के बीजाणु न पनप सकें।",
                "हवा और धूप के लिए पेड़ों की समय पर छंटाई (प्रूनिंग) करें।",
                "ड्रिप सिंचाई का उपयोग करें, पत्तियों पर पानी के छिड़काव से बचें।"
            ],
            "general_management": [
                "शुरुआती कलियों के समय जैविक कवकनाशी या कॉपर सल्फेट का छिड़काव करें।",
                "रोग प्रतिरोधी किस्मों का चयन करें।"
            ]
        }
    },

    "Apple___Black_rot": {
        "crop": "Apple",
        "disease_name": "Apple Black Rot (Frogeye Leaf Spot)",
        "scientific_name": "Botryosphaeria obtusa (Fungus)",
        "hindi_name": "सेब का ब्लैक रॉट (मेंढक आंख धब्बा)",
        "description": "A complex fungal disorder affecting apple leaves, branches (cankers), and fruit, commonly known as frogeye leaf spot on foliage.",
        "symptoms": [
            "Small purple spots appear on leaves that enlarge into circular lesions with tan centers and dark purple margins ('frogeye' appearance).",
            "Tiny black pycnidia (spore-bearing bodies) may be visible within the center of mature lesions.",
            "Bark cankers on limbs that turn sunken and reddish-brown."
        ],
        "possible_causes": [
            "Pathogen enters through pruning wounds, winter frost cracks, or fire blight injuries.",
            "Spores spread from dead wood and mummified fruit left hanging on trees."
        ],
        "favorable_conditions": {
            "temperature_range": "20°C - 28°C",
            "relative_humidity_min": 80,
            "leaf_wetness_hours": 6,
            "season": "Warm, humid periods from petal fall through mid-summer"
        },
        "preventive_measures": [
            "Prune out all dead or diseased twigs and cankered branches at least 15 cm below visible infection.",
            "Remove all mummified fruit from trees and orchard floor during winter sanitation.",
            "Disinfect pruning shears with 70% alcohol between cuts."
        ],
        "general_management": [
            "Maintain optimal orchard tree vigor through balanced potassium and nitrogen fertilization.",
            "Apply protective bio-fungicides during the primary infection window from tight cluster to petal fall."
        ],
        "hindi": {
            "description": "यह एक फफूंद जनित रोग है जो सेब की पत्तियों पर 'मेंढक आंख' जैसे धब्बे बनाता है और तनों में घाव पैदा करता है।",
            "symptoms": [
                "पत्तियों पर छोटे बैंगनी धब्बे जो बीच में हल्के भूरे और किनारों पर गहरे बैंगनी हो जाते हैं।",
                "तनों पर काले, धंसे हुए घाव।",
                "फलों का सड़ना और सूखना।"
            ],
            "preventive_measures": [
                "सूखी और रोगग्रस्त टहनियों को काटकर जला दें।",
                "पेड़ों पर लटके सूखे और सड़े फलों (ममी) को हटा दें।",
                "छंटाई के औजारों को नियमित रूप से कीटाणुरहित करें।"
            ],
            "general_management": [
                "संतुलित खाद और पोषण प्रबंधन अपनाएं।",
                "संक्रमण के समय विशेषज्ञ की सलाह से कवकनाशी का प्रयोग करें।"
            ]
        }
    },

    "Apple___healthy": {
        "crop": "Apple",
        "disease_name": "Healthy Apple Foliage",
        "scientific_name": "Malus domestica (Healthy)",
        "hindi_name": "स्वस्थ सेब की पत्तियां",
        "description": "Foliage exhibits vigorous chlorophyll pigmentation, uniform laminar texture, and robust vascular venation with no pathological lesions.",
        "symptoms": [
            "Uniform vibrant green coloration across upper and lower surfaces.",
            "Intact serrated leaf margins without chlorosis or necrosis.",
            "Normal turgidity, vigorous petiole attachment, and absence of pustules."
        ],
        "possible_causes": ["Optimal agronomic conditions and absence of fungal pathogens."],
        "favorable_conditions": {
            "temperature_range": "15°C - 25°C",
            "relative_humidity_min": 50,
            "leaf_wetness_hours": 0,
            "season": "All vegetative stages"
        },
        "preventive_measures": [
            "Continue routine scout monitoring every 7-10 days.",
            "Maintain balanced soil nutrition based on periodic leaf tissue and soil testing.",
            "Maintain proper canopy pruning to sustain sunlight penetration."
        ],
        "general_management": [
            "No chemical or corrective interventions required.",
            "Ensure regular irrigation matching orchard evapotranspiration demands."
        ],
        "hindi": {
            "description": "पत्तियां पूरी तरह स्वस्थ हैं। इनमें सामान्य हरा रंग और मजबूत संरचना है। कोई रोग नहीं है।",
            "symptoms": ["स्वस्थ और समान हरा रंग।", "पत्तियों के किनारों पर कोई पीलापन या सूखापन नहीं।"],
            "preventive_measures": ["खेत की नियमित निगरानी रखें।", "संतुलित सिंचाई और खाद जारी रखें।"],
            "general_management": ["किसी रासायनिक उपचार की आवश्यकता नहीं है।"]
        }
    },

    # ---------------- CORN (MAIZE) ----------------
    "Corn___Common_rust": {
        "crop": "Corn",
        "disease_name": "Corn Common Rust",
        "scientific_name": "Puccinia sorghi (Fungus)",
        "hindi_name": "मक्के का सामान्य रतुआ (कॉमन रस्ट)",
        "description": "A widespread fungal foliar infection of maize characterized by distinctive powdery cinnamon-brown pustules on both leaf surfaces.",
        "symptoms": [
            "Small, oval to elongate cinnamon-brown to golden pustules on both upper and lower leaf surfaces.",
            "Pustules rupture the leaf epidermis, releasing powdery rust-colored urediniospores.",
            "Surrounding leaf tissue becomes chlorotic; severe infection leads to leaf death and reduced grain fill."
        ],
        "possible_causes": [
            "Airborne urediniospores carried northward by prevailing storm systems from warmer southern regions.",
            "Prolonged periods of heavy dews and cool-to-moderate temperatures."
        ],
        "favorable_conditions": {
            "temperature_range": "16°C - 25°C",
            "relative_humidity_min": 95,
            "leaf_wetness_hours": 6,
            "season": "Mid to late vegetative and tasseling stages"
        },
        "preventive_measures": [
            "Plant corn hybrids possessing genetic resistance (Rp single-gene resistance or partial adult-plant resistance).",
            "Plant early in the season to allow crops to mature before spore flights peak.",
            "Maintain balanced nitrogen-potassium soil ratios to prevent excessive succulent tissue growth."
        ],
        "general_management": [
            "Scout weekly starting before tasseling; count pustules on leaves at and above the ear level.",
            "Consider bio-fungicides or approved systemic fungicides if pustules cover >10% of ear-leaf area before silking."
        ],
        "hindi": {
            "description": "यह मक्के का एक सामान्य फफूंद रोग है जिसमें पत्तियों के दोनों तरफ भूरे-नारंगी पाउडर वाले दाने बनते हैं।",
            "symptoms": [
                "पत्तियों की दोनों सतहों पर अंडाकार दालचीनी जैसे भूरे दाने (पुस्तूल)।",
                "छूने पर पत्तियों से भूरे रंग का पाउडर जैसा बीजाणु निकलता है।",
                "पत्तियों का पीला पड़ना और समय से पहले सूखना।"
            ],
            "preventive_measures": [
                "रोग प्रतिरोधी मक्का संकर (हाइब्रिड) किस्मों की बुवाई करें।",
                "मौसम की शुरुआत में जल्दी बुवाई करें ताकि फसल संक्रमण से पहले मजबूत हो जाए।",
                "नाइट्रोजन का अत्यधिक उपयोग न करें, पोटाश संतुलित मात्रा में दें।"
            ],
            "general_management": [
                "भुट्टे बनने के समय पत्तियों की नियमित जांच करें।",
                "संक्रमण अधिक होने पर नजदीकी कृषि केंद्र से परामर्श लें।"
            ]
        }
    },

    "Corn___Northern_Leaf_Blight": {
        "crop": "Corn",
        "disease_name": "Corn Northern Leaf Blight (NLB)",
        "scientific_name": "Exserohilum turcicum (Fungus)",
        "hindi_name": "मक्के का उत्तरी पत्ती झुलसा (एनएलबी)",
        "description": "A major foliar disease of maize causing extensive long, elliptical necrotic blighted lesions that drastically reduce photosynthesis.",
        "symptoms": [
            "Long, elliptical, cigar-shaped grayish-green to tan lesions measuring 2.5 to 15 cm in length.",
            "Dark, olive-green fungal sporulation develops within the lesion centers under damp conditions.",
            "Lesions coalesce, blighting entire leaves and resulting in significant ear fill reduction."
        ],
        "possible_causes": [
            "Fungus overwinters as mycelia and chlamydospores in infected corn crop residue.",
            "Conidia splashed by raindrops or carried by wind onto lower leaves."
        ],
        "favorable_conditions": {
            "temperature_range": "18°C - 27°C",
            "relative_humidity_min": 90,
            "leaf_wetness_hours": 6,
            "season": "Tasseling to dent stage during extended humid, overcast weather"
        },
        "preventive_measures": [
            "Select resistant hybrids carrying Ht resistance genes.",
            "Rotate corn with non-host crops (soybean, legumes, or sunflower) for at least one year.",
            "Incorporate crop residue into the soil with conservation tillage to accelerate fungal decay."
        ],
        "general_management": [
            "Monitor lower leaves from V8 stage through pollination.",
            "Avoid overhead irrigation in the evening to reduce overnight leaf surface wetness."
        ],
        "hindi": {
            "description": "मक्के का एक मुख्य रोग है जिसमें पत्तियों पर सिगार के आकार के लंबे भूरे-धूसर धब्बे बन जाते हैं।",
            "symptoms": [
                "पत्तियों पर 2 से 15 सेमी लंबे, सिगार के आकार के धूसर या भूरे धब्बे।",
                "नमी के मौसम में धब्बों के बीच में गहरा हरा या काला फफूंद जम जाता है।",
                "पूरी पत्ती सूख जाती है और दानों का भराव कम हो जाता है।"
            ],
            "preventive_measures": [
                "प्रतिरोधी किस्मों की बुवाई करें।",
                "फसल चक्र अपनाएं (मक्के के बाद दालें या तिलहन लगाएं)।",
                "फसल अवशेषों को खेत में गहरा जोतकर नष्ट करें।"
            ],
            "general_management": [
                "शाम के समय सिंचाई से बचें ताकि पत्तियों पर रात भर नमी न रहे।"
            ]
        }
    },

    "Corn___healthy": {
        "crop": "Corn",
        "disease_name": "Healthy Corn Foliage",
        "scientific_name": "Zea mays (Healthy)",
        "hindi_name": "स्वस्थ मक्के की पत्तियां",
        "description": "Vigorous, elongated lanceolate leaf blades with clear parallel venation, uniform dark green color, and no fungal pustules or blight lesions.",
        "symptoms": ["Uniform deep green color.", "Smooth blade edges without marginal necrosis.", "Clear, distinct midrib without discoloration."],
        "possible_causes": ["Favorable agronomic conditions and absence of fungal pathogens."],
        "favorable_conditions": {
            "temperature_range": "20°C - 30°C",
            "relative_humidity_min": 60,
            "leaf_wetness_hours": 0,
            "season": "All growth stages"
        },
        "preventive_measures": ["Maintain balanced nitrogen-phosphorus-potassium nutrition.", "Conduct periodic scouting for pest pressure."],
        "general_management": ["Maintain routine crop management and adequate soil moisture during silking and grain filling."],
        "hindi": {
            "description": "मक्के की पत्तियां पूरी तरह स्वस्थ हैं, गहरी हरी हैं और किसी भी बीमारी से मुक्त हैं।",
            "symptoms": ["गहरा हरा रंग।", "पत्ती की सतह पर कोई धब्बा या फफोला नहीं।"],
            "preventive_measures": ["संतुलित उर्वरक (एनपीके) का प्रयोग जारी रखें।"],
            "general_management": ["दाने भरते समय पर्याप्त नमी बनाए रखें।"]
        }
    },

    # ---------------- POTATO ----------------
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease_name": "Potato Early Blight",
        "scientific_name": "Alternaria solani (Fungus)",
        "hindi_name": "आलू का अगेती झुलसा",
        "description": "A common fungal disease causing dark brown to black spots with concentric rings, typically attacking older, stressed lower leaves first.",
        "symptoms": [
            "Small, dark circular spots that expand and develop distinctive concentric rings ('target-board' pattern).",
            "A chlorotic (yellow) halo frequently surrounds each lesion.",
            "Severely infected lower leaves turn yellow, senesce prematurely, and drop."
        ],
        "possible_causes": [
            "Overwinters in solanaceous plant residue, infected tubers, and alternative nightshade weeds.",
            "Favored by alternating wet and dry weather cycles."
        ],
        "favorable_conditions": {
            "temperature_range": "24°C - 30°C",
            "relative_humidity_min": 85,
            "leaf_wetness_hours": 8,
            "season": "Mid to late season when vines are bulking and tubers are sizing"
        },
        "preventive_measures": [
            "Practice minimum 2-3 year crop rotation away from solanaceous crops (tomato, potato, eggplant).",
            "Maintain optimal plant nutrition; plants stressed for nitrogen or potassium are far more susceptible.",
            "Use certified disease-free seed tubers.",
            "Ensure wide plant spacing to facilitate rapid canopy drying."
        ],
        "general_management": [
            "Irrigate in early morning to allow leaves to dry rapidly during daylight.",
            "Apply approved protective bio-agents (Trichoderma viride or Bacillus amyloliquefaciens).",
            "Remove and destroy infected vine debris after harvest."
        ],
        "hindi": {
            "description": "आलू का यह फफूंद रोग पत्तियों पर चक्राकार (गोल छल्लेदार) भूरे-काले धब्बे बनाता है।",
            "symptoms": [
                "पत्तियों पर गोल धब्बे जिनमें गोल छल्ले (टारगेट बोर्ड जैसे) दिखाई देते हैं।",
                "धब्बे के चारों ओर पीला घेरा बन जाता है।",
                "निचली पुरानी पत्तियां पहले पीली होकर सूखने लगती हैं।"
            ],
            "preventive_measures": [
                "प्रमाणित और रोगमुक्त आलू बीज का ही उपयोग करें।",
                "टमाटर, आलू, बैंगन के साथ फसल चक्र न अपनाएं (कम से कम 2-3 साल का अंतर रखें)।",
                "संतुलित खाद दें, क्योंकि कमजोर पौधे में यह रोग तेजी से फैलता है।"
            ],
            "general_management": [
                "सुबह के समय सिंचाई करें ताकि धूप से पत्तियां जल्दी सूख जाएं।",
                "रोग की शुरुआत में ट्राइकोडर्मा जैसे जैविक कवकनाशी का प्रयोग करें।"
            ]
        }
    },

    "Potato___Late_blight": {
        "crop": "Potato",
        "disease_name": "Potato Late Blight",
        "scientific_name": "Phytophthora infestans (Oomycete)",
        "hindi_name": "आलू का पछेती झुलसा",
        "description": "A devastating water-mold disease capable of destroying entire fields within days under cool, humid conditions.",
        "symptoms": [
            "Pale green, water-soaked irregular spots on leaves that rapidly enlarge into dark brown-black necrotic lesions.",
            "Delicate white cottony mildew growth visible on the underside of leaves along the lesion margins in humid conditions.",
            "Rapid stem collapse, foul-smelling foliage decay, and reddish-brown dry rot in tubers."
        ],
        "possible_causes": [
            "Infected seed tubers, cull piles, and volunteer potato plants.",
            "Airborne sporangia capable of traveling miles on moist winds."
        ],
        "favorable_conditions": {
            "temperature_range": "10°C - 20°C",
            "relative_humidity_min": 90,
            "leaf_wetness_hours": 10,
            "season": "Cool, cloudy, foggy, or persistently rainy periods"
        },
        "preventive_measures": [
            "Plant certified late-blight-free seed potatoes.",
            "Destroy all cull piles and volunteer potato sprouts before the growing season.",
            "Select resistant cultivars where available.",
            "Hilling up soil over developing tubers protects them from washed-down spores."
        ],
        "general_management": [
            "Immediate preventative intervention upon first regional forecast advisory.",
            "If severe infection occurs, kill vine tops (haulm destruction) before harvest to prevent tuber contamination.",
            "Consult local agricultural extension (KVK) immediately for emergency localized containment protocols."
        ],
        "hindi": {
            "description": "आलू का सबसे विनाशकारी रोग, जो ठंडे और नम मौसम में पूरी फसल को कुछ ही दिनों में नष्ट कर सकता है।",
            "symptoms": [
                "पत्तियों पर पानी से भीगे जैसे अनियंत्रित भूरे-काले धब्बे।",
                "नमी में पत्ती की निचली सतह पर सफेद रुई जैसा फफूंद दिखाई देना।",
                "तनों का गलना और सड़े हुए पौधों से दुर्गंध आना।"
            ],
            "preventive_measures": [
                "रोगमुक्त और प्रमाणित बीज का प्रयोग करें।",
                "खेत के आसपास फेंके गए सड़े आलू के ढेरों को नष्ट करें।",
                "कंदों को मिट्टी से अच्छी तरह ढकें (मिट्टी चढ़ाना)।"
            ],
            "general_management": [
                "बादल छाए रहने और ठंडी-नम हवाओं में तुरंत कृषि विशेषज्ञ से संपर्क करें।",
                "खुदाई से पहले प्रभावित बेलों को काट दें ताकि आलू के कंद सुरक्षित रहें।"
            ]
        }
    },

    "Potato___healthy": {
        "crop": "Potato",
        "disease_name": "Healthy Potato Foliage",
        "scientific_name": "Solanum tuberosum (Healthy)",
        "hindi_name": "स्वस्थ आलू की पत्तियां",
        "description": "Compound foliage displays vibrant, uniform dark green leaflets with no water-soaked lesions, target spots, or fungal mildew.",
        "symptoms": ["Uniform green leaves without chlorosis or necrosis.", "Crisp leaflet margins without curling.", "Vigorous erect stems."],
        "possible_causes": ["Absence of bacterial/fungal pathogens and optimal agronomy."],
        "favorable_conditions": {
            "temperature_range": "15°C - 22°C",
            "relative_humidity_min": 60,
            "leaf_wetness_hours": 0,
            "season": "All vegetative stages"
        },
        "preventive_measures": ["Scout fields twice weekly during cool/humid weather.", "Ensure balanced potassium and phosphorus application."],
        "general_management": ["Maintain routine irrigation and hill up soil around roots."],
        "hindi": {
            "description": "आलू की पत्तियां पूरी तरह स्वस्थ और हरी-भरी हैं।",
            "symptoms": ["स्वस्थ हरा रंग और मजबूत तने।"],
            "preventive_measures": ["नियमित निगरानी रखें और खरपतवार नियंत्रण बनाए रखें।"],
            "general_management": ["पर्याप्त सिंचाई और मिट्टी चढ़ाने का कार्य जारी रखें।"]
        }
    },

    # ---------------- RICE ----------------
    "Rice___Brown_Spot": {
        "crop": "Rice",
        "disease_name": "Rice Brown Spot",
        "scientific_name": "Bipolaris oryzae (Fungus)",
        "hindi_name": "धान का भूरा धब्बा रोग (ब्राउन स्पॉट)",
        "description": "A serious fungal disease of rice associated with nutrient-deficient soils, causing circular to oval brown spots with grey centers on leaves.",
        "symptoms": [
            "Small, circular to oval, reddish-brown to dark brown spots uniformly scattered across leaf blades.",
            "Older spots have a distinct light brown or greyish-white center with a dark reddish-brown margin.",
            "Yellow halo visible around expanding spots; severely infected seedlings become blighted and stunted."
        ],
        "possible_causes": [
            "Seed-borne and soil-borne fungal inoculum surviving on crop stubble.",
            "Prevalent in soils deficient in silicon, potassium, or nitrogen, or in water-stressed soils."
        ],
        "favorable_conditions": {
            "temperature_range": "25°C - 32°C",
            "relative_humidity_min": 90,
            "leaf_wetness_hours": 8,
            "season": "Seedling to milky grain stage, particularly during drought stress"
        },
        "preventive_measures": [
            "Use certified clean seed; treat seeds with hot water (52°C-54°C for 15 min) or biocontrol agents.",
            "Apply balanced fertilizer; correct soil deficiencies in potassium, phosphorus, and silicon.",
            "Ensure proper water management; avoid prolonged drought stress in paddy fields."
        ],
        "general_management": [
            "Apply silicate fertilizers (calcium silicate) to strengthen leaf epidermis against fungal penetration.",
            "Spray bio-fungicide formulations (Pseudomonas fluorescens) at seedling and tillering stages."
        ],
        "hindi": {
            "description": "धान का यह रोग कमजोर और पोषक तत्वों की कमी वाली मिट्टी में अधिक फैलता है। पत्तियों पर भूरे धब्बे बनते हैं।",
            "symptoms": [
                "पत्तियों पर छोटे, गोल या अंडाकार लाल-भूरे रंग के धब्बे।",
                "पुराने धब्बों के बीच में हल्का धूसर रंग और किनारा गहरा भूरा होता है।",
                "गंभीर संक्रमण में पत्तियां पीली होकर सूखने लगती हैं।"
            ],
            "preventive_measures": [
                "प्रमाणित बीजों का प्रयोग करें और बीज शोधन अवश्य करें।",
                "खेत में पोटाश और जिंक की कमी न होने दें।",
                "धान के खेत में पानी की गंभीर कमी (सूखा) न होने दें।"
            ],
            "general_management": [
                "स्यूडोमोनास जैसे जैविक घोल का छिड़काव करें।",
                "उर्वरकों का संतुलित उपयोग करें।"
            ]
        }
    },

    "Rice___Leaf_Blast": {
        "crop": "Rice",
        "disease_name": "Rice Leaf Blast",
        "scientific_name": "Magnaporthe oryzae (Fungus)",
        "hindi_name": "धान का ब्लास्ट रोग (झोंका रोग)",
        "description": "The most catastrophic fungal disease of rice worldwide, causing distinctive spindle/diamond-shaped lesions that can kill entire hills.",
        "symptoms": [
            "Spindle-shaped (diamond-shaped) lesions with pointed ends, greyish or whitish centers, and brown to reddish-brown margins.",
            "Lesions expand rapidly and coalesce, causing entire leaves to scorch and wither ('blast' appearance).",
            "Also affects node (node blast) and panicle neck (neck blast), causing complete grain sterility."
        ],
        "possible_causes": [
            "Windborne conidial spores traveling long distances.",
            "Excessive nitrogenous fertilization creating lush, succulent, highly susceptible tissues."
        ],
        "favorable_conditions": {
            "temperature_range": "20°C - 26°C",
            "relative_humidity_min": 92,
            "leaf_wetness_hours": 10,
            "season": "Cloudy, rainy weather with cool night temperatures and high relative humidity"
        },
        "preventive_measures": [
            "Avoid excessive or split-less nitrogen applications; split nitrogen into 3-4 balanced doses.",
            "Plant blast-resistant paddy varieties tailored to your regional agro-climatic zone.",
            "Maintain continuous shallow flooding; do not let the field dry out completely during vegetative growth.",
            "Adjust planting dates to avoid heading during peak cool, humid seasons."
        ],
        "general_management": [
            "Treat seed with Trichoderma harzianum or approved bio-inoculants before sowing.",
            "Apply silica amendments to enhance physical resistance of plant cell walls.",
            "Contact your local Krishi Vigyan Kendra (KVK) immediately upon sighting diamond-shaped lesions."
        ],
        "hindi": {
            "description": "धान का सबसे खतरनाक रोग जिसे 'झोंका रोग' भी कहते हैं। इसमें पत्तियां झुलसकर जलने जैसी हो जाती हैं।",
            "symptoms": [
                "पत्तियों पर नाव या आंख के आकार के (दोनों सिरों पर नुकीले) धब्बे, जिनके बीच का हिस्सा राख जैसा धूसर और किनारे भूरे होते हैं।",
                "धब्बे आपस में मिलकर पूरी पत्ती को झुलसा देते हैं।",
                "बाली की गर्दन पर लगने से दाने नहीं बनते (नेक ब्लास्ट)।"
            ],
            "preventive_measures": [
                "खेत में यूरिया (नाइट्रोजन) का अधिक इस्तेमाल बिल्कुल न करें; इसे किस्तों में दें।",
                "ब्लास्ट प्रतिरोधी धान की किस्मों का चयन करें।",
                "खेत में पर्याप्त नमी बनाए रखें, खेत को सूखने न दें।"
            ],
            "general_management": [
                "बीजोपचार अवश्य करें।",
                "शुरुआती लक्षण दिखते ही कृषि वैज्ञानिक से सलाह लेकर उपचार करें।"
            ]
        }
    },

    "Rice___healthy": {
        "crop": "Rice",
        "disease_name": "Healthy Rice Foliage",
        "scientific_name": "Oryza sativa (Healthy)",
        "hindi_name": "स्वस्थ धान की पत्तियां",
        "description": "Erect, slender linear leaf blades displaying vibrant green pigmentation, strong tillering vigor, and no blast or brown spot lesions.",
        "symptoms": ["Vibrant emerald green linear blades.", "Smooth edges without necrotic tip-burn.", "Strong, healthy tillers."],
        "possible_causes": ["Balanced fertilization and proper standing water management."],
        "favorable_conditions": {
            "temperature_range": "22°C - 32°C",
            "relative_humidity_min": 70,
            "leaf_wetness_hours": 0,
            "season": "All growth phases"
        },
        "preventive_measures": ["Maintain water level at 2-5 cm.", "Monitor for stem borers and brown planthoppers."],
        "general_management": ["Continue balanced micro-nutrient and macro-nutrient management."],
        "hindi": {
            "description": "धान की पत्तियां स्वस्थ, हरी और मजबूत हैं।",
            "symptoms": ["चमकदार हरा रंग, मजबूत कल्ले और कोई धब्बा नहीं।"],
            "preventive_measures": ["खेत में उचित जल स्तर बनाए रखें।"],
            "general_management": ["संतुलित खाद प्रबंधन जारी रखें।"]
        }
    },

    # ---------------- TOMATO ----------------
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease_name": "Tomato Early Blight",
        "scientific_name": "Alternaria solani (Fungus)",
        "hindi_name": "टमाटर का अगेती झुलसा",
        "description": "A destructive foliar fungal disease causing characteristic target-like concentric rings on older lower leaves, eventually moving upward.",
        "symptoms": [
            "Circular brown-to-black spots with distinct concentric rings (target pattern) on older foliage.",
            "Extensive bright yellow chlorotic halos developing around lesions.",
            "Premature defoliation exposing fruit to sunscald; dark leathery sunken lesions on stems and fruit stem-end."
        ],
        "possible_causes": [
            "Overwintering fungal mycelium in solanaceous plant residue and solanaceous weed hosts.",
            "Rain-splash or sprinkler irrigation splashing soil-borne spores onto lower leaves."
        ],
        "favorable_conditions": {
            "temperature_range": "24°C - 29°C",
            "relative_humidity_min": 85,
            "leaf_wetness_hours": 8,
            "season": "Mid-summer to late harvest during warm, humid conditions"
        },
        "preventive_measures": [
            "Stake or trellis tomato plants to keep foliage off the ground and improve air flow.",
            "Apply organic mulch (straw or plastic) around plant bases to prevent soil splashing onto bottom leaves.",
            "Prune off the lowest 20-30 cm of leaves once plants are established to eliminate splash targets.",
            "Use drip irrigation; never wet tomato foliage with overhead sprinklers."
        ],
        "general_management": [
            "Remove and destroy infected lower leaves at first detection.",
            "Apply preventive bio-fungicides (Bacillus subtilis, copper hydroxide) early in the season.",
            "Rotate crops for at least 3 years away from tomatoes, potatoes, and peppers."
        ],
        "hindi": {
            "description": "टमाटर का यह रोग निचली पुरानी पत्तियों पर चक्राकार (छल्लेदार) भूरे-काले धब्बे बनाता है।",
            "symptoms": [
                "पत्तियों पर गोल धब्बे जिनमें छल्ले (निशाने जैसा आकार) होते हैं।",
                "धब्बे के आसपास पत्ती पीली पड़ जाती है।",
                "पत्तियां गिर जाती हैं जिससे टमाटर पर धूप का असर (सनस्कैल्ड) होता है।"
            ],
            "preventive_measures": [
                "पौधों को डंडों (मचान/स्टेकिंग) से सहारा देकर ऊपर रखें ताकि पत्तियां जमीन से न छुएं।",
                "जमीन पर पुआल या प्लास्टिक मल्चिंग बिछाएं ताकि मिट्टी के छींटे पत्तियों पर न पड़ें।",
                "ड्रिप सिंचाई करें, ऊपर से पानी न छिड़कें।"
            ],
            "general_management": [
                "रोगग्रस्त निचली पत्तियों को तोड़कर खेत से दूर नष्ट करें।",
                "फसल चक्र अपनाएं (3 साल तक उस खेत में टमाटर, आलू न लगाएं)।"
            ]
        }
    },

    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease_name": "Tomato Late Blight",
        "scientific_name": "Phytophthora infestans (Oomycete)",
        "hindi_name": "टमाटर का पछेती झुलसा",
        "description": "A rapid and devastating water-mold disease of tomatoes that causes dark water-soaked lesions, stem girdling, and complete foliage rot.",
        "symptoms": [
            "Large, irregular, water-soaked, olive-green to greasy dark-brown lesions on leaves.",
            "White velvety fungal sporulation on leaf undersides in wet, humid conditions.",
            "Stems develop dark brown-to-black greasy cankers; green and ripe fruit develop firm, bumpy golden-brown rot."
        ],
        "possible_causes": [
            "Windborne sporangia originating from infected neighboring fields, infected potato volunteer plants, or transplants.",
            "Continuous periods of rain, persistent fog, and cool temperatures."
        ],
        "favorable_conditions": {
            "temperature_range": "15°C - 21°C",
            "relative_humidity_min": 90,
            "leaf_wetness_hours": 10,
            "season": "Cool, overcast, and rainy autumn or winter periods"
        },
        "preventive_measures": [
            "Plant resistant tomato cultivars (e.g., Defiant, Mountain Magic, Plum Regal).",
            "Maintain generous row and plant spacing (at least 60-90 cm) for maximum ventilation.",
            "Scout plants daily during prolonged overcast, cool, humid weather spells.",
            "Eliminate all weed hosts (hairy nightshade) and volunteer potato plants around field borders."
        ],
        "general_management": [
            "Immediately remove and bag severely infected plants to prevent airborne spore escape.",
            "Do not compost late-blight infected plant debris.",
            "Consult local agricultural extension experts immediately for emergency protective treatment recommendations."
        ],
        "hindi": {
            "description": "यह टमाटर का अत्यंत गंभीर रोग है जो ठंडे और नम मौसम में पूरी फसल को तेजी से सड़ा देता है।",
            "symptoms": [
                "पत्तियों पर तेल जैसे या पानी से भीगे भूरे-काले बड़े धब्बे।",
                "पत्ती के नीचे सफेद फफूंद का पाउडर दिखाई देना।",
                "तनों का काला पड़ना और फलों पर कड़े भूरे चकत्ते बनना।"
            ],
            "preventive_measures": [
                "रोग प्रतिरोधी किस्मों का चयन करें।",
                "पौधों के बीच पर्याप्त दूरी रखें ताकि हवा का संचार बना रहे।",
                "खेत में और आसपास उगे जंगली खरपतवारों को नष्ट करें।"
            ],
            "general_management": [
                "रोगग्रस्त पौधों को तुरंत उखाड़कर जमीन में दबा दें या जला दें।",
                "मौसम में नमी बढ़ते ही कृषि वैज्ञानिक की सलाह लें।"
            ]
        }
    },

    "Tomato___healthy": {
        "crop": "Tomato",
        "disease_name": "Healthy Tomato Foliage",
        "scientific_name": "Solanum lycopersicum (Healthy)",
        "hindi_name": "स्वस्थ टमाटर की पत्तियां",
        "description": "Compound tomato foliage displays vigorous, deep green coloration, healthy glandular hairs, robust stems, and no necrotic blighting.",
        "symptoms": ["Uniform rich green leaflets.", "Intact glandular trichomes with strong characteristic tomato aroma.", "Strong apical growth."],
        "possible_causes": ["Balanced nutrition, proper spacing, and absence of fungal pathogens."],
        "favorable_conditions": {
            "temperature_range": "18°C - 28°C",
            "relative_humidity_min": 60,
            "leaf_wetness_hours": 0,
            "season": "All vegetative and reproductive stages"
        },
        "preventive_measures": ["Maintain drip irrigation and root-zone moisture.", "Monitor weekly for early signs of hornworms or whiteflies."],
        "general_management": ["Prune suckers as recommended for indeterminate varieties to maintain open canopy."],
        "hindi": {
            "description": "टमाटर की पत्तियां पूरी तरह स्वस्थ और हरी हैं।",
            "symptoms": ["गहरा हरा रंग, मजबूत तने और कोई धब्बा नहीं।"],
            "preventive_measures": ["ड्रिप सिंचाई जारी रखें और खेत को खरपतवार मुक्त रखें।"],
            "general_management": ["पौधों को समय पर सहारा दें और नियमित पोषण दें।"]
        }
    },

    # ---------------- WHEAT ----------------
    "Wheat___Brown_Rust": {
        "crop": "Wheat",
        "disease_name": "Wheat Brown Rust (Leaf Rust)",
        "scientific_name": "Puccinia triticina (Fungus)",
        "hindi_name": "गेहूं का भूरा रतुआ (लीफ रस्ट)",
        "description": "The most widely distributed rust disease of wheat, causing scattered circular to oval orange-brown powdery pustules across the leaf blade.",
        "symptoms": [
            "Small, circular to oval, bright orange-brown to reddish pustules randomly scattered across upper leaf surfaces.",
            "Pustules rupture the epidermis, releasing massed powdery urediniospores that easily rub off on fingers.",
            "Heavy infection causes rapid leaf chlorosis, premature senescence, reduced kernel weight, and shriveled grains."
        ],
        "possible_causes": [
            "Windborne urediniospores carried hundreds of kilometers from overwintering regions.",
            "High humidity and prolonged dew formation on leaf surfaces."
        ],
        "favorable_conditions": {
            "temperature_range": "15°C - 25°C",
            "relative_humidity_min": 95,
            "leaf_wetness_hours": 6,
            "season": "Booting to heading and grain fill stages during warm spring days and cool nights"
        },
        "preventive_measures": [
            "Plant resistant wheat cultivars featuring multi-gene adult plant resistance (APR) like Lr34.",
            "Avoid late sowing; plant at optimal regional window to ensure grain fill before rust pressure peaks.",
            "Do not over-fertilize with nitrogen; maintain balanced potassium fertilization to bolster cell walls."
        ],
        "general_management": [
            "Regularly monitor flag leaves during the flag leaf emergence and boot stages.",
            "Apply approved biological agents (Trichoderma or mineral salts) at early appearance.",
            "Consult local Krishi Vigyan Kendra (KVK) for regional wheat rust advisories and approved treatments."
        ],
        "hindi": {
            "description": "गेहूं का एक प्रमुख फफूंद रोग जिसमें पत्तियों पर नारंगी-भूरे रंग के बिखरे हुए दाने (पुस्तूल) बन जाते हैं।",
            "symptoms": [
                "पत्तियों की ऊपरी सतह पर छोटे, गोल, नारंगी-भूरे रंग के बिखरे हुए दाने।",
                "उंगली से छूने पर पत्तियों से भूरा पाउडर निकलता है।",
                "पत्तियां पीली होकर सूख जाती हैं और दाना सिकुड़ जाता है।"
            ],
            "preventive_measures": [
                "रतुआ प्रतिरोधी गेहूं की उन्नत किस्मों की बुवाई करें।",
                "गेहूं की समय पर बुवाई करें (देरी से बुवाई करने पर रोग का खतरा बढ़ जाता है)।",
                "नाइट्रोजन का अत्यधिक उपयोग न करें, पोटाश संतुलित मात्रा में दें।"
            ],
            "general_management": [
                "झंडा पत्ती (फ्लैग लीफ) की नियमित जांच करें।",
                "रोग दिखते ही नजदीकी कृषि विज्ञान केंद्र से सलाह लें।"
            ]
        }
    },

    "Wheat___Yellow_Rust": {
        "crop": "Wheat",
        "disease_name": "Wheat Yellow Rust (Stripe Rust)",
        "scientific_name": "Puccinia striiformis f. sp. tritici (Fungus)",
        "hindi_name": "गेहूं का पीला रतुआ (स्ट्राइप रस्ट)",
        "description": "A destructive cool-season rust disease that forms characteristic bright yellow pustules arranged in parallel linear stripes along leaf veins.",
        "symptoms": [
            "Bright lemon-yellow powdery pustules arranged in long, narrow parallel stripes along leaf veins ('stripe rust').",
            "Yellow stripes appear as if stitched into the leaf blade, often extending the entire length of the leaf.",
            "Can also infect wheat glumes and awns inside developing spikes, leading to severe grain yield destruction."
        ],
        "possible_causes": [
            "Long-distance atmospheric wind dispersal of urediniospores from high-altitude foothill regions.",
            "Continuous cool, moist, and cloudy weather."
        ],
        "favorable_conditions": {
            "temperature_range": "10°C - 18°C",
            "relative_humidity_min": 95,
            "leaf_wetness_hours": 6,
            "season": "Cool winter and early spring months (December - February in South Asian plains)"
        },
        "preventive_measures": [
            "Grow recommended yellow-rust resistant wheat varieties carrying Yr resistance genes.",
            "Plant at optimal recommended seed rate to avoid overly dense micro-climates in the field.",
            "Implement community-wide surveillance in foothill and river-basin regions."
        ],
        "general_management": [
            "Scout fields weekly during cool winter months, inspecting lower leaves and early canopy layers.",
            "Isolate first infection foci ('yellow rust spots') immediately upon identification.",
            "Immediately report outbreaks to local agricultural extension officers for timely community containment."
        ],
        "hindi": {
            "description": "गेहूं का यह गंभीर रोग ठंडे मौसम में होता है, जिसमें पत्तियों पर नसों के समानांतर पीले रंग की लंबी धारियां बनती हैं।",
            "symptoms": [
                "पत्तियों पर चमकीले पीले रंग की लंबी धारियों में व्यवस्थित दाने।",
                "पत्तियों को छूने पर हाथ पर पीला पाउडर (हल्दी जैसा) लग जाता है।",
                "रोग बालियों तक पहुंचकर दानों को पूरी तरह नष्ट कर सकता है।"
            ],
            "preventive_measures": [
                "पीला रतुआ प्रतिरोधी किस्मों की ही बुवाई करें।",
                "अनुशंसित बीज दर का उपयोग करें, बहुत घना न बोएं।",
                "दिसंबर से फरवरी के ठंडे महीनों में खेत की विशेष निगरानी रखें।"
            ],
            "general_management": [
                "खेत में पीला रतुआ दिखते ही तुरंत कृषि विभाग या केवीके को सूचित करें।",
                "विशेषज्ञ की सलाह से समय रहते अनुशंसित उपचार अपनाएं।"
            ]
        }
    },

    "Wheat___healthy": {
        "crop": "Wheat",
        "disease_name": "Healthy Wheat Foliage",
        "scientific_name": "Triticum aestivum (Healthy)",
        "hindi_name": "स्वस्थ गेहूं की पत्तियां",
        "description": "Vigorous, erect linear foliage with uniform green pigmentation, robust flag leaves, and zero rust pustules or chlorotic striping.",
        "symptoms": ["Uniform green linear leaves.", "No yellow stripes or powdery orange-brown pustules.", "Strong, healthy tillers and sturdy stems."],
        "possible_causes": ["Resistant cultivars, optimal planting date, and absence of rust spores."],
        "favorable_conditions": {
            "temperature_range": "15°C - 24°C",
            "relative_humidity_min": 60,
            "leaf_wetness_hours": 0,
            "season": "All growth stages"
        },
        "preventive_measures": ["Maintain timely irrigation at crown root initiation (CRI), booting, and grain filling stages.", "Ensure weed-free field borders."],
        "general_management": ["Continue balanced macro- and micro-nutrient management."],
        "hindi": {
            "description": "गेहूं की फसल पूरी तरह स्वस्थ है, पत्तियां हरी और मजबूत हैं।",
            "symptoms": ["स्वस्थ हरा रंग, कोई पीली या भूरी धारी नहीं।"],
            "preventive_measures": ["क्राउन रूट, कल्ले फूटते समय और दाना बनते समय उचित सिंचाई करें।"],
            "general_management": ["संतुलित खाद प्रबंधन जारी रखें।"]
        }
    }
}


class DiseaseKnowledgeService:
    """Provides querying and structured retrieval of agricultural disease information."""

    def __init__(self, data: Dict[str, Dict] = DISEASE_KNOWLEDGE_BASE):
        self.data = data

    def get_disease_info(self, class_name: str, language: str = "en") -> Optional[Dict]:
        """
        Retrieves complete disease metadata for a given class in English or Hindi.
        """
        info = self.data.get(class_name)
        if not info:
            return None

        disclaimer_en = (
            "IMPORTANT NOTICE: The agronomic information provided is for educational and preliminary decision-support purposes only. "
            "Never apply synthetic chemical pesticides or fungicides without direct consultation with certified local agricultural extension "
            "officers or Krishi Vigyan Kendra (KVK) agronomists to determine crop-specific dosages, safe pre-harvest intervals, and legal compliance."
        )

        disclaimer_hi = (
            "महत्वपूर्ण सूचना: दी गई कृषि जानकारी केवल शैक्षणिक और प्रारंभिक निर्णय-सहायता के लिए है। "
            "फसल के लिए किसी भी रासायनिक कीटनाशक या कवकनाशी का प्रयोग करने से पहले हमेशा स्थानीय कृषि विज्ञान केंद्र (KVK) "
            "या प्रमाणित कृषि विशेषज्ञ से खुराक और सुरक्षा नियमों की सलाह अवश्य लें।"
        )

        if language.lower() == "hi":
            hi_data = info.get("hindi", {})
            return {
                "class_name": class_name,
                "crop": info["crop"],
                "disease_name": info["hindi_name"],
                "scientific_name": info["scientific_name"],
                "is_healthy": "healthy" in class_name.lower(),
                "description": hi_data.get("description", info["description"]),
                "symptoms": hi_data.get("symptoms", info["symptoms"]),
                "preventive_measures": hi_data.get("preventive_measures", info["preventive_measures"]),
                "general_management": hi_data.get("general_management", info["general_management"]),
                "favorable_conditions": info["favorable_conditions"],
                "disclaimer": disclaimer_hi
            }
        else:
            return {
                "class_name": class_name,
                "crop": info["crop"],
                "disease_name": info["disease_name"],
                "scientific_name": info["scientific_name"],
                "hindi_name": info["hindi_name"],
                "is_healthy": "healthy" in class_name.lower(),
                "description": info["description"],
                "symptoms": info["symptoms"],
                "possible_causes": info["possible_causes"],
                "preventive_measures": info["preventive_measures"],
                "general_management": info["general_management"],
                "favorable_conditions": info["favorable_conditions"],
                "disclaimer": disclaimer_en
            }

    def get_environmental_risk_profile(self, class_name: str) -> Optional[Dict]:
        """Returns the weather-risk threshold profile for a disease."""
        info = self.data.get(class_name)
        if not info:
            return None
        return info.get("favorable_conditions")

    def get_all_classes(self) -> List[str]:
        """Returns list of all supported diagnostic classes."""
        return list(self.data.keys())

    def get_supported_crops(self) -> List[str]:
        """Returns unique list of supported target crops."""
        crops = sorted(list(set(item["crop"] for item in self.data.values())))
        return crops


# Singleton instance
_GLOBAL_KNOWLEDGE_SERVICE = None


def get_knowledge_service() -> DiseaseKnowledgeService:
    """Returns singleton disease knowledge service instance."""
    global _GLOBAL_KNOWLEDGE_SERVICE
    if _GLOBAL_KNOWLEDGE_SERVICE is None:
        _GLOBAL_KNOWLEDGE_SERVICE = DiseaseKnowledgeService()
    return _GLOBAL_KNOWLEDGE_SERVICE


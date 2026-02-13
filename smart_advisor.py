"""
Zenith Farms - Smart Agricultural Advisor
Adds: Season logic, Pest/Disease warnings, Water/Fertilizer planning, Location→Soil mapping
"""

from datetime import datetime
from typing import Dict, List, Tuple, Optional
import config

# ============================================================
# SEASON DETECTION (INDIAN AGRICULTURAL CALENDAR)
# ============================================================

def get_current_season() -> Dict:
    """Get current Indian agricultural season based on month"""
    month = datetime.now().month
    
    if month in [6, 7, 8, 9, 10]:  # June - October
        return {
            'name': 'Kharif',
            'hindi': 'खरीफ',
            'description': 'Monsoon season crops, sown with onset of rains',
            'months': 'June - October',
            'rainfall': 'High (monsoon)',
            'suitable_crops': ['Rice', 'Maize', 'Sorghum', 'Pearl Millet', 'Cotton', 
                              'Soybean', 'Groundnut', 'Jute', 'Sugarcane', 'Turmeric']
        }
    elif month in [11, 12, 1, 2, 3]:  # November - March
        return {
            'name': 'Rabi',
            'hindi': 'रबी',
            'description': 'Winter season crops, sown after monsoon',
            'months': 'November - March',
            'rainfall': 'Low (winter)',
            'suitable_crops': ['Wheat', 'Barley', 'Mustard', 'Gram', 'Peas', 
                              'Lentil', 'Potato', 'Onion', 'Garlic', 'Coriander']
        }
    else:  # April - May
        return {
            'name': 'Zaid',
            'hindi': 'जायद',
            'description': 'Summer season crops, short duration',
            'months': 'April - May',
            'rainfall': 'Very Low (summer)',
            'suitable_crops': ['Watermelon', 'Muskmelon', 'Cucumber', 'Pumpkin',
                              'Bitter Gourd', 'Moong', 'Urad', 'Sunflower']
        }

def filter_crops_by_season(crops: List[str], season: str = None) -> List[str]:
    """Filter crop recommendations by current season"""
    if season is None:
        season = get_current_season()['name']
    
    season_crops = {
        'Kharif': ['rice', 'maize', 'sorghum', 'millet', 'cotton', 'soybean', 
                   'groundnut', 'jute', 'sugarcane', 'turmeric', 'ginger', 
                   'chilli', 'tomato', 'okra', 'brinjal'],
        'Rabi': ['wheat', 'barley', 'mustard', 'gram', 'chickpea', 'peas', 
                 'lentil', 'potato', 'onion', 'garlic', 'coriander', 'cumin',
                 'fenugreek', 'spinach', 'carrot'],
        'Zaid': ['watermelon', 'muskmelon', 'cucumber', 'pumpkin', 'gourd',
                 'moong', 'urad', 'sunflower', 'fodder']
    }
    
    valid_crops = season_crops.get(season, [])
    filtered = [c for c in crops if c.lower() in valid_crops]
    
    # If no matches, return original but with warning
    return filtered if filtered else crops

# ============================================================
# LOCATION → SOIL TYPE MAPPING (INDIA)
# ============================================================

STATE_SOIL_MAP = {
    # Alluvial Soil States
    'punjab': {'soil': 'Alluvial soil', 'fertility': 'High'},
    'haryana': {'soil': 'Alluvial soil', 'fertility': 'High'},
    'uttar pradesh': {'soil': 'Alluvial soil', 'fertility': 'High'},
    'bihar': {'soil': 'Alluvial soil', 'fertility': 'High'},
    'west bengal': {'soil': 'Alluvial soil', 'fertility': 'High'},
    'assam': {'soil': 'Alluvial soil', 'fertility': 'Medium'},
    
    # Black Soil States
    'maharashtra': {'soil': 'Black Soil', 'fertility': 'High'},
    'madhya pradesh': {'soil': 'Black Soil', 'fertility': 'High'},
    'gujarat': {'soil': 'Black Soil', 'fertility': 'Medium'},
    'andhra pradesh': {'soil': 'Black Soil', 'fertility': 'Medium'},
    'karnataka': {'soil': 'Black Soil', 'fertility': 'Medium'},
    'telangana': {'soil': 'Black Soil', 'fertility': 'Medium'},
    
    # Red Soil States
    'tamil nadu': {'soil': 'Red soil', 'fertility': 'Low'},
    'odisha': {'soil': 'Red soil', 'fertility': 'Low'},
    'jharkhand': {'soil': 'Red soil', 'fertility': 'Low'},
    'chhattisgarh': {'soil': 'Red soil', 'fertility': 'Low'},
    
    # Laterite/Clay Soil States
    'kerala': {'soil': 'Clay soil', 'fertility': 'Medium'},
    'goa': {'soil': 'Clay soil', 'fertility': 'Medium'},
    
    # Special regions
    'rajasthan': {'soil': 'Desert/Sandy soil', 'fertility': 'Low'},
    'himachal pradesh': {'soil': 'Mountain soil', 'fertility': 'Medium'},
    'uttarakhand': {'soil': 'Mountain soil', 'fertility': 'Medium'},
}

# Coordinate-based rough mapping (lat, lon ranges)
COORDINATE_SOIL_MAP = [
    # (lat_min, lat_max, lon_min, lon_max, soil_type)
    (28, 32, 74, 78, 'Alluvial soil'),      # Punjab, Haryana
    (24, 28, 78, 85, 'Alluvial soil'),      # UP, Bihar
    (15, 22, 72, 80, 'Black Soil'),         # Maharashtra, MP
    (10, 15, 76, 80, 'Red soil'),           # Tamil Nadu
    (8, 13, 75, 78, 'Clay soil'),           # Kerala
    (22, 28, 68, 75, 'Desert/Sandy soil'),  # Rajasthan
]

def get_soil_from_location(lat: float = None, lon: float = None, state: str = None) -> Dict:
    """Get probable soil type from location"""
    
    # If state name provided
    if state:
        state_lower = state.lower().strip()
        if state_lower in STATE_SOIL_MAP:
            info = STATE_SOIL_MAP[state_lower]
            return {
                'soil_type': info['soil'],
                'fertility': info['fertility'],
                'source': 'State mapping',
                'confidence': 'High'
            }
    
    # If coordinates provided
    if lat and lon:
        for lat_min, lat_max, lon_min, lon_max, soil in COORDINATE_SOIL_MAP:
            if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                return {
                    'soil_type': soil,
                    'fertility': 'Medium',
                    'source': 'Coordinate mapping',
                    'confidence': 'Medium'
                }
    
    return {
        'soil_type': 'Unknown',
        'fertility': 'Unknown',
        'source': 'No data',
        'confidence': 'Low'
    }

# ============================================================
# PEST & DISEASE WARNINGS
# ============================================================

PEST_DISEASE_RULES = {
    'rice': {
        'high_humidity': {
            'condition': lambda h, t, r: h > 85,
            'diseases': ['Rice Blast', 'Sheath Blight', 'Bacterial Leaf Blight'],
            'pests': ['Brown Plant Hopper', 'Stem Borer'],
            'prevention': 'Apply fungicide, ensure proper spacing, avoid excess nitrogen'
        },
        'high_temperature': {
            'condition': lambda h, t, r: t > 35,
            'diseases': ['Heat stress', 'Spikelet sterility'],
            'pests': ['White-backed Plant Hopper'],
            'prevention': 'Irrigate during evening, use heat-tolerant varieties'
        }
    },
    'wheat': {
        'high_humidity': {
            'condition': lambda h, t, r: h > 80 and t > 20,
            'diseases': ['Rust (Yellow/Brown)', 'Powdery Mildew', 'Karnal Bunt'],
            'pests': ['Aphids', 'Termites'],
            'prevention': 'Spray fungicide, avoid late sowing, use resistant varieties'
        }
    },
    'cotton': {
        'monsoon': {
            'condition': lambda h, t, r: r > 150,
            'diseases': ['Root Rot', 'Wilt', 'Grey Mildew'],
            'pests': ['Bollworm', 'Whitefly', 'Pink Bollworm'],
            'prevention': 'Proper drainage, neem-based pesticide, pheromone traps'
        }
    },
    'tomato': {
        'high_humidity': {
            'condition': lambda h, t, r: h > 80,
            'diseases': ['Early Blight', 'Late Blight', 'Leaf Curl Virus'],
            'pests': ['Fruit Borer', 'Whitefly', 'Mites'],
            'prevention': 'Stake plants, remove infected leaves, spray copper fungicide'
        }
    },
    'potato': {
        'high_humidity': {
            'condition': lambda h, t, r: h > 85 and t < 25,
            'diseases': ['Late Blight', 'Early Blight', 'Black Scurf'],
            'pests': ['Aphids', 'Cutworms'],
            'prevention': 'Use certified seeds, earthing up, fungicide spray'
        }
    },
    'maize': {
        'monsoon': {
            'condition': lambda h, t, r: r > 100,
            'diseases': ['Maydis Leaf Blight', 'Downy Mildew'],
            'pests': ['Fall Armyworm', 'Stem Borer', 'Cob Borer'],
            'prevention': 'Early sowing, neem oil spray, remove infected plants'
        }
    },
    'groundnut': {
        'high_humidity': {
            'condition': lambda h, t, r: h > 80,
            'diseases': ['Tikka Disease', 'Collar Rot', 'Rust'],
            'pests': ['Leaf Miner', 'Aphids', 'White Grub'],
            'prevention': 'Crop rotation, seed treatment, balanced fertilization'
        }
    }
}

def get_pest_disease_warnings(crop: str, humidity: float, temperature: float, rainfall: float) -> List[Dict]:
    """Get pest and disease warnings based on crop and weather"""
    
    warnings = []
    crop_lower = crop.lower()
    
    # Check crop-specific rules
    if crop_lower in PEST_DISEASE_RULES:
        rules = PEST_DISEASE_RULES[crop_lower]
        for rule_name, rule in rules.items():
            if rule['condition'](humidity, temperature, rainfall):
                warnings.append({
                    'type': 'warning',
                    'trigger': rule_name,
                    'diseases': rule['diseases'],
                    'pests': rule['pests'],
                    'prevention': rule['prevention'],
                    'severity': 'High' if humidity > 90 or temperature > 38 else 'Medium'
                })
    
    # General warnings
    if humidity > 90:
        warnings.append({
            'type': 'general',
            'message': 'Very high humidity - increased risk of fungal diseases',
            'action': 'Ensure good air circulation, avoid overhead irrigation'
        })
    
    if temperature > 40:
        warnings.append({
            'type': 'general',
            'message': 'Extreme heat - risk of crop stress and wilting',
            'action': 'Irrigate during cooler hours, use mulching'
        })
    
    if rainfall > 200:
        warnings.append({
            'type': 'general',
            'message': 'Heavy rainfall - risk of waterlogging and root diseases',
            'action': 'Ensure proper drainage, avoid standing water'
        })
    
    return warnings

# ============================================================
# WATER & FERTILIZER CALCULATOR
# ============================================================

CROP_WATER_REQUIREMENTS = {
    # Crop: (mm/day during growth, total mm for season, critical stages)
    'rice': {'daily': 8, 'total': 1200, 'critical': 'Tillering, Flowering'},
    'wheat': {'daily': 4, 'total': 450, 'critical': 'Crown root, Flowering, Grain filling'},
    'maize': {'daily': 5, 'total': 500, 'critical': 'Tasseling, Silking'},
    'cotton': {'daily': 6, 'total': 700, 'critical': 'Flowering, Boll formation'},
    'sugarcane': {'daily': 7, 'total': 2000, 'critical': 'Tillering, Grand growth'},
    'groundnut': {'daily': 4, 'total': 400, 'critical': 'Flowering, Pegging'},
    'soybean': {'daily': 5, 'total': 450, 'critical': 'Flowering, Pod filling'},
    'potato': {'daily': 5, 'total': 500, 'critical': 'Tuber initiation, Bulking'},
    'tomato': {'daily': 4, 'total': 600, 'critical': 'Flowering, Fruit development'},
    'onion': {'daily': 3, 'total': 350, 'critical': 'Bulb formation'},
}

CROP_FERTILIZER_REQUIREMENTS = {
    # Crop: (N kg/ha, P kg/ha, K kg/ha)
    'rice': {'N': 120, 'P': 60, 'K': 40, 'schedule': 'N in 3 splits: basal-50%, tillering-25%, panicle-25%'},
    'wheat': {'N': 120, 'P': 60, 'K': 40, 'schedule': 'N in 2 splits: basal-50%, crown root-50%'},
    'maize': {'N': 150, 'P': 75, 'K': 40, 'schedule': 'N in 3 splits: basal-33%, knee-high-33%, tasseling-33%'},
    'cotton': {'N': 150, 'P': 60, 'K': 60, 'schedule': 'N in 3 splits: basal-25%, 30 days-50%, flowering-25%'},
    'sugarcane': {'N': 250, 'P': 80, 'K': 80, 'schedule': 'N in 3 splits: planting-33%, 60 days-33%, 90 days-33%'},
    'groundnut': {'N': 20, 'P': 40, 'K': 40, 'schedule': 'All basal, add gypsum 400 kg/ha at flowering'},
    'soybean': {'N': 30, 'P': 60, 'K': 40, 'schedule': 'All basal, inoculate with Rhizobium'},
    'potato': {'N': 150, 'P': 100, 'K': 120, 'schedule': 'N in 2 splits: planting-50%, earthing up-50%'},
    'tomato': {'N': 120, 'P': 80, 'K': 80, 'schedule': 'N in 3 splits: transplanting-33%, 30 days-33%, 60 days-33%'},
    'onion': {'N': 100, 'P': 50, 'K': 50, 'schedule': 'N in 2 splits: transplanting-50%, 30 days-50%'},
}

def calculate_water_needs(crop: str, area_hectares: float, current_rainfall: float) -> Dict:
    """Calculate irrigation water requirement"""
    
    crop_lower = crop.lower()
    if crop_lower not in CROP_WATER_REQUIREMENTS:
        return {'error': f'No water data for {crop}'}
    
    req = CROP_WATER_REQUIREMENTS[crop_lower]
    
    total_needed = req['total'] * area_hectares * 10  # Convert mm to liters per hectare, then total
    rainfall_contribution = current_rainfall * area_hectares * 10
    irrigation_needed = max(0, total_needed - rainfall_contribution)
    
    return {
        'crop': crop,
        'area_hectares': area_hectares,
        'daily_requirement_mm': req['daily'],
        'total_season_mm': req['total'],
        'total_water_liters': total_needed,
        'rainfall_contribution_liters': rainfall_contribution,
        'irrigation_needed_liters': irrigation_needed,
        'irrigation_needed_mm': irrigation_needed / (area_hectares * 10),
        'critical_stages': req['critical'],
        'recommendation': f"Irrigate every {max(1, int(50/req['daily']))} days during dry periods"
    }

def calculate_fertilizer_needs(crop: str, area_hectares: float, soil_n: float = 50, soil_p: float = 25, soil_k: float = 150) -> Dict:
    """Calculate fertilizer requirement based on crop and soil nutrients"""
    
    crop_lower = crop.lower()
    if crop_lower not in CROP_FERTILIZER_REQUIREMENTS:
        return {'error': f'No fertilizer data for {crop}'}
    
    req = CROP_FERTILIZER_REQUIREMENTS[crop_lower]
    
    # Adjust based on soil nutrients (simplified calculation)
    n_adjustment = max(0.5, 1 - (soil_n / 100))  # Less N if soil is rich
    p_adjustment = max(0.5, 1 - (soil_p / 50))
    k_adjustment = max(0.5, 1 - (soil_k / 200))
    
    n_needed = req['N'] * area_hectares * n_adjustment
    p_needed = req['P'] * area_hectares * p_adjustment
    k_needed = req['K'] * area_hectares * k_adjustment
    
    # Convert to common fertilizers
    urea_kg = n_needed / 0.46  # Urea is 46% N
    dap_kg = p_needed / 0.46   # DAP is 46% P2O5
    mop_kg = k_needed / 0.60   # MOP is 60% K2O
    
    return {
        'crop': crop,
        'area_hectares': area_hectares,
        'nitrogen_kg': round(n_needed, 1),
        'phosphorus_kg': round(p_needed, 1),
        'potassium_kg': round(k_needed, 1),
        'urea_bags': round(urea_kg / 50, 1),  # 50 kg bags
        'dap_bags': round(dap_kg / 50, 1),
        'mop_bags': round(mop_kg / 50, 1),
        'application_schedule': req['schedule'],
        'estimated_cost_inr': round((urea_kg * 6) + (dap_kg * 27) + (mop_kg * 18))  # Approximate prices
    }

# ============================================================
# UNIFIED SMART ADVISOR
# ============================================================

class SmartAdvisor:
    """Complete agricultural advisor combining all features"""
    
    def __init__(self):
        self.current_season = get_current_season()
    
    def get_complete_advice(
        self,
        lat: float = None,
        lon: float = None,
        state: str = None,
        crop: str = None,
        temperature: float = 25,
        humidity: float = 70,
        rainfall: float = 100,
        soil_n: float = 50,
        soil_p: float = 25,
        soil_k: float = 40,
        area_hectares: float = 1
    ) -> Dict:
        """Get complete agricultural advice"""
        
        advice = {
            'timestamp': datetime.now().isoformat(),
            'season': self.current_season,
            'location': {},
            'soil': {},
            'crop_suitability': {},
            'warnings': [],
            'water_plan': {},
            'fertilizer_plan': {},
            'recommendations': []
        }
        
        # Location & Soil
        if lat and lon:
            advice['location'] = {'latitude': lat, 'longitude': lon}
        if state:
            advice['location']['state'] = state
        
        advice['soil'] = get_soil_from_location(lat, lon, state)
        
        # Season suitability
        if crop:
            season_crops = self.current_season['suitable_crops']
            is_suitable = any(crop.lower() in c.lower() for c in season_crops)
            advice['crop_suitability'] = {
                'crop': crop,
                'current_season': self.current_season['name'],
                'is_suitable': is_suitable,
                'suitable_crops_this_season': season_crops[:5],
                'message': f"{crop} is {'suitable' if is_suitable else 'NOT ideal'} for {self.current_season['name']} season"
            }
            
            # Pest/Disease warnings
            advice['warnings'] = get_pest_disease_warnings(crop, humidity, temperature, rainfall)
            
            # Water planning
            advice['water_plan'] = calculate_water_needs(crop, area_hectares, rainfall)
            
            # Fertilizer planning
            advice['fertilizer_plan'] = calculate_fertilizer_needs(crop, area_hectares, soil_n, soil_p, soil_k)
        
        # General recommendations
        advice['recommendations'] = self._generate_recommendations(advice)
        
        return advice
    
    def _generate_recommendations(self, advice: Dict) -> List[str]:
        """Generate actionable recommendations"""
        recs = []
        
        # Season-based
        season = advice['season']['name']
        recs.append(f"Current season: {season} ({advice['season']['months']})")
        
        # Soil-based
        if advice['soil'].get('soil_type') != 'Unknown':
            soil = advice['soil']['soil_type']
            recs.append(f"Your region has {soil} - {config.SOIL_DESCRIPTIONS.get(soil, '')[:100]}...")
        
        # Crop suitability
        if not advice['crop_suitability'].get('is_suitable', True):
            recs.append(f"⚠️ Consider these crops instead: {', '.join(advice['crop_suitability']['suitable_crops_this_season'])}")
        
        # Warnings
        if advice['warnings']:
            recs.append(f"⚠️ {len(advice['warnings'])} pest/disease warnings - check details")
        
        # Water
        if 'irrigation_needed_mm' in advice.get('water_plan', {}):
            water_mm = advice['water_plan']['irrigation_needed_mm']
            recs.append(f"💧 Irrigation needed: {water_mm:.0f} mm this season")
        
        # Fertilizer
        if 'urea_bags' in advice.get('fertilizer_plan', {}):
            fp = advice['fertilizer_plan']
            recs.append(f"🌱 Fertilizer: {fp['urea_bags']} bags Urea + {fp['dap_bags']} bags DAP + {fp['mop_bags']} bags MOP")
        
        return recs
    
    def get_season_crops(self) -> List[str]:
        """Get crops suitable for current season"""
        return self.current_season['suitable_crops']
    
    def format_advice(self, advice: Dict) -> str:
        """Format advice as readable text"""
        
        text = f"""
================================================================================
                    🌾 SMART AGRICULTURAL ADVISOR REPORT
================================================================================

📅 Date: {advice['timestamp'][:10]}
🌤️ Season: {advice['season']['name']} ({advice['season']['hindi']})
📍 Region: {advice.get('location', {}).get('state', 'Not specified')}

--------------------------------------------------------------------------------
                              SOIL INFORMATION
--------------------------------------------------------------------------------
Type: {advice['soil'].get('soil_type', 'Unknown')}
Fertility: {advice['soil'].get('fertility', 'Unknown')}
Source: {advice['soil'].get('source', 'Unknown')}
"""
        
        if advice.get('crop_suitability'):
            cs = advice['crop_suitability']
            text += f"""
--------------------------------------------------------------------------------
                            CROP SUITABILITY
--------------------------------------------------------------------------------
Selected Crop: {cs.get('crop', 'N/A')}
Season Match: {'✅ Suitable' if cs.get('is_suitable') else '❌ Not ideal for this season'}
Better Options: {', '.join(cs.get('suitable_crops_this_season', [])[:5])}
"""
        
        if advice.get('warnings'):
            text += """
--------------------------------------------------------------------------------
                         ⚠️ PEST & DISEASE WARNINGS
--------------------------------------------------------------------------------
"""
            for w in advice['warnings']:
                if w['type'] == 'warning':
                    text += f"""
🔴 {w['trigger'].upper()} ALERT:
   Diseases: {', '.join(w.get('diseases', []))}
   Pests: {', '.join(w.get('pests', []))}
   Prevention: {w.get('prevention', 'N/A')}
"""
                else:
                    text += f"\n⚠️ {w.get('message', '')}\n   Action: {w.get('action', '')}\n"
        
        if 'water_plan' in advice and 'error' not in advice['water_plan']:
            wp = advice['water_plan']
            text += f"""
--------------------------------------------------------------------------------
                            💧 WATER MANAGEMENT
--------------------------------------------------------------------------------
Daily Need: {wp.get('daily_requirement_mm', 0)} mm/day
Season Total: {wp.get('total_season_mm', 0)} mm
Irrigation Needed: {wp.get('irrigation_needed_mm', 0):.0f} mm
Critical Stages: {wp.get('critical_stages', 'N/A')}
Tip: {wp.get('recommendation', 'N/A')}
"""
        
        if 'fertilizer_plan' in advice and 'error' not in advice['fertilizer_plan']:
            fp = advice['fertilizer_plan']
            text += f"""
--------------------------------------------------------------------------------
                          🌱 FERTILIZER PLAN
--------------------------------------------------------------------------------
For {fp.get('area_hectares', 1)} hectare(s):
   Urea: {fp.get('urea_bags', 0)} bags (50 kg each)
   DAP: {fp.get('dap_bags', 0)} bags
   MOP: {fp.get('mop_bags', 0)} bags
   Estimated Cost: ₹{fp.get('estimated_cost_inr', 0):,}

Application: {fp.get('application_schedule', 'N/A')}
"""
        
        text += """
--------------------------------------------------------------------------------
                          📋 RECOMMENDATIONS
--------------------------------------------------------------------------------
"""
        for i, rec in enumerate(advice.get('recommendations', []), 1):
            text += f"{i}. {rec}\n"
        
        text += """
================================================================================
                    Report by Zenith Farms AI
================================================================================
"""
        return text


# Quick test
if __name__ == "__main__":
    advisor = SmartAdvisor()
    
    print("Current Season:", advisor.current_season['name'])
    print("Suitable Crops:", advisor.get_season_crops())
    
    advice = advisor.get_complete_advice(
        state="Maharashtra",
        crop="Cotton",
        temperature=32,
        humidity=85,
        rainfall=150,
        area_hectares=2
    )
    
    print(advisor.format_advice(advice))






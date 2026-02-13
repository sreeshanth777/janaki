"""
Soil Detail Refinement Module
Allows users to provide more specific soil information and updates recommendations
"""

from typing import Dict, List, Optional, Tuple
import json

class SoilRefiner:
    def __init__(self):
        # Soil texture characteristics
        self.soil_textures = {
            "clay": {
                "water_retention": "high",
                "drainage": "poor",
                "nutrient_retention": "high",
                "ph_tendency": "alkaline",
                "organic_matter_typical": 3.5,
                "n_adjustment": 1.2,  # Clay holds more N
                "p_adjustment": 0.8,  # P gets fixed in clay
                "k_adjustment": 1.1
            },
            "sandy": {
                "water_retention": "low",
                "drainage": "excellent",
                "nutrient_retention": "low",
                "ph_tendency": "acidic",
                "organic_matter_typical": 1.5,
                "n_adjustment": 0.7,  # N leaches quickly
                "p_adjustment": 1.0,
                "k_adjustment": 0.8   # K leaches out
            },
            "loam": {
                "water_retention": "medium",
                "drainage": "good",
                "nutrient_retention": "medium",
                "ph_tendency": "neutral",
                "organic_matter_typical": 2.5,
                "n_adjustment": 1.0,
                "p_adjustment": 1.0,
                "k_adjustment": 1.0
            },
            "silt": {
                "water_retention": "high",
                "drainage": "moderate",
                "nutrient_retention": "high",
                "ph_tendency": "neutral",
                "organic_matter_typical": 3.0,
                "n_adjustment": 1.1,
                "p_adjustment": 1.1,
                "k_adjustment": 1.0
            },
            "sandy_loam": {
                "water_retention": "medium",
                "drainage": "good",
                "nutrient_retention": "medium",
                "ph_tendency": "slightly_acidic",
                "organic_matter_typical": 2.0,
                "n_adjustment": 0.9,
                "p_adjustment": 1.0,
                "k_adjustment": 0.9
            },
            "clay_loam": {
                "water_retention": "high",
                "drainage": "moderate",
                "nutrient_retention": "high",
                "ph_tendency": "neutral",
                "organic_matter_typical": 3.0,
                "n_adjustment": 1.1,
                "p_adjustment": 0.9,
                "k_adjustment": 1.1
            }
        }
        
        # Crop-specific soil preferences
        self.crop_soil_preferences = {
            "rice": {"preferred_texture": ["clay", "clay_loam"], "ph_range": [5.5, 7.0]},
            "wheat": {"preferred_texture": ["loam", "clay_loam"], "ph_range": [6.0, 7.5]},
            "maize": {"preferred_texture": ["loam", "sandy_loam"], "ph_range": [6.0, 7.0]},
            "cotton": {"preferred_texture": ["clay_loam", "loam"], "ph_range": [5.8, 8.0]},
            "sugarcane": {"preferred_texture": ["clay_loam", "loam"], "ph_range": [6.0, 7.5]},
            "soybean": {"preferred_texture": ["loam", "sandy_loam"], "ph_range": [6.0, 7.0]},
            "groundnut": {"preferred_texture": ["sandy_loam", "loam"], "ph_range": [6.0, 7.0]},
            "tomato": {"preferred_texture": ["loam", "sandy_loam"], "ph_range": [6.0, 7.0]},
            "potato": {"preferred_texture": ["sandy_loam", "loam"], "ph_range": [5.0, 6.5]},
            "onion": {"preferred_texture": ["loam", "sandy_loam"], "ph_range": [6.0, 7.0]}
        }
    
    def refine_soil_analysis(self, 
                           auto_detected_data: Dict,
                           user_soil_texture: Optional[str] = None,
                           user_organic_matter: Optional[float] = None,
                           user_ph: Optional[float] = None,
                           user_drainage: Optional[str] = None) -> Dict:
        """
        Refine soil analysis based on user-provided detailed information
        """
        refined_data = auto_detected_data.copy()
        refinements_made = []
        
        # Apply soil texture refinements
        if user_soil_texture and user_soil_texture.lower() in self.soil_textures:
            texture_data = self.soil_textures[user_soil_texture.lower()]
            
            # Adjust nutrient values based on soil texture
            if "n" in refined_data:
                old_n = refined_data["n"]
                refined_data["n"] = round(old_n * texture_data["n_adjustment"], 2)
                if abs(refined_data["n"] - old_n) > 1:
                    refinements_made.append(f"Nitrogen adjusted from {old_n} to {refined_data['n']} based on {user_soil_texture} texture")
            
            if "p" in refined_data:
                old_p = refined_data["p"]
                refined_data["p"] = round(old_p * texture_data["p_adjustment"], 2)
                if abs(refined_data["p"] - old_p) > 1:
                    refinements_made.append(f"Phosphorus adjusted from {old_p} to {refined_data['p']} based on {user_soil_texture} texture")
            
            if "k" in refined_data:
                old_k = refined_data["k"]
                refined_data["k"] = round(old_k * texture_data["k_adjustment"], 2)
                if abs(refined_data["k"] - old_k) > 1:
                    refinements_made.append(f"Potassium adjusted from {old_k} to {refined_data['k']} based on {user_soil_texture} texture")
            
            refined_data["soil_texture"] = user_soil_texture
            refined_data["water_retention"] = texture_data["water_retention"]
            refined_data["drainage"] = texture_data["drainage"]
            refined_data["nutrient_retention"] = texture_data["nutrient_retention"]
        
        # Apply organic matter refinements
        if user_organic_matter is not None:
            refined_data["organic_matter"] = user_organic_matter
            
            # Organic matter affects nutrient availability
            if user_organic_matter > 3.0:  # High organic matter
                if "n" in refined_data:
                    old_n = refined_data["n"]
                    refined_data["n"] = round(old_n * 1.15, 2)  # 15% increase
                    refinements_made.append(f"Nitrogen increased due to high organic matter ({user_organic_matter}%)")
            elif user_organic_matter < 1.5:  # Low organic matter
                if "n" in refined_data:
                    old_n = refined_data["n"]
                    refined_data["n"] = round(old_n * 0.9, 2)  # 10% decrease
                    refinements_made.append(f"Nitrogen decreased due to low organic matter ({user_organic_matter}%)")
        
        # Apply pH refinements
        if user_ph is not None:
            old_ph = refined_data.get("ph", 7.0)
            refined_data["ph"] = user_ph
            
            if abs(user_ph - old_ph) > 0.5:
                refinements_made.append(f"pH updated from {old_ph} to {user_ph}")
                
                # pH affects nutrient availability
                if user_ph < 6.0:  # Acidic soil
                    if "p" in refined_data:
                        refined_data["p"] = round(refined_data["p"] * 0.8, 2)
                        refinements_made.append("Phosphorus availability reduced due to acidic pH")
                elif user_ph > 8.0:  # Alkaline soil
                    if "p" in refined_data:
                        refined_data["p"] = round(refined_data["p"] * 0.7, 2)
                        refinements_made.append("Phosphorus availability reduced due to alkaline pH")
        
        # Apply drainage refinements
        if user_drainage:
            refined_data["drainage"] = user_drainage
            if user_drainage == "poor":
                refinements_made.append("Poor drainage noted - may affect root development")
            elif user_drainage == "excessive":
                refinements_made.append("Excessive drainage noted - nutrients may leach quickly")
        
        return {
            "refined_data": refined_data,
            "refinements_made": refinements_made,
            "confidence_score": self._calculate_confidence_score(refined_data, len(refinements_made))
        }
    
    def get_crop_suitability_score(self, soil_data: Dict, crop: str) -> Dict:
        """
        Calculate how suitable the soil is for a specific crop
        """
        if crop.lower() not in self.crop_soil_preferences:
            return {"error": f"Crop '{crop}' not found in database"}
        
        crop_prefs = self.crop_soil_preferences[crop.lower()]
        score = 100
        issues = []
        recommendations = []
        
        # Check soil texture suitability
        if "soil_texture" in soil_data:
            if soil_data["soil_texture"] not in crop_prefs["preferred_texture"]:
                score -= 20
                issues.append(f"{soil_data['soil_texture']} soil is not ideal for {crop}")
                recommendations.append(f"Consider soil amendments or choose crops better suited to {soil_data['soil_texture']} soil")
        
        # Check pH suitability
        if "ph" in soil_data:
            ph_min, ph_max = crop_prefs["ph_range"]
            if soil_data["ph"] < ph_min:
                score -= 15
                issues.append(f"Soil pH ({soil_data['ph']}) is too acidic for {crop}")
                recommendations.append(f"Apply lime to raise pH to {ph_min}-{ph_max} range")
            elif soil_data["ph"] > ph_max:
                score -= 15
                issues.append(f"Soil pH ({soil_data['ph']}) is too alkaline for {crop}")
                recommendations.append(f"Apply sulfur or organic matter to lower pH to {ph_min}-{ph_max} range")
        
        # Check drainage
        if "drainage" in soil_data:
            if crop.lower() == "rice" and soil_data["drainage"] == "excellent":
                score -= 25
                issues.append("Excellent drainage is not suitable for rice cultivation")
                recommendations.append("Consider creating bunds or choosing upland rice varieties")
            elif crop.lower() in ["wheat", "maize", "cotton"] and soil_data["drainage"] == "poor":
                score -= 20
                issues.append("Poor drainage can cause root rot and reduce yields")
                recommendations.append("Improve drainage through field preparation or raised beds")
        
        # Determine suitability category
        if score >= 80:
            suitability = "Excellent"
        elif score >= 60:
            suitability = "Good"
        elif score >= 40:
            suitability = "Fair"
        else:
            suitability = "Poor"
        
        return {
            "crop": crop,
            "suitability_score": max(0, score),
            "suitability_category": suitability,
            "issues": issues,
            "recommendations": recommendations
        }
    
    def suggest_soil_improvements(self, soil_data: Dict, target_crop: Optional[str] = None) -> Dict:
        """
        Suggest specific soil improvements based on current conditions
        """
        improvements = []
        
        # pH improvements
        if "ph" in soil_data:
            if soil_data["ph"] < 6.0:
                improvements.append({
                    "issue": "Acidic soil",
                    "solution": "Apply agricultural lime",
                    "quantity": f"{2-3} tons per hectare",
                    "cost_estimate": "₹8,000-12,000 per hectare",
                    "timeline": "Apply 2-3 months before planting"
                })
            elif soil_data["ph"] > 8.0:
                improvements.append({
                    "issue": "Alkaline soil",
                    "solution": "Apply sulfur or organic compost",
                    "quantity": "500-1000 kg per hectare",
                    "cost_estimate": "₹5,000-8,000 per hectare",
                    "timeline": "Apply 1-2 months before planting"
                })
        
        # Organic matter improvements
        if "organic_matter" in soil_data and soil_data["organic_matter"] < 2.0:
            improvements.append({
                "issue": "Low organic matter",
                "solution": "Add compost or farmyard manure",
                "quantity": "5-10 tons per hectare",
                "cost_estimate": "₹15,000-25,000 per hectare",
                "timeline": "Apply during land preparation"
            })
        
        # Drainage improvements
        if "drainage" in soil_data:
            if soil_data["drainage"] == "poor":
                improvements.append({
                    "issue": "Poor drainage",
                    "solution": "Create drainage channels or raised beds",
                    "quantity": "As per field requirement",
                    "cost_estimate": "₹10,000-20,000 per hectare",
                    "timeline": "Before monsoon season"
                })
        
        # Nutrient-specific improvements
        if "n" in soil_data and soil_data["n"] < 200:
            improvements.append({
                "issue": "Low nitrogen",
                "solution": "Apply nitrogen-rich fertilizers or green manure",
                "quantity": "100-150 kg N per hectare",
                "cost_estimate": "₹8,000-12,000 per hectare",
                "timeline": "Split application during crop growth"
            })
        
        if "p" in soil_data and soil_data["p"] < 15:
            improvements.append({
                "issue": "Low phosphorus",
                "solution": "Apply DAP or rock phosphate",
                "quantity": "50-75 kg P2O5 per hectare",
                "cost_estimate": "₹6,000-9,000 per hectare",
                "timeline": "Apply as basal dose"
            })
        
        if "k" in soil_data and soil_data["k"] < 120:
            improvements.append({
                "issue": "Low potassium",
                "solution": "Apply MOP or potash fertilizers",
                "quantity": "40-60 kg K2O per hectare",
                "cost_estimate": "₹4,000-6,000 per hectare",
                "timeline": "Apply in 2-3 splits"
            })
        
        return {
            "total_improvements": len(improvements),
            "improvements": improvements,
            "total_cost_estimate": f"₹{sum([int(imp['cost_estimate'].split('-')[0].replace('₹', '').replace(',', '')) for imp in improvements if 'per hectare' in imp['cost_estimate']])//1000}k-{sum([int(imp['cost_estimate'].split('-')[1].split(' ')[0].replace(',', '')) for imp in improvements if 'per hectare' in imp['cost_estimate']])//1000}k per hectare"
        }
    
    def _calculate_confidence_score(self, soil_data: Dict, num_refinements: int) -> float:
        """
        Calculate confidence score based on available data and refinements
        """
        base_score = 70  # Base confidence for auto-detected data
        
        # Increase confidence for each user refinement
        refinement_bonus = min(num_refinements * 5, 20)
        
        # Increase confidence for complete data
        data_completeness = 0
        required_fields = ["n", "p", "k", "ph", "soil_texture"]
        for field in required_fields:
            if field in soil_data:
                data_completeness += 4
        
        final_score = min(base_score + refinement_bonus + data_completeness, 95)
        return round(final_score, 1)

# Global instance
soil_refiner = SoilRefiner()
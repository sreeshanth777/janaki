"""
Fertilizer Cost Optimization Module
Suggests cheaper fertilizer combinations with similar nutrient composition
"""

import json
from typing import Dict, List, Tuple, Optional

class FertilizerOptimizer:
    def __init__(self):
        # Common fertilizer database with NPK ratios and approximate costs (per kg)
        self.fertilizers = {
            # Single nutrient fertilizers
            "Urea": {"N": 46, "P": 0, "K": 0, "cost_per_kg": 6.5},
            "DAP": {"N": 18, "P": 46, "K": 0, "cost_per_kg": 28.0},
            "MOP": {"N": 0, "P": 0, "K": 60, "cost_per_kg": 18.0},
            "SSP": {"N": 0, "P": 16, "K": 0, "cost_per_kg": 8.5},
            "TSP": {"N": 0, "P": 46, "K": 0, "cost_per_kg": 25.0},
            
            # Complex fertilizers
            "NPK 10-26-26": {"N": 10, "P": 26, "K": 26, "cost_per_kg": 22.0},
            "NPK 12-32-16": {"N": 12, "P": 32, "K": 16, "cost_per_kg": 24.0},
            "NPK 17-17-17": {"N": 17, "P": 17, "K": 17, "cost_per_kg": 26.0},
            "NPK 20-20-0": {"N": 20, "P": 20, "K": 0, "cost_per_kg": 20.0},
            "NPK 14-35-14": {"N": 14, "P": 35, "K": 14, "cost_per_kg": 28.0},
            
            # Organic alternatives
            "Compost": {"N": 1.5, "P": 1.0, "K": 1.0, "cost_per_kg": 3.0},
            "Vermicompost": {"N": 2.0, "P": 1.5, "K": 1.5, "cost_per_kg": 8.0},
            "Neem Cake": {"N": 5.0, "P": 1.0, "K": 1.4, "cost_per_kg": 15.0},
            "Bone Meal": {"N": 4.0, "P": 12.0, "K": 0, "cost_per_kg": 25.0},
        }
    
    def calculate_fertilizer_cost(self, fertilizer_name: str, quantity_kg: float) -> float:
        """Calculate cost for given fertilizer and quantity"""
        if fertilizer_name not in self.fertilizers:
            return 0
        return self.fertilizers[fertilizer_name]["cost_per_kg"] * quantity_kg
    
    def find_cheaper_alternatives(self, 
                                recommended_fertilizer: str, 
                                required_n: float, 
                                required_p: float, 
                                required_k: float,
                                area_hectares: float = 1.0) -> Dict:
        """
        Find cheaper fertilizer combinations that provide similar nutrients
        """
        if recommended_fertilizer not in self.fertilizers:
            return {"error": "Recommended fertilizer not found in database"}
        
        original = self.fertilizers[recommended_fertilizer]
        
        # Calculate required quantity for recommended fertilizer
        # Assuming standard application rate based on nutrient requirements
        required_qty = max(
            required_n / (original["N"] / 100) if original["N"] > 0 else 0,
            required_p / (original["P"] / 100) if original["P"] > 0 else 0,
            required_k / (original["K"] / 100) if original["K"] > 0 else 0
        ) * area_hectares
        
        original_cost = self.calculate_fertilizer_cost(recommended_fertilizer, required_qty)
        
        # Find alternative combinations
        alternatives = []
        
        # Method 1: Single nutrient combination
        urea_qty = required_n / 46 * 100 * area_hectares if required_n > 0 else 0
        dap_qty = required_p / 46 * 100 * area_hectares if required_p > 0 else 0
        mop_qty = required_k / 60 * 100 * area_hectares if required_k > 0 else 0
        
        single_combo_cost = (
            self.calculate_fertilizer_cost("Urea", urea_qty) +
            self.calculate_fertilizer_cost("DAP", dap_qty) +
            self.calculate_fertilizer_cost("MOP", mop_qty)
        )
        
        if single_combo_cost < original_cost:
            alternatives.append({
                "name": "Single Nutrient Mix",
                "combination": [
                    {"fertilizer": "Urea", "quantity_kg": round(urea_qty, 1), "cost": round(self.calculate_fertilizer_cost("Urea", urea_qty), 2)},
                    {"fertilizer": "DAP", "quantity_kg": round(dap_qty, 1), "cost": round(self.calculate_fertilizer_cost("DAP", dap_qty), 2)},
                    {"fertilizer": "MOP", "quantity_kg": round(mop_qty, 1), "cost": round(self.calculate_fertilizer_cost("MOP", mop_qty), 2)}
                ],
                "total_cost": round(single_combo_cost, 2),
                "savings": round(original_cost - single_combo_cost, 2),
                "savings_percent": round((original_cost - single_combo_cost) / original_cost * 100, 1)
            })
        
        # Method 2: Organic + Chemical mix
        organic_ratio = 0.3  # 30% organic
        chemical_ratio = 0.7  # 70% chemical
        
        organic_n = required_n * organic_ratio
        organic_p = required_p * organic_ratio
        organic_k = required_k * organic_ratio
        
        vermi_qty = max(organic_n / 2, organic_p / 1.5, organic_k / 1.5) * 100 * area_hectares
        remaining_n = required_n * chemical_ratio
        remaining_p = required_p * chemical_ratio
        remaining_k = required_k * chemical_ratio
        
        chem_urea = remaining_n / 46 * 100 * area_hectares
        chem_dap = remaining_p / 46 * 100 * area_hectares
        chem_mop = remaining_k / 60 * 100 * area_hectares
        
        organic_combo_cost = (
            self.calculate_fertilizer_cost("Vermicompost", vermi_qty) +
            self.calculate_fertilizer_cost("Urea", chem_urea) +
            self.calculate_fertilizer_cost("DAP", chem_dap) +
            self.calculate_fertilizer_cost("MOP", chem_mop)
        )
        
        if organic_combo_cost < original_cost:
            alternatives.append({
                "name": "Organic + Chemical Mix",
                "combination": [
                    {"fertilizer": "Vermicompost", "quantity_kg": round(vermi_qty, 1), "cost": round(self.calculate_fertilizer_cost("Vermicompost", vermi_qty), 2)},
                    {"fertilizer": "Urea", "quantity_kg": round(chem_urea, 1), "cost": round(self.calculate_fertilizer_cost("Urea", chem_urea), 2)},
                    {"fertilizer": "DAP", "quantity_kg": round(chem_dap, 1), "cost": round(self.calculate_fertilizer_cost("DAP", chem_dap), 2)},
                    {"fertilizer": "MOP", "quantity_kg": round(chem_mop, 1), "cost": round(self.calculate_fertilizer_cost("MOP", chem_mop), 2)}
                ],
                "total_cost": round(organic_combo_cost, 2),
                "savings": round(original_cost - organic_combo_cost, 2),
                "savings_percent": round((original_cost - organic_combo_cost) / original_cost * 100, 1)
            })
        
        # Sort alternatives by savings
        alternatives.sort(key=lambda x: x["savings"], reverse=True)
        
        return {
            "original": {
                "fertilizer": recommended_fertilizer,
                "quantity_kg": round(required_qty, 1),
                "cost": round(original_cost, 2)
            },
            "alternatives": alternatives[:3],  # Top 3 alternatives
            "area_hectares": area_hectares
        }
    
    def get_fertilizer_info(self, fertilizer_name: str) -> Optional[Dict]:
        """Get detailed information about a specific fertilizer"""
        if fertilizer_name not in self.fertilizers:
            return None
        
        info = self.fertilizers[fertilizer_name].copy()
        info["name"] = fertilizer_name
        return info
    
    def list_all_fertilizers(self) -> List[Dict]:
        """Get list of all available fertilizers with their properties"""
        return [
            {
                "name": name,
                "N": data["N"],
                "P": data["P"], 
                "K": data["K"],
                "cost_per_kg": data["cost_per_kg"]
            }
            for name, data in self.fertilizers.items()
        ]

# Global instance
fertilizer_optimizer = FertilizerOptimizer()
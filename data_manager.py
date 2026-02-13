"""
Zenith Farms - Unified Crop Prediction AI
Data Manager - Loads all CSVs and provides Q&A capabilities
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import re

import config


class AgriculturalDataManager:
    """
    Manages all agricultural data from CSV files.
    Provides data access and Q&A capabilities.
    """
    
    def __init__(self):
        self.data = {}
        self.metadata = {}
        self._load_all_data()
        self._build_knowledge_base()
    
    def _load_all_data(self):
        """Load all CSV files"""
        print("\nLoading agricultural data...")
        
        # Crop Recommendation Dataset (N, P, K, temp, humidity, pH, rainfall -> crop)
        if config.CSV_FILES['crop_recommendation'].exists():
            self.data['crop_recommendation'] = pd.read_csv(config.CSV_FILES['crop_recommendation'])
            print(f"  Loaded crop_recommendation: {len(self.data['crop_recommendation'])} records")
        
        # Crop Yield Dataset (historical yield data by state, season)
        if config.CSV_FILES['crop_yield'].exists():
            self.data['crop_yield'] = pd.read_csv(config.CSV_FILES['crop_yield'])
            print(f"  Loaded crop_yield: {len(self.data['crop_yield'])} records")
        
        # Soil Nutrients Dataset (detailed nutrient analysis)
        if config.CSV_FILES['soil_nutrients'].exists():
            self.data['soil_nutrients'] = pd.read_csv(config.CSV_FILES['soil_nutrients'])
            print(f"  Loaded soil_nutrients: {len(self.data['soil_nutrients'])} records")
        
        # Crop Data (additional crop info)
        if config.CSV_FILES['crop_data'].exists():
            try:
                self.data['crop_data'] = pd.read_csv(config.CSV_FILES['crop_data'])
                print(f"  Loaded crop_data: {len(self.data['crop_data'])} records")
            except:
                pass
        
        print(f"Total datasets loaded: {len(self.data)}")
    
    def _build_knowledge_base(self):
        """Build knowledge base for Q&A"""
        self.knowledge = {}
        
        # Extract crop information
        if 'crop_recommendation' in self.data:
            df = self.data['crop_recommendation']
            self.knowledge['crops'] = df['label'].unique().tolist()
            
            # Optimal conditions per crop
            self.knowledge['crop_conditions'] = {}
            for crop in self.knowledge['crops']:
                crop_data = df[df['label'] == crop]
                self.knowledge['crop_conditions'][crop] = {
                    'N': {'min': crop_data['N'].min(), 'max': crop_data['N'].max(), 'avg': crop_data['N'].mean()},
                    'P': {'min': crop_data['P'].min(), 'max': crop_data['P'].max(), 'avg': crop_data['P'].mean()},
                    'K': {'min': crop_data['K'].min(), 'max': crop_data['K'].max(), 'avg': crop_data['K'].mean()},
                    'temperature': {'min': crop_data['temperature'].min(), 'max': crop_data['temperature'].max(), 'avg': crop_data['temperature'].mean()},
                    'humidity': {'min': crop_data['humidity'].min(), 'max': crop_data['humidity'].max(), 'avg': crop_data['humidity'].mean()},
                    'ph': {'min': crop_data['ph'].min(), 'max': crop_data['ph'].max(), 'avg': crop_data['ph'].mean()},
                    'rainfall': {'min': crop_data['rainfall'].min(), 'max': crop_data['rainfall'].max(), 'avg': crop_data['rainfall'].mean()},
                }
        
        # Extract yield information
        if 'crop_yield' in self.data:
            df = self.data['crop_yield']
            self.knowledge['states'] = df['State'].unique().tolist()
            self.knowledge['yield_crops'] = df['Crop'].unique().tolist()
            self.knowledge['seasons'] = df['Season'].str.strip().unique().tolist()
            
            # State-wise top crops
            self.knowledge['state_top_crops'] = {}
            for state in self.knowledge['states']:
                state_data = df[df['State'] == state]
                top_crops = state_data.groupby('Crop')['Production'].sum().nlargest(5).index.tolist()
                self.knowledge['state_top_crops'][state] = top_crops
    
    def get_crop_info(self, crop_name: str) -> Dict:
        """Get detailed information about a crop"""
        crop_name = crop_name.lower()
        
        info = {
            'name': crop_name,
            'conditions': None,
            'yield_data': None,
            'nutrient_requirements': None
        }
        
        # Optimal growing conditions
        if 'crop_conditions' in self.knowledge and crop_name in self.knowledge['crop_conditions']:
            info['conditions'] = self.knowledge['crop_conditions'][crop_name]
        
        # Yield data
        if 'crop_yield' in self.data:
            df = self.data['crop_yield']
            crop_data = df[df['Crop'].str.lower().str.contains(crop_name, na=False)]
            if len(crop_data) > 0:
                info['yield_data'] = {
                    'avg_yield': crop_data['Yield'].mean(),
                    'max_yield': crop_data['Yield'].max(),
                    'top_states': crop_data.groupby('State')['Production'].sum().nlargest(5).to_dict(),
                    'best_season': crop_data.groupby('Season')['Yield'].mean().idxmax()
                }
        
        return info
    
    def get_state_recommendations(self, state: str) -> Dict:
        """Get crop recommendations for a specific state"""
        if 'crop_yield' not in self.data:
            return {}
        
        df = self.data['crop_yield']
        state_data = df[df['State'].str.lower() == state.lower()]
        
        if len(state_data) == 0:
            return {'error': f'No data found for state: {state}'}
        
        return {
            'state': state,
            'top_crops': state_data.groupby('Crop')['Production'].sum().nlargest(10).to_dict(),
            'best_season': state_data.groupby('Season')['Yield'].mean().to_dict(),
            'avg_rainfall': state_data['Annual_Rainfall'].mean(),
            'total_area': state_data['Area'].sum()
        }
    
    def recommend_crop_from_conditions(
        self, 
        N: float, P: float, K: float, 
        temperature: float, humidity: float, 
        ph: float, rainfall: float
    ) -> List[Tuple[str, float]]:
        """Recommend crops based on soil and weather conditions"""
        
        if 'crop_recommendation' not in self.data:
            return []
        
        df = self.data['crop_recommendation']
        
        # Calculate distance/similarity for each crop
        recommendations = []
        
        for crop in df['label'].unique():
            crop_data = df[df['label'] == crop]
            
            # Calculate how well conditions match (lower = better match)
            n_dist = abs(N - crop_data['N'].mean()) / crop_data['N'].std() if crop_data['N'].std() > 0 else 0
            p_dist = abs(P - crop_data['P'].mean()) / crop_data['P'].std() if crop_data['P'].std() > 0 else 0
            k_dist = abs(K - crop_data['K'].mean()) / crop_data['K'].std() if crop_data['K'].std() > 0 else 0
            temp_dist = abs(temperature - crop_data['temperature'].mean()) / crop_data['temperature'].std() if crop_data['temperature'].std() > 0 else 0
            hum_dist = abs(humidity - crop_data['humidity'].mean()) / crop_data['humidity'].std() if crop_data['humidity'].std() > 0 else 0
            ph_dist = abs(ph - crop_data['ph'].mean()) / crop_data['ph'].std() if crop_data['ph'].std() > 0 else 0
            rain_dist = abs(rainfall - crop_data['rainfall'].mean()) / crop_data['rainfall'].std() if crop_data['rainfall'].std() > 0 else 0
            
            total_dist = n_dist + p_dist + k_dist + temp_dist + hum_dist + ph_dist + rain_dist
            similarity = 100 / (1 + total_dist)  # Convert distance to similarity score
            
            recommendations.append((crop, similarity))
        
        # Sort by similarity (highest first)
        recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return recommendations[:10]  # Top 10
    
    def answer_question(self, question: str) -> str:
        """Answer questions based on agricultural data"""
        question = question.lower().strip()
        
        # Question patterns and handlers
        patterns = [
            (r'what.*(crop|plant).*(grow|suitable|best).*(\w+)\s*(soil|state|region)?', self._answer_crop_recommendation),
            (r'(optimal|best|ideal).*(condition|requirement).*(\w+)', self._answer_optimal_conditions),
            (r'(yield|production).*(\w+).*(state|region)?', self._answer_yield_info),
            (r'(which|what).*(state|region).*(best|top|highest).*(\w+)', self._answer_best_state),
            (r'(npk|nutrient|fertilizer).*(\w+)', self._answer_nutrient_info),
            (r'(rainfall|rain|water).*(\w+)', self._answer_rainfall_info),
            (r'(season|when|time).*(grow|plant|sow).*(\w+)', self._answer_season_info),
            (r'(how|what).*(ph|acidity).*(\w+)', self._answer_ph_info),
            (r'(temperature|temp|climate).*(\w+)', self._answer_temperature_info),
            (r'(list|show|tell).*(crop|plant)', self._answer_list_crops),
            (r'(list|show|tell).*(state|region)', self._answer_list_states),
        ]
        
        for pattern, handler in patterns:
            match = re.search(pattern, question)
            if match:
                try:
                    return handler(question, match)
                except Exception as e:
                    continue
        
        # Default response
        return self._answer_general(question)
    
    def _answer_crop_recommendation(self, question: str, match) -> str:
        """Answer crop recommendation questions"""
        # Check for soil type mention
        for soil in config.SOIL_CLASSES:
            if soil.lower() in question:
                crops = config.SOIL_CROPS.get(soil, [])
                return f"For {soil}, the recommended crops are: {', '.join(crops)}.\n\n{config.SOIL_DESCRIPTIONS.get(soil, '')}"
        
        # Check for state mention
        for state in self.knowledge.get('states', []):
            if state.lower() in question:
                top_crops = self.knowledge.get('state_top_crops', {}).get(state, [])
                if top_crops:
                    return f"Top crops for {state} based on historical production data:\n" + \
                           "\n".join([f"  {i+1}. {crop}" for i, crop in enumerate(top_crops)])
        
        return "Please specify a soil type (Alluvial, Black, Clay, Red) or a state name for crop recommendations."
    
    def _answer_optimal_conditions(self, question: str, match) -> str:
        """Answer optimal growing conditions questions"""
        for crop in self.knowledge.get('crops', []):
            if crop in question:
                conditions = self.knowledge['crop_conditions'].get(crop, {})
                if conditions:
                    return f"""Optimal growing conditions for {crop.upper()}:

Temperature: {conditions['temperature']['avg']:.1f}C (Range: {conditions['temperature']['min']:.1f} - {conditions['temperature']['max']:.1f}C)
Humidity: {conditions['humidity']['avg']:.1f}% (Range: {conditions['humidity']['min']:.1f} - {conditions['humidity']['max']:.1f}%)
pH Level: {conditions['ph']['avg']:.2f} (Range: {conditions['ph']['min']:.2f} - {conditions['ph']['max']:.2f})
Rainfall: {conditions['rainfall']['avg']:.1f}mm (Range: {conditions['rainfall']['min']:.1f} - {conditions['rainfall']['max']:.1f}mm)

Nutrient Requirements (mg/kg):
  - Nitrogen (N): {conditions['N']['avg']:.1f} (Range: {conditions['N']['min']:.0f} - {conditions['N']['max']:.0f})
  - Phosphorus (P): {conditions['P']['avg']:.1f} (Range: {conditions['P']['min']:.0f} - {conditions['P']['max']:.0f})
  - Potassium (K): {conditions['K']['avg']:.1f} (Range: {conditions['K']['min']:.0f} - {conditions['K']['max']:.0f})"""
        
        return "Please specify a crop name to get its optimal growing conditions."
    
    def _answer_yield_info(self, question: str, match) -> str:
        """Answer yield/production questions"""
        if 'crop_yield' not in self.data:
            return "Yield data not available."
        
        df = self.data['crop_yield']
        
        for crop in self.knowledge.get('yield_crops', []):
            if crop.lower() in question:
                crop_data = df[df['Crop'].str.lower() == crop.lower()]
                if len(crop_data) > 0:
                    avg_yield = crop_data['Yield'].mean()
                    max_yield = crop_data['Yield'].max()
                    top_state = crop_data.groupby('State')['Production'].sum().idxmax()
                    return f"""Yield information for {crop}:

Average Yield: {avg_yield:.2f} tonnes/hectare
Maximum Yield: {max_yield:.2f} tonnes/hectare
Top Producing State: {top_state}
Total Production Records: {len(crop_data)}"""
        
        return "Please specify a crop name for yield information."
    
    def _answer_best_state(self, question: str, match) -> str:
        """Answer questions about best state for a crop"""
        if 'crop_yield' not in self.data:
            return "State data not available."
        
        df = self.data['crop_yield']
        
        for crop in self.knowledge.get('yield_crops', []):
            if crop.lower() in question:
                crop_data = df[df['Crop'].str.lower() == crop.lower()]
                if len(crop_data) > 0:
                    top_states = crop_data.groupby('State')['Production'].sum().nlargest(5)
                    result = f"Top 5 states for {crop} production:\n\n"
                    for i, (state, production) in enumerate(top_states.items(), 1):
                        result += f"  {i}. {state}: {production:,.0f} tonnes\n"
                    return result
        
        return "Please specify a crop name."
    
    def _answer_nutrient_info(self, question: str, match) -> str:
        """Answer NPK/nutrient questions"""
        for crop in self.knowledge.get('crops', []):
            if crop in question:
                conditions = self.knowledge['crop_conditions'].get(crop, {})
                if conditions:
                    return f"""Nutrient requirements for {crop.upper()} (mg/kg):

Nitrogen (N): {conditions['N']['avg']:.1f} (Optimal range: {conditions['N']['min']:.0f} - {conditions['N']['max']:.0f})
Phosphorus (P): {conditions['P']['avg']:.1f} (Optimal range: {conditions['P']['min']:.0f} - {conditions['P']['max']:.0f})
Potassium (K): {conditions['K']['avg']:.1f} (Optimal range: {conditions['K']['min']:.0f} - {conditions['K']['max']:.0f})

Tips:
- Apply nitrogen in split doses during growth stages
- Phosphorus is essential for root development
- Potassium improves disease resistance and fruit quality"""
        
        # Soil type nutrients
        for soil in config.SOIL_CLASSES:
            if soil.lower() in question:
                nutrients = config.SOIL_NUTRIENTS.get(soil, {})
                return f"""Nutrient characteristics of {soil}:

Nitrogen (N): {nutrients.get('N', 'N/A')}
Phosphorus (P): {nutrients.get('P', 'N/A')}
Potassium (K): {nutrients.get('K', 'N/A')}
pH Range: {nutrients.get('pH', 'N/A')}
Drainage: {nutrients.get('drainage', 'N/A')}"""
        
        return "Please specify a crop or soil type for nutrient information."
    
    def _answer_rainfall_info(self, question: str, match) -> str:
        """Answer rainfall questions"""
        for crop in self.knowledge.get('crops', []):
            if crop in question:
                conditions = self.knowledge['crop_conditions'].get(crop, {})
                if conditions:
                    return f"""Rainfall requirements for {crop.upper()}:

Average Required: {conditions['rainfall']['avg']:.1f} mm
Minimum: {conditions['rainfall']['min']:.1f} mm
Maximum: {conditions['rainfall']['max']:.1f} mm

Note: These values represent annual rainfall requirements."""
        
        return "Please specify a crop for rainfall requirements."
    
    def _answer_season_info(self, question: str, match) -> str:
        """Answer season/timing questions"""
        if 'crop_yield' not in self.data:
            return "Season data not available."
        
        df = self.data['crop_yield']
        
        for crop in self.knowledge.get('yield_crops', []):
            if crop.lower() in question:
                crop_data = df[df['Crop'].str.lower() == crop.lower()]
                if len(crop_data) > 0:
                    season_yield = crop_data.groupby('Season')['Yield'].mean().sort_values(ascending=False)
                    result = f"Best seasons for growing {crop}:\n\n"
                    for season, yield_val in season_yield.items():
                        result += f"  - {season.strip()}: Avg yield {yield_val:.2f} tonnes/hectare\n"
                    return result
        
        return "Please specify a crop for season information."
    
    def _answer_ph_info(self, question: str, match) -> str:
        """Answer pH questions"""
        for crop in self.knowledge.get('crops', []):
            if crop in question:
                conditions = self.knowledge['crop_conditions'].get(crop, {})
                if conditions:
                    return f"""pH requirements for {crop.upper()}:

Optimal pH: {conditions['ph']['avg']:.2f}
Range: {conditions['ph']['min']:.2f} - {conditions['ph']['max']:.2f}

pH Guide:
- Below 6.0: Acidic (add lime to raise pH)
- 6.0-7.0: Slightly acidic (ideal for most crops)
- 7.0-7.5: Neutral (ideal)
- Above 7.5: Alkaline (add sulfur to lower pH)"""
        
        return "Please specify a crop for pH requirements."
    
    def _answer_temperature_info(self, question: str, match) -> str:
        """Answer temperature questions"""
        for crop in self.knowledge.get('crops', []):
            if crop in question:
                conditions = self.knowledge['crop_conditions'].get(crop, {})
                if conditions:
                    return f"""Temperature requirements for {crop.upper()}:

Optimal Temperature: {conditions['temperature']['avg']:.1f}C
Minimum: {conditions['temperature']['min']:.1f}C
Maximum: {conditions['temperature']['max']:.1f}C

Growing Tips:
- Temperatures below minimum may cause frost damage
- Temperatures above maximum may cause heat stress
- Optimal temperature promotes best growth and yield"""
        
        return "Please specify a crop for temperature requirements."
    
    def _answer_list_crops(self, question: str, match) -> str:
        """List all available crops"""
        crops = self.knowledge.get('crops', [])
        if crops:
            result = f"Available crops in our database ({len(crops)} total):\n\n"
            for i, crop in enumerate(sorted(crops), 1):
                result += f"  {i}. {crop.capitalize()}\n"
            return result
        return "No crop data available."
    
    def _answer_list_states(self, question: str, match) -> str:
        """List all available states"""
        states = self.knowledge.get('states', [])
        if states:
            result = f"States in our database ({len(states)} total):\n\n"
            for i, state in enumerate(sorted(states), 1):
                result += f"  {i}. {state}\n"
            return result
        return "No state data available."
    
    def _answer_general(self, question: str) -> str:
        """General fallback answer"""
        return """I can help you with:

1. Crop Recommendations:
   - "What crops grow best in Alluvial soil?"
   - "What crops are suitable for Maharashtra?"

2. Growing Conditions:
   - "What are the optimal conditions for rice?"
   - "What temperature does wheat need?"

3. Yield Information:
   - "What is the yield of cotton?"
   - "Which state has highest rice production?"

4. Nutrient Requirements:
   - "What NPK does tomato need?"
   - "What is the pH requirement for mango?"

5. Season Information:
   - "When should I plant rice?"
   - "What is the best season for cotton?"

Please ask a specific question about crops, soil, or growing conditions!"""


# Singleton instance
_data_manager = None

def get_data_manager() -> AgriculturalDataManager:
    """Get singleton data manager instance"""
    global _data_manager
    if _data_manager is None:
        _data_manager = AgriculturalDataManager()
    return _data_manager


if __name__ == "__main__":
    # Test the data manager
    dm = get_data_manager()
    
    print("\n" + "="*60)
    print("Testing Q&A System")
    print("="*60)
    
    questions = [
        "What crops grow best in black soil?",
        "What are the optimal conditions for rice?",
        "Which state is best for cotton?",
        "What NPK does wheat need?",
        "When should I plant sugarcane?",
    ]
    
    for q in questions:
        print(f"\nQ: {q}")
        print(f"A: {dm.answer_question(q)[:300]}...")






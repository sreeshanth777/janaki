"""
Zenith Farms - Unified Crop Prediction AI
Combines: Soil Image Classification + Location-based Prediction + Data-based Q&A
"""

import os
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from PIL import Image
from datetime import datetime, timedelta
import requests

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
import pandas as pd

import config
from data_manager import get_data_manager


class SoilImageClassifier:
    """Classifies soil type from images using deep learning"""
    
    def __init__(self, model_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.class_names = config.SOIL_CLASSES
        
        self.transform = transforms.Compose([
            transforms.Resize((config.IMG_HEIGHT, config.IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self._load_model(model_path)
    
    def _load_model(self, model_path: str = None):
        """Load trained soil classification model"""
        if model_path is None:
            model_path = config.MODEL_DIR / 'soil_classifier_best.pth'
        
        if not Path(model_path).exists():
            print(f"Warning: Soil classifier model not found at {model_path}")
            self.model = None
            return
        
        print(f"Loading soil classifier from: {model_path}")
        
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.model.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, config.NUM_SOIL_CLASSES)
        )
        
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        print("Soil classifier loaded successfully!")
    
    def classify(self, image: Union[str, np.ndarray, Image.Image]) -> Dict:
        """
        Classify soil type from image
        
        Returns:
            Dict with predictions, top_prediction, confidence, and recommendations
        """
        if self.model is None:
            return {'error': 'Model not loaded. Please train the model first.'}
        
        # Preprocess image
        if isinstance(image, str):
            img = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert('RGB')
        else:
            img = image.convert('RGB')
        
        input_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
        
        probs = probabilities.cpu().numpy()
        
        # Get predictions
        predictions = {
            self.class_names[i]: float(probs[i] * 100)
            for i in range(len(self.class_names))
        }
        predictions = dict(sorted(predictions.items(), key=lambda x: x[1], reverse=True))
        
        top_idx = probs.argmax()
        top_class = self.class_names[top_idx]
        
        return {
            'predictions': predictions,
            'top_prediction': top_class,
            'confidence': float(probs[top_idx] * 100),
            'description': config.SOIL_DESCRIPTIONS.get(top_class, ''),
            'recommended_crops': config.SOIL_CROPS.get(top_class, []),
            'nutrients': config.SOIL_NUTRIENTS.get(top_class, {})
        }


class LocationPredictor:
    """Predicts soil/weather conditions and crops based on location coordinates"""
    
    def __init__(self):
        self.p_model = None
        self.p_scaler = None
        self.k_model = None
        self.k_scaler = None
        self.crop_model = None
        self.crop_scaler = None
        self.crop_dict = None
        
        self._load_models()
    
    def _load_models(self):
        """Load all prediction models"""
        print("Loading location-based prediction models...")
        
        # P Prediction model
        p_model_path = config.BASE_DIR / 'P_Prediction' / 'P_pred_model.pkl'
        p_scaler_path = config.BASE_DIR / 'P_Prediction' / 'P_pred_scaler.pkl'
        if p_model_path.exists() and p_scaler_path.exists():
            with open(p_model_path, 'rb') as f:
                self.p_model = pickle.load(f)
            with open(p_scaler_path, 'rb') as f:
                self.p_scaler = pickle.load(f)
            print("  P prediction model loaded")
        
        # K Prediction model
        k_model_path = config.BASE_DIR / 'K_Prediction' / 'K_pred_model.pkl'
        k_scaler_path = config.BASE_DIR / 'K_Prediction' / 'K_pred_scaler.pkl'
        if k_model_path.exists() and k_scaler_path.exists():
            with open(k_model_path, 'rb') as f:
                self.k_model = pickle.load(f)
            with open(k_scaler_path, 'rb') as f:
                self.k_scaler = pickle.load(f)
            print("  K prediction model loaded")
        
        # Crop prediction model
        crop_model_path = config.BASE_DIR / 'Crop_Data_Prediction' / 'model_pred_model.pkl'
        crop_scaler_path = config.BASE_DIR / 'Crop_Data_Prediction' / 'model_pred_scaler.pkl'
        crop_dict_path = config.BASE_DIR / 'Crop_Data_Prediction' / 'model_dict.pkl'
        if crop_model_path.exists():
            with open(crop_model_path, 'rb') as f:
                self.crop_model = pickle.load(f)
            with open(crop_scaler_path, 'rb') as f:
                self.crop_scaler = pickle.load(f)
            with open(crop_dict_path, 'rb') as f:
                self.crop_dict = pickle.load(f)
            print("  Crop prediction model loaded")
    
    def get_weather_data(self, lat: float, lon: float) -> Dict:
        """Fetch weather data from NASA POWER API"""
        try:
            end_date = datetime.now() - timedelta(days=4)
            start_date = end_date - timedelta(days=6)
            start_str = start_date.strftime("%Y%m%d")
            end_str = end_date.strftime("%Y%m%d")
            
            url = (
                "https://power.larc.nasa.gov/api/temporal/daily/point"
                "?parameters=T2M,RH2M,PRECTOTCORR"
                f"&community=AG&latitude={lat}&longitude={lon}"
                f"&start={start_str}&end={end_str}&format=JSON"
            )
            
            response = requests.get(url, timeout=30)
            data = response.json()
            
            temp_list = list(data['properties']['parameter']['T2M'].values())
            rh_list = list(data['properties']['parameter']['RH2M'].values())
            rain_list = list(data['properties']['parameter']['PRECTOTCORR'].values())
            
            return {
                'temperature': round(sum(temp_list) / len(temp_list), 2),
                'humidity': round(sum(rh_list) / len(rh_list), 2),
                'rainfall': round(sum([x * 24 for x in rain_list]) / len(rain_list), 2),
                'source': 'NASA POWER API'
            }
        except Exception as e:
            return {'error': str(e)}
    
    def get_soil_data(self, lat: float, lon: float) -> Dict:
        """Fetch soil data from SoilGrids API"""
        try:
            url = f"https://rest.isric.org/soilgrids/v2.0/properties/query?lon={lon}&lat={lat}&property=nitrogen&property=phh2o&depth=0-5cm&value=mean"
            response = requests.get(url, timeout=30)
            data = response.json()
            
            nitrogen = data['properties']['layers'][0]['depths'][0]['values']['mean'] / 100
            ph = data['properties']['layers'][1]['depths'][0]['values']['mean'] / 10
            
            return {
                'nitrogen': round(nitrogen, 2),
                'ph': round(ph, 2),
                'source': 'ISRIC SoilGrids'
            }
        except Exception as e:
            # Return default values if API fails
            return {
                'nitrogen': 50,  # Default middle value
                'ph': 6.5,  # Default neutral pH
                'source': 'Default values (API unavailable)',
                'warning': str(e)
            }
    
    def predict_phosphorus(self, N: float, temp: float, rh: float, ph: float, rain: float) -> float:
        """Predict phosphorus content"""
        if self.p_model is None:
            return 40.0  # Default value
        
        try:
            X = self.p_scaler.transform([[N, temp, rh, ph, rain]])
            return float(self.p_model.predict(X)[0])
        except:
            return 40.0
    
    def predict_potassium(self, N: float, temp: float, rh: float, ph: float, rain: float, P: float) -> float:
        """Predict potassium content"""
        if self.k_model is None:
            return 40.0  # Default value
        
        try:
            X = self.k_scaler.transform([[N, temp, rh, ph, rain, P]])
            return float(self.k_model.predict(X)[0])
        except:
            return 40.0
    
    def predict_crop(self, temp: float, rh: float, ph: float, rain: float) -> str:
        """Predict best crop based on conditions"""
        if self.crop_model is None:
            return "Unknown"
        
        try:
            X = self.crop_scaler.transform([[temp, rh, ph, rain]])
            prediction = self.crop_model.predict(X)[0]
            
            for crop, num in self.crop_dict.items():
                if num == prediction:
                    return crop.upper()
            return "Unknown"
        except:
            return "Unknown"
    
    def predict_from_location(self, lat: float, lon: float) -> Dict:
        """
        Complete prediction pipeline from location coordinates
        
        Returns:
            Dict with weather data, soil data, NPK values, and crop recommendation
        """
        result = {
            'location': {'latitude': lat, 'longitude': lon},
            'weather': {},
            'soil': {},
            'nutrients': {},
            'recommended_crop': '',
            'errors': []
        }
        
        # Get weather data
        weather = self.get_weather_data(lat, lon)
        if 'error' in weather:
            result['errors'].append(f"Weather API: {weather['error']}")
            weather = {'temperature': 25, 'humidity': 70, 'rainfall': 100}
        result['weather'] = weather
        
        # Get soil data
        soil = self.get_soil_data(lat, lon)
        if 'warning' in soil:
            result['errors'].append(f"Soil API: {soil['warning']}")
        result['soil'] = soil
        
        # Extract values
        temp = weather.get('temperature', 25)
        rh = weather.get('humidity', 70)
        rain = weather.get('rainfall', 100)
        N = soil.get('nitrogen', 50)
        ph = soil.get('ph', 6.5)
        
        # Predict P and K
        P = self.predict_phosphorus(N, temp, rh, ph, rain)
        K = self.predict_potassium(N, temp, rh, ph, rain, P)
        
        result['nutrients'] = {
            'nitrogen': round(N, 2),
            'phosphorus': round(P, 2),
            'potassium': round(K, 2),
            'ph': round(ph, 2)
        }
        
        # Predict crop
        result['recommended_crop'] = self.predict_crop(temp, rh, ph, rain)
        
        return result


class UnifiedCropPredictor:
    """
    Unified AI that combines all prediction methods:
    1. Soil image classification
    2. Location-based prediction
    3. Manual input prediction
    4. Q&A based on agricultural data
    """
    
    def __init__(self):
        print("\n" + "="*60)
        print("ZENITH FARMS - UNIFIED CROP PREDICTION AI")
        print("="*60)
        
        self.soil_classifier = SoilImageClassifier()
        self.location_predictor = LocationPredictor()
        self.data_manager = get_data_manager()
        
        # Train crop recommendation model from CSV if available
        self._train_recommendation_model()
        
        print("\nUnified Predictor initialized!")
    
    def _train_recommendation_model(self):
        """Train a simple crop recommendation model from CSV"""
        self.recommendation_model = None
        self.recommendation_scaler = None
        self.label_encoder = None
        
        if 'crop_recommendation' not in self.data_manager.data:
            return
        
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler, LabelEncoder
            
            df = self.data_manager.data['crop_recommendation']
            
            X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].values
            y = df['label'].values
            
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y)
            
            self.recommendation_scaler = StandardScaler()
            X_scaled = self.recommendation_scaler.fit_transform(X)
            
            self.recommendation_model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.recommendation_model.fit(X_scaled, y_encoded)
            
            print("  Crop recommendation model trained from CSV")
        except Exception as e:
            print(f"  Could not train recommendation model: {e}")
    
    def predict_from_image(self, image: Union[str, np.ndarray, Image.Image]) -> Dict:
        """Predict crop recommendations from soil image"""
        result = self.soil_classifier.classify(image)
        
        if 'error' in result:
            return result
        
        # Add data-based recommendations
        soil_type = result['top_prediction']
        
        # Get additional info from data manager
        result['additional_info'] = {
            'soil_description': config.SOIL_DESCRIPTIONS.get(soil_type, ''),
            'nutrient_profile': config.SOIL_NUTRIENTS.get(soil_type, {}),
            'growing_tips': self._get_soil_tips(soil_type)
        }
        
        return result
    
    def predict_from_location(self, lat: float, lon: float) -> Dict:
        """Predict crop recommendations from GPS coordinates"""
        result = self.location_predictor.predict_from_location(lat, lon)
        
        # Add data-based recommendations
        nutrients = result.get('nutrients', {})
        weather = result.get('weather', {})
        
        if self.recommendation_model is not None and nutrients and weather:
            try:
                X = [[
                    nutrients.get('nitrogen', 50),
                    nutrients.get('phosphorus', 40),
                    nutrients.get('potassium', 40),
                    weather.get('temperature', 25),
                    weather.get('humidity', 70),
                    nutrients.get('ph', 6.5),
                    weather.get('rainfall', 100)
                ]]
                X_scaled = self.recommendation_scaler.transform(X)
                
                # Get top 5 predictions with probabilities
                probs = self.recommendation_model.predict_proba(X_scaled)[0]
                top_indices = probs.argsort()[-5:][::-1]
                
                result['top_crops'] = [
                    {
                        'crop': self.label_encoder.inverse_transform([idx])[0],
                        'probability': float(probs[idx] * 100)
                    }
                    for idx in top_indices
                ]
            except Exception as e:
                result['model_error'] = str(e)
        
        return result
    
    def predict_from_manual_input(
        self, 
        N: float, P: float, K: float,
        temperature: float, humidity: float,
        ph: float, rainfall: float
    ) -> Dict:
        """Predict crops from manually entered values"""
        result = {
            'input': {
                'N': N, 'P': P, 'K': K,
                'temperature': temperature,
                'humidity': humidity,
                'ph': ph,
                'rainfall': rainfall
            },
            'recommendations': []
        }
        
        # Use data manager for recommendations
        recommendations = self.data_manager.recommend_crop_from_conditions(
            N, P, K, temperature, humidity, ph, rainfall
        )
        result['recommendations'] = [
            {'crop': crop, 'score': score}
            for crop, score in recommendations
        ]
        
        # Also use trained model if available
        if self.recommendation_model is not None:
            try:
                X = [[N, P, K, temperature, humidity, ph, rainfall]]
                X_scaled = self.recommendation_scaler.transform(X)
                probs = self.recommendation_model.predict_proba(X_scaled)[0]
                top_indices = probs.argsort()[-5:][::-1]
                
                result['model_predictions'] = [
                    {
                        'crop': self.label_encoder.inverse_transform([idx])[0],
                        'probability': float(probs[idx] * 100)
                    }
                    for idx in top_indices
                ]
            except:
                pass
        
        return result
    
    def answer_question(self, question: str) -> str:
        """Answer agricultural questions using the knowledge base"""
        return self.data_manager.answer_question(question)
    
    def _get_soil_tips(self, soil_type: str) -> List[str]:
        """Get growing tips for a soil type"""
        tips = {
            "Alluvial soil": [
                "Excellent for intensive agriculture",
                "Maintain proper drainage to prevent waterlogging",
                "Regular addition of organic matter improves yield",
                "Ideal for crop rotation practices",
                "Best suited for paddy, wheat, and sugarcane"
            ],
            "Black Soil": [
                "Best suited for rain-fed agriculture",
                "Add gypsum to prevent soil cracking",
                "Deep plowing recommended before monsoon",
                "Excellent moisture retention - reduce irrigation",
                "Ideal for cotton and oilseeds"
            ],
            "Clay soil": [
                "Improve drainage with sand or organic matter",
                "Avoid working soil when wet",
                "Mulching helps regulate temperature",
                "Consider raised beds for better drainage",
                "Good for rice and vegetables"
            ],
            "Red soil": [
                "Add lime to correct acidity if needed",
                "Regular application of organic fertilizers",
                "Mulching prevents nutrient leaching",
                "Green manuring improves nitrogen content",
                "Suitable for millets and groundnuts"
            ]
        }
        return tips.get(soil_type, [])
    
    def generate_comprehensive_report(
        self,
        image: Optional[Union[str, np.ndarray]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        manual_input: Optional[Dict] = None
    ) -> str:
        """Generate a comprehensive agricultural report"""
        
        report = f"""
================================================================================
              ZENITH FARMS - COMPREHENSIVE AGRICULTURAL REPORT
================================================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

"""
        
        # Image-based analysis
        if image is not None:
            result = self.predict_from_image(image)
            if 'error' not in result:
                report += f"""
--------------------------------------------------------------------------------
                         SOIL IMAGE ANALYSIS
--------------------------------------------------------------------------------

Detected Soil Type: {result['top_prediction']}
Confidence: {result['confidence']:.1f}%

Soil Composition Analysis:
"""
                for soil, pct in result['predictions'].items():
                    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    report += f"  {soil:15s} [{bar}] {pct:5.1f}%\n"
                
                report += f"""
Description: {result['description']}

Recommended Crops: {', '.join(result['recommended_crops'])}

Soil Characteristics:
  - Nitrogen: {result['nutrients'].get('N', 'N/A')}
  - Phosphorus: {result['nutrients'].get('P', 'N/A')}
  - Potassium: {result['nutrients'].get('K', 'N/A')}
  - pH Range: {result['nutrients'].get('pH', 'N/A')}
  - Drainage: {result['nutrients'].get('drainage', 'N/A')}

Growing Tips:
"""
                for tip in result['additional_info']['growing_tips']:
                    report += f"  - {tip}\n"
        
        # Location-based analysis
        if lat is not None and lon is not None:
            result = self.predict_from_location(lat, lon)
            report += f"""
--------------------------------------------------------------------------------
                      LOCATION-BASED ANALYSIS
--------------------------------------------------------------------------------

Coordinates: {lat:.4f}°N, {lon:.4f}°E

Weather Conditions:
  Temperature: {result['weather'].get('temperature', 'N/A')}°C
  Humidity: {result['weather'].get('humidity', 'N/A')}%
  Rainfall: {result['weather'].get('rainfall', 'N/A')} mm

Soil Nutrients (estimated):
  Nitrogen (N): {result['nutrients'].get('nitrogen', 'N/A')} mg/kg
  Phosphorus (P): {result['nutrients'].get('phosphorus', 'N/A')} mg/kg
  Potassium (K): {result['nutrients'].get('potassium', 'N/A')} mg/kg
  pH: {result['nutrients'].get('ph', 'N/A')}

Primary Recommendation: {result.get('recommended_crop', 'N/A')}
"""
            if 'top_crops' in result:
                report += "\nTop Crop Recommendations:\n"
                for i, crop_info in enumerate(result['top_crops'], 1):
                    report += f"  {i}. {crop_info['crop'].capitalize()} ({crop_info['probability']:.1f}% match)\n"
        
        # Manual input analysis
        if manual_input:
            result = self.predict_from_manual_input(**manual_input)
            report += f"""
--------------------------------------------------------------------------------
                      MANUAL INPUT ANALYSIS
--------------------------------------------------------------------------------

Input Parameters:
  N: {manual_input['N']} mg/kg
  P: {manual_input['P']} mg/kg
  K: {manual_input['K']} mg/kg
  Temperature: {manual_input['temperature']}°C
  Humidity: {manual_input['humidity']}%
  pH: {manual_input['ph']}
  Rainfall: {manual_input['rainfall']} mm

Top Recommendations:
"""
            for i, rec in enumerate(result['recommendations'][:5], 1):
                report += f"  {i}. {rec['crop'].capitalize()} (Score: {rec['score']:.1f})\n"
        
        report += """
================================================================================
                    REPORT GENERATED BY ZENITH FARMS AI
               For agricultural guidance only - consult local experts
================================================================================
"""
        
        return report


# Global instance
_predictor = None

def get_predictor() -> UnifiedCropPredictor:
    """Get singleton predictor instance"""
    global _predictor
    if _predictor is None:
        _predictor = UnifiedCropPredictor()
    return _predictor


if __name__ == "__main__":
    predictor = get_predictor()
    
    print("\n" + "="*60)
    print("Testing Manual Input Prediction")
    print("="*60)
    
    result = predictor.predict_from_manual_input(
        N=90, P=42, K=43,
        temperature=25, humidity=80,
        ph=6.5, rainfall=200
    )
    
    print("\nTop Recommendations:")
    for rec in result['recommendations'][:5]:
        print(f"  {rec['crop']}: {rec['score']:.1f}")
    
    print("\n" + "="*60)
    print("Testing Q&A")
    print("="*60)
    
    print("\nQ: What crops grow best in black soil?")
    print(f"A: {predictor.answer_question('What crops grow best in black soil?')}")






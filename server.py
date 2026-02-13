"""
Janaki Farms - Simple Flask API Server
Serves the HTML frontend and handles predictions
"""

import os
import sys
import json
import base64
import requests
from io import BytesIO
from datetime import datetime
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
from PIL import Image

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from smart_advisor import SmartAdvisor, get_current_season
from chatbot import get_chatbot
from fertilizer_optimizer import fertilizer_optimizer
from location_handler import location_handler
from soil_refiner import soil_refiner

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# Initialize components
advisor = SmartAdvisor()
soil_classifier = None
chatbot = None

# Weather API (OpenWeatherMap - free tier)
WEATHER_API_KEY = os.environ.get('OPENWEATHER_API_KEY', '4d8fb5b93d4af21d66a2948710284366')  # Free demo key

def load_soil_classifier():
    """Load soil classifier if available"""
    global soil_classifier
    try:
        from crop_predictor import SoilImageClassifier
        soil_classifier = SoilImageClassifier()
        print("Soil classifier loaded!")
    except Exception as e:
        print(f"Soil classifier not available: {e}")

def load_chatbot():
    """Load chatbot"""
    global chatbot
    try:
        chatbot = get_chatbot()
        print("Chatbot loaded!")
    except Exception as e:
        print(f"Chatbot initialization error: {e}")

# ============================================================
# API ROUTES
# ============================================================

@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('.', 'index.html')

@app.route('/api/season', methods=['GET'])
def get_season():
    """Get current agricultural season"""
    season = get_current_season()
    return jsonify(season)

@app.route('/api/soil-from-location', methods=['POST'])
def soil_from_location():
    """Get soil type from location"""
    data = request.json
    from smart_advisor import get_soil_from_location
    
    result = get_soil_from_location(
        lat=data.get('lat'),
        lon=data.get('lon'),
        state=data.get('state')
    )
    return jsonify(result)

@app.route('/api/predict-image', methods=['POST'])
def predict_from_image():
    """Predict soil type from uploaded image"""
    global soil_classifier
    
    if soil_classifier is None:
        return jsonify({'error': 'Soil classifier not loaded. Run training first.'})
    
    try:
        # Get image from request
        if 'image' not in request.files:
            # Try base64
            data = request.json
            if data and 'image' in data:
                image_data = base64.b64decode(data['image'].split(',')[1])
                image = Image.open(BytesIO(image_data))
            else:
                return jsonify({'error': 'No image provided'})
        else:
            image = Image.open(request.files['image'])
        
        # Predict
        result = soil_classifier.classify(image)
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/smart-advice', methods=['POST'])
def smart_advice():
    """Get complete smart farming advice"""
    data = request.json
    
    try:
        advice = advisor.get_complete_advice(
            lat=data.get('lat'),
            lon=data.get('lon'),
            state=data.get('state'),
            crop=data.get('crop'),
            temperature=float(data.get('temperature', 25)),
            humidity=float(data.get('humidity', 70)),
            rainfall=float(data.get('rainfall', 100)),
            soil_n=float(data.get('n', 50)),
            soil_p=float(data.get('p', 30)),
            soil_k=float(data.get('k', 40)),
            area_hectares=float(data.get('area', 1))
        )
        
        # Add formatted text
        advice['formatted'] = advisor.format_advice(advice)
        
        return jsonify(advice)
    
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/crop-recommend', methods=['POST'])
def crop_recommend():
    """Get crop recommendations from manual input"""
    data = request.json
    
    try:
        from data_manager import get_data_manager
        dm = get_data_manager()
        
        recommendations = dm.recommend_crop_from_conditions(
            N=float(data.get('n', 50)),
            P=float(data.get('p', 30)),
            K=float(data.get('k', 40)),
            temperature=float(data.get('temperature', 25)),
            humidity=float(data.get('humidity', 70)),
            ph=float(data.get('ph', 6.5)),
            rainfall=float(data.get('rainfall', 100))
        )
        
        return jsonify({
            'recommendations': [{'crop': c, 'score': s} for c, s in recommendations[:10]]
        })
    
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/ask', methods=['POST'])
def ask_question():
    """Answer agricultural questions"""
    data = request.json
    question = data.get('question', '')
    
    try:
        from data_manager import get_data_manager
        dm = get_data_manager()
        answer = dm.answer_question(question)
        return jsonify({'answer': answer})
    
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/pest-warnings', methods=['POST'])
def pest_warnings():
    """Get pest and disease warnings"""
    data = request.json
    
    from smart_advisor import get_pest_disease_warnings
    
    warnings = get_pest_disease_warnings(
        crop=data.get('crop', 'rice'),
        humidity=float(data.get('humidity', 70)),
        temperature=float(data.get('temperature', 25)),
        rainfall=float(data.get('rainfall', 100))
    )
    
    return jsonify({'warnings': warnings})

@app.route('/api/water-plan', methods=['POST'])
def water_plan():
    """Calculate water requirements"""
    data = request.json
    
    from smart_advisor import calculate_water_needs
    
    result = calculate_water_needs(
        crop=data.get('crop', 'rice'),
        area_hectares=float(data.get('area', 1)),
        current_rainfall=float(data.get('rainfall', 100))
    )
    
    return jsonify(result)

@app.route('/api/fertilizer-plan', methods=['POST'])
def fertilizer_plan():
    """Calculate fertilizer requirements"""
    data = request.json
    
    from smart_advisor import calculate_fertilizer_needs
    
    result = calculate_fertilizer_needs(
        crop=data.get('crop', 'rice'),
        area_hectares=float(data.get('area', 1)),
        soil_n=float(data.get('n', 50)),
        soil_p=float(data.get('p', 25)),
        soil_k=float(data.get('k', 150))
    )
    
    return jsonify(result)

# ============================================================
# WEATHER API
# ============================================================

@app.route('/api/weather', methods=['GET', 'POST'])
def get_weather():
    """Get live weather data"""
    try:
        if request.method == 'POST':
            data = request.json
            lat = data.get('lat')
            lon = data.get('lon')
            city = data.get('city')
        else:
            lat = request.args.get('lat')
            lon = request.args.get('lon')
            city = request.args.get('city')
        
        # Build API URL
        if lat and lon:
            url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={WEATHER_API_KEY}&units=metric"
        elif city:
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={WEATHER_API_KEY}&units=metric"
        else:
            return jsonify({'error': 'Please provide lat/lon or city name'})
        
        response = requests.get(url, timeout=10)
        weather_data = response.json()
        
        if response.status_code != 200:
            return jsonify({'error': weather_data.get('message', 'Weather API error')})
        
        # Format response
        result = {
            'temperature': round(weather_data['main']['temp'], 1),
            'feels_like': round(weather_data['main']['feels_like'], 1),
            'humidity': weather_data['main']['humidity'],
            'pressure': weather_data['main']['pressure'],
            'wind_speed': round(weather_data['wind']['speed'] * 3.6, 1),  # m/s to km/h
            'wind_direction': weather_data['wind'].get('deg', 0),
            'description': weather_data['weather'][0]['description'].title(),
            'icon': weather_data['weather'][0]['icon'],
            'location': weather_data['name'],
            'country': weather_data['sys']['country'],
            'clouds': weather_data['clouds']['all'],
            'visibility': weather_data.get('visibility', 10000) / 1000,  # meters to km
            'sunrise': datetime.fromtimestamp(weather_data['sys']['sunrise']).strftime('%H:%M'),
            'sunset': datetime.fromtimestamp(weather_data['sys']['sunset']).strftime('%H:%M'),
            'timestamp': datetime.now().isoformat()
        }
        
        # Add rain data if available
        if 'rain' in weather_data:
            result['rain_1h'] = weather_data['rain'].get('1h', 0)
            result['rain_3h'] = weather_data['rain'].get('3h', 0)
        else:
            result['rain_1h'] = 0
            result['rain_3h'] = 0
        
        return jsonify(result)
    
    except requests.exceptions.Timeout:
        return jsonify({'error': 'Weather service timeout. Please try again.'})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/weather/forecast', methods=['GET', 'POST'])
def get_forecast():
    """Get 5-day weather forecast"""
    try:
        if request.method == 'POST':
            data = request.json
            lat = data.get('lat')
            lon = data.get('lon')
            city = data.get('city')
        else:
            lat = request.args.get('lat')
            lon = request.args.get('lon')
            city = request.args.get('city')
        
        if lat and lon:
            url = f"https://api.openweathermap.org/data/2.5/forecast?lat={lat}&lon={lon}&appid={WEATHER_API_KEY}&units=metric"
        elif city:
            url = f"https://api.openweathermap.org/data/2.5/forecast?q={city},IN&appid={WEATHER_API_KEY}&units=metric"
        else:
            return jsonify({'error': 'Please provide lat/lon or city name'})
        
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if response.status_code != 200:
            return jsonify({'error': data.get('message', 'Weather API error')})
        
        # Process forecast data (every 3 hours for 5 days)
        forecast = []
        for item in data['list'][:16]:  # Next 48 hours
            forecast.append({
                'datetime': item['dt_txt'],
                'temperature': round(item['main']['temp'], 1),
                'humidity': item['main']['humidity'],
                'description': item['weather'][0]['description'].title(),
                'icon': item['weather'][0]['icon'],
                'wind_speed': round(item['wind']['speed'] * 3.6, 1),
                'rain': item.get('rain', {}).get('3h', 0)
            })
        
        return jsonify({
            'location': data['city']['name'],
            'country': data['city']['country'],
            'forecast': forecast
        })
    
    except Exception as e:
        return jsonify({'error': str(e)})

# ============================================================
# ENHANCED FEATURES API
# ============================================================

@app.route('/api/location/detect', methods=['POST'])
def detect_location():
    """Enhanced location detection with error handling"""
    try:
        result = location_handler.detect_location_from_ip()
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/location/validate', methods=['POST'])
def validate_location():
    """Validate coordinates and get location info"""
    data = request.json
    lat = float(data.get('lat'))
    lon = float(data.get('lon'))
    
    try:
        result = location_handler.validate_coordinates(lat, lon)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/location/nearby', methods=['POST'])
def nearby_locations():
    """Get nearby major cities for better data availability"""
    data = request.json
    lat = float(data.get('lat'))
    lon = float(data.get('lon'))
    radius = int(data.get('radius', 50))
    
    try:
        result = location_handler.suggest_nearby_locations(lat, lon, radius)
        return jsonify({'nearby_locations': result})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/fertilizer/alternatives', methods=['POST'])
def fertilizer_alternatives():
    """Get cheaper fertilizer alternatives"""
    data = request.json
    
    try:
        result = fertilizer_optimizer.find_cheaper_alternatives(
            recommended_fertilizer=data.get('recommended_fertilizer', 'NPK 17-17-17'),
            required_n=float(data.get('required_n', 50)),
            required_p=float(data.get('required_p', 30)),
            required_k=float(data.get('required_k', 40)),
            area_hectares=float(data.get('area_hectares', 1))
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/fertilizer/list', methods=['GET'])
def list_fertilizers():
    """Get list of all available fertilizers"""
    try:
        result = fertilizer_optimizer.list_all_fertilizers()
        return jsonify({'fertilizers': result})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/soil/refine', methods=['POST'])
def refine_soil_analysis():
    """Refine soil analysis with user-provided details"""
    data = request.json
    
    try:
        result = soil_refiner.refine_soil_analysis(
            auto_detected_data=data.get('auto_detected_data', {}),
            user_soil_texture=data.get('soil_texture'),
            user_organic_matter=data.get('organic_matter'),
            user_ph=data.get('ph'),
            user_drainage=data.get('drainage')
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/soil/suitability', methods=['POST'])
def crop_suitability():
    """Check crop suitability for given soil conditions"""
    data = request.json
    
    try:
        result = soil_refiner.get_crop_suitability_score(
            soil_data=data.get('soil_data', {}),
            crop=data.get('crop', 'rice')
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/soil/improvements', methods=['POST'])
def soil_improvements():
    """Get soil improvement suggestions"""
    data = request.json
    
    try:
        result = soil_refiner.suggest_soil_improvements(
            soil_data=data.get('soil_data', {}),
            target_crop=data.get('target_crop')
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/weather/enhanced', methods=['POST'])
def enhanced_weather():
    """Get weather with enhanced error handling and fallbacks"""
    data = request.json
    lat = float(data.get('lat'))
    lon = float(data.get('lon'))
    
    try:
        result = location_handler.get_weather_with_fallback(lat, lon)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

# ============================================================
# CHATBOT API
# ============================================================

@app.route('/api/chat', methods=['POST'])
def chat():
    """Chat with AI assistant"""
    global chatbot
    
    data = request.json
    message = data.get('message', '')
    weather_data = data.get('weather')  # Optional weather context
    
    if not chatbot:
        try:
            chatbot = get_chatbot()
        except Exception as e:
            return jsonify({'error': f'Chatbot not available: {e}'})
    
    try:
        response = chatbot.get_response(message, weather_data)
        return jsonify({
            'response': response,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/chat/recommend', methods=['POST'])
def chat_recommend():
    """Get crop recommendations from chatbot"""
    global chatbot
    
    data = request.json
    
    if not chatbot:
        try:
            chatbot = get_chatbot()
        except Exception as e:
            return jsonify({'error': f'Chatbot not available: {e}'})
    
    try:
        recommendations = chatbot.recommend_crops(
            n=float(data.get('n', 50)),
            p=float(data.get('p', 30)),
            k=float(data.get('k', 40)),
            temperature=float(data.get('temperature', 25)),
            humidity=float(data.get('humidity', 70)),
            ph=float(data.get('ph', 6.5)),
            rainfall=float(data.get('rainfall', 100))
        )
        
        return jsonify({
            'recommendations': [{'crop': c, 'score': round(s, 2)} for c, s in recommendations]
        })
    except Exception as e:
        return jsonify({'error': str(e)})

# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("JANAKI FARMS - WEB SERVER")
    print("="*60)
    
    # Try to load soil classifier
    load_soil_classifier()
    
    # Load chatbot
    load_chatbot()
    
    print(f"\nStarting server at http://127.0.0.1:5000")
    print("Features: Soil Analysis | Crop Recommendation | Weather | AI Chat")
    print("="*60)
    
    app.run(host='127.0.0.1', port=5000, debug=True)



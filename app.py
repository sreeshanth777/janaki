"""
Janaki Farms - Unified Crop Prediction AI
Complete Web Application with Gradio
Features:
1. Soil Image Classification
2. Location-based Prediction (GPS coordinates)
3. Manual Input Prediction
4. Agricultural Q&A Chatbot
5. Smart Advisor (Season, Pest/Disease, Water, Fertilizer)
"""

import numpy as np
from typing import Tuple, Dict, Optional, Any
from datetime import datetime
import json
import os

import gradio as gr
import pandas as pd

import config
from crop_predictor import get_predictor, UnifiedCropPredictor
from smart_advisor import SmartAdvisor, get_current_season
from ai_chatbot import AgriculturalChatbot


# ============================================================
# PREDICTION FUNCTIONS
# ============================================================

def predict_from_image(image: np.ndarray) -> Tuple[Dict, str, str, str]:
    """Predict from soil image"""
    if image is None:
        return {}, "Please upload an image", "", ""
    
    try:
        predictor = get_predictor()
        result = predictor.predict_from_image(image)
        
        if 'error' in result:
            return {}, result['error'], "", ""
        
        # Format predictions
        predictions = {k: v/100 for k, v in result['predictions'].items()}
        
        top_text = f"{result['top_prediction']} ({result['confidence']:.1f}%)"
        description = result['description']
        crops = ", ".join(result['recommended_crops'])
        
        return predictions, top_text, description, crops
    
    except Exception as e:
        return {}, f"Error: {str(e)}", "", ""


def predict_from_location(lat: float, lon: float) -> str:
    """Predict from GPS coordinates"""
    if lat == 0 and lon == 0:
        return "Please enter valid coordinates"
    
    try:
        predictor = get_predictor()
        result = predictor.predict_from_location(lat, lon)
        
        output = f"""
## Location Analysis: {lat:.4f}N, {lon:.4f}E

### Weather Conditions
- Temperature: {result['weather'].get('temperature', 'N/A')}C
- Humidity: {result['weather'].get('humidity', 'N/A')}%
- Rainfall: {result['weather'].get('rainfall', 'N/A')} mm

### Soil Nutrients
- Nitrogen (N): {result['nutrients'].get('nitrogen', 'N/A')} mg/kg
- Phosphorus (P): {result['nutrients'].get('phosphorus', 'N/A')} mg/kg
- Potassium (K): {result['nutrients'].get('potassium', 'N/A')} mg/kg
- pH: {result['nutrients'].get('ph', 'N/A')}

### Recommended Crop: **{result.get('recommended_crop', 'N/A')}**
"""
        
        if 'top_crops' in result:
            output += "\n### Top 5 Crop Recommendations:\n"
            for i, crop in enumerate(result['top_crops'], 1):
                output += f"{i}. {crop['crop'].capitalize()} ({crop['probability']:.1f}% match)\n"
        
        if result.get('errors'):
            output += f"\n*Note: Some data sources were unavailable*"
        
        return output
    
    except Exception as e:
        return f"Error: {str(e)}"


def predict_from_manual(n, p, k, temp, humidity, ph, rainfall) -> str:
    """Predict from manual input"""
    try:
        predictor = get_predictor()
        result = predictor.predict_from_manual_input(
            N=float(n), P=float(p), K=float(k),
            temperature=float(temp), humidity=float(humidity),
            ph=float(ph), rainfall=float(rainfall)
        )
        
        output = f"""
## Crop Recommendations

### Your Input Values:
- N: {n} mg/kg | P: {p} mg/kg | K: {k} mg/kg
- Temperature: {temp}C | Humidity: {humidity}%
- pH: {ph} | Rainfall: {rainfall} mm

### Top Recommendations:
"""
        
        for i, rec in enumerate(result['recommendations'][:5], 1):
            bar = "█" * int(rec['score'] / 5) + "░" * (20 - int(rec['score'] / 5))
            output += f"{i}. **{rec['crop'].capitalize()}** [{bar}] {rec['score']:.1f}\n"
        
        if 'model_predictions' in result:
            output += "\n### AI Model Predictions:\n"
            for i, pred in enumerate(result['model_predictions'][:3], 1):
                output += f"{i}. {pred['crop'].capitalize()} ({pred['probability']:.1f}%)\n"
        
        return output
    
    except Exception as e:
        return f"Error: {str(e)}"


def answer_question(question: str, history: list) -> Tuple[list, str]:
    """Answer agricultural questions using the AI model"""
    if not question.strip():
        return history, ""
    
    try:
        if not chatbot:
            return history, "Error: AI Chatbot is not available. Please try again later."
        
        # Generate response using our AI model
        response = chatbot.generate_response(question)
        
        # Add to history
        history.append((question, response))
        return history, ""
    except Exception as e:
        return history, f"Error: {str(e)}"


def generate_report(image, lat, lon, n, p, k, temp, humidity, ph, rainfall) -> str:
    """Generate comprehensive report"""
    try:
        predictor = get_predictor()
        
        manual_input = None
        if any([n, p, k, temp, humidity, ph, rainfall]):
            manual_input = {
                'N': float(n or 50), 'P': float(p or 40), 'K': float(k or 40),
                'temperature': float(temp or 25), 'humidity': float(humidity or 70),
                'ph': float(ph or 6.5), 'rainfall': float(rainfall or 100)
            }
        
        report = predictor.generate_comprehensive_report(
            image=image,
            lat=float(lat) if lat else None,
            lon=float(lon) if lon else None,
            manual_input=manual_input
        )
        
        return report
    
    except Exception as e:
        return f"Error generating report: {str(e)}"


# ============================================================
# GRADIO INTERFACE
# ============================================================

def create_interface():
    """Create the complete Gradio interface with enhanced UI/UX"""
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        max-width: 1200px !important;
        margin: 0 auto !important;
        padding: 20px !important;
    }
    .tab-nav {
        margin-bottom: 20px !important;
    }
    .input-panel {
        background: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .output-panel {
        background: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #4CAF50;
    }
    .primary-btn {
        background: linear-gradient(135deg, #2D5A3D 0%, #4A7C59 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 24px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    .primary-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .slider-container .wrap {
        margin-bottom: 10px;
    }
    """
    
    with gr.Blocks(
        title="Janaki Farms AI | Smart Agriculture Assistant",
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="teal",
            neutral_hue="slate"
        ),
        css=custom_css
    ) as demo:
        
        # Enhanced Header with Navigation
        gr.HTML("""
            <header style="background: linear-gradient(135deg, #2D5A3D 0%, #4A7C59 100%); 
                        border-radius: 15px; margin-bottom: 25px; overflow: hidden;">
                <div style="padding: 25px 30px; text-align: center;">
                    <h1 style="color: white; margin: 0; font-size: 2.5em; font-weight: 700;">
                        🌾 Janaki Farms AI
                    </h1>
                    <p style="color: #E8D5B7; font-size: 1.1em; margin: 10px 0 0;">
                        Smart Agricultural Intelligence for Modern Farmers
                    </p>
                </div>
                <nav style="background: rgba(0,0,0,0.1); padding: 10px 20px; display: flex; gap: 15px;">
                    <a href="#" class="tab-nav-link active" data-tab="soil-tab">Soil Analysis</a>
                    <a href="#" class="tab-nav-link" data-tab="location-tab">Location Insights</a>
                    <a href="#" class="tab-nav-link" data-tab="manual-tab">Manual Input</a>
                    <a href="#" class="tab-nav-link" data-tab="chat-tab">Ask Expert</a>
                </nav>
            </header>
            <style>
                .tab-nav-link {
                    color: rgba(255,255,255,0.8);
                    text-decoration: none;
                    padding: 8px 15px;
                    border-radius: 6px;
                    font-weight: 500;
                    transition: all 0.3s ease;
                }
                .tab-nav-link:hover, .tab-nav-link.active {
                    background: rgba(255,255,255,0.2);
                    color: white;
                }
            </style>
        """)
        
        with gr.Tabs():
            # ============================================================
            # TAB 1: SOIL IMAGE CLASSIFICATION
            # ============================================================
            with gr.TabItem("📷 Soil Analysis", id="soil-tab"):
                gr.Markdown("## 🌱 Soil Analysis & Crop Recommendations")
                gr.Markdown("Upload a clear photo of your soil to identify its type and get personalized crop recommendations.")
                
                with gr.Row(equal_height=True):
                    # Input Panel
                    with gr.Column(scale=1, variant="panel"):
                        with gr.Group():
                            gr.Markdown("### 1. Upload Soil Image")
                            image_input = gr.Image(
                                label="",
                                type="numpy",
                                height=300,
                                show_label=False,
                                interactive=True
                            )
                            gr.HTML("<div style='text-align: center; margin: 10px 0; color: #666;'>or</div>")
                            gr.Examples(
                                examples=[["path/to/example_soil1.jpg"], ["path/to/example_soil2.jpg"]],
                                inputs=image_input,
                                label="Example Soil Images",
                                examples_per_page=2
                            )
                        
                        analyze_btn = gr.Button(
                            "🔍 Analyze Soil Composition",
                            variant="primary",
                            size="lg",
                            elem_classes=["primary-btn"]
                        )
                    
                    # Output Panel
                    with gr.Column(scale=1, variant="panel"):
                        gr.Markdown("### Analysis Results")
                        with gr.Row():
                            with gr.Column(scale=1):
                                soil_predictions = gr.Plot(label="Soil Composition")
                            with gr.Column(scale=1):
                                soil_type = gr.Textbox(
                                    label="Detected Soil Type",
                                    interactive=False,
                                    container=False
                                )
                                soil_description = gr.Textbox(
                                    label="Description",
                                    interactive=False,
                                    max_lines=3,
                                    container=False
                                )
                        
                        with gr.Accordion("🌾 Recommended Crops", open=True):
                            recommended_crops = gr.HTML()
                        
                        gr.HTML("""
                        <div style="margin-top: 15px; padding: 12px; background: #f0f9f0; border-radius: 8px; border-left: 4px solid #4CAF50;">
                            <h4 style="margin: 0 0 8px 0; color: #2D5A3D;">💡 Tip</h4>
                            <p style="margin: 0; color: #4a7c59;">For best results, take photos in natural daylight with a neutral background.</p>
                        </div>
                        """)
                
                analyze_btn.click(
                    fn=predict_from_image,
                    inputs=[image_input],
                    outputs=[soil_predictions, soil_type, soil_description, recommended_crops]
                )
            
            # ============================================================
            # TAB 2: LOCATION-BASED PREDICTION
            # ============================================================
            with gr.TabItem("📍 Location Insights", id="location-tab"):
                gr.Markdown("## 🌍 Location-Based Agricultural Insights")
                gr.Markdown("Enter your location details to get localized weather, soil data, and crop recommendations.")
                
                with gr.Row(equal_height=True):
                    # Input Panel
                    with gr.Column(scale=1, variant="panel"):
                        gr.Markdown("### 1. Enter Location")
                        
                        with gr.Group():
                            with gr.Row():
                                lat_input = gr.Number(
                                    label="Latitude",
                                    value=28.6139,
                                    precision=6,
                                    minimum=-90,
                                    maximum=90,
                                    step=0.0001
                                )
                                lon_input = gr.Number(
                                    label="Longitude",
                                    value=77.2090,
                                    precision=6,
                                    minimum=-180,
                                    maximum=180,
                                    step=0.0001
                                )
                            
                            # Add map component (placeholder for future implementation)
                            gr.HTML("""
                            <div style="height: 200px; background: #f5f5f5; border-radius: 8px; 
                                        display: flex; align-items: center; justify-content: center;
                                        margin: 15px 0; border: 2px dashed #ddd;">
                                <p style="color: #888;">Interactive Map (Coming Soon)</p>
                            </div>
                            """)
                        
                        with gr.Accordion("📍 Find My Location", open=False):
                            gr.HTML("""
                            <div style="margin-bottom: 15px;">
                                <p>Allow browser to access your location for automatic detection:</p>
                                <button onclick="getLocation()" style="padding: 8px 16px; background: #4CAF50; 
                                    color: white; border: none; border-radius: 4px; cursor: pointer;">
                                    🌍 Detect My Location
                                </button>
                                <p id="locationStatus" style="margin: 10px 0 0 0; font-size: 0.9em; color: #666;"></p>
                            </div>
                            <script>
                            function getLocation() {
                                const status = document.getElementById('locationStatus');
                                status.textContent = 'Detecting your location...';
                                
                                if (navigator.geolocation) {
                                    navigator.geolocation.getCurrentPosition(
                                        function(position) {
                                            const lat = position.coords.latitude;
                                            const lon = position.coords.longitude;
                                            document.querySelector('input[data-testid="number-Latitude"]').value = lat;
                                            document.querySelector('input[data-testid="number-Longitude"]').value = lon;
                                            status.innerHTML = 'Location detected successfully! <span style="color: #4CAF50;">✓</span>';
                                            // Trigger input event to update the values in Gradio
                                            const event = new Event('input', { bubbles: true });
                                            document.querySelector('input[data-testid="number-Latitude"]').dispatchEvent(event);
                                            document.querySelector('input[data-testid="number-Longitude"]').dispatchEvent(event);
                                        },
                                        function(error) {
                                            let message = 'Error getting location: ';
                                            switch(error.code) {
                                                case error.PERMISSION_DENIED:
                                                    message += 'User denied the request for geolocation.';
                                                    break;
                                                case error.POSITION_UNAVAILABLE:
                                                    message += 'Location information is unavailable.';
                                                    break;
                                                case error.TIMEOUT:
                                                    message += 'The request to get user location timed out.';
                                                    break;
                                                default:
                                                    message += 'An unknown error occurred.';
                                            }
                                            status.textContent = message;
                                        }
                                    );
                                } else {
                                    status.textContent = 'Geolocation is not supported by this browser.';
                                }
                            }
                            </script>
                            """)
                        
                        with gr.Accordion("🌐 Example Locations", open=False):
                            gr.Examples(
                                examples=[
                                    [28.6139, 77.2090, "Delhi, India"],
                                    [19.0760, 72.8777, "Mumbai, India"],
                                    [12.9716, 77.5946, "Bangalore, India"],
                                    [13.0827, 80.2707, "Chennai, India"]
                                ],
                                inputs=[lat_input, lon_input, gr.Textbox(visible=False)],
                                label="Quick Select"
                            )
                        
                        location_btn = gr.Button(
                            "🌍 Analyze Location",
                            variant="primary",
                            size="lg",
                            elem_classes=["primary-btn"]
                        )
                    
                    # Output Panel
                    with gr.Column(scale=1, variant="panel"):
                        gr.Markdown("### Location Analysis")
                        location_output = gr.HTML(
                            "<div style='text-align: center; padding: 40px 20px; color: #666;'>"
                            "<p>Enter location details and click 'Analyze Location' to see results</p>"
                            "<p>🌡️ Weather data • 🌱 Soil analysis • 🌾 Crop recommendations</p>"
                            "</div>"
                        )
                
                location_btn.click(
                    fn=predict_from_location,
                    inputs=[lat_input, lon_input],
                    outputs=[location_output]
                )
            
            # ============================================================
            # TAB 3: MANUAL INPUT PREDICTION
            # ============================================================
            with gr.TabItem("✏️ Manual Input", id="manual-tab"):
                gr.Markdown("## 🌡️ Custom Crop Recommendations")
                gr.Markdown("Enter your soil and weather parameters to get personalized crop recommendations.")
                
                with gr.Row(equal_height=True):
                    # Input Panel
                    with gr.Column(scale=1, variant="panel"):
                        with gr.Tabs():
                            with gr.TabItem("🌱 Soil Parameters"):
                                gr.Markdown("### Soil Nutrients (mg/kg)")
                                with gr.Group():
                                    n_input = gr.Slider(
                                        0, 150, value=50, step=1,
                                        label="Nitrogen (N)",
                                        info="Essential for leaf growth and green color"
                                    )
                                    p_input = gr.Slider(
                                        0, 150, value=40, step=1,
                                        label="Phosphorus (P)",
                                        info="Important for root development and energy transfer"
                                    )
                                    k_input = gr.Slider(
                                        0, 210, value=40, step=1,
                                        label="Potassium (K)",
                                        info="Vital for overall plant health and disease resistance"
                                    )
                                
                                gr.Markdown("### Soil Properties")
                                with gr.Group():
                                    ph_input = gr.Slider(
                                        3.5, 10, value=6.5, step=0.1,
                                        label="pH Level",
                                        info="Measures soil acidity/alkalinity (7 is neutral)"
                                    )
                                    
                                    # Add visual pH scale
                                    gr.HTML("""
                                    <div style="margin: 10px 0 15px 0;">
                                        <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                                            <span style="color: #e74c3c;">Acidic</span>
                                            <span style="color: #2ecc71;">Neutral</span>
                                            <span style="color: #e67e22;">Alkaline</span>
                                        </div>
                                        <div style="height: 10px; background: linear-gradient(90deg, #e74c3c 0%, #f39c12 30%, #2ecc71 50%, #f39c12 70%, #e74c3c 100%); 
                                                    border-radius: 5px; overflow: hidden;">
                                            <div id="ph-indicator" style="height: 100%; width: 4px; background: #333; position: relative; left: 30%;"></div>
                                        </div>
                                        <div style="display: flex; justify-content: space-between; margin-top: 5px;">
                                            <span>3.5</span>
                                            <span>7.0</span>
                                            <span>10.0</span>
                                        </div>
                                    </div>
                                    <script>
                                    document.addEventListener('DOMContentLoaded', function() {
                                        const phSlider = document.querySelector('input[aria-label="pH Level"]');
                                        const phIndicator = document.getElementById('ph-indicator');
                                        
                                        function updatePhIndicator() {
                                            const value = parseFloat(phSlider.value);
                                            const percentage = ((value - 3.5) / 6.5) * 100;
                                            phIndicator.style.left = `calc(${percentage}% - 2px)`;
                                        }
                                        
                                        phSlider.addEventListener('input', updatePhIndicator);
                                        updatePhIndicator();
                                    });
                                    </script>
                                    """)
                            
                            with gr.TabItem("🌤️ Weather Conditions"):
                                gr.Markdown("### Current Weather")
                                with gr.Group():
                                    temp_input = gr.Slider(
                                        -10, 50, value=25, step=0.5,
                                        label="Temperature (°C)",
                                        info="Current air temperature"
                                    )
                                    humidity_input = gr.Slider(
                                        0, 100, value=70, step=1,
                                        label="Humidity (%)",
                                        info="Relative humidity in the air"
                                    )
                                    rainfall_input = gr.Slider(
                                        0, 300, value=100, step=1,
                                        label="Rainfall (mm/month)",
                                        info="Average monthly rainfall"
                                    )
                                
                                # Add weather visualization
                                gr.HTML("""
                                <div style="margin: 20px 0; text-align: center;">
                                    <div id="weather-visual" style="font-size: 3em; margin-bottom: 10px;">☀️</div>
                                    <div id="weather-desc" style="color: #666;">Sunny, 25°C, 70% Humidity</div>
                                </div>
                                <script>
                                document.addEventListener('DOMContentLoaded', function() {
                                    const tempSlider = document.querySelector('input[aria-label="Temperature (°C)"]');
                                    const humiditySlider = document.querySelector('input[aria-label="Humidity (%)"]');
                                    const rainfallSlider = document.querySelector('input[aria-label="Rainfall (mm/month)"]');
                                    const weatherVisual = document.getElementById('weather-visual');
                                    const weatherDesc = document.getElementById('weather-desc');
                                    
                                    function updateWeather() {
                                        const temp = parseFloat(tempSlider.value);
                                        const humidity = parseFloat(humiditySlider.value);
                                        const rainfall = parseFloat(rainfallSlider.value);
                                        
                                        let weatherIcon = '🌤️';
                                        let condition = 'Partly Cloudy';
                                        
                                        if (rainfall > 150) {
                                            weatherIcon = '🌧️';
                                            condition = 'Rainy';
                                        } else if (temp > 30) {
                                            weatherIcon = '☀️';
                                            condition = 'Sunny';
                                        } else if (temp < 10) {
                                            weatherIcon = '❄️';
                                            condition = 'Cold';
                                        } else if (humidity > 80) {
                                            weatherIcon = '🌫️';
                                            condition = 'Humid';
                                        }
                                        
                                        weatherVisual.textContent = weatherIcon;
                                        weatherDesc.textContent = `${condition}, ${temp}°C, ${humidity}% Humidity`;
                                    }
                                    
                                    [tempSlider, humiditySlider, rainfallSlider].forEach(slider => {
                                        slider.addEventListener('input', updateWeather);
                                    });
                                    
                                    updateWeather();
                                });
                                </script>
                                """)
                        
                        manual_btn = gr.Button(
                            "🌱 Get Crop Recommendations",
                            variant="primary",
                            size="lg",
                            elem_classes=["primary-btn"],
                            full_width=True
                        )
                    
                    # Output Panel
                    with gr.Column(scale=1, variant="panel"):
                        gr.Markdown("### Recommended Crops")
                        manual_output = gr.HTML(
                            "<div style='text-align: center; padding: 40px 20px; color: #666;'>"
                            "<p>Enter your soil and weather parameters to see crop recommendations</p>"
                            "<p>🌾 Best suited crops • 📊 Growth conditions • 💧 Water needs</p>"
                            "</div>"
                        )
                
                manual_output = gr.Markdown(label="Recommendations")
                
                manual_btn.click(
                    fn=predict_from_manual,
                    inputs=[n_input, p_input, k_input, temp_input, humidity_input, ph_input, rainfall_input],
                    outputs=[manual_output]
                )
            
            # ============================================================
            # TAB 4: Q&A CHATBOT
            # ============================================================
            with gr.TabItem("💬 Ask Expert", id="chat-tab"):
                gr.Markdown("## 🤖 Agricultural Expert Assistant")
                gr.Markdown("Ask any question about farming, crops, soil, weather, and more! Our AI assistant is here to help.")
                
                with gr.Row(equal_height=True):
                    # Chat Interface
                    with gr.Column(scale=2, variant="panel"):
                        chatbot = gr.Chatbot(
                            label="Chat with Zenith AI",
                            height=500,
                            show_label=False,
                            bubble_full_width=False
                        )
                        
                        with gr.Row():
                            question_input = gr.Textbox(
                                label="",
                                placeholder="Type your question here... (e.g., What's the best time to plant rice in North India?)",
                                container=False,
                                scale=5,
                                min_width=100
                            )
                            ask_btn = gr.Button(
                                "Ask",
                                variant="primary",
                                size="lg",
                                min_width=100,
                                elem_classes=["primary-btn"]
                            )
                        
                        with gr.Row():
                            clear_btn = gr.Button("🗑️ Clear Chat", size="sm")
                            voice_btn = gr.Button("🎤 Voice Input", size="sm")
                    
                    # Sidebar with Quick Actions
                    with gr.Column(scale=1, variant="panel"):
                        gr.Markdown("### Quick Actions")
                        
                        with gr.Accordion("🌾 Common Questions", open=True):
                            gr.Examples(
                                examples=[
                                    ["What's the best fertilizer for tomatoes?"],
                                    ["How to control pests in rice fields?"],
                                    ["Best crops for black soil in Maharashtra?"],
                                    ["How much water does wheat need?"],
                                    ["Organic farming methods for vegetables"]
                                ],
                                inputs=[question_input],
                                label="",
                                examples_per_page=5
                            )
                        
                        with gr.Accordion("📚 Farming Guides", open=True):
                            gr.HTML("""
                            <div style="display: flex; flex-direction: column; gap: 8px;">
                                <a href="#" class="guide-link" style="display: flex; align-items: center; padding: 8px 12px; background: #f5f5f5; border-radius: 6px; text-decoration: none; color: #333; transition: all 0.2s;">
                                    <span style="margin-right: 10px;">🌱</span>
                                    <span>Beginner's Guide to Organic Farming</span>
                                </a>
                                <a href="#" class="guide-link" style="display: flex; align-items: center; padding: 8px 12px; background: #f5f5f5; border-radius: 6px; text-decoration: none; color: #333; transition: all 0.2s;">
                                    <span style="margin-right: 10px;">💧</span>
                                    <span>Efficient Irrigation Techniques</span>
                                </a>
                                <a href="#" class="guide-link" style="display: flex; align-items: center; padding: 8px 12px; background: #f5f5f5; border-radius: 6px; text-decoration: none; color: #333; transition: all 0.2s;">
                                    <span style="margin-right: 10px;">🐛</span>
                                    <span>Pest Management Handbook</span>
                                </a>
                            </div>
                            <style>
                                .guide-link:hover {
                                    background: #e8f5e9 !important;
                                    transform: translateX(3px);
                                }
                            </style>
                            """)
                        
                        with gr.Accordion("📊 Recent Analysis", open=True):
                            gr.HTML("""
                            <div style="color: #666; font-size: 0.9em;">
                                <p>Your recent analyses will appear here.</p>
                                <div style="margin-top: 10px; padding: 10px; background: #f8f9fa; border-radius: 6px; border-left: 3px solid #4CAF50;">
                                    <div style="font-weight: 500; color: #2D5A3D;">Soil Analysis</div>
                                    <div style="font-size: 0.85em; color: #666;">Black Soil • 15 min ago</div>
                                </div>
                            </div>
                            """)
                
                # Chat functionality
                def respond(message, chat_history):
                    # This is a placeholder - in a real app, you would call your AI model here
                    if not message.strip():
                        return "", chat_history
                    
                    # Add user message to chat history
                    chat_history.append((message, None))
                    
                    # Simulate typing indicator
                    yield chat_history
                    
                    # Simulate AI response (replace with actual AI call)
                    import time
                    time.sleep(1)  # Simulate processing time
                    
                    # Sample responses based on keywords
                    message_lower = message.lower()
                    if "fertilizer" in message_lower and "tomato" in message_lower:
                        response = """For tomatoes, I recommend a balanced fertilizer with an NPK ratio of 5-10-10 or 10-10-10. 
                        
                        **Key Nutrients:**
                        - Nitrogen (N): For healthy leaf growth
                        - Phosphorus (P): For root and fruit development
                        - Potassium (K): For overall plant health
                        
                        **Application Tips:**
                        1. Before planting: Mix compost into the soil
                        2. At planting: Use a starter fertilizer
                        3. During growth: Side-dress with fertilizer when first fruits appear
                        
                        Would you like more specific recommendations based on your soil test results?
                        """
                    elif "pest" in message_lower and "rice" in message_lower:
                        response = """For rice pest management, here are some effective strategies:
                        
                        **Common Rice Pests:**
                        - Stem borers
                        - Brown plant hoppers
                        - Leaf folders
                        
                        **Integrated Pest Management (IPM) Approach:**
                        1. **Cultural Control:**
                           - Use pest-resistant varieties
                           - Maintain proper water levels
                           - Practice crop rotation
                        
                        2. **Biological Control:**
                           - Encourage natural predators (spiders, dragonflies)
                           - Use biopesticides like neem oil
                        
                        3. **Chemical Control (as last resort):**
                           - Use recommended pesticides only when necessary
                           - Follow proper application guidelines
                        
                        Would you like specific recommendations for your region?
                        """
                    else:
                        response = f"I'm here to help with your farming questions! You asked: {message}\n\nThis is a demo response. In the full version, I would provide specific, accurate information based on your query and location data."
                    
                    # Add AI response to chat history
                    chat_history[-1] = (chat_history[-1][0], response)
                    return "", chat_history
                
                # Connect the chat interface
                msg = question_input
                ask_btn.click(
                    fn=respond,
                    inputs=[msg, chatbot],
                    outputs=[msg, chatbot]
                )
                
                # Handle Enter key press
                question_input.submit(
                    fn=respond,
                    inputs=[question_input, chatbot],
                    outputs=[question_input, chatbot]
                )
                
                # Clear chat history
                def clear_chat():
                    return []
                
                clear_btn.click(
                    fn=clear_chat,
                    outputs=[chatbot]
                )
                
                question_input.submit(
                    fn=answer_question,
                    inputs=[question_input, chatbot],
                    outputs=[question_input, chatbot]
                )
            
            # ============================================================
            # TAB 5: SMART ADVISOR
            # ============================================================
            with gr.TabItem("🧠 Smart Advisor"):
                season = get_current_season()
                gr.Markdown(f"""### 🌾 Smart Agricultural Advisor
                
**Current Season: {season['name']} ({season['hindi']})** - {season['months']}

Get complete farming advice including pest/disease warnings, water & fertilizer planning.
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("**Location**")
                        advisor_state = gr.Dropdown(
                            choices=["Select State"] + config.INDIAN_STATES,
                            label="State",
                            value="Select State"
                        )
                        advisor_lat = gr.Number(label="Latitude (optional)", precision=4)
                        advisor_lon = gr.Number(label="Longitude (optional)", precision=4)
                        
                        gr.Markdown("**Crop & Area**")
                        advisor_crop = gr.Dropdown(
                            choices=["Rice", "Wheat", "Cotton", "Maize", "Sugarcane", 
                                    "Groundnut", "Soybean", "Potato", "Tomato", "Onion"],
                            label="Select Crop",
                            value="Rice"
                        )
                        advisor_area = gr.Slider(0.5, 50, value=1, step=0.5, label="Area (hectares)")
                    
                    with gr.Column(scale=1):
                        gr.Markdown("**Weather Conditions**")
                        advisor_temp = gr.Slider(10, 45, value=28, label="Temperature (°C)")
                        advisor_humidity = gr.Slider(30, 100, value=70, label="Humidity (%)")
                        advisor_rainfall = gr.Slider(0, 300, value=100, label="Rainfall (mm)")
                        
                        gr.Markdown("**Soil Nutrients (optional)**")
                        with gr.Row():
                            advisor_n = gr.Number(label="N", value=50, precision=0)
                            advisor_p = gr.Number(label="P", value=30, precision=0)
                            advisor_k = gr.Number(label="K", value=40, precision=0)
                
                advisor_btn = gr.Button("🧠 Get Smart Advice", variant="primary", size="lg")
                advisor_output = gr.Textbox(label="Complete Farming Advice", lines=30, interactive=False)
                
                def get_smart_advice(state, lat, lon, crop, area, temp, humidity, rainfall, n, p, k):
                    try:
                        advisor = SmartAdvisor()
                        advice = advisor.get_complete_advice(
                            lat=float(lat) if lat else None,
                            lon=float(lon) if lon else None,
                            state=state if state != "Select State" else None,
                            crop=crop,
                            temperature=float(temp),
                            humidity=float(humidity),
                            rainfall=float(rainfall),
                            soil_n=float(n),
                            soil_p=float(p),
                            soil_k=float(k),
                            area_hectares=float(area)
                        )
                        return advisor.format_advice(advice)
                    except Exception as e:
                        return f"Error: {str(e)}"
                
                advisor_btn.click(
                    fn=get_smart_advice,
                    inputs=[advisor_state, advisor_lat, advisor_lon, advisor_crop, advisor_area,
                           advisor_temp, advisor_humidity, advisor_rainfall, advisor_n, advisor_p, advisor_k],
                    outputs=[advisor_output]
                )
            
            # ============================================================
            # TAB 6: COMPREHENSIVE REPORT
            # ============================================================
            with gr.TabItem("📋 Generate Report"):
                gr.Markdown("### Generate a comprehensive agricultural report")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**Soil Image (Optional)**")
                        report_image = gr.Image(label="Upload Image", type="numpy", height=200)
                        
                        gr.Markdown("**Location (Optional)**")
                        report_lat = gr.Number(label="Latitude", precision=4)
                        report_lon = gr.Number(label="Longitude", precision=4)
                    
                    with gr.Column():
                        gr.Markdown("**Manual Values (Optional)**")
                        with gr.Row():
                            report_n = gr.Number(label="N", precision=1)
                            report_p = gr.Number(label="P", precision=1)
                            report_k = gr.Number(label="K", precision=1)
                        with gr.Row():
                            report_temp = gr.Number(label="Temp", precision=1)
                            report_humidity = gr.Number(label="Humidity", precision=1)
                        with gr.Row():
                            report_ph = gr.Number(label="pH", precision=2)
                            report_rainfall = gr.Number(label="Rainfall", precision=1)
                
                report_btn = gr.Button("📄 Generate Comprehensive Report", variant="primary", size="lg")
                report_output = gr.Textbox(label="Report", lines=30, interactive=False)
                
                report_btn.click(
                    fn=generate_report,
                    inputs=[report_image, report_lat, report_lon, report_n, report_p, report_k, 
                           report_temp, report_humidity, report_ph, report_rainfall],
                    outputs=[report_output]
                )
        
        # Footer
        gr.HTML("""
            <div style="text-align: center; padding: 20px; margin-top: 20px; border-top: 1px solid #ddd;">
                <p style="color: #666;">🌾 <strong>Janaki Farms AI</strong> - Cultivating Tomorrow, Today</p>
                <p style="color: #999; font-size: 0.9em;">Predictions are for guidance only. Please consult local agricultural experts.</p>
            </div>
        """)
    
    return demo


def main():
    """Launch the application"""
    
    print("\n" + "="*60)
    print("JANAKI FARMS - UNIFIED CROP PREDICTION AI")
    print("="*60)
    
    # Check for models
    soil_model = config.MODEL_DIR / 'soil_classifier_best.pth'
    crop_model = config.MODEL_DIR / 'crop_recommendation_model.pkl'
    
    if not soil_model.exists():
        print("\n[!] Soil classifier not found. Run 'python train.py' first.")
    else:
        print("[OK] Soil classifier found")
    
    if not crop_model.exists():
        print("[!] Crop recommendation model not found.")
    else:
        print("[OK] Crop recommendation model found")
    
    # Initialize predictor
    print("\nInitializing predictor...")
    try:
        predictor = get_predictor()
        print("Predictor initialized!")
    except Exception as e:
        print(f"Warning: {e}")
    
    # Launch
    print(f"\nLaunching web interface...")
    print(f"URL: http://{config.APP_HOST}:{config.APP_PORT}")
    print("="*60)
    
    demo = create_interface()
    demo.footer = """
    <div style="text-align: center; margin-top: 30px; padding: 20px; color: #666; font-size: 0.9em;">
        <p>🌱 <strong>Janaki Farms AI</strong> - Empowering Farmers with AI-Powered Agricultural Intelligence</p>
        <div style="margin: 15px 0; display: flex; justify-content: center; gap: 20px;">
            <a href="#" style="color: #4CAF50; text-decoration: none;">About Us</a>
            <a href="#" style="color: #4CAF50; text-decoration: none;">Contact</a>
            <a href="#" style="color: #4CAF50; text-decoration: none;">Privacy Policy</a>
            <a href="#" style="color: #4CAF50; text-decoration: none;">Terms of Service</a>
        </div>
        <p> 2025 Janaki Farms. All rights reserved.</p>
    </div>
    """
    
    # Add analytics and tracking (placeholder)
    demo.head = """
    <!-- Google Analytics (example) -->
    <script async src="https://www.googletagmanager.com/gtag/js?id=YOUR_GA_ID"></script>
    <script>
      window.dataLayer = window.dataLayer || [];
      function gtag(){dataLayer.push(arguments);}
      gtag('js', new Date());
      gtag('config', 'YOUR_GA_ID');
    </script>
    """
    
    # Launch the demo with improved configuration
    demo.launch(
        share=config.SHARE_LINK,
        server_name=config.SERVER_NAME,
        server_port=config.SERVER_PORT,
        favicon_path="favicon.ico",
        show_api=False,
        show_error=True,
        debug=False
    )


def _get_weather_emoji(weather_code: int) -> str:
    """Convert weather code to emoji"""
    # WMO Weather interpretation codes (https://open-meteo.com/en/docs)
    if weather_code in [0]:
        return "☀️"  # Clear sky
    elif weather_code in [1, 2, 3]:
        return "⛅"  # Mainly clear, partly cloudy, and overcast
    elif weather_code in [45, 48]:
        return "🌫️"  # Fog and depositing rime fog
    elif weather_code in [51, 53, 55]:
        return "🌧️"  # Drizzle: Light, moderate, and dense intensity
    elif weather_code in [56, 57]:
        return "🌧️❄️"  # Freezing Drizzle: Light and dense intensity
    elif weather_code in [61, 63, 65]:
        return "🌧️"  # Rain: Slight, moderate and heavy intensity
    elif weather_code in [66, 67]:
        return "🌧️❄️"  # Freezing Rain: Light and heavy intensity
    elif weather_code in [71, 73, 75]:
        return "❄️"  # Snow fall: Slight, moderate, and heavy intensity
    elif weather_code in [77]:
        return "🌨️"  # Snow grains
    elif weather_code in [80, 81, 82]:
        return "🌧️"  # Rain showers: Slight, moderate, and violent
    elif weather_code in [85, 86]:
        return "🌨️"  # Snow showers slight and heavy
    elif weather_code in [95, 96, 99]:
        return "⛈️"  # Thunderstorm: Slight or moderate, with slight and heavy hail
    else:
        return "🌤️"  # Default weather icon

if __name__ == "__main__":
    # Add _get_weather_emoji to the global scope for Gradio callbacks
    import __main__
    __main__._get_weather_emoji = _get_weather_emoji
    
    # Run the application
    main()

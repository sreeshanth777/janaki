"""
Janaki Farms - Unified Crop Prediction AI
Configuration Settings
"""

import os
from pathlib import Path

# ============================================================
# PATH CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "Dataset"
TRAIN_DIR = DATASET_DIR / "Train"
TEST_DIR = DATASET_DIR / "test"
MODEL_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

# Create directories
MODEL_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ============================================================
# CSV DATA FILES
# ============================================================
CSV_FILES = {
    'crop_recommendation': BASE_DIR / 'Crop_recommendation.csv',
    'crop_yield': BASE_DIR / 'crop_yield.csv',
    'soil_nutrients': BASE_DIR / 'dataset.csv',
    'crop_data': BASE_DIR / 'Crop_Data_Prediction' / 'Crop_Data.xlsx.csv',
}

# ============================================================
# SOIL CLASSIFICATION
# ============================================================
SOIL_CLASSES = ["Alluvial soil", "Black Soil", "Clay soil", "Red soil"]
NUM_SOIL_CLASSES = len(SOIL_CLASSES)

SOIL_DESCRIPTIONS = {
    "Alluvial soil": "Rich and fertile soil found in river plains. High in nutrients, excellent water retention. Ideal for rice, wheat, sugarcane, and vegetables.",
    "Black Soil": "Also called Regur soil. High moisture retention, self-plowing, rich in calcium, potassium, and magnesium. Perfect for cotton, soybeans, citrus crops.",
    "Clay soil": "Dense, nutrient-rich soil with poor drainage. Holds water and nutrients well. Suitable for rice paddies, broccoli, and cabbage.",
    "Red soil": "Iron-rich soil with good drainage, slightly acidic. Found in tropical regions. Great for groundnuts, millets, potatoes, and fruits."
}

SOIL_CROPS = {
    "Alluvial soil": ["Rice", "Wheat", "Sugarcane", "Maize", "Pulses", "Oilseeds", "Vegetables"],
    "Black Soil": ["Cotton", "Soybean", "Wheat", "Jowar", "Sunflower", "Citrus", "Tobacco"],
    "Clay soil": ["Rice", "Lettuce", "Broccoli", "Cabbage", "Beans", "Peas", "Wheat"],
    "Red soil": ["Groundnut", "Millet", "Potato", "Tomato", "Tobacco", "Wheat", "Pulses"]
}

# Soil nutrient characteristics
SOIL_NUTRIENTS = {
    "Alluvial soil": {"N": "High", "P": "Medium", "K": "High", "pH": "6.5-7.5", "drainage": "Good"},
    "Black Soil": {"N": "Low", "P": "Low", "K": "High", "pH": "7.0-8.5", "drainage": "Poor"},
    "Clay soil": {"N": "Medium", "P": "Medium", "K": "Medium", "pH": "6.0-7.0", "drainage": "Poor"},
    "Red soil": {"N": "Low", "P": "Low", "K": "Low", "pH": "5.5-6.5", "drainage": "Good"}
}

# ============================================================
# MODEL CONFIGURATION
# ============================================================
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
MODEL_ARCHITECTURE = 'resnet18'

# ============================================================
# TRAINING CONFIGURATION  
# ============================================================
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42
EARLY_STOPPING_PATIENCE = 7

# ============================================================
# CROP RECOMMENDATION MODEL CONFIGURATION
# ============================================================
CROP_FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
CROP_LABELS = [
    'rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas', 'mothbeans',
    'mungbean', 'blackgram', 'lentil', 'pomegranate', 'banana', 'mango',
    'grapes', 'watermelon', 'muskmelon', 'apple', 'orange', 'papaya',
    'coconut', 'cotton', 'jute', 'coffee'
]

# ============================================================
# INDIAN STATES (for location-based predictions)
# ============================================================
INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal"
]

SEASONS = ["Kharif", "Rabi", "Whole Year", "Summer", "Winter", "Autumn"]

# ============================================================
# WEB APP CONFIGURATION
# ============================================================
APP_HOST = "127.0.0.1"
APP_PORT = 7860
GRADIO_SHARE = False

# Gradio launch configuration
SHARE_LINK = False
SERVER_NAME = "127.0.0.1"
SERVER_PORT = 7860

print("Configuration loaded successfully!")
print(f"  Dataset: {DATASET_DIR}")
print(f"  Soil Classes: {NUM_SOIL_CLASSES}")
print(f"  CSV Files: {len(CSV_FILES)}")

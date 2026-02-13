"""
Janaki Farms - AI Agricultural Chatbot
Trained on all datasets with live weather integration
"""

import json
import pickle
import random
import numpy as np
import pandas as pd
from pathlib import Path
import re
import os

# For neural network
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    NLTK_AVAILABLE = True
except:
    NLTK_AVAILABLE = False

try:
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.optimizers import SGD
    from sklearn.utils import shuffle
    TF_AVAILABLE = True
except:
    TF_AVAILABLE = False

import config


class JanakiChatbot:
    """
    AI Chatbot trained on all agricultural datasets
    """
    
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.chatbot_dir = self.base_dir / "ai-chatbot-tensorflow2-default-v1"
        
        # Load intents
        self.intents = self._load_intents()
        
        # Load all data
        self.crop_data = {}
        self._load_all_datasets()
        
        # Initialize NLP components
        self.lemmatizer = None
        self.model = None
        self.words = []
        self.classes = []
        
        if NLTK_AVAILABLE:
            self.lemmatizer = WordNetLemmatizer()
        
        # Try to load or train model
        self._initialize_model()
        
        print("JanakiChatbot initialized!")
    
    def _load_intents(self):
        """Load intents from JSON"""
        intents_path = self.chatbot_dir / "intents.json"
        if intents_path.exists():
            with open(intents_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"intents": []}
    
    def _load_all_datasets(self):
        """Load all CSV datasets for dynamic answers"""
        print("Loading agricultural datasets...")
        
        # Crop Recommendation (N, P, K, temp, humidity, pH, rainfall -> crop)
        crop_rec_path = self.base_dir / "Crop_recommendation.csv"
        if crop_rec_path.exists():
            self.crop_data['crop_recommendation'] = pd.read_csv(crop_rec_path)
            print(f"  - Crop recommendation: {len(self.crop_data['crop_recommendation'])} records")
        
        # Crop Yield
        crop_yield_path = self.base_dir / "crop_yield.csv"
        if crop_yield_path.exists():
            self.crop_data['crop_yield'] = pd.read_csv(crop_yield_path)
            print(f"  - Crop yield: {len(self.crop_data['crop_yield'])} records")
        
        # Soil Nutrients
        nutrients_path = self.base_dir / "dataset.csv"
        if nutrients_path.exists():
            self.crop_data['soil_nutrients'] = pd.read_csv(nutrients_path)
            print(f"  - Soil nutrients: {len(self.crop_data['soil_nutrients'])} records")
        
        # India Agriculture Production
        india_agri_path = self.base_dir / "India Agriculture Crop Production.csv" / "India Agriculture Crop Production.csv"
        if india_agri_path.exists():
            self.crop_data['india_production'] = pd.read_csv(india_agri_path)
            print(f"  - India production: {len(self.crop_data['india_production'])} records")
        
        # Build knowledge base
        self._build_knowledge_base()
    
    def _build_knowledge_base(self):
        """Build searchable knowledge from data"""
        self.knowledge = {
            'crops': [],
            'states': [],
            'crop_conditions': {},
            'state_crops': {},
            'crop_stats': {},
            'yield_crops': [],
            'crop_yield_info': {}
        }
        
        # From crop_recommendation
        if 'crop_recommendation' in self.crop_data:
            df = self.crop_data['crop_recommendation']
            self.knowledge['crops'] = df['label'].unique().tolist()
            
            for crop in self.knowledge['crops']:
                crop_df = df[df['label'] == crop]
                self.knowledge['crop_conditions'][crop] = {
                    'N': {'min': crop_df['N'].min(), 'max': crop_df['N'].max(), 'avg': crop_df['N'].mean()},
                    'P': {'min': crop_df['P'].min(), 'max': crop_df['P'].max(), 'avg': crop_df['P'].mean()},
                    'K': {'min': crop_df['K'].min(), 'max': crop_df['K'].max(), 'avg': crop_df['K'].mean()},
                    'temperature': {'min': crop_df['temperature'].min(), 'max': crop_df['temperature'].max(), 'avg': crop_df['temperature'].mean()},
                    'humidity': {'min': crop_df['humidity'].min(), 'max': crop_df['humidity'].max(), 'avg': crop_df['humidity'].mean()},
                    'ph': {'min': crop_df['ph'].min(), 'max': crop_df['ph'].max(), 'avg': crop_df['ph'].mean()},
                    'rainfall': {'min': crop_df['rainfall'].min(), 'max': crop_df['rainfall'].max(), 'avg': crop_df['rainfall'].mean()},
                }
        
        # From crop_yield
        if 'crop_yield' in self.crop_data:
            df = self.crop_data['crop_yield']
            self.knowledge['states'] = df['State'].unique().tolist()
            self.knowledge['yield_crops'] = df['Crop'].unique().tolist()
            
            for state in self.knowledge['states']:
                state_df = df[df['State'] == state]
                top_crops = state_df.groupby('Crop')['Production'].sum().nlargest(5).index.tolist()
                self.knowledge['state_crops'][state] = top_crops
            
            # Build yield info for each crop
            for crop in self.knowledge['yield_crops']:
                crop_df = df[df['Crop'] == crop]
                if len(crop_df) > 0:
                    self.knowledge['crop_yield_info'][crop] = {
                        'avg_yield': crop_df['Yield'].mean(),
                        'max_yield': crop_df['Yield'].max(),
                        'best_season': crop_df.groupby('Season')['Yield'].mean().idxmax() if len(crop_df) > 1 else crop_df['Season'].iloc[0],
                        'top_states': crop_df.groupby('State')['Production'].sum().nlargest(5).to_dict(),
                        'avg_rainfall': crop_df['Annual_Rainfall'].mean(),
                        'avg_fertilizer': crop_df['Fertilizer'].mean()
                    }
        
        # From india_production
        if 'india_production' in self.crop_data:
            df = self.crop_data['india_production']
            all_crops = df['Crop'].unique().tolist()
            for crop in all_crops[:50]:  # Top 50 crops
                crop_df = df[df['Crop'] == crop]
                if len(crop_df) > 0:
                    self.knowledge['crop_stats'][crop] = {
                        'total_production': crop_df['Production'].sum() if 'Production' in crop_df else 0,
                        'avg_yield': crop_df['Yield'].mean() if 'Yield' in crop_df else 0,
                        'top_states': crop_df.groupby('State')['Production'].sum().nlargest(3).to_dict() if 'Production' in crop_df else {}
                    }
    
    def _initialize_model(self):
        """Initialize or train the neural network model"""
        if not NLTK_AVAILABLE or not TF_AVAILABLE:
            print("NLTK or TensorFlow not available, using rule-based responses")
            return
        
        words_path = self.chatbot_dir / "words.pkl"
        classes_path = self.chatbot_dir / "classes.pkl"
        model_path = self.chatbot_dir / "chatbot_model.h5"
        
        # Check if pre-trained model exists
        if words_path.exists() and classes_path.exists() and model_path.exists():
            try:
                self.words = pickle.load(open(words_path, 'rb'))
                self.classes = pickle.load(open(classes_path, 'rb'))
                self.model = load_model(model_path)
                print("Loaded pre-trained chatbot model")
                return
            except Exception as e:
                print(f"Error loading model: {e}")
        
        # Train new model
        self._train_model()
    
    def _train_model(self):
        """Train the neural network on intents"""
        if not NLTK_AVAILABLE or not TF_AVAILABLE or not self.intents.get('intents'):
            return
        
        print("Training chatbot model...")
        
        words = []
        classes = []
        documents = []
        ignore_chars = ['?', '!', '.', ',', "'"]
        
        for intent in self.intents['intents']:
            for pattern in intent['patterns']:
                if not pattern:
                    continue
                word_list = nltk.word_tokenize(pattern)
                words.extend(word_list)
                documents.append((word_list, intent['tag']))
                if intent['tag'] not in classes:
                    classes.append(intent['tag'])
        
        words = [self.lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_chars]
        words = sorted(set(words))
        classes = sorted(set(classes))
        
        self.words = words
        self.classes = classes
        
        # Save words and classes
        pickle.dump(words, open(self.chatbot_dir / "words.pkl", 'wb'))
        pickle.dump(classes, open(self.chatbot_dir / "classes.pkl", 'wb'))
        
        # Create training data
        training = []
        output_empty = [0] * len(classes)
        
        for doc in documents:
            bag = []
            word_patterns = [self.lemmatizer.lemmatize(w.lower()) for w in doc[0]]
            for w in words:
                bag.append(1 if w in word_patterns else 0)
            
            output_row = list(output_empty)
            output_row[classes.index(doc[1])] = 1
            training.append([bag, output_row])
        
        random.shuffle(training)
        training = np.array(training, dtype=object)
        
        train_x = np.array(list(training[:, 0]))
        train_y = np.array(list(training[:, 1]))
        
        # Build model
        model = Sequential()
        model.add(Input(shape=(len(train_x[0]),)))
        model.add(Dense(256, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(128, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(len(train_y[0]), activation='softmax'))
        
        sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
        model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
        
        # Train
        model.fit(train_x, train_y, epochs=200, batch_size=8, verbose=0)
        
        # Save model
        model.save(self.chatbot_dir / "chatbot_model.h5")
        self.model = model
        
        print(f"Model trained! Classes: {len(classes)}, Words: {len(words)}")
    
    def _clean_sentence(self, sentence):
        """Tokenize and lemmatize"""
        if not NLTK_AVAILABLE or not self.lemmatizer:
            return sentence.lower().split()
        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [self.lemmatizer.lemmatize(w.lower()) for w in sentence_words]
        return sentence_words
    
    def _bag_of_words(self, sentence):
        """Create bag of words"""
        sentence_words = self._clean_sentence(sentence)
        bag = [0] * len(self.words)
        for w in sentence_words:
            if w in self.words:
                bag[self.words.index(w)] = 1
        return np.array(bag)
    
    def _predict_intent(self, sentence):
        """Predict intent using neural network"""
        if not self.model or not self.words:
            return []
        
        bow = self._bag_of_words(sentence)
        res = self.model.predict(np.array([bow]), verbose=0)[0]
        
        ERROR_THRESHOLD = 0.25
        results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
        results.sort(key=lambda x: x[1], reverse=True)
        
        return [{"intent": self.classes[r[0]], "probability": float(r[1])} for r in results]
    
    def _get_intent_response(self, intent_tag):
        """Get random response for intent"""
        for intent in self.intents['intents']:
            if intent['tag'] == intent_tag:
                return random.choice(intent['responses'])
        return None
    
    def _get_data_driven_answer(self, message):
        """Generate answer from datasets"""
        message_lower = message.lower()
        
        # Check for crop-specific queries
        for crop in self.knowledge.get('crops', []):
            if crop.lower() in message_lower:
                if any(w in message_lower for w in ['condition', 'require', 'need', 'grow', 'cultivation', 'how', 'what', 'tell', 'about']):
                    conditions = self.knowledge['crop_conditions'].get(crop, {})
                    if conditions:
                        return f"""Growing conditions for {crop.upper()}:

🌡️ Temperature: {conditions['temperature']['avg']:.1f}°C (Range: {conditions['temperature']['min']:.1f}-{conditions['temperature']['max']:.1f}°C)
💧 Humidity: {conditions['humidity']['avg']:.1f}% (Range: {conditions['humidity']['min']:.1f}-{conditions['humidity']['max']:.1f}%)
📊 pH: {conditions['ph']['avg']:.2f} (Range: {conditions['ph']['min']:.2f}-{conditions['ph']['max']:.2f})
🌧️ Rainfall: {conditions['rainfall']['avg']:.1f}mm (Range: {conditions['rainfall']['min']:.1f}-{conditions['rainfall']['max']:.1f}mm)

🧪 NPK Requirements (mg/kg):
  • Nitrogen: {conditions['N']['avg']:.0f} ({conditions['N']['min']:.0f}-{conditions['N']['max']:.0f})
  • Phosphorus: {conditions['P']['avg']:.0f} ({conditions['P']['min']:.0f}-{conditions['P']['max']:.0f})
  • Potassium: {conditions['K']['avg']:.0f} ({conditions['K']['min']:.0f}-{conditions['K']['max']:.0f})"""
                
                if any(w in message_lower for w in ['npk', 'nutrient', 'fertilizer']):
                    conditions = self.knowledge['crop_conditions'].get(crop, {})
                    if conditions:
                        return f"""NPK Requirements for {crop.upper()}:

🔹 Nitrogen (N): {conditions['N']['avg']:.0f} mg/kg
   - Range: {conditions['N']['min']:.0f} - {conditions['N']['max']:.0f}
   - Promotes leafy growth

🔹 Phosphorus (P): {conditions['P']['avg']:.0f} mg/kg
   - Range: {conditions['P']['min']:.0f} - {conditions['P']['max']:.0f}
   - Essential for roots & fruits

🔹 Potassium (K): {conditions['K']['avg']:.0f} mg/kg
   - Range: {conditions['K']['min']:.0f} - {conditions['K']['max']:.0f}
   - Improves disease resistance"""
        
        # Check for yield crops (like Wheat, Sugarcane, Cotton etc. that aren't in crop_recommendation)
        for crop_name in self.knowledge.get('yield_crops', []):
            if crop_name.lower() in message_lower:
                yield_info = self.knowledge.get('crop_yield_info', {}).get(crop_name, {})
                if yield_info:
                    top_states = yield_info.get('top_states', {})
                    states_list = '\n'.join([f'  {i+1}. {s}: {p:,.0f} tonnes' for i, (s, p) in enumerate(list(top_states.items())[:5])])
                    return f"""📊 **{crop_name}** - Yield & Production Info:

🌾 Average Yield: {yield_info.get('avg_yield', 0):.2f} tonnes/hectare
📈 Maximum Yield: {yield_info.get('max_yield', 0):.2f} tonnes/hectare
📅 Best Season: {yield_info.get('best_season', 'N/A').strip()}
🌧️ Avg Rainfall Needed: {yield_info.get('avg_rainfall', 0):.0f} mm

🏆 Top Producing States:
{states_list}

💡 For best results, check soil type and local weather!"""
        
        # Check for state-specific queries
        for state in self.knowledge.get('states', []):
            if state.lower() in message_lower:
                crops = self.knowledge['state_crops'].get(state, [])
                if crops:
                    return f"""Top crops in {state}:

{chr(10).join([f'  {i+1}. {c}' for i, c in enumerate(crops)])}

These crops have historically shown the highest production in {state}. Consider local soil type and water availability for best results."""
        
        # Check for production/yield queries
        for crop_name, stats in self.knowledge.get('crop_stats', {}).items():
            if crop_name.lower() in message_lower:
                if any(w in message_lower for w in ['production', 'yield', 'output', 'state', 'where']):
                    top_states = stats.get('top_states', {})
                    if top_states:
                        states_list = '\n'.join([f'  • {s}: {p:,.0f} tonnes' for s, p in top_states.items()])
                        return f"""Production stats for {crop_name}:

📊 Average Yield: {stats['avg_yield']:.2f} tonnes/hectare

🏆 Top Producing States:
{states_list}"""
        
        return None
    
    def get_response(self, message, weather_data=None):
        """
        Get chatbot response for a message
        Combines neural network intent detection with data-driven answers
        """
        if not message or not message.strip():
            return "Please ask me something about farming! I can help with crops, soil, weather, and more."
        
        message = message.strip()
        
        # First, try data-driven answer for specific queries
        data_answer = self._get_data_driven_answer(message)
        if data_answer:
            return data_answer
        
        # Check for weather-related queries
        message_lower = message.lower()
        if weather_data and any(w in message_lower for w in ['weather', 'temperature', 'rain', 'humidity', 'mausam', 'climate']):
            return self._format_weather_response(weather_data)
        
        # Use neural network for intent classification
        intents = self._predict_intent(message)
        
        if intents and intents[0]['probability'] > 0.5:
            response = self._get_intent_response(intents[0]['intent'])
            if response:
                return response
        
        # Fallback - check for keywords
        response = self._keyword_fallback(message)
        if response:
            return response
        
        # Default response
        return """I'm not sure about that specific query. Try asking about:

🌾 **Crops**: "How to grow rice", "Best crops for Punjab"
🌍 **Soil**: "Tell me about black soil", "What is pH"
🌡️ **Weather**: "Weather today" (enable location for live data)
💊 **Pests**: "Rice diseases", "How to control pests"
💰 **Schemes**: "PM Kisan", "Crop insurance"
🧪 **Fertilizers**: "NPK for wheat", "How to use urea"

Or try our **Smart Advisor** for personalized recommendations!"""
    
    def _format_weather_response(self, weather_data):
        """Format weather data into a readable response"""
        if not weather_data:
            return "Weather data not available. Please enable location access for live weather updates."
        
        temp = weather_data.get('temperature', 'N/A')
        humidity = weather_data.get('humidity', 'N/A')
        description = weather_data.get('description', 'N/A')
        location = weather_data.get('location', 'your area')
        wind = weather_data.get('wind_speed', 'N/A')
        
        response = f"""🌤️ **Current Weather in {location}**

🌡️ Temperature: {temp}°C
💧 Humidity: {humidity}%
🌬️ Wind: {wind} km/h
☁️ Conditions: {description}

"""
        # Add farming advice based on weather
        if isinstance(temp, (int, float)):
            if temp > 35:
                response += "⚠️ **High temperature alert!** Increase irrigation frequency and consider shade nets for sensitive crops."
            elif temp < 10:
                response += "❄️ **Cold weather alert!** Protect crops from frost. Cover sensitive plants overnight."
        
        if isinstance(humidity, (int, float)):
            if humidity > 80:
                response += "\n🦠 High humidity increases disease risk. Monitor for fungal infections."
            elif humidity < 40:
                response += "\n💧 Low humidity - crops may need more water. Consider mulching."
        
        return response
    
    def _keyword_fallback(self, message):
        """Keyword-based fallback responses"""
        message_lower = message.lower()
        
        # Greetings
        greetings = ['hi', 'hello', 'hey', 'namaste', 'good morning', 'good afternoon', 'good evening']
        if any(g in message_lower for g in greetings):
            return "Hello! 🌾 I'm Krishu, your AI farming assistant. How can I help you today? Ask me about crops, soil, weather, or farming tips!"
        
        # Identity
        if any(w in message_lower for w in ['who are you', 'your name', 'what are you']):
            return "I'm Krishu! 🤖 Your AI agricultural assistant at Janaki Farms. I can help with crop recommendations, soil analysis, weather updates, pest control, and farming advice. Just ask!"
        
        # Soil types
        soil_responses = {
            'alluvial': """🌍 **Alluvial Soil** - India's Most Fertile!

📍 Found in: Punjab, Haryana, UP, Bihar, West Bengal (Indo-Gangetic Plains)
🌱 Best Crops: Rice, Wheat, Sugarcane, Maize, Pulses, Vegetables
📊 Nutrients: High N, Medium P, High K
💧 pH: 6.5-7.5
✅ Drainage: Good

This is India's most productive agricultural soil, formed by river deposits!""",
            'black': """🌍 **Black Soil (Regur)** - Cotton King!

📍 Found in: Maharashtra, Gujarat, MP, Karnataka, AP (Deccan Plateau)
🌱 Best Crops: Cotton, Soybean, Wheat, Jowar, Sunflower, Citrus
📊 Nutrients: Low N, Low P, High K
💧 pH: 7.0-8.5
⚠️ Drainage: Poor - self-plowing, cracks when dry

Perfect for cotton cultivation - high moisture retention!""",
            'clay': """🌍 **Clay Soil** - Water Retainer!

📍 Found in: Various regions across India
🌱 Best Crops: Rice, Lettuce, Broccoli, Cabbage, Beans, Wheat
📊 Nutrients: Medium N, Medium P, Medium K
💧 pH: 6.0-7.0
⚠️ Drainage: Poor - compact and heavy

Ideal for paddy cultivation due to excellent water retention!""",
            'red': """🌍 **Red Soil** - Iron Rich!

📍 Found in: Tamil Nadu, Karnataka, Odisha, Jharkhand, Eastern MP
🌱 Best Crops: Groundnut, Millet, Potato, Tomato, Tobacco, Pulses
📊 Nutrients: Low N, Low P, Low K - needs fertilization
💧 pH: 5.5-6.5
✅ Drainage: Good

Great for dryland farming and fruit orchards!"""
        }
        
        for soil_type, response in soil_responses.items():
            if soil_type in message_lower:
                return response
        
        # Government schemes
        if any(w in message_lower for w in ['scheme', 'government', 'subsidy', 'pm kisan', 'yojana']):
            return """🏛️ **Major Government Schemes for Farmers:**

💰 **PM-KISAN**: ₹6000/year direct transfer (3 installments)

🌾 **PM Fasal Bima**: Crop insurance at 1.5-5% premium

🚜 **PM-KUSUM**: Solar pumps with 60% subsidy

💧 **PM Krishi Sinchai**: Drip/Sprinkler irrigation support

🏦 **Kisan Credit Card (KCC)**: Low-interest loans at 4%

📜 **Soil Health Card**: Free soil testing & recommendations

Visit your nearest Agriculture office or CSC center to apply!"""
        
        # NPK
        if 'npk' in message_lower:
            return """🧪 **NPK - Essential Soil Nutrients:**

🔹 **N (Nitrogen)**:
   - Promotes leaf growth & green color
   - Deficiency: Yellow leaves
   - Sources: Urea, DAP

🔹 **P (Phosphorus)**:
   - Root development & flowering
   - Deficiency: Purple leaves
   - Sources: DAP, SSP

🔹 **K (Potassium)**:
   - Disease resistance & fruit quality
   - Deficiency: Brown leaf edges
   - Sources: MOP, SOP

💡 Get your soil tested to know exact requirements!"""
        
        # Seasons
        if any(w in message_lower for w in ['kharif', 'rabi', 'zaid', 'season']):
            return """📅 **Indian Agricultural Seasons:**

🌧️ **Kharif (June-October)**:
   - Monsoon crops
   - Rice, Maize, Cotton, Soybean, Groundnut
   
❄️ **Rabi (October-March)**:
   - Winter crops
   - Wheat, Barley, Gram, Mustard, Peas
   
☀️ **Zaid (March-June)**:
   - Summer crops
   - Watermelon, Cucumber, Moong, Vegetables

Ask me about specific crops for any season!"""
        
        # Keywords dictionary for complex queries
        keywords = {
            ('list', 'crop'): f"📋 Available crops: {', '.join(self.knowledge.get('crops', [])[:15])}...\nAnd many more! Ask about any specific crop.",
            ('list', 'state'): f"📋 States covered: {', '.join(self.knowledge.get('states', [])[:10])}...\nAsk about any state for top crops!",
            ('loan', 'credit'): "🏦 For agriculture loans, check our **Agri Loans** page! We have options from SBI, PNB, NABARD & more at low interest rates.",
            ('save', 'money'): "💰 For savings, check our **Smart Savings** page! Open RD accounts with up to 8.5% interest.",
            ('sell', 'market'): "🏪 Check our **Marketplace** to connect directly with ITC, Reliance, Cargill & other buyers. No middlemen!",
        }
        
        for keys, response in keywords.items():
            if all(k in message_lower for k in keys):
                return response
        
        # Capabilities
        if any(w in message_lower for w in ['help', 'what can you do', 'capabilities']):
            return """🤖 I can help you with:

1. 🌾 **Crop Info**: "How to grow rice", "Tell me about wheat"
2. 🌍 **Soil Types**: "Tell me about black soil"
3. 🗺️ **State-wise Crops**: "Best crops for Punjab"
4. 🌡️ **Weather**: "Weather in Delhi" (check sidebar for live updates)
5. 🧪 **Fertilizers**: "What is NPK", "Urea usage"
6. 🐛 **Pests**: "Rice diseases", "Cotton pests"
7. 💰 **Schemes**: "PM Kisan", "Crop insurance"
8. 📅 **Seasons**: "Kharif crops", "Rabi season"

Just type your question! 🌱"""
        
        return None
    
    def recommend_crops(self, n, p, k, temperature, humidity, ph, rainfall):
        """Recommend crops based on conditions"""
        if 'crop_recommendation' not in self.crop_data:
            return []
        
        df = self.crop_data['crop_recommendation']
        recommendations = []
        
        for crop in df['label'].unique():
            crop_data = df[df['label'] == crop]
            
            # Calculate similarity score
            n_score = 1 - abs(n - crop_data['N'].mean()) / max(crop_data['N'].std(), 1)
            p_score = 1 - abs(p - crop_data['P'].mean()) / max(crop_data['P'].std(), 1)
            k_score = 1 - abs(k - crop_data['K'].mean()) / max(crop_data['K'].std(), 1)
            temp_score = 1 - abs(temperature - crop_data['temperature'].mean()) / max(crop_data['temperature'].std(), 1)
            hum_score = 1 - abs(humidity - crop_data['humidity'].mean()) / max(crop_data['humidity'].std(), 1)
            ph_score = 1 - abs(ph - crop_data['ph'].mean()) / max(crop_data['ph'].std(), 1)
            rain_score = 1 - abs(rainfall - crop_data['rainfall'].mean()) / max(crop_data['rainfall'].std(), 1)
            
            total_score = (n_score + p_score + k_score + temp_score + hum_score + ph_score + rain_score) / 7
            recommendations.append((crop, max(0, total_score * 100)))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:10]


# Global chatbot instance
_chatbot = None

def get_chatbot():
    """Get singleton chatbot instance"""
    global _chatbot
    if _chatbot is None:
        _chatbot = JanakiChatbot()
    return _chatbot


if __name__ == "__main__":
    # Test the chatbot
    bot = get_chatbot()
    
    print("\n" + "="*60)
    print("JANAKI FARMS - AI CHATBOT TEST")
    print("="*60)
    
    test_messages = [
        "Hello",
        "What crops grow best in Punjab?",
        "How to grow rice?",
        "Tell me about black soil",
        "What NPK does wheat need?",
        "Government schemes for farmers",
        "What's the weather like?"
    ]
    
    for msg in test_messages:
        print(f"\n👤 You: {msg}")
        response = bot.get_response(msg)
        print(f"🤖 Krishu: {response[:300]}...")


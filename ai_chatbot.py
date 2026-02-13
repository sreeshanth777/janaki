import os
import json
import torch
from typing import Dict, List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer, util
import numpy as np
import pandas as pd
from datetime import datetime
import openmeteo_requests
import requests_cache
from geopy.geocoders import Nominatim

class AgriculturalChatbot:
    def __init__(self, model_name="microsoft/DialoGPT-medium"):
        """Initialize the agricultural chatbot with a pre-trained model."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        
        # Initialize the language model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Initialize sentence transformer for semantic search
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load agricultural knowledge base
        self.knowledge_base = self._load_knowledge_base()
        
        # Initialize weather client
        self.weather_client = self._init_weather_client()
        self.geolocator = Nominatim(user_agent="zenith_farms_ai")
        
        # Initialize chat history
        self.chat_history = []
    
    def _load_knowledge_base(self) -> Dict[str, str]:
        """Load agricultural knowledge base from files."""
        knowledge_base = {}
        
        # Load crop data
        try:
            crop_data = pd.read_csv('Crop_Data_Prediction/Crop_recommendation.csv')
            knowledge_base['crop_data'] = crop_data.to_dict('records')
        except Exception as e:
            print(f"Warning: Could not load crop data: {e}")
        
        # Load agricultural knowledge
        knowledge_base['general'] = {
            "crop_rotation": "Crop rotation helps maintain soil health and reduce pests. A common rotation is legumes -> roots -> brassicas -> alliums.",
            "organic_farming": "Organic farming avoids synthetic inputs and relies on techniques like crop rotation, green manure, and biological pest control.",
            "soil_health": "Healthy soil should have good structure, proper pH levels, and be rich in organic matter and beneficial microorganisms.",
            "irrigation": "Drip irrigation is the most water-efficient method, delivering water directly to plant roots with minimal evaporation.",
            "pest_control": "Integrated Pest Management (IPM) combines biological, cultural, physical and chemical tools to manage pests economically."
        }
        
        return knowledge_base
    
    def _init_weather_client(self):
        """Initialize the weather API client."""
        # Setup the Open-Meteo API client with cache
        cache_session = requests_cache.CachedSession('.weather_cache', expire_after=3600)  # Cache for 1 hour
        return openmeteo_requests.Client(session=cache_session)
    
    def get_weather(self, location: str, days: int = 7) -> dict:
        """Get weather forecast for a location."""
        try:
            # Get coordinates from location name
            location_data = self.geolocator.geocode(location)
            if not location_data:
                return {"error": f"Could not find location: {location}"}
                
            # Make sure all required weather variables are listed here
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude": location_data.latitude,
                "longitude": location_data.longitude,
                "current": ["temperature_2m", "relative_humidity_2m", "precipitation", "weather_code"],
                "daily": ["weather_code", "temperature_2m_max", "temperature_2m_min", "precipitation_sum", "precipitation_hours"],
                "timezone": "auto",
                "forecast_days": days
            }
            
            responses = self.weather_client.weather_api(url, params=params)
            response = responses[0]
            
            # Process current weather
            current = response.Current()
            daily = response.Daily()
            
            weather_data = {
                "location": {
                    "name": location,
                    "latitude": location_data.latitude,
                    "longitude": location_data.longitude,
                    "elevation": response.Elevation()
                },
                "current": {
                    "time": current.Time(),
                    "temperature": current.Variables(0).Value(),
                    "humidity": current.Variables(1).Value(),
                    "precipitation": current.Variables(2).Value(),
                    "weather_code": current.Variables(3).Value()
                },
                "forecast": []
            }
            
            # Process forecast
            for i in range(days):
                weather_data["forecast"].append({
                    "date": daily.Time().Date(i * 86400),
                    "weather_code": daily.Variables(0).ValuesAsNumpy()[i],
                    "temperature_max": daily.Variables(1).ValuesAsNumpy()[i],
                    "temperature_min": daily.Variables(2).ValuesAsNumpy()[i],
                    "precipitation_sum": daily.Variables(3).ValuesAsNumpy()[i],
                    "precipitation_hours": daily.Variables(4).ValuesAsNumpy()[i]
                })
            
            return weather_data
            
        except Exception as e:
            return {"error": f"Error fetching weather data: {str(e)}"}
    
    def _get_relevant_knowledge(self, query: str, top_k: int = 3) -> List[Dict]:
        """Retrieve relevant knowledge base entries for a query."""
        # Encode query and knowledge base
        query_embedding = self.embedder.encode(query, convert_to_tensor=True)
        
        # Search in general knowledge
        general_knowledge = list(self.knowledge_base['general'].items())
        knowledge_texts = [f"{k}: {v}" for k, v in general_knowledge]
        knowledge_embeddings = self.embedder.encode(knowledge_texts, convert_to_tensor=True)
        
        # Calculate similarity
        cos_scores = util.pytorch_cos_sim(query_embedding, knowledge_embeddings)[0]
        top_results = torch.topk(cos_scores, k=min(top_k, len(cos_scores)))
        
        # Return top results
        results = []
        for score, idx in zip(top_results[0], top_results[1]):
            if score > 0.3:  # Only include if similarity is above threshold
                key, value = general_knowledge[idx]
                results.append({"source": "general", "key": key, "content": value, "score": score.item()})
        
        return results
    
    def generate_response(self, user_input: str, context: List[Dict] = None) -> str:
        """Generate a response to user input using the LLM and knowledge base."""
        # Add user input to chat history
        self.chat_history.append({"role": "user", "content": user_input})
        
        # Get relevant knowledge
        knowledge = self._get_relevant_knowledge(user_input)
        knowledge_context = "\n".join([f"- {item['content']}" for item in knowledge])
        
        # Prepare prompt with context and knowledge
        prompt = f"""You are Zenith, an AI agricultural assistant. Use the following information to help answer the user's question.
        
        Context:
        {knowledge_context}
        
        Chat History:
        {self._format_chat_history()}
        
        User: {user_input}
        Assistant:"""
        
        # Generate response
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_length=500,
                num_return_sequences=1,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode and clean up response
        response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        response = response.split("Assistant:")[-1].strip()
        
        # Add assistant's response to chat history
        self.chat_history.append({"role": "assistant", "content": response})
        
        # Keep chat history manageable
        if len(self.chat_history) > 10:  # Keep last 5 exchanges
            self.chat_history = self.chat_history[-10:]
        
        return response
    
    def _format_chat_history(self) -> str:
        """Format chat history as a string."""
        return "\n".join([
            f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}" 
            for msg in self.chat_history
        ])
    
    def reset_chat(self):
        """Reset the chat history."""
        self.chat_history = []

# Example usage
if __name__ == "__main__":
    chatbot = AgriculturalChatbot()
    print("Agricultural Chatbot initialized. Type 'quit' to exit.")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['quit', 'exit', 'bye']:
            break
            
        response = chatbot.generate_response(user_input)
        print(f"\nAssistant: {response}")
        
        # Example weather query
        if "weather" in user_input.lower():
            location = input("For which location? ")
            weather = chatbot.get_weather(location)
            if "error" in weather:
                print(f"Error: {weather['error']}")
            else:
                print(f"\nCurrent weather in {location}:")
                print(f"Temperature: {weather['current']['temperature']}°C")
                print(f"Humidity: {weather['current']['humidity']}%")
                print(f"Precipitation: {weather['current']['precipitation']} mm")

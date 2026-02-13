"""
Enhanced Location Handling Module
Handles GPS detection errors and provides fallback options
"""

import requests
import json
from typing import Dict, Optional, Tuple, List
import time

class LocationHandler:
    def __init__(self):
        self.weather_api_key = "4d8fb5b93d4af21d66a2948710284366"
        self.backup_apis = [
            "http://ip-api.com/json/",
            "https://ipapi.co/json/",
            "https://ipinfo.io/json"
        ]
    
    def detect_location_from_ip(self) -> Dict:
        """
        Detect user location from IP address with multiple fallback APIs
        """
        for api_url in self.backup_apis:
            try:
                response = requests.get(api_url, timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    
                    # Normalize response format
                    if api_url.startswith("http://ip-api.com"):
                        return {
                            "success": True,
                            "lat": data.get("lat"),
                            "lon": data.get("lon"),
                            "city": data.get("city"),
                            "region": data.get("regionName"),
                            "country": data.get("country"),
                            "accuracy": "medium",
                            "source": "ip-api.com"
                        }
                    elif api_url.startswith("https://ipapi.co"):
                        return {
                            "success": True,
                            "lat": data.get("latitude"),
                            "lon": data.get("longitude"),
                            "city": data.get("city"),
                            "region": data.get("region"),
                            "country": data.get("country_name"),
                            "accuracy": "medium",
                            "source": "ipapi.co"
                        }
                    elif api_url.startswith("https://ipinfo.io"):
                        loc = data.get("loc", "").split(",")
                        if len(loc) == 2:
                            return {
                                "success": True,
                                "lat": float(loc[0]),
                                "lon": float(loc[1]),
                                "city": data.get("city"),
                                "region": data.get("region"),
                                "country": data.get("country"),
                                "accuracy": "medium",
                                "source": "ipinfo.io"
                            }
            except Exception as e:
                print(f"Failed to get location from {api_url}: {e}")
                continue
        
        return {
            "success": False,
            "error": "Unable to detect location from IP",
            "fallback_suggestions": [
                {"city": "Delhi", "lat": 28.6139, "lon": 77.2090},
                {"city": "Mumbai", "lat": 19.0760, "lon": 72.8777},
                {"city": "Bangalore", "lat": 12.9716, "lon": 77.5946},
                {"city": "Chennai", "lat": 13.0827, "lon": 80.2707}
            ]
        }
    
    def validate_coordinates(self, lat: float, lon: float) -> Dict:
        """
        Validate if coordinates are reasonable and get location info
        """
        # Basic coordinate validation
        if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            return {
                "valid": False,
                "error": "Coordinates out of valid range",
                "message": "Latitude must be between -90 and 90, Longitude between -180 and 180"
            }
        
        # Check if coordinates are in India (rough bounds)
        india_bounds = {
            "lat_min": 6.0, "lat_max": 37.0,
            "lon_min": 68.0, "lon_max": 98.0
        }
        
        is_in_india = (
            india_bounds["lat_min"] <= lat <= india_bounds["lat_max"] and
            india_bounds["lon_min"] <= lon <= india_bounds["lon_max"]
        )
        
        # Try to get location name for validation
        try:
            # Reverse geocoding using OpenWeatherMap
            url = f"http://api.openweathermap.org/geo/1.0/reverse?lat={lat}&lon={lon}&limit=1&appid={self.weather_api_key}"
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                if data:
                    location_info = data[0]
                    return {
                        "valid": True,
                        "lat": lat,
                        "lon": lon,
                        "location_name": f"{location_info.get('name', 'Unknown')}, {location_info.get('state', '')}, {location_info.get('country', '')}",
                        "is_in_india": is_in_india,
                        "accuracy": "high" if is_in_india else "medium",
                        "warning": None if is_in_india else "Location appears to be outside India. Results may be less accurate."
                    }
        except Exception as e:
            print(f"Reverse geocoding failed: {e}")
        
        # Fallback validation
        return {
            "valid": True,
            "lat": lat,
            "lon": lon,
            "location_name": f"Coordinates: {lat:.4f}, {lon:.4f}",
            "is_in_india": is_in_india,
            "accuracy": "low",
            "warning": "Could not verify location name. Please ensure coordinates are correct."
        }
    
    def get_weather_with_fallback(self, lat: float, lon: float) -> Dict:
        """
        Get weather data with error handling and fallback options
        """
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={self.weather_api_key}&units=metric"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "success": True,
                    "temperature": round(data['main']['temp'], 1),
                    "humidity": data['main']['humidity'],
                    "pressure": data['main']['pressure'],
                    "description": data['weather'][0]['description'],
                    "location": data['name'],
                    "accuracy": "high"
                }
            elif response.status_code == 401:
                return {
                    "success": False,
                    "error": "Weather API key invalid",
                    "fallback": self._get_fallback_weather(lat, lon)
                }
            elif response.status_code == 404:
                return {
                    "success": False,
                    "error": "Location not found in weather database",
                    "fallback": self._get_fallback_weather(lat, lon)
                }
            else:
                return {
                    "success": False,
                    "error": f"Weather API error: {response.status_code}",
                    "fallback": self._get_fallback_weather(lat, lon)
                }
        
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "error": "Weather service timeout",
                "fallback": self._get_fallback_weather(lat, lon)
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Weather fetch error: {str(e)}",
                "fallback": self._get_fallback_weather(lat, lon)
            }
    
    def _get_fallback_weather(self, lat: float, lon: float) -> Dict:
        """
        Provide fallback weather data based on location and season
        """
        import datetime
        
        # Determine season in India
        month = datetime.datetime.now().month
        if month in [12, 1, 2]:
            season = "winter"
            temp_range = (15, 25)
            humidity_range = (40, 70)
        elif month in [3, 4, 5]:
            season = "summer"
            temp_range = (25, 40)
            humidity_range = (30, 60)
        elif month in [6, 7, 8, 9]:
            season = "monsoon"
            temp_range = (20, 30)
            humidity_range = (70, 90)
        else:
            season = "post-monsoon"
            temp_range = (20, 30)
            humidity_range = (50, 80)
        
        # Adjust based on latitude (rough approximation)
        if lat > 30:  # Northern regions
            temp_adjustment = -3
        elif lat < 15:  # Southern regions
            temp_adjustment = 2
        else:
            temp_adjustment = 0
        
        return {
            "temperature": temp_range[0] + temp_adjustment + (temp_range[1] - temp_range[0]) / 2,
            "humidity": (humidity_range[0] + humidity_range[1]) / 2,
            "description": f"Typical {season} weather",
            "note": "Using estimated weather data. For accurate results, please check your internet connection.",
            "accuracy": "estimated"
        }
    
    def suggest_nearby_locations(self, lat: float, lon: float, radius_km: int = 50) -> List[Dict]:
        """
        Suggest nearby major cities/towns for better data availability
        """
        # Major Indian cities with coordinates
        major_cities = [
            {"name": "Delhi", "lat": 28.6139, "lon": 77.2090},
            {"name": "Mumbai", "lat": 19.0760, "lon": 72.8777},
            {"name": "Bangalore", "lat": 12.9716, "lon": 77.5946},
            {"name": "Chennai", "lat": 13.0827, "lon": 80.2707},
            {"name": "Kolkata", "lat": 22.5726, "lon": 88.3639},
            {"name": "Hyderabad", "lat": 17.3850, "lon": 78.4867},
            {"name": "Pune", "lat": 18.5204, "lon": 73.8567},
            {"name": "Ahmedabad", "lat": 23.0225, "lon": 72.5714},
            {"name": "Jaipur", "lat": 26.9124, "lon": 75.7873},
            {"name": "Lucknow", "lat": 26.8467, "lon": 80.9462}
        ]
        
        nearby = []
        for city in major_cities:
            # Calculate approximate distance (rough calculation)
            lat_diff = abs(lat - city["lat"])
            lon_diff = abs(lon - city["lon"])
            approx_distance = ((lat_diff ** 2 + lon_diff ** 2) ** 0.5) * 111  # Rough km conversion
            
            if approx_distance <= radius_km:
                nearby.append({
                    "name": city["name"],
                    "lat": city["lat"],
                    "lon": city["lon"],
                    "distance_km": round(approx_distance, 1)
                })
        
        return sorted(nearby, key=lambda x: x["distance_km"])[:5]

# Global instance
location_handler = LocationHandler()
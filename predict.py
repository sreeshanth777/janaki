"""
Zenith Farms - Soil Classification AI
Prediction Module (PyTorch Version)
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, Union
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

import config


class SoilClassifier:
    """Soil Classification Inference Engine"""
    
    def __init__(self, model_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.class_names = config.SOIL_CLASSES
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((config.IMG_HEIGHT, config.IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self._load_model(model_path)
    
    def _load_model(self, model_path: str = None):
        """Load the trained model"""
        
        if model_path is None:
            # Try to find the best model
            model_patterns = [
                config.MODEL_DIR / 'soil_classifier_best.pth',
                config.MODEL_DIR / 'soil_classifier_final.pth',
            ]
            
            for path in model_patterns:
                if path.exists():
                    model_path = str(path)
                    break
            else:
                raise FileNotFoundError(
                    f"No trained model found in {config.MODEL_DIR}. "
                    "Please run train.py first."
                )
        
        print(f"📂 Loading model from: {model_path}")
        
        # Create model architecture
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.model.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, config.NUM_CLASSES)
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded successfully!")
    
    def preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """Preprocess image for prediction"""
        
        if isinstance(image, str):
            img = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert('RGB')
        elif isinstance(image, Image.Image):
            img = image.convert('RGB')
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        return self.transform(img).unsqueeze(0).to(self.device)
    
    def predict(self, image: Union[str, np.ndarray, Image.Image], return_all: bool = True) -> Dict:
        """
        Predict soil type percentages from image
        
        Returns:
            Dictionary with predictions, top_prediction, confidence, and recommendations
        """
        
        # Preprocess
        input_tensor = self.preprocess_image(image)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
        
        # Get percentages
        probs = probabilities.cpu().numpy()
        percentages = {
            self.class_names[i]: float(probs[i] * 100)
            for i in range(len(self.class_names))
        }
        
        # Sort by confidence
        sorted_predictions = dict(
            sorted(percentages.items(), key=lambda x: x[1], reverse=True)
        )
        
        # Get top prediction
        top_idx = probs.argmax()
        top_class = self.class_names[top_idx]
        top_confidence = float(probs[top_idx] * 100)
        
        # Get recommendations
        recommendations = {
            'crops': config.SOIL_CROPS.get(top_class, []),
            'description': config.SOIL_DESCRIPTIONS.get(top_class, '')
        }
        
        return {
            'predictions': sorted_predictions if return_all else {top_class: top_confidence},
            'top_prediction': top_class,
            'confidence': top_confidence,
            'recommendations': recommendations
        }
    
    def generate_report(self, image: Union[str, np.ndarray, Image.Image], output_path: str = None) -> str:
        """Generate detailed soil analysis report"""
        
        result = self.predict(image)
        
        report = f"""
================================================================================
                    🌾 ZENITH FARMS SOIL ANALYSIS REPORT 🌾
================================================================================

📅 Analysis Date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

--------------------------------------------------------------------------------
                              SOIL COMPOSITION
--------------------------------------------------------------------------------

"""
        
        for soil_type, percentage in result['predictions'].items():
            bar_length = int(percentage / 2)
            bar = '█' * bar_length + '░' * (50 - bar_length)
            report += f"  {soil_type:20s} [{bar}] {percentage:5.1f}%\n"
        
        report += f"""

--------------------------------------------------------------------------------
                            PRIMARY CLASSIFICATION
--------------------------------------------------------------------------------

  🎯 Detected Soil Type: {result['top_prediction']}
  📊 Confidence Level: {result['confidence']:.1f}%

--------------------------------------------------------------------------------
                              SOIL DESCRIPTION
--------------------------------------------------------------------------------

  {result['recommendations']['description']}

--------------------------------------------------------------------------------
                           RECOMMENDED CROPS
--------------------------------------------------------------------------------

"""
        
        for i, crop in enumerate(result['recommendations']['crops'], 1):
            report += f"  {i}. {crop}\n"
        
        report += """

================================================================================
                         REPORT GENERATED BY ZENITH FARMS AI
================================================================================
"""
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"✅ Report saved: {output_path}")
        
        return report


def main():
    """Quick prediction demo"""
    import sys
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        classifier = SoilClassifier()
        result = classifier.predict(image_path)
        
        print("\n" + "=" * 50)
        print("🌾 SOIL CLASSIFICATION RESULTS")
        print("=" * 50)
        print(f"\n🎯 Detected: {result['top_prediction']}")
        print(f"📊 Confidence: {result['confidence']:.1f}%")
        print("\n📈 All Predictions:")
        for soil, conf in result['predictions'].items():
            print(f"   • {soil}: {conf:.1f}%")
        print(f"\n🌱 Recommended Crops: {', '.join(result['recommendations']['crops'])}")
    else:
        print("Usage: python predict.py <image_path>")


if __name__ == "__main__":
    main()

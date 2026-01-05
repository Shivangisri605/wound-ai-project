import tensorflow as tf
import numpy as np
import cv2
import os
from typing import Tuple

class WoundSeverityModel:
    """
    Wound severity prediction model
    Categories: Minor, Moderate, Severe, Critical
    """
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.model = None
        self.severity_levels = ["Minor", "Moderate", "Severe", "Critical"]
        self.load_model()
    
    def load_model(self):
        """Load pre-trained model or create a dummy one for demo"""
        try:
            if self.model_path and os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
                print(f"✅ Model loaded from {self.model_path}")
            else:
                # Create a simple CNN model for demonstration
                print("⚠️  Trained model not found. Using dummy model for demo.")
                self.model = self._create_dummy_model()
        except Exception as e:
            print(f"Error loading model: {e}. Using dummy model.")
            self.model = self._create_dummy_model()
    
    def _create_dummy_model(self):
        """Create a simple model for testing"""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(224, 224, 3)),
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(4, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model input"""
        # Resize to 224x224
        image = cv2.resize(image, (224, 224))
        # Normalize to [0, 1]
        image = image.astype('float32') / 255.0
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        return image
    
    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Predict wound severity
        
        Args:
            image: Input image (BGR format from OpenCV)
        
        Returns:
            Tuple of (severity_level, confidence)
        """
        # Preprocess
        processed_image = self.preprocess_image(image)
        
        # Predict
        predictions = self.model.predict(processed_image, verbose=0)
        severity_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][severity_idx])
        
        severity = self.severity_levels[severity_idx]
        
        return severity, confidence

# Global model instance
_model = None

def get_model():
    """Get or create the global model instance"""
    global _model
    if _model is None:
        # Try real model first, then transfer learning, then basic
        if os.path.exists("models/wound_model_real.h5"):
            print("✅ Loading REAL wound model...")
            _model = WoundSeverityModel(model_path="models/wound_model_real.h5")
        elif os.path.exists("models/wound_model_transfer.h5"):
            print("✅ Loading Transfer Learning model...")
            _model = WoundSeverityModel(model_path="models/wound_model_transfer.h5")
        else:
            print("⚠️  Loading basic model...")
            _model = WoundSeverityModel(model_path="models/wound_model.h5")
    return _model

def predict_wound_severity(image: np.ndarray) -> Tuple[str, float]:
    """
    Predict wound severity from image
    
    Args:
        image: Input image (BGR format from OpenCV)
    
    Returns:
        Tuple of (severity_level, confidence)
    """
    model = get_model()
    return model.predict(image)

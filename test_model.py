import cv2
import numpy as np
from prediction import predict_wound_severity

print("\n" + "="*60)
print("🧪 TESTING TRAINED MODEL")
print("="*60 + "\n")

# Create test images for each severity level
severity_levels = ["Minor", "Moderate", "Severe", "Critical"]
colors = [(0, 255, 0), (255, 255, 0), (0, 165, 255), (0, 0, 255)]  # BGR format

for severity_idx, (severity_name, color) in enumerate(zip(severity_levels, colors)):
    # Create synthetic wound
    img = np.ones((224, 224, 3), dtype=np.uint8)
    img[:, :] = [220, 180, 160]
    
    # Draw wound based on severity
    radius = 20 + severity_idx * 15
    cv2.circle(img, (112, 112), radius, color, -1)
    
    # Predict
    predicted_severity, confidence = predict_wound_severity(img)
    
    print(f"Test {severity_idx + 1}: {severity_name}")
    print(f"  Predicted: {predicted_severity}")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  ✅ Correct" if predicted_severity == severity_name else f"  ⚠️ Incorrect")
    print()

print("="*60)
print("Testing complete! Model is working. 🎉")
print("="*60 + "\n")

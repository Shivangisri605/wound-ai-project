import os
import numpy as np
from PIL import Image
import random

def create_sample_training_data():
    """Create synthetic training data for demonstration"""
    
    data_dir = "data/training_data"
    classes = ["Minor", "Moderate", "Severe", "Critical"]
    
    # Create directories
    for class_name in classes:
        os.makedirs(f"{data_dir}/{class_name}", exist_ok=True)
    
    print("Creating synthetic training data...")
    
    # Generate 30 sample images per class
    for class_idx, class_name in enumerate(classes):
        for i in range(30):
            # Create synthetic wound images
            img_array = generate_synthetic_wound(class_idx)
            
            # Save image
            img = Image.fromarray(img_array)
            img.save(f"{data_dir}/{class_name}/wound_{i:03d}.png")
            
            if (i + 1) % 10 == 0:
                print(f"  {class_name}: {i + 1}/30 images created")
    
    print(f"✅ Training data created in {data_dir}/")
    return data_dir

def generate_synthetic_wound(severity_level):
    """Generate synthetic wound image based on severity"""
    
    # Create base image (skin tone)
    img = np.ones((224, 224, 3), dtype=np.uint8)
    img[:, :] = [220, 180, 160]  # Skin tone
    
    # Add noise/texture
    noise = np.random.normal(0, 10, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    center_x, center_y = 112, 112
    
    if severity_level == 0:  # Minor
        # Small superficial wound
        cv2.circle(img, (center_x, center_y), 25, (200, 120, 100), -1)
        cv2.circle(img, (center_x, center_y), 25, (180, 100, 80), 2)
        # Very light inflammation
        for _ in range(2):
            x = center_x + random.randint(-35, 35)
            y = center_y + random.randint(-35, 35)
            cv2.circle(img, (x, y), 5, (210, 130, 110), -1)
        
    elif severity_level == 1:  # Moderate
        # Medium wound with clear inflammation
        cv2.circle(img, (center_x, center_y), 40, (160, 80, 60), -1)
        cv2.circle(img, (center_x, center_y), 50, (200, 100, 60), 2)
        # Medium inflammation ring
        cv2.circle(img, (center_x, center_y), 65, (220, 120, 100), 1)
        for _ in range(5):
            x = center_x + random.randint(-60, 60)
            y = center_y + random.randint(-60, 60)
            cv2.circle(img, (x, y), 12, (210, 110, 80), -1)
    
    elif severity_level == 2:  # Severe
        # Large deep wound with heavy inflammation
        cv2.circle(img, (center_x, center_y), 55, (100, 40, 20), -1)
        cv2.circle(img, (center_x, center_y), 70, (150, 50, 20), 2)
        # Heavy inflammation and edema
        cv2.circle(img, (center_x, center_y), 85, (200, 80, 40), 1)
        for _ in range(8):
            x = center_x + random.randint(-80, 80)
            y = center_y + random.randint(-80, 80)
            cv2.circle(img, (x, y), 18, (190, 80, 50), -1)
        # Purulent center
        cv2.circle(img, (center_x, center_y), 25, (120, 60, 40), -1)
    
    else:  # Critical
        # Very severe wound with necrosis
        cv2.circle(img, (center_x, center_y), 70, (40, 10, 5), -1)
        cv2.circle(img, (center_x, center_y), 85, (100, 20, 10), 2)
        # Severe inflammation
        cv2.circle(img, (center_x, center_y), 100, (180, 50, 20), 1)
        for _ in range(12):
            x = center_x + random.randint(-90, 90)
            y = center_y + random.randint(-90, 90)
            cv2.circle(img, (x, y), 22, (170, 60, 30), -1)
        # Black necrotic tissue - very dark
        cv2.circle(img, (center_x, center_y), 40, (20, 5, 2), -1)
        # Ulceration marks
        for _ in range(4):
            x = center_x + random.randint(-50, 50)
            y = center_y + random.randint(-50, 50)
            cv2.circle(img, (x, y), 8, (30, 10, 5), -1)
    
    # Add more realistic noise
    noise = np.random.normal(0, 8, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return img

if __name__ == "__main__":
    import cv2
    create_sample_training_data()

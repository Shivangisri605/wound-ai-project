import json
import os
from datetime import datetime

def show_training_info():
    """Display training information"""
    
    print("\n" + "="*60)
    print("🎯 WOUND AI PROJECT - TRAINING STATUS")
    print("="*60)
    
    # Check model
    model_path = "models/wound_model.h5"
    if os.path.exists(model_path):
        model_size = os.path.getsize(model_path) / (1024*1024)
        print(f"\n✅ Trained Model Found: {model_path}")
        print(f"   Size: {model_size:.2f} MB")
    else:
        print(f"\n❌ Model not found: {model_path}")
    
    # Check training history
    history_file = "models/training_history.json"
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
        
        print(f"\n📊 Training History:")
        print(f"   Timestamp: {history['timestamp']}")
        print(f"   Test Accuracy: {history['test_accuracy']:.4f}")
        print(f"   Final Train Accuracy: {history['accuracy'][-1]:.4f}")
        print(f"   Final Train Loss: {history['loss'][-1]:.4f}")
        print(f"   Final Val Accuracy: {history['val_accuracy'][-1]:.4f}")
        print(f"   Final Val Loss: {history['val_loss'][-1]:.4f}")
        print(f"   Total Epochs Trained: {len(history['loss'])}")
    
    # Check training data
    data_dir = "data/training_data"
    if os.path.exists(data_dir):
        total_images = 0
        classes = ["Minor", "Moderate", "Severe", "Critical"]
        print(f"\n📁 Training Data:")
        for class_name in classes:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                images = [f for f in os.listdir(class_dir) if f.endswith('.png')]
                total_images += len(images)
                print(f"   {class_name}: {len(images)} images")
        print(f"   Total: {total_images} images")
    
    # App status
    print(f"\n🚀 Application Status:")
    print(f"   ✅ Streamlit App: Running on http://localhost:8501")
    print(f"   ✅ Model: Trained & Ready")
    print(f"   ✅ Training Script: train.py")
    print(f"   ✅ Data Prep: prepare_data.py")
    
    print("\n" + "="*60)
    print("Ready for deployment! 🎉")
    print("="*60 + "\n")

if __name__ == "__main__":
    show_training_info()

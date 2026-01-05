# import os
# import numpy as np
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras.applications import MobileNetV2
# from tensorflow.keras import layers
# import cv2
# import json
# from datetime import datetime
# from sklearn.preprocessing import LabelEncoder
# import shutil


# # 1. Setup Paths
# train_dir = 'data/training_data'

# class RealWoundTrainer:
#     """Train on REAL wound images using Transfer Learning"""
    
#     def __init__(self, model_save_path="models/wound_model_real.h5"):
#         self.model_save_path = model_save_path
#         self.history_file = "models/training_history_real.json"
#         self.model = None
#         self.history = None
#         os.makedirs("models", exist_ok=True)
    
#     def organize_real_data(self):
#         """Organize real wound images - Manual classification needed"""
        
#         print("\n📁 Organizing REAL wound data...")
        
#         source_dir = "data/data_wound_seg/train_images"
#         target_dir = "data/training_data"
        
#         # Create severity folders
#         severity_folders = ["Minor", "Moderate", "Severe", "Critical"]
#         for folder in severity_folders:
#             os.makedirs(f"{target_dir}/{folder}", exist_ok=True)
        
#         if not os.path.exists(source_dir):
#             print(f"Source directory not found: {source_dir}")
#             return False
        
#         images = [f for f in os.listdir(source_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
#         print(f"Found {len(images)} real wound images")
        
#         # Manual severity distribution based on filename or image characteristics
#         # For now: equal distribution across severity
#         print("\n⚠️  MANUAL CLASSIFICATION REQUIRED!")
#         print("   Images will be distributed equally for now.")
#         print("   For better results, manually classify by severity!")
        
#         for idx, img_file in enumerate(images):
#             source_path = os.path.join(source_dir, img_file)
            
#             # Distribute equally across 4 severity levels
#             severity_idx = idx % 4
#             severity = severity_folders[severity_idx]
#             target_path = os.path.join(target_dir, severity, img_file)
            
#             try:
#                 shutil.copy2(source_path, target_path)
#             except Exception as e:
#                 print(f"❌ Error copying {img_file}: {e}")
        
#         # Show organization
#         print("\n📊 Data Organization:")
#         for severity in severity_folders:
#             count = len([f for f in os.listdir(f"{target_dir}/{severity}") if f.endswith(('.jpg', '.jpeg', '.png'))])
#             print(f"   {severity}: {count} images")
        
#         return True
    
#     def build_model(self, num_classes=4):
#         """Build transfer learning model using MobileNetV2"""
        
#         # Load pre-trained MobileNetV2
#         base_model = MobileNetV2(
#             input_shape=(224, 224, 3),
#             include_top=False,
#             weights='imagenet'
#         )
        
#         # Freeze base model layers
#         base_model.trainable = False
        
#         model = keras.Sequential([
#             base_model,
#             layers.GlobalAveragePooling2D(),
#             layers.Dense(256, activation='relu'),
#             layers.BatchNormalization(),
#             layers.Dropout(0.5),
#             layers.Dense(128, activation='relu'),
#             layers.BatchNormalization(),
#             layers.Dropout(0.3),
#             layers.Dense(num_classes, activation='softmax')
#         ])
        
#         model.compile(
#             optimizer=keras.optimizers.Adam(learning_rate=0.001),
#             loss='categorical_crossentropy',
#             metrics=['accuracy']
#         )
        
#         return model
    
#     def load_real_data(self, data_dir="data/training_data", img_size=(224, 224)):
#         """Load REAL wound images"""
        
#         X = []
#         y = []
#         classes = ["Minor", "Moderate", "Severe", "Critical"]
        
#         for class_idx, class_name in enumerate(classes):
#             class_dir = os.path.join(data_dir, class_name)
            
#             if not os.path.exists(class_dir):
#                 print(f"⚠️  Warning: {class_dir} not found")
#                 continue
            
#             images = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
#             print(f"📸 Loading {class_name}: {len(images)} REAL images")
            
#             for img_file in images:
#                 img_path = os.path.join(class_dir, img_file)
#                 try:
#                     img = cv2.imread(img_path)
                    
#                     if img is not None:
#                         # Convert BGR to RGB
#                         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#                         img = cv2.resize(img, img_size)
#                         img = img.astype('float32') / 255.0
#                         X.append(img)
#                         y.append(class_idx)
#                 except Exception as e:
#                     print(f"❌ Error loading {img_path}: {e}")
        
#         if len(X) == 0:
#             print("❌ No images loaded!")
#             return None, None
        
#         X = np.array(X)
#         y = keras.utils.to_categorical(np.array(y), num_classes=4)
        
#         return X, y
    
#     def train(self, data_dir="data/training_data", epochs=50, batch_size=16):
#         """Train on REAL wound images"""
        
#         print("\n" + "="*70)
#         print("🏥 TRAINING ON REAL WOUND IMAGES - TRANSFER LEARNING")
#         print("="*70)
        
#         # Organize data
#         self.organize_real_data()
        
#         # Load REAL data
#         print("\n📦 Loading REAL wound images...")
#         X, y = self.load_real_data(data_dir)
        
#         if X is None:
#             print("❌ Failed to load data!")
#             return False
        
#         print(f"\n✅ Loaded {len(X)} REAL wound images")
        
#         # Split data (80-20)
#         split_idx = int(0.8 * len(X))
#         X_train, X_test = X[:split_idx], X[split_idx:]
#         y_train, y_test = y[:split_idx], y[split_idx:]
        
#         print(f"📊 Training: {len(X_train)}, Testing: {len(X_test)}")
        
#         # Build model
#         print("\n🏗️  Building Transfer Learning Model with MobileNetV2...")
#         self.model = self.build_model()
#         print(self.model.summary())
        
#         # Data augmentation
#         data_augmentation = keras.Sequential([
#             layers.RandomFlip("horizontal"),
#             layers.RandomRotation(0.2),
#             layers.RandomZoom(0.2),
#             layers.RandomBrightness(0.2),
#         ])
        
#         # Callbacks
#         callbacks = [
#             keras.callbacks.EarlyStopping(
#                 monitor='val_loss',
#                 patience=5,
#                 restore_best_weights=True,
#                 verbose=1
#             ),
#             keras.callbacks.ReduceLROnPlateau(
#                 monitor='val_loss',
#                 factor=0.5,
#                 patience=3,
#                 min_lr=0.00001,
#                 verbose=1
#             )
#         ]
        
#         # Train on REAL data
#         print("\n🚀 Training on REAL wound images...")
#         self.history = self.model.fit(
#             X_train, y_train,
#             validation_data=(X_test, y_test),
#             epochs=epochs,
#             batch_size=batch_size,
#             callbacks=callbacks,
#             verbose=1
#         )
        
#         # Evaluate
#         print("\n📈 Evaluating on TEST set...")
#         test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
#         print(f"Test Loss: {test_loss:.4f}")
#         print(f"Test Accuracy: {test_accuracy:.4f}")
        
#         if test_accuracy > 0.70:
#             print(f"\n🎉 EXCELLENT! Model accuracy is {test_accuracy:.2%}")
#         elif test_accuracy > 0.50:
#             print(f"\n✅ Good! Model accuracy is {test_accuracy:.2%}")
#         else:
#             print(f"\n⚠️  Model accuracy is {test_accuracy:.2%} - more training needed")
        
#         # Save
#         self._save_model(test_accuracy)
        
#         return True
    
#     def _save_model(self, accuracy):
#         """Save trained model"""
        
#         print(f"\n💾 Saving REAL model to {self.model_save_path}...")
#         self.model.save(self.model_save_path)
        
#         # Save history
#         history_data = {
#             'loss': [float(x) for x in self.history.history['loss']],
#             'accuracy': [float(x) for x in self.history.history['accuracy']],
#             'val_loss': [float(x) for x in self.history.history['val_loss']],
#             'val_accuracy': [float(x) for x in self.history.history['val_accuracy']],
#             'test_accuracy': float(accuracy),
#             'timestamp': datetime.now().isoformat(),
#             'method': 'Transfer Learning (MobileNetV2) on REAL wound images',
#             'note': 'Trained on real wound segmentation dataset'
#         }
        
#         with open(self.history_file, 'w') as f:
#             json.dump(history_data, f, indent=4)
        
#         print(f"✅ Model saved successfully!")
#         print(f"✅ History saved to {self.history_file}")

# if __name__ == "__main__":
#     trainer = RealWoundTrainer()
#     trainer.train(epochs=50, batch_size=16)

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# 1. Setup Paths
train_dir = 'data/training_data' # Apne folder ka sahi path yahan check karein

# 2. Data Augmentation (Sabse zaroori step)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2  # 20% data testing ke liye
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 3. Build Model (MobileNetV2 Transfer Learning)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Shuruat mein frozen rakhein

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5), # Overfitting rokne ke liye
    layers.Dense(4, activation='softmax') # 4 classes: Minor, Moderate, Severe, Critical
])

# 4. Compile with Lower Learning Rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Train
print("Starting Training...")
history = model.fit(
    train_generator,
    epochs=20,
    validation_data=validation_generator
)

# 6. Save Model
model.save('models/wound_model_real.h5')
print("Model Saved Successfully! ✅")
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers
import cv2
import json
from datetime import datetime

class TransferLearningTrainer:
    """Transfer Learning for wound classification using MobileNetV2"""
    
    def __init__(self, model_save_path="models/wound_model_transfer.h5"):
        self.model_save_path = model_save_path
        self.history_file = "models/training_history_transfer.json"
        self.model = None
        self.history = None
        os.makedirs("models", exist_ok=True)
    
    def build_model(self, num_classes=4):
        """Build transfer learning model using MobileNetV2"""
        
        # Load pre-trained MobileNetV2
        base_model = MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model layers (transfer learning)
        base_model.trainable = False
        
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def load_data(self, data_dir="data/training_data", img_size=(224, 224)):
        """Load training data from directory"""
        
        X = []
        y = []
        classes = ["Minor", "Moderate", "Severe", "Critical"]
        
        for class_idx, class_name in enumerate(classes):
            class_dir = os.path.join(data_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: {class_dir} not found")
                continue
            
            images = [f for f in os.listdir(class_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
            print(f"Loading {class_name}: {len(images)} images")
            
            for img_file in images:
                img_path = os.path.join(class_dir, img_file)
                try:
                    img = cv2.imread(img_path)
                    
                    if img is not None:
                        img = cv2.resize(img, img_size)
                        img = img.astype('float32') / 255.0
                        X.append(img)
                        y.append(class_idx)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        X = np.array(X)
        y = keras.utils.to_categorical(np.array(y), num_classes=4)
        
        return X, y
    
    def train(self, data_dir="data/training_data", epochs=30, batch_size=16):
        """Train the model using transfer learning"""
        
        print("=" * 60)
        print("🚀 TRANSFER LEARNING - WOUND SEVERITY CLASSIFICATION")
        print("=" * 60)
        
        # Load data
        print("\n📦 Loading training data...")
        X, y = self.load_data(data_dir)
        
        if len(X) == 0:
            print("❌ No training data found!")
            return False
        
        print(f"✅ Loaded {len(X)} images")
        
        # Split data (80-20)
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"📊 Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Build model
        print("\n🏗️  Building Transfer Learning Model...")
        self.model = self.build_model()
        print(self.model.summary())
        
        # Data augmentation
        data_augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.2),
            layers.RandomBrightness(0.2),
        ])
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        # Train
        print("\n🚀 Training started with Transfer Learning...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        print("\n📈 Evaluating model...")
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Save
        self._save_model(test_accuracy)
        
        return True
    
    def _save_model(self, accuracy):
        """Save trained model"""
        
        print(f"\n💾 Saving model to {self.model_save_path}...")
        self.model.save(self.model_save_path)
        
        # Save history
        history_data = {
            'loss': [float(x) for x in self.history.history['loss']],
            'accuracy': [float(x) for x in self.history.history['accuracy']],
            'val_loss': [float(x) for x in self.history.history['val_loss']],
            'val_accuracy': [float(x) for x in self.history.history['val_accuracy']],
            'test_accuracy': float(accuracy),
            'timestamp': datetime.now().isoformat(),
            'method': 'Transfer Learning (MobileNetV2)'
        }
        
        with open(self.history_file, 'w') as f:
            json.dump(history_data, f, indent=4)
        
        print(f"✅ Model saved successfully!")
        print(f"✅ History saved to {self.history_file}")

if __name__ == "__main__":
    trainer = TransferLearningTrainer()
    trainer.train(epochs=30, batch_size=16)

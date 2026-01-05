import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import json
from datetime import datetime

class WoundSeverityTrainer:
    """Train wound severity classification model"""
    
    def __init__(self, model_save_path="models/wound_model.h5"):
        self.model_save_path = model_save_path
        self.history_file = "models/training_history.json"
        self.model = None
        self.history = None
        os.makedirs("models", exist_ok=True)
    
    def build_model(self, input_shape=(224, 224, 3), num_classes=4):
        """Build CNN model for wound classification"""
        
        model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 4
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global Average Pooling
            layers.GlobalAveragePooling2D(),
            
            # Fully Connected Layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output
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
            
            images = [f for f in os.listdir(class_dir) if f.endswith('.png')]
            print(f"Loading {class_name}: {len(images)} images")
            
            for img_file in images:
                img_path = os.path.join(class_dir, img_file)
                img = cv2.imread(img_path)
                
                if img is not None:
                    img = cv2.resize(img, img_size)
                    img = img.astype('float32') / 255.0
                    X.append(img)
                    y.append(class_idx)
        
        X = np.array(X)
        y = keras.utils.to_categorical(np.array(y), num_classes=4)
        
        return X, y
    
    def train(self, data_dir="data/training_data", epochs=50, batch_size=16):
        """Train the model"""
        
        print("=" * 50)
        print("WOUND SEVERITY MODEL TRAINING")
        print("=" * 50)
        
        # Load data
        print("\n📦 Loading training data...")
        X, y = self.load_data(data_dir)
        
        if len(X) == 0:
            print("❌ No training data found!")
            return False
        
        print(f"✅ Loaded {len(X)} images")
        print(f"   Data shape: {X.shape}")
        print(f"   Classes: {y.shape}")
        
        # Split data (80-20 train-test)
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"\n📊 Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Build model
        print("\n🏗️  Building model...")
        self.model = self.build_model()
        print(self.model.summary())
        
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
        
        # Train model
        print("\n🚀 Training started...")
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
        
        # Save model
        self._save_model(test_accuracy)
        
        return True
    
    def _save_model(self, accuracy):
        """Save trained model"""
        
        print(f"\n💾 Saving model to {self.model_save_path}...")
        self.model.save(self.model_save_path)
        
        # Save training history
        history_data = {
            'loss': [float(x) for x in self.history.history['loss']],
            'accuracy': [float(x) for x in self.history.history['accuracy']],
            'val_loss': [float(x) for x in self.history.history['val_loss']],
            'val_accuracy': [float(x) for x in self.history.history['val_accuracy']],
            'test_accuracy': float(accuracy),
            'timestamp': datetime.now().isoformat()
        }
        
        with open(self.history_file, 'w') as f:
            json.dump(history_data, f, indent=4)
        
        print(f"✅ Model saved successfully!")
        print(f"✅ History saved to {self.history_file}")

if __name__ == "__main__":
    trainer = WoundSeverityTrainer()
    trainer.train(epochs=50, batch_size=16)

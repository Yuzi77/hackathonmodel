"""
Food Recognition Module - Image-based Calorie Detection
Uses computer vision to identify food items and estimate calories
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import io
import os
import json
import requests
from pathlib import Path

class FoodRecognitionSystem:
    def __init__(self):
        self.model = None
        self.class_names = []
        self.food_database = {}
        self.model_loaded = False
        self.api_key = None  # For potential external API usage
        
        # Create models directory if it doesn't exist
        os.makedirs('models/food_recognition', exist_ok=True)
        
        # Load food calorie database
        self._load_food_database()
    
    def _load_food_database(self):
        """Load food calorie database from JSON file"""
        database_path = Path('models/food_recognition/food_database.json')
        
        if database_path.exists():
            try:
                with open(database_path, 'r') as file:
                    self.food_database = json.load(file)
                print(f"Loaded database with {len(self.food_database)} food items")
            except Exception as e:
                print(f"Error loading food database: {str(e)}")
                self._create_default_database()
        else:
            self._create_default_database()
    
    def _create_default_database(self):
        """Create default food database with common items"""
        self.food_database = {
            "apple": {"calories_per_100g": 52, "serving_size_g": 182, "protein_g": 0.3, "carbs_g": 14, "fat_g": 0.2},
            "banana": {"calories_per_100g": 89, "serving_size_g": 118, "protein_g": 1.1, "carbs_g": 22.8, "fat_g": 0.3},
            "orange": {"calories_per_100g": 47, "serving_size_g": 131, "protein_g": 0.9, "carbs_g": 11.8, "fat_g": 0.1},
            "salad": {"calories_per_100g": 15, "serving_size_g": 150, "protein_g": 1.5, "carbs_g": 2.9, "fat_g": 0.2},
            "chicken_breast": {"calories_per_100g": 165, "serving_size_g": 172, "protein_g": 31, "carbs_g": 0, "fat_g": 3.6},
            "salmon": {"calories_per_100g": 208, "serving_size_g": 178, "protein_g": 20, "carbs_g": 0, "fat_g": 13},
            "rice": {"calories_per_100g": 130, "serving_size_g": 158, "protein_g": 2.7, "carbs_g": 28, "fat_g": 0.3},
            "pasta": {"calories_per_100g": 131, "serving_size_g": 140, "protein_g": 5, "carbs_g": 25, "fat_g": 1.1},
            "bread": {"calories_per_100g": 265, "serving_size_g": 50, "protein_g": 9, "carbs_g": 49, "fat_g": 3.2},
            "pizza": {"calories_per_100g": 266, "serving_size_g": 175, "protein_g": 11, "carbs_g": 33, "fat_g": 10},
            "burger": {"calories_per_100g": 295, "serving_size_g": 240, "protein_g": 15, "carbs_g": 24, "fat_g": 17},
            "fries": {"calories_per_100g": 312, "serving_size_g": 117, "protein_g": 3.4, "carbs_g": 41, "fat_g": 15},
            "ice_cream": {"calories_per_100g": 207, "serving_size_g": 72, "protein_g": 3.5, "carbs_g": 24, "fat_g": 11},
            "chocolate": {"calories_per_100g": 546, "serving_size_g": 43, "protein_g": 4.9, "carbs_g": 61, "fat_g": 31},
            "soda": {"calories_per_100g": 41, "serving_size_g": 355, "protein_g": 0, "carbs_g": 10.6, "fat_g": 0},
            "coffee": {"calories_per_100g": 1, "serving_size_g": 240, "protein_g": 0.1, "carbs_g": 0, "fat_g": 0},
            "milk": {"calories_per_100g": 42, "serving_size_g": 244, "protein_g": 3.4, "carbs_g": 5, "fat_g": 1},
            "yogurt": {"calories_per_100g": 59, "serving_size_g": 245, "protein_g": 3.5, "carbs_g": 5, "fat_g": 3.3},
            "egg": {"calories_per_100g": 155, "serving_size_g": 50, "protein_g": 12.6, "carbs_g": 0.6, "fat_g": 10.6},
            "oatmeal": {"calories_per_100g": 68, "serving_size_g": 234, "protein_g": 2.4, "carbs_g": 12, "fat_g": 1.4}
        }
        
        # Save the default database
        with open('models/food_recognition/food_database.json', 'w') as file:
            json.dump(self.food_database, file, indent=2)
        
        print(f"Created default food database with {len(self.food_database)} items")
    
    def load_model(self):
        """Load the food recognition model"""
        model_path = 'models/food_recognition/food_model'
        
        if os.path.exists(model_path):
            try:
                self.model = keras.models.load_model(model_path)
                
                # Load class names
                with open(os.path.join(model_path, 'class_names.json'), 'r') as f:
                    self.class_names = json.load(f)
                
                self.model_loaded = True
                print("Food recognition model loaded successfully")
                return True
            except Exception as e:
                print(f"Error loading model: {str(e)}")
                return False
        else:
            print("Food recognition model not found. Will use simplified detection.")
            return False
    
    def preprocess_image(self, image_data):
        """Preprocess image for model input"""
        try:
            # Convert image data to PIL Image
            if isinstance(image_data, bytes):
                image = Image.open(io.BytesIO(image_data))
            else:
                image = Image.open(image_data)
            
            # Resize to model input size
            image = image.resize((224, 224))
            
            # Convert to array and preprocess
            img_array = keras.preprocessing.image.img_to_array(image)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0  # Normalize to [0,1]
            
            return img_array
        except Exception as e:
            print(f"Error preprocessing image: {str(e)}")
            return None
    
    def identify_food(self, image_data, confidence_threshold=0.5):
        """Identify food in image and return nutritional information"""
        if not self.model_loaded and not self.load_model():
            # Use placeholder detection (simplified) when model isn't available
            return self._simplified_detection(image_data)
        
        img_array = self.preprocess_image(image_data)
        if img_array is None:
            return {"error": "Could not process image"}
        
        # Get predictions
        predictions = self.model.predict(img_array)[0]
        
        # Get top predictions
        top_indices = predictions.argsort()[-3:][::-1]  # Top 3 predictions
        
        results = []
        for i in top_indices:
            if predictions[i] >= confidence_threshold:
                food_name = self.class_names[i]
                nutritional_info = self._get_nutritional_info(food_name)
                
                results.append({
                    "food_name": food_name,
                    "confidence": float(predictions[i]),
                    "nutritional_info": nutritional_info
                })
        
        if not results:
            return {"detected_foods": [], "message": "No food detected with sufficient confidence"}
        
        return {"detected_foods": results}
    
    def _simplified_detection(self, image_data):
        """
        Simplified detection when ML model isn't available
        Uses image characteristics for basic classification
        """
        try:
            if isinstance(image_data, bytes):
                image = Image.open(io.BytesIO(image_data))
            else:
                image = Image.open(image_data)
            
            # Get color histogram
            image = image.resize((100, 100))
            image = image.convert('RGB')
            r, g, b = image.split()
            r_mean = np.mean(np.array(r))
            g_mean = np.mean(np.array(g))
            b_mean = np.mean(np.array(b))
            
            # Very simplified classification based on color
            if g_mean > r_mean and g_mean > b_mean:
                # Green dominant - likely salad or vegetables
                foods = ["salad"]
                confidence = 0.6
            elif r_mean > g_mean and r_mean > b_mean:
                # Red dominant - could be meat or fruits
                foods = ["apple", "chicken_breast"]
                confidence = 0.4
            elif abs(r_mean - g_mean) < 20 and abs(r_mean - b_mean) < 20:
                # Balanced colors - bread, pasta or grains
                foods = ["bread", "pasta", "rice"]
                confidence = 0.3
            else:
                # Default case
                foods = ["apple", "banana", "bread"]
                confidence = 0.2
            
            results = []
            for food in foods:
                nutritional_info = self._get_nutritional_info(food)
                results.append({
                    "food_name": food,
                    "confidence": confidence,
                    "nutritional_info": nutritional_info
                })
            
            return {
                "detected_foods": results,
                "message": "Using simplified detection. Consider training a proper model for better accuracy."
            }
            
        except Exception as e:
            print(f"Error in simplified detection: {str(e)}")
            return {"error": "Could not process image", "detected_foods": []}
    
    def _get_nutritional_info(self, food_name):
        """Get nutritional information for a food item"""
        # Clean food name for database lookup
        clean_name = food_name.lower().replace(' ', '_')
        
        # Get info from database
        if clean_name in self.food_database:
            info = self.food_database[clean_name]
            return {
                "food_name": food_name,
                "calories_per_100g": info["calories_per_100g"],
                "serving_size_g": info["serving_size_g"],
                "calories_per_serving": round(info["calories_per_100g"] * info["serving_size_g"] / 100),
                "protein_g": info["protein_g"],
                "carbs_g": info["carbs_g"],
                "fat_g": info["fat_g"]
            }
        else:
            # Default values if not found
            return {
                "food_name": food_name,
                "calories_per_100g": 100,  # Default value
                "serving_size_g": 100,
                "calories_per_serving": 100,
                "protein_g": 5,
                "carbs_g": 15,
                "fat_g": 2
            }
    
    def calculate_meal_calories(self, food_items, serving_adjustments=None):
        """
        Calculate total calories for a meal with multiple food items
        food_items: list of food names
        serving_adjustments: dictionary of {food_name: serving_size_multiplier}
        """
        if serving_adjustments is None:
            serving_adjustments = {}
        
        total_calories = 0
        total_protein = 0
        total_carbs = 0
        total_fat = 0
        food_details = []
        
        for food in food_items:
            nutritional_info = self._get_nutritional_info(food)
            serving_multiplier = serving_adjustments.get(food, 1.0)
            
            calories = nutritional_info["calories_per_serving"] * serving_multiplier
            protein = nutritional_info["protein_g"] * serving_multiplier
            carbs = nutritional_info["carbs_g"] * serving_multiplier
            fat = nutritional_info["fat_g"] * serving_multiplier
            
            total_calories += calories
            total_protein += protein
            total_carbs += carbs
            total_fat += fat
            
            food_details.append({
                "food_name": food,
                "serving_size": f"{serving_multiplier:.1f}x",
                "calories": round(calories),
                "protein_g": round(protein, 1),
                "carbs_g": round(carbs, 1),
                "fat_g": round(fat, 1)
            })
        
        return {
            "total_calories": round(total_calories),
            "total_protein_g": round(total_protein, 1),
            "total_carbs_g": round(total_carbs, 1),
            "total_fat_g": round(total_fat, 1),
            "food_details": food_details
        }
    
    def add_food_to_database(self, food_name, calories_per_100g, serving_size_g, protein_g, carbs_g, fat_g):
        """Add a new food item to the database"""
        food_name = food_name.lower().replace(' ', '_')
        
        self.food_database[food_name] = {
            "calories_per_100g": calories_per_100g,
            "serving_size_g": serving_size_g,
            "protein_g": protein_g,
            "carbs_g": carbs_g,
            "fat_g": fat_g
        }
        
        # Save the updated database
        with open('models/food_recognition/food_database.json', 'w') as file:
            json.dump(self.food_database, file, indent=2)
        
        return True
    
    def train_model(self, data_directory, epochs=10):
        """
        Train food recognition model on custom dataset
        data_directory should have subdirectories for each food class
        """
        try:
            # Check if TensorFlow and data directory exist
            if not os.path.exists(data_directory):
                return {"error": "Data directory not found"}
            
            print(f"Starting model training with data from {data_directory}")
            
            # Data preprocessing and augmentation
            image_size = (224, 224)
            batch_size = 32
            
            # Create data generators
            train_datagen = keras.preprocessing.image.ImageDataGenerator(
                rescale=1./255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                validation_split=0.2
            )
            
            train_generator = train_datagen.flow_from_directory(
                data_directory,
                target_size=image_size,
                batch_size=batch_size,
                class_mode='categorical',
                subset='training'
            )
            
            validation_generator = train_datagen.flow_from_directory(
                data_directory,
                target_size=image_size,
                batch_size=batch_size,
                class_mode='categorical',
                subset='validation'
            )
            
            # Get class names
            self.class_names = list(train_generator.class_indices.keys())
            
            # Create model (MobileNetV2 transfer learning)
            base_model = keras.applications.MobileNetV2(
                input_shape=(224, 224, 3),
                include_top=False,
                weights='imagenet'
            )
            
            # Freeze base layers
            base_model.trainable = False
            
            # Create new model on top
            model = keras.Sequential([
                base_model,
                keras.layers.GlobalAveragePooling2D(),
                keras.layers.Dense(128, activation='relu'),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(len(self.class_names), activation='softmax')
            ])
            
            # Compile model
            model.compile(
                optimizer=keras.optimizers.Adam(),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Train model
            history = model.fit(
                train_generator,
                steps_per_epoch=train_generator.samples // batch_size,
                validation_data=validation_generator,
                validation_steps=validation_generator.samples // batch_size,
                epochs=epochs
            )
            
            # Save model
            model_save_path = 'models/food_recognition/food_model'
            model.save(model_save_path)
            
            # Save class names
            with open(os.path.join(model_save_path, 'class_names.json'), 'w') as f:
                json.dump(self.class_names, f)
            
            self.model = model
            self.model_loaded = True
            
            # Return training results
            return {
                "success": True,
                "classes": self.class_names,
                "training_accuracy": float(history.history['accuracy'][-1]),
                "validation_accuracy": float(history.history['val_accuracy'][-1])
            }
            
        except Exception as e:
            print(f"Error training model: {str(e)}")
            return {"error": str(e)}

# Usage example
if __name__ == "__main__":
    food_system = FoodRecognitionSystem()
    print("Food Recognition System initialized")

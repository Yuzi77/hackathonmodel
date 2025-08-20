"""
ML Models for Fitness Tracking System
Includes models for BMI, body fat, calorie needs, and workout recommendations
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
import joblib
import warnings
warnings.filterwarnings('ignore')

class FitnessPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        
    def calculate_bmi(self, height_cm, weight_kg):
        """Calculate BMI"""
        return weight_kg / ((height_cm / 100) ** 2)
    
    def calculate_bmr(self, age, gender, height_cm, weight_kg):
        """Calculate BMR using Mifflin-St Jeor equation"""
        if gender.lower() == 'male':
            return (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + 5
        else:
            return (10 * weight_kg) + (6.25 * height_cm) - (5 * age) - 161
    
    def calculate_tdee(self, bmr, activity_level):
        """Calculate TDEE based on activity level"""
        activity_multipliers = {
            'sedentary': 1.2,
            'lightly active': 1.375,
            'moderately active': 1.55,
            'very active': 1.725,
            'extra active': 1.9
        }
        return bmr * activity_multipliers.get(activity_level.lower(), 1.55)
    
    def train_body_fat_model(self, data):
        """Train body fat percentage prediction model"""
        print("Training body fat prediction model...")
        
        # Features for body fat prediction
        features = ['age', 'gender', 'height_cm', 'weight_kg', 'bmi', 'activity_level']
        X = data[features].copy()
        y = data['body_fat_percentage']
        
        # Encode categorical variables
        le_gender = LabelEncoder()
        le_activity = LabelEncoder()
        
        X['gender_encoded'] = le_gender.fit_transform(X['gender'])
        X['activity_encoded'] = le_activity.fit_transform(X['activity_level'])
        
        # Select numeric features for modeling
        X_numeric = X[['age', 'height_cm', 'weight_kg', 'bmi', 'gender_encoded', 'activity_encoded']]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_numeric, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train multiple models and select best
        models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'xgboost': xgb.XGBRegressor(n_estimators=100, random_state=42),
            'neural_network': self._create_neural_network(X_train_scaled.shape[1])
        }
        
        best_model = None
        best_score = -float('inf')
        
        for name, model in models.items():
            if name == 'neural_network':
                model.fit(X_train_scaled, y_train, epochs=100, batch_size=32, verbose=0, validation_split=0.2)
                y_pred = model.predict(X_test_scaled).flatten()
            else:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            
            score = r2_score(y_test, y_pred)
            print(f"{name} R² score: {score:.3f}")
            
            if score > best_score:
                best_score = score
                best_model = model
        
        # Save best model
        self.models['body_fat'] = best_model
        self.scalers['body_fat'] = scaler
        self.encoders['body_fat'] = {'gender': le_gender, 'activity': le_activity}
        
        print(f"Best body fat model R² score: {best_score:.3f}")
        return best_model
    
    def train_calorie_burn_model(self, workout_data, user_data):
        """Train calorie burn prediction model"""
        print("Training calorie burn prediction model...")
        
        # Merge workout data with user data
        merged_data = workout_data.merge(user_data, on='user_id')
        
        # Features for calorie burn prediction
        features = ['age', 'gender', 'weight_kg', 'height_cm', 'muscle_group', 'duration_minutes', 'sets', 'reps']
        X = merged_data[features].copy()
        y = merged_data['calories_burned']
        
        # Encode categorical variables
        le_gender = LabelEncoder()
        le_muscle = LabelEncoder()
        
        X['gender_encoded'] = le_gender.fit_transform(X['gender'])
        X['muscle_group_encoded'] = le_muscle.fit_transform(X['muscle_group'])
        
        # Select numeric features
        X_numeric = X[['age', 'weight_kg', 'height_cm', 'duration_minutes', 'sets', 'reps', 
                      'gender_encoded', 'muscle_group_encoded']]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_numeric, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train XGBoost model (often best for this type of data)
        model = xgb.XGBRegressor(n_estimators=200, random_state=42)
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        score = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"Calorie burn model R² score: {score:.3f}, MAE: {mae:.2f} calories")
        
        # Save model
        self.models['calorie_burn'] = model
        self.scalers['calorie_burn'] = scaler
        self.encoders['calorie_burn'] = {'gender': le_gender, 'muscle_group': le_muscle}
        
        return model
    
    def _create_neural_network(self, input_dim):
        """Create neural network for regression"""
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(1, activation='linear')
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model
    
    def predict_body_fat(self, age, gender, height_cm, weight_kg, activity_level):
        """Predict body fat percentage"""
        if 'body_fat' not in self.models:
            raise ValueError("Body fat model not trained yet")
        
        bmi = self.calculate_bmi(height_cm, weight_kg)
        
        # Encode inputs
        gender_encoded = self.encoders['body_fat']['gender'].transform([gender])[0]
        activity_encoded = self.encoders['body_fat']['activity'].transform([activity_level])[0]
        
        # Prepare input
        X = np.array([[age, height_cm, weight_kg, bmi, gender_encoded, activity_encoded]])
        X_scaled = self.scalers['body_fat'].transform(X)
        
        # Predict
        prediction = self.models['body_fat'].predict(X_scaled)
        if hasattr(prediction, 'flatten'):
            prediction = prediction.flatten()
        
        return max(5.0, min(50.0, float(prediction[0])))  # Reasonable bounds
    
    def predict_calorie_burn(self, age, gender, weight_kg, height_cm, muscle_group, duration_minutes, sets=3, reps=10):
        """Predict calories burned for a workout"""
        if 'calorie_burn' not in self.models:
            raise ValueError("Calorie burn model not trained yet")
        
        # Encode inputs
        gender_encoded = self.encoders['calorie_burn']['gender'].transform([gender])[0]
        muscle_group_encoded = self.encoders['calorie_burn']['muscle_group'].transform([muscle_group])[0]
        
        # Prepare input
        X = np.array([[age, weight_kg, height_cm, duration_minutes, sets, reps, 
                      gender_encoded, muscle_group_encoded]])
        X_scaled = self.scalers['calorie_burn'].transform(X)
        
        # Predict
        prediction = self.models['calorie_burn'].predict(X_scaled)
        return max(10.0, float(prediction[0]))  # Minimum 10 calories
    
    def save_models(self, path='models/'):
        """Save all trained models"""
        import os
        os.makedirs(path, exist_ok=True)
        
        for name, model in self.models.items():
            if hasattr(model, 'save'):  # TensorFlow model
                model.save(f'{path}{name}_model.h5')
            else:  # Scikit-learn/XGBoost model
                joblib.dump(model, f'{path}{name}_model.pkl')
        
        # Save scalers and encoders
        joblib.dump(self.scalers, f'{path}scalers.pkl')
        joblib.dump(self.encoders, f'{path}encoders.pkl')
        
        print(f"Models saved to {path}")
    
    def load_models(self, path='models/'):
        """Load pre-trained models"""
        import os
        
        # Load scalers and encoders
        if os.path.exists(f'{path}scalers.pkl'):
            self.scalers = joblib.load(f'{path}scalers.pkl')
        if os.path.exists(f'{path}encoders.pkl'):
            self.encoders = joblib.load(f'{path}encoders.pkl')
        
        # Load models
        for model_name in ['body_fat', 'calorie_burn']:
            pkl_path = f'{path}{model_name}_model.pkl'
            h5_path = f'{path}{model_name}_model.h5'
            
            if os.path.exists(pkl_path):
                self.models[model_name] = joblib.load(pkl_path)
            elif os.path.exists(h5_path):
                self.models[model_name] = keras.models.load_model(h5_path)
        
        print(f"Models loaded from {path}")


class WorkoutRecommendationEngine:
    def __init__(self):
        self.workout_templates = {
            'Weight Loss': {
                'weekly_plan': ['Cardio + Core', 'Upper Body + Cardio', 'Legs + Core', 'Cardio + Arms', 'Full Body', 'Cardio + Core', 'Rest'],
                'focus': ['Cardio', 'Core', 'Full Body'],
                'intensity': 'moderate_to_high'
            },
            'Muscle Gain': {
                'weekly_plan': ['Chest + Triceps', 'Back + Biceps', 'Legs', 'Shoulders + Core', 'Arms', 'Back + Chest', 'Rest'],
                'focus': ['Chest', 'Back', 'Legs', 'Shoulders', 'Arms'],
                'intensity': 'high'
            },
            'Endurance': {
                'weekly_plan': ['Cardio', 'Legs + Core', 'Cardio + Upper Body', 'Cardio', 'Full Body', 'Cardio + Core', 'Rest'],
                'focus': ['Cardio', 'Core', 'Legs'],
                'intensity': 'moderate'
            },
            'General Fitness': {
                'weekly_plan': ['Full Body', 'Cardio + Core', 'Upper Body', 'Legs', 'Cardio + Arms', 'Full Body', 'Rest'],
                'focus': ['Full Body', 'Cardio', 'Core'],
                'intensity': 'moderate'
            }
        }
        
        self.exercises = {
            'Chest': [
                {'name': 'Push-ups', 'equipment': 'bodyweight', 'difficulty': 'beginner'},
                {'name': 'Bench Press', 'equipment': 'barbell', 'difficulty': 'intermediate'},
                {'name': 'Dumbbell Flyes', 'equipment': 'dumbbells', 'difficulty': 'intermediate'},
                {'name': 'Cable Crossover', 'equipment': 'cable', 'difficulty': 'advanced'}
            ],
            'Back': [
                {'name': 'Pull-ups', 'equipment': 'bodyweight', 'difficulty': 'intermediate'},
                {'name': 'Lat Pulldown', 'equipment': 'machine', 'difficulty': 'beginner'},
                {'name': 'Barbell Row', 'equipment': 'barbell', 'difficulty': 'intermediate'},
                {'name': 'Deadlift', 'equipment': 'barbell', 'difficulty': 'advanced'}
            ],
            'Legs': [
                {'name': 'Squats', 'equipment': 'bodyweight', 'difficulty': 'beginner'},
                {'name': 'Leg Press', 'equipment': 'machine', 'difficulty': 'beginner'},
                {'name': 'Lunges', 'equipment': 'bodyweight', 'difficulty': 'beginner'},
                {'name': 'Leg Curls', 'equipment': 'machine', 'difficulty': 'intermediate'}
            ],
            'Shoulders': [
                {'name': 'Shoulder Press', 'equipment': 'dumbbells', 'difficulty': 'intermediate'},
                {'name': 'Lateral Raises', 'equipment': 'dumbbells', 'difficulty': 'beginner'},
                {'name': 'Front Raises', 'equipment': 'dumbbells', 'difficulty': 'beginner'},
                {'name': 'Shrugs', 'equipment': 'dumbbells', 'difficulty': 'beginner'}
            ],
            'Arms': [
                {'name': 'Bicep Curls', 'equipment': 'dumbbells', 'difficulty': 'beginner'},
                {'name': 'Tricep Dips', 'equipment': 'bodyweight', 'difficulty': 'intermediate'},
                {'name': 'Hammer Curls', 'equipment': 'dumbbells', 'difficulty': 'beginner'},
                {'name': 'Tricep Extensions', 'equipment': 'dumbbells', 'difficulty': 'intermediate'}
            ],
            'Core': [
                {'name': 'Planks', 'equipment': 'bodyweight', 'difficulty': 'beginner'},
                {'name': 'Crunches', 'equipment': 'bodyweight', 'difficulty': 'beginner'},
                {'name': 'Russian Twists', 'equipment': 'bodyweight', 'difficulty': 'intermediate'},
                {'name': 'Leg Raises', 'equipment': 'bodyweight', 'difficulty': 'intermediate'}
            ],
            'Cardio': [
                {'name': 'Running', 'equipment': 'none', 'difficulty': 'beginner'},
                {'name': 'Cycling', 'equipment': 'bike', 'difficulty': 'beginner'},
                {'name': 'Swimming', 'equipment': 'pool', 'difficulty': 'intermediate'},
                {'name': 'Jump Rope', 'equipment': 'rope', 'difficulty': 'intermediate'}
            ]
        }
    
    def generate_workout_plan(self, fitness_goal, workout_duration, available_equipment=None, fitness_level='beginner'):
        """Generate a personalized workout plan"""
        if fitness_goal not in self.workout_templates:
            fitness_goal = 'General Fitness'
        
        template = self.workout_templates[fitness_goal]
        weekly_plan = template['weekly_plan']
        
        workout_plan = []
        
        for day, workout_type in enumerate(weekly_plan):
            if workout_type == 'Rest':
                workout_plan.append({
                    'day': day + 1,
                    'type': 'Rest',
                    'exercises': [],
                    'estimated_duration': 0,
                    'estimated_calories': 0
                })
                continue
            
            # Parse workout type (e.g., "Chest + Triceps")
            muscle_groups = [mg.strip() for mg in workout_type.split('+')]
            
            daily_exercises = []
            total_duration = 0
            
            for muscle_group in muscle_groups:
                if muscle_group in self.exercises:
                    # Select 3-4 exercises per muscle group
                    available_exercises = self.exercises[muscle_group]
                    
                    # Filter by equipment if specified
                    if available_equipment:
                        available_exercises = [ex for ex in available_exercises 
                                             if ex['equipment'] in available_equipment or ex['equipment'] == 'bodyweight']
                    
                    # Filter by fitness level
                    level_priority = {'beginner': 1, 'intermediate': 2, 'advanced': 3}
                    user_level_num = level_priority.get(fitness_level, 1)
                    
                    suitable_exercises = [ex for ex in available_exercises 
                                        if level_priority.get(ex['difficulty'], 1) <= user_level_num + 1]
                    
                    if not suitable_exercises:
                        suitable_exercises = available_exercises
                    
                    # Select exercises
                    selected_exercises = np.random.choice(suitable_exercises, 
                                                        min(3, len(suitable_exercises)), 
                                                        replace=False)
                    
                    for exercise in selected_exercises:
                        # Determine sets and reps based on fitness goal
                        if fitness_goal == 'Muscle Gain':
                            sets, reps = 4, 8
                        elif fitness_goal == 'Endurance':
                            sets, reps = 3, 15
                        else:
                            sets, reps = 3, 12
                        
                        if muscle_group == 'Cardio':
                            duration = min(30, workout_duration // 2)
                            sets, reps = 1, 1
                        else:
                            duration = sets * 3  # 3 minutes per set
                        
                        daily_exercises.append({
                            'name': exercise['name'],
                            'muscle_group': muscle_group,
                            'sets': sets,
                            'reps': reps,
                            'duration_minutes': duration,
                            'equipment': exercise['equipment'],
                            'difficulty': exercise['difficulty']
                        })
                        
                        total_duration += duration
            
            # Ensure workout fits within duration preference
            if total_duration > workout_duration:
                # Scale down durations proportionally
                scale_factor = workout_duration / total_duration
                for exercise in daily_exercises:
                    exercise['duration_minutes'] = int(exercise['duration_minutes'] * scale_factor)
                total_duration = workout_duration
            
            workout_plan.append({
                'day': day + 1,
                'type': workout_type,
                'exercises': daily_exercises,
                'estimated_duration': total_duration,
                'estimated_calories': self._estimate_workout_calories(daily_exercises, 70)  # Assume 70kg user
            })
        
        return {
            'fitness_goal': fitness_goal,
            'weekly_plan': workout_plan,
            'total_weekly_duration': sum(day['estimated_duration'] for day in workout_plan),
            'total_weekly_calories': sum(day['estimated_calories'] for day in workout_plan)
        }
    
    def _estimate_workout_calories(self, exercises, weight_kg):
        """Estimate calories burned for a workout"""
        total_calories = 0
        
        met_values = {
            'Chest': 6.0, 'Back': 6.0, 'Legs': 7.0,
            'Shoulders': 5.5, 'Arms': 5.0, 'Core': 4.0, 'Cardio': 8.0
        }
        
        for exercise in exercises:
            met = met_values.get(exercise['muscle_group'], 5.0)
            calories = met * weight_kg * (exercise['duration_minutes'] / 60)
            total_calories += calories
        
        return int(total_calories)
    
    def get_daily_workout(self, workout_plan, day):
        """Get workout for specific day"""
        if 1 <= day <= len(workout_plan['weekly_plan']):
            return workout_plan['weekly_plan'][day - 1]
        return None


class CalorieTracker:
    def __init__(self):
        self.met_values = {
            # Activities with their MET values
            'sitting': 1.3,
            'walking_slow': 2.5,
            'walking_moderate': 3.5,
            'walking_fast': 4.3,
            'running_light': 6.0,
            'running_moderate': 8.0,
            'running_fast': 10.0,
            'cycling_light': 4.0,
            'cycling_moderate': 6.8,
            'cycling_fast': 8.5,
            'swimming': 6.0,
            'strength_training': 6.0
        }
    
    def calculate_calories_from_sensors(self, steps, heart_rate_avg, duration_minutes, weight_kg, age, gender):
        """Calculate calories burned from sensor data"""
        # Estimate activity level from steps and heart rate
        steps_per_minute = steps / duration_minutes if duration_minutes > 0 else 0
        
        # Determine activity type based on steps and heart rate
        if steps_per_minute < 50:
            activity = 'sitting'
        elif steps_per_minute < 100:
            activity = 'walking_slow'
        elif steps_per_minute < 130:
            activity = 'walking_moderate'
        else:
            activity = 'walking_fast'
        
        # Adjust based on heart rate
        if heart_rate_avg > 140:
            if activity == 'walking_fast':
                activity = 'running_light'
            elif activity == 'walking_moderate':
                activity = 'walking_fast'
        
        # Calculate calories
        met = self.met_values.get(activity, 3.5)
        calories = met * weight_kg * (duration_minutes / 60)
        
        # Adjust for age and gender
        if gender.lower() == 'female':
            calories *= 0.9
        
        age_factor = 1 - (age - 25) * 0.002 if age > 25 else 1
        calories *= age_factor
        
        return max(1, int(calories))
    
    def set_daily_calorie_goals(self, tdee, fitness_goal, target_body_fat, current_body_fat, timeline_weeks=12):
        """Set daily calorie intake and burn goals"""
        
        # Calculate calorie deficit/surplus needed
        if fitness_goal == 'Weight Loss':
            # Create moderate deficit
            calorie_intake = tdee - 500
            calorie_burn_target = 300  # Additional exercise calories
        elif fitness_goal == 'Muscle Gain':
            # Create moderate surplus
            calorie_intake = tdee + 300
            calorie_burn_target = 200  # Light cardio to minimize fat gain
        else:
            # Maintenance
            calorie_intake = tdee
            calorie_burn_target = 250  # General fitness
        
        # Adjust based on body fat goals
        if target_body_fat < current_body_fat:
            # Need to lose fat
            deficit_needed = (current_body_fat - target_body_fat) * 100  # Rough estimate
            calorie_intake -= min(200, deficit_needed * 5)  # Additional deficit
            calorie_burn_target += min(100, deficit_needed * 3)
        
        return {
            'calorie_intake_goal': max(1200, int(calorie_intake)),  # Minimum 1200 calories
            'calorie_burn_goal': int(calorie_burn_target),
            'net_calorie_goal': int(calorie_intake - calorie_burn_target),
            'weekly_goals': {
                'total_intake': int(calorie_intake * 7),
                'total_burn': int(calorie_burn_target * 7),
                'net_calories': int((calorie_intake - calorie_burn_target) * 7)
            }
        }


if __name__ == "__main__":
    # Example usage
    print("Fitness ML Models initialized!")
    print("Use this module to train models and make predictions.")

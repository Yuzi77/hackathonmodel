"""
Personalized ML Models for Fitness Tracking System
Implements continuous learning and user-specific model adaptation
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import SGDRegressor, PassiveAggressiveRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import joblib
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class PersonalizedFitnessModel:
    def __init__(self, user_id):
        self.user_id = user_id
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.user_data_history = pd.DataFrame()
        self.model_performance = {}
        self.min_samples_for_personalization = 7  # Need at least 1 week of data
        self.retrain_frequency = 3  # Retrain every 3 days
        self.last_retrain_date = None
        
        # Initialize incremental learners
        self.incremental_models = {
            'body_fat': SGDRegressor(random_state=42, learning_rate='adaptive', eta0=0.01),
            'calorie_burn': SGDRegressor(random_state=42, learning_rate='adaptive', eta0=0.01),
            'performance': PassiveAggressiveRegressor(random_state=42)
        }
        
        self.preference_weights = {
            'exercise_preference': {},
            'time_preference': {},
            'intensity_preference': 1.0,
            'recovery_time': 1.0
        }
    
    def add_daily_data(self, user_metrics, workout_data, sensor_data, nutrition_data, performance_feedback=None):
        """Add daily user data for continuous learning"""
        today = datetime.now().date()
        
        # Combine all daily data
        daily_record = {
            'date': today,
            'age': user_metrics['age'],
            'gender': user_metrics['gender'],
            'height_cm': user_metrics['height_cm'],
            'weight_kg': user_metrics['weight_kg'],
            'activity_level': user_metrics['activity_level'],
            'bmi': user_metrics.get('bmi', user_metrics['weight_kg'] / ((user_metrics['height_cm']/100)**2)),
            'actual_body_fat': user_metrics.get('actual_body_fat'),  # If measured
            'steps': sensor_data.get('steps', 0),
            'avg_heart_rate': sensor_data.get('avg_heart_rate', 70),
            'active_minutes': sensor_data.get('active_minutes', 0),
            'calories_consumed': nutrition_data.get('calories_consumed', 0),
            'protein_intake': nutrition_data.get('protein_g', 0),
            'workout_completed': len(workout_data) > 0,
            'workout_duration': sum([ex.get('duration_minutes', 0) for ex in workout_data]),
            'workout_intensity': self._calculate_workout_intensity(workout_data),
            'muscle_groups_worked': list(set([ex.get('muscle_group', '') for ex in workout_data])),
            'actual_calories_burned': sum([ex.get('calories_burned', 0) for ex in workout_data]),
            'performance_rating': performance_feedback.get('rating', 3) if performance_feedback else 3,  # 1-5 scale
            'energy_level': performance_feedback.get('energy_level', 3) if performance_feedback else 3,
            'muscle_soreness': performance_feedback.get('soreness', 2) if performance_feedback else 2,
            'sleep_quality': performance_feedback.get('sleep_quality', 3) if performance_feedback else 3
        }
        
        # Add to history
        self.user_data_history = pd.concat([
            self.user_data_history, 
            pd.DataFrame([daily_record])
        ], ignore_index=True)
        
        # Update preference weights based on user behavior
        self._update_preferences(daily_record, workout_data)
        
        # Incremental learning if we have enough data
        if len(self.user_data_history) >= 3:  # Start incremental learning after 3 days
            self._incremental_update(daily_record, workout_data)
        
        # Full retrain if conditions are met
        if self._should_retrain():
            self._retrain_personalized_models()
    
    def _calculate_workout_intensity(self, workout_data):
        """Calculate workout intensity based on exercises"""
        if not workout_data:
            return 0
        
        intensity_map = {
            'Cardio': 4.0,
            'Legs': 3.5,
            'Back': 3.0,
            'Chest': 3.0,
            'Shoulders': 2.5,
            'Arms': 2.0,
            'Core': 2.5
        }
        
        total_intensity = 0
        for exercise in workout_data:
            muscle_group = exercise.get('muscle_group', 'Core')
            base_intensity = intensity_map.get(muscle_group, 2.5)
            duration_factor = min(exercise.get('duration_minutes', 10) / 10, 2.0)
            total_intensity += base_intensity * duration_factor
        
        return total_intensity / len(workout_data) if workout_data else 0
    
    def _update_preferences(self, daily_record, workout_data):
        """Update user preferences based on daily behavior"""
        # Exercise preference (exercises user actually completes)
        for exercise in workout_data:
            muscle_group = exercise.get('muscle_group', '')
            if muscle_group:
                current_pref = self.preference_weights['exercise_preference'].get(muscle_group, 1.0)
                # Increase preference for completed exercises
                self.preference_weights['exercise_preference'][muscle_group] = min(current_pref + 0.1, 2.0)
        
        # Time preference (when user works out)
        current_hour = datetime.now().hour
        time_slot = 'morning' if 6 <= current_hour < 12 else 'afternoon' if 12 <= current_hour < 18 else 'evening'
        
        if daily_record['workout_completed']:
            current_time_pref = self.preference_weights['time_preference'].get(time_slot, 1.0)
            self.preference_weights['time_preference'][time_slot] = min(current_time_pref + 0.1, 2.0)
        
        # Intensity preference based on performance
        if daily_record['performance_rating'] >= 4:
            self.preference_weights['intensity_preference'] = min(
                self.preference_weights['intensity_preference'] + 0.05, 2.0
            )
        elif daily_record['performance_rating'] <= 2:
            self.preference_weights['intensity_preference'] = max(
                self.preference_weights['intensity_preference'] - 0.05, 0.5
            )
        
        # Recovery time based on soreness
        if daily_record['muscle_soreness'] >= 4:
            self.preference_weights['recovery_time'] = min(
                self.preference_weights['recovery_time'] + 0.1, 2.0
            )
        elif daily_record['muscle_soreness'] <= 1:
            self.preference_weights['recovery_time'] = max(
                self.preference_weights['recovery_time'] - 0.05, 0.5
            )
    
    def _incremental_update(self, daily_record, workout_data):
        """Update models incrementally with new data"""
        try:
            # Update body fat model if we have actual measurement
            if daily_record.get('actual_body_fat'):
                features = np.array([[
                    daily_record['age'],
                    daily_record['height_cm'],
                    daily_record['weight_kg'],
                    daily_record['bmi'],
                    1 if daily_record['gender'] == 'Male' else 0,
                    self._encode_activity_level(daily_record['activity_level'])
                ]])
                
                target = np.array([daily_record['actual_body_fat']])
                self.incremental_models['body_fat'].partial_fit(features, target)
            
            # Update calorie burn model with actual burned calories
            if workout_data and daily_record.get('actual_calories_burned'):
                for exercise in workout_data:
                    features = np.array([[
                        daily_record['age'],
                        daily_record['weight_kg'],
                        daily_record['height_cm'],
                        exercise.get('duration_minutes', 10),
                        exercise.get('sets', 3),
                        exercise.get('reps', 10),
                        1 if daily_record['gender'] == 'Male' else 0,
                        self._encode_muscle_group(exercise.get('muscle_group', 'Core'))
                    ]])
                    
                    target = np.array([exercise.get('calories_burned', 100)])
                    self.incremental_models['calorie_burn'].partial_fit(features, target)
            
            # Update performance model
            performance_features = np.array([[
                daily_record['workout_intensity'],
                daily_record['workout_duration'],
                daily_record['steps'] / 1000,  # Scale steps
                daily_record['sleep_quality'],
                daily_record['energy_level']
            ]])
            
            performance_target = np.array([daily_record['performance_rating']])
            self.incremental_models['performance'].partial_fit(performance_features, performance_target)
            
        except Exception as e:
            print(f"Incremental update failed: {e}")
    
    def _should_retrain(self):
        """Determine if full retraining is needed"""
        if len(self.user_data_history) < self.min_samples_for_personalization:
            return False
        
        if self.last_retrain_date is None:
            return True
        
        days_since_retrain = (datetime.now().date() - self.last_retrain_date).days
        return days_since_retrain >= self.retrain_frequency
    
    def _retrain_personalized_models(self):
        """Retrain models with full user history"""
        print(f"Retraining personalized models for user {self.user_id}...")
        
        if len(self.user_data_history) < self.min_samples_for_personalization:
            return
        
        # Prepare data for body fat prediction
        if self.user_data_history['actual_body_fat'].notna().sum() >= 3:
            self._retrain_body_fat_model()
        
        # Prepare data for calorie burn prediction
        if 'actual_calories_burned' in self.user_data_history.columns:
            self._retrain_calorie_burn_model()
        
        # Train performance prediction model
        self._retrain_performance_model()
        
        self.last_retrain_date = datetime.now().date()
        print(f"Personalized models retrained for user {self.user_id}")
    
    def _retrain_body_fat_model(self):
        """Retrain body fat model with user data"""
        valid_data = self.user_data_history.dropna(subset=['actual_body_fat'])
        
        if len(valid_data) < 3:
            return
        
        # Features for body fat prediction
        X = valid_data[['age', 'height_cm', 'weight_kg', 'bmi']].copy()
        X['gender_encoded'] = (valid_data['gender'] == 'Male').astype(int)
        X['activity_encoded'] = valid_data['activity_level'].apply(self._encode_activity_level)
        
        y = valid_data['actual_body_fat']
        
        # Scale features
        if 'body_fat' not in self.scalers:
            self.scalers['body_fat'] = StandardScaler()
        
        X_scaled = self.scalers['body_fat'].fit_transform(X)
        
        # Train personalized model
        self.models['body_fat'] = RandomForestRegressor(n_estimators=50, random_state=42)
        self.models['body_fat'].fit(X_scaled, y)
    
    def _retrain_calorie_burn_model(self):
        """Retrain calorie burn model with user data"""
        # This would require storing exercise-level data
        # For now, use the incremental model
        pass
    
    def _retrain_performance_model(self):
        """Train model to predict workout performance"""
        if len(self.user_data_history) < 5:
            return
        
        X = self.user_data_history[['workout_intensity', 'workout_duration', 'sleep_quality', 'energy_level']].copy()
        X['steps_scaled'] = self.user_data_history['steps'] / 1000
        X['previous_soreness'] = self.user_data_history['muscle_soreness'].shift(1).fillna(2)
        
        y = self.user_data_history['performance_rating']
        
        # Remove rows with NaN values
        valid_indices = ~(X.isna().any(axis=1) | y.isna())
        X = X[valid_indices]
        y = y[valid_indices]
        
        if len(X) < 3:
            return
        
        # Scale features
        if 'performance' not in self.scalers:
            self.scalers['performance'] = StandardScaler()
        
        X_scaled = self.scalers['performance'].fit_transform(X)
        
        # Train model
        self.models['performance'] = RandomForestRegressor(n_estimators=30, random_state=42)
        self.models['performance'].fit(X_scaled, y)
    
    def predict_personalized_body_fat(self, age, gender, height_cm, weight_kg, activity_level):
        """Predict body fat using personalized model"""
        if 'body_fat' in self.models:
            # Use personalized model
            bmi = weight_kg / ((height_cm / 100) ** 2)
            X = np.array([[age, height_cm, weight_kg, bmi, 
                          1 if gender == 'Male' else 0, 
                          self._encode_activity_level(activity_level)]])
            X_scaled = self.scalers['body_fat'].transform(X)
            return self.models['body_fat'].predict(X_scaled)[0]
        else:
            # Fall back to incremental model
            features = np.array([[age, height_cm, weight_kg, 
                                weight_kg / ((height_cm / 100) ** 2),
                                1 if gender == 'Male' else 0, 
                                self._encode_activity_level(activity_level)]])
            return self.incremental_models['body_fat'].predict(features)[0]
    
    def predict_personalized_calorie_burn(self, age, gender, weight_kg, height_cm, 
                                        muscle_group, duration_minutes, sets=3, reps=10):
        """Predict calories burned using personalized model"""
        features = np.array([[age, weight_kg, height_cm, duration_minutes, sets, reps,
                            1 if gender == 'Male' else 0,
                            self._encode_muscle_group(muscle_group)]])
        
        base_prediction = self.incremental_models['calorie_burn'].predict(features)[0]
        
        # Adjust based on user's historical performance
        user_multiplier = self.preference_weights.get('intensity_preference', 1.0)
        return max(10, base_prediction * user_multiplier)
    
    def predict_workout_performance(self, workout_intensity, workout_duration, sleep_quality, energy_level, steps=8000):
        """Predict how well user will perform in workout"""
        if 'performance' in self.models:
            X = np.array([[workout_intensity, workout_duration, sleep_quality, energy_level, 
                          steps/1000, 2]])  # Default soreness
            X_scaled = self.scalers['performance'].transform(X)
            return self.models['performance'].predict(X_scaled)[0]
        else:
            features = np.array([[workout_intensity, workout_duration, steps/1000, sleep_quality, energy_level]])
            return self.incremental_models['performance'].predict(features)[0]
    
    def get_personalized_recommendations(self, fitness_goal, available_equipment, fitness_level):
        """Generate recommendations based on user preferences and performance"""
        recommendations = {
            'preferred_exercises': [],
            'optimal_workout_time': None,
            'recommended_intensity': self.preference_weights['intensity_preference'],
            'recovery_suggestions': [],
            'nutrition_tips': []
        }
        
        # Exercise recommendations based on preferences
        exercise_prefs = self.preference_weights['exercise_preference']
        if exercise_prefs:
            sorted_prefs = sorted(exercise_prefs.items(), key=lambda x: x[1], reverse=True)
            recommendations['preferred_exercises'] = [muscle for muscle, weight in sorted_prefs[:3]]
        
        # Time recommendations
        time_prefs = self.preference_weights['time_preference']
        if time_prefs:
            best_time = max(time_prefs.items(), key=lambda x: x[1])
            recommendations['optimal_workout_time'] = best_time[0]
        
        # Recovery recommendations
        if self.preference_weights['recovery_time'] > 1.5:
            recommendations['recovery_suggestions'] = [
                "Consider adding more rest days between intense workouts",
                "Focus on stretching and mobility work",
                "Ensure adequate sleep (7-9 hours)"
            ]
        
        # Performance-based adjustments
        if len(self.user_data_history) >= 5:
            avg_performance = self.user_data_history['performance_rating'].tail(5).mean()
            if avg_performance < 3:
                recommendations['intensity_reduction'] = True
                recommendations['recovery_suggestions'].append("Consider reducing workout intensity")
        
        return recommendations
    
    def _encode_activity_level(self, activity_level):
        """Encode activity level to numeric"""
        mapping = {
            'Sedentary': 0, 'Lightly Active': 1, 'Moderately Active': 2,
            'Very Active': 3, 'Extra Active': 4
        }
        return mapping.get(activity_level, 2)
    
    def _encode_muscle_group(self, muscle_group):
        """Encode muscle group to numeric"""
        mapping = {
            'Cardio': 0, 'Core': 1, 'Arms': 2, 'Shoulders': 3,
            'Chest': 4, 'Back': 5, 'Legs': 6
        }
        return mapping.get(muscle_group, 1)
    
    def save_personalized_models(self, path='personalized_models/'):
        """Save personalized models and user data"""
        os.makedirs(path, exist_ok=True)
        user_path = f'{path}user_{self.user_id}/'
        os.makedirs(user_path, exist_ok=True)
        
        # Save models
        for name, model in self.models.items():
            joblib.dump(model, f'{user_path}{name}_model.pkl')
        
        # Save scalers
        joblib.dump(self.scalers, f'{user_path}scalers.pkl')
        
        # Save user data and preferences
        self.user_data_history.to_csv(f'{user_path}user_history.csv', index=False)
        joblib.dump(self.preference_weights, f'{user_path}preferences.pkl')
        
        # Save incremental models
        joblib.dump(self.incremental_models, f'{user_path}incremental_models.pkl')
        
        print(f"Personalized models saved for user {self.user_id}")
    
    def load_personalized_models(self, path='personalized_models/'):
        """Load personalized models and user data"""
        user_path = f'{path}user_{self.user_id}/'
        
        if not os.path.exists(user_path):
            print(f"No personalized models found for user {self.user_id}")
            return False
        
        try:
            # Load models
            for model_name in ['body_fat', 'calorie_burn', 'performance']:
                model_path = f'{user_path}{model_name}_model.pkl'
                if os.path.exists(model_path):
                    self.models[model_name] = joblib.load(model_path)
            
            # Load scalers
            scaler_path = f'{user_path}scalers.pkl'
            if os.path.exists(scaler_path):
                self.scalers = joblib.load(scaler_path)
            
            # Load user history
            history_path = f'{user_path}user_history.csv'
            if os.path.exists(history_path):
                self.user_data_history = pd.read_csv(history_path)
                self.user_data_history['date'] = pd.to_datetime(self.user_data_history['date']).dt.date
            
            # Load preferences
            pref_path = f'{user_path}preferences.pkl'
            if os.path.exists(pref_path):
                self.preference_weights = joblib.load(pref_path)
            
            # Load incremental models
            inc_path = f'{user_path}incremental_models.pkl'
            if os.path.exists(inc_path):
                self.incremental_models = joblib.load(inc_path)
            
            print(f"Personalized models loaded for user {self.user_id}")
            return True
            
        except Exception as e:
            print(f"Error loading personalized models for user {self.user_id}: {e}")
            return False

class PersonalizedWorkoutRecommendationEngine:
    def __init__(self, user_model: PersonalizedFitnessModel):
        self.user_model = user_model
        self.base_exercises = {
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
    
    def generate_personalized_workout_plan(self, fitness_goal, workout_duration, available_equipment, fitness_level):
        """Generate workout plan based on user preferences and performance"""
        
        # Get personalized recommendations
        recommendations = self.user_model.get_personalized_recommendations(
            fitness_goal, available_equipment, fitness_level
        )
        
        # Adjust intensity based on recent performance
        intensity_multiplier = recommendations['recommended_intensity']
        
        # Prioritize preferred exercises
        preferred_muscle_groups = recommendations.get('preferred_exercises', [])
        
        # Generate base plan
        weekly_plan = self._generate_adaptive_weekly_plan(
            fitness_goal, preferred_muscle_groups, intensity_multiplier
        )
        
        # Customize each day
        personalized_plan = []
        for day_num, workout_type in enumerate(weekly_plan):
            if workout_type == 'Rest':
                personalized_plan.append({
                    'day': day_num + 1,
                    'type': 'Rest',
                    'exercises': [],
                    'estimated_duration': 0,
                    'estimated_calories': 0,
                    'personalization_notes': self._get_rest_day_suggestions()
                })
            else:
                day_plan = self._create_personalized_day_plan(
                    day_num + 1, workout_type, workout_duration, available_equipment,
                    fitness_level, intensity_multiplier, preferred_muscle_groups
                )
                personalized_plan.append(day_plan)
        
        return {
            'fitness_goal': fitness_goal,
            'weekly_plan': personalized_plan,
            'personalization_notes': recommendations,
            'total_weekly_duration': sum(day['estimated_duration'] for day in personalized_plan),
            'total_weekly_calories': sum(day['estimated_calories'] for day in personalized_plan)
        }
    
    def _generate_adaptive_weekly_plan(self, fitness_goal, preferred_muscle_groups, intensity_multiplier):
        """Generate weekly plan adapted to user preferences"""
        base_plans = {
            'Weight Loss': ['Cardio + Core', 'Upper Body + Cardio', 'Legs + Core', 'Cardio + Arms', 'Full Body', 'Cardio + Core', 'Rest'],
            'Muscle Gain': ['Chest + Triceps', 'Back + Biceps', 'Legs', 'Shoulders + Core', 'Arms', 'Back + Chest', 'Rest'],
            'Endurance': ['Cardio', 'Legs + Core', 'Cardio + Upper Body', 'Cardio', 'Full Body', 'Cardio + Core', 'Rest'],
            'General Fitness': ['Full Body', 'Cardio + Core', 'Upper Body', 'Legs', 'Cardio + Arms', 'Full Body', 'Rest']
        }
        
        plan = base_plans.get(fitness_goal, base_plans['General Fitness']).copy()
        
        # Adjust based on preferred muscle groups
        if preferred_muscle_groups:
            for i, workout in enumerate(plan):
                if '+' in workout and workout != 'Rest':
                    parts = workout.split(' + ')
                    # Replace with preferred muscle groups when possible
                    for j, part in enumerate(parts):
                        if part in ['Upper Body', 'Full Body']:
                            if preferred_muscle_groups:
                                parts[j] = preferred_muscle_groups[0]
                                preferred_muscle_groups = preferred_muscle_groups[1:]  # Use each preference once
                    plan[i] = ' + '.join(parts)
        
        # Adjust recovery based on user's recovery needs
        recovery_multiplier = self.user_model.preference_weights.get('recovery_time', 1.0)
        if recovery_multiplier > 1.5:
            # Add more rest days for users who need more recovery
            if 'Rest' not in plan[:-1]:  # Don't modify the last day
                plan[3] = 'Rest'  # Make middle of week a rest day
        
        return plan
    
    def _create_personalized_day_plan(self, day_num, workout_type, duration, equipment, 
                                    fitness_level, intensity_multiplier, preferred_muscle_groups):
        """Create a personalized daily workout plan"""
        muscle_groups = [mg.strip() for mg in workout_type.split('+')]
        daily_exercises = []
        total_duration = 0
        
        for muscle_group in muscle_groups:
            if muscle_group in self.base_exercises:
                # Select exercises based on preferences
                available_exercises = self.base_exercises[muscle_group]
                
                # Filter by equipment
                if equipment:
                    available_exercises = [ex for ex in available_exercises 
                                         if ex['equipment'] in equipment or ex['equipment'] == 'bodyweight']
                
                # Filter by fitness level
                level_priority = {'beginner': 1, 'intermediate': 2, 'advanced': 3}
                user_level_num = level_priority.get(fitness_level, 1)
                suitable_exercises = [ex for ex in available_exercises 
                                    if level_priority.get(ex['difficulty'], 1) <= user_level_num + 1]
                
                if not suitable_exercises:
                    suitable_exercises = available_exercises
                
                # Prioritize exercises from preferred muscle groups
                if muscle_group in preferred_muscle_groups:
                    num_exercises = min(4, len(suitable_exercises))  # More exercises for preferred groups
                else:
                    num_exercises = min(3, len(suitable_exercises))
                
                selected_exercises = np.random.choice(suitable_exercises, num_exercises, replace=False)
                
                for exercise in selected_exercises:
                    # Adjust sets and reps based on intensity multiplier
                    base_sets, base_reps = self._get_base_sets_reps(muscle_group, fitness_level)
                    
                    adjusted_sets = max(1, int(base_sets * intensity_multiplier))
                    adjusted_reps = max(5, int(base_reps * intensity_multiplier))
                    
                    if muscle_group == 'Cardio':
                        exercise_duration = min(30, int(duration * 0.4 * intensity_multiplier))
                        adjusted_sets, adjusted_reps = 1, 1
                    else:
                        exercise_duration = adjusted_sets * 3
                    
                    daily_exercises.append({
                        'name': exercise['name'],
                        'muscle_group': muscle_group,
                        'sets': adjusted_sets,
                        'reps': adjusted_reps,
                        'duration_minutes': exercise_duration,
                        'equipment': exercise['equipment'],
                        'difficulty': exercise['difficulty'],
                        'personalization_score': 1.2 if muscle_group in preferred_muscle_groups else 1.0
                    })
                    
                    total_duration += exercise_duration
        
        # Ensure workout fits duration
        if total_duration > duration:
            scale_factor = duration / total_duration
            for exercise in daily_exercises:
                exercise['duration_minutes'] = int(exercise['duration_minutes'] * scale_factor)
                exercise['sets'] = max(1, int(exercise['sets'] * scale_factor))
            total_duration = duration
        
        return {
            'day': day_num,
            'type': workout_type,
            'exercises': daily_exercises,
            'estimated_duration': total_duration,
            'estimated_calories': self._estimate_personalized_calories(daily_exercises),
            'personalization_notes': f"Adjusted for {intensity_multiplier:.1f}x intensity preference",
            'expected_performance': self.user_model.predict_workout_performance(
                sum(ex.get('personalization_score', 1.0) for ex in daily_exercises) / len(daily_exercises),
                total_duration, 3, 3  # Default sleep and energy
            ) if daily_exercises else 3
        }
    
    def _get_base_sets_reps(self, muscle_group, fitness_level):
        """Get base sets and reps for muscle group and fitness level"""
        base_map = {
            ('beginner', 'Cardio'): (1, 1),
            ('beginner', 'Core'): (2, 10),
            ('beginner', 'default'): (3, 10),
            ('intermediate', 'Cardio'): (1, 1),
            ('intermediate', 'Core'): (3, 15),
            ('intermediate', 'default'): (3, 12),
            ('advanced', 'Cardio'): (1, 1),
            ('advanced', 'Core'): (4, 20),
            ('advanced', 'default'): (4, 12)
        }
        
        key = (fitness_level, muscle_group)
        if key in base_map:
            return base_map[key]
        else:
            return base_map[(fitness_level, 'default')]
    
    def _estimate_personalized_calories(self, exercises):
        """Estimate calories with personalization factors"""
        total_calories = 0
        met_values = {
            'Chest': 6.0, 'Back': 6.0, 'Legs': 7.0,
            'Shoulders': 5.5, 'Arms': 5.0, 'Core': 4.0, 'Cardio': 8.0
        }
        
        for exercise in exercises:
            base_met = met_values.get(exercise['muscle_group'], 5.0)
            personalization_score = exercise.get('personalization_score', 1.0)
            calories = base_met * 70 * (exercise['duration_minutes'] / 60) * personalization_score
            total_calories += calories
        
        return int(total_calories)
    
    def _get_rest_day_suggestions(self):
        """Get personalized rest day suggestions"""
        recovery_time = self.user_model.preference_weights.get('recovery_time', 1.0)
        
        if recovery_time > 1.5:
            return [
                "Focus on gentle stretching and mobility work",
                "Consider a light walk or easy yoga session",
                "Prioritize sleep and hydration",
                "Light foam rolling for muscle recovery"
            ]
        else:
            return [
                "Active recovery: light cardio or stretching",
                "Prepare for tomorrow's workout",
                "Review your nutrition goals"
            ]


if __name__ == "__main__":
    # Example usage
    print("Personalized Fitness Model initialized!")
    print("This model learns from daily user data and provides personalized recommendations.")

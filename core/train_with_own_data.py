"""
Training the Personalized Fitness Model with Your Own Dataset
This script provides tools and guidelines for using real user data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from personalized_models import PersonalizedFitnessModel, PersonalizedWorkoutRecommendationEngine
from fitness_models import FitnessPredictor, WorkoutRecommendationEngine, CalorieTracker
import json
import os

class RealDataTrainer:
    def __init__(self):
        self.fitness_predictor = FitnessPredictor()
        
    def validate_user_profile_data(self, df):
        """Validate user profile dataset format"""
        required_columns = [
            'user_id', 'age', 'gender', 'height_cm', 'weight_kg', 
            'activity_level', 'fitness_goal'
        ]
        
        optional_columns = [
            'bmi', 'body_fat_percentage', 'bmr', 'tdee',
            'workout_duration_preference', 'target_body_fat_percentage'
        ]
        
        print("📊 VALIDATING USER PROFILE DATA:")
        print("=" * 50)
        
        # Check required columns
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            print(f"❌ Missing required columns: {missing_required}")
            return False
        else:
            print("✅ All required columns present")
        
        # Check data types and ranges
        validation_results = []
        
        # Age validation
        age_valid = df['age'].between(15, 100).all()
        validation_results.append(("Age range (15-100)", age_valid))
        
        # Gender validation
        gender_valid = df['gender'].isin(['Male', 'Female', 'male', 'female', 'M', 'F']).all()
        validation_results.append(("Gender values", gender_valid))
        
        # Height validation (cm)
        height_valid = df['height_cm'].between(100, 250).all()
        validation_results.append(("Height range (100-250 cm)", height_valid))
        
        # Weight validation (kg)
        weight_valid = df['weight_kg'].between(30, 300).all()
        validation_results.append(("Weight range (30-300 kg)", weight_valid))
        
        # Activity level validation
        valid_activity_levels = [
            'Sedentary', 'Lightly Active', 'Moderately Active', 'Very Active', 'Extra Active',
            'sedentary', 'lightly active', 'moderately active', 'very active', 'extra active'
        ]
        activity_valid = df['activity_level'].isin(valid_activity_levels).all()
        validation_results.append(("Activity level values", activity_valid))
        
        # Fitness goal validation
        valid_goals = [
            'Weight Loss', 'Muscle Gain', 'Endurance', 'General Fitness',
            'weight loss', 'muscle gain', 'endurance', 'general fitness'
        ]
        goal_valid = df['fitness_goal'].isin(valid_goals).all()
        validation_results.append(("Fitness goal values", goal_valid))
        
        # Print validation results
        all_valid = True
        for check, result in validation_results:
            status = "✅" if result else "❌"
            print(f"{status} {check}")
            if not result:
                all_valid = False
        
        print(f"\n📈 Dataset size: {len(df)} users")
        print(f"📅 Validation result: {'✅ PASSED' if all_valid else '❌ FAILED'}")
        
        return all_valid
    
    def validate_workout_data(self, df):
        """Validate workout dataset format"""
        required_columns = [
            'user_id', 'date', 'exercise', 'muscle_group', 
            'duration_minutes', 'sets', 'reps'
        ]
        
        optional_columns = [
            'calories_burned', 'weight_used', 'difficulty', 
            'completed', 'performance_rating'
        ]
        
        print("\n💪 VALIDATING WORKOUT DATA:")
        print("=" * 50)
        
        # Check required columns
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            print(f"❌ Missing required columns: {missing_required}")
            return False
        else:
            print("✅ All required columns present")
        
        # Validation checks
        validation_results = []
        
        # Duration validation
        duration_valid = df['duration_minutes'].between(1, 300).all()
        validation_results.append(("Duration range (1-300 min)", duration_valid))
        
        # Sets validation
        sets_valid = df['sets'].between(1, 20).all()
        validation_results.append(("Sets range (1-20)", sets_valid))
        
        # Reps validation
        reps_valid = df['reps'].between(1, 100).all()
        validation_results.append(("Reps range (1-100)", reps_valid))
        
        # Muscle group validation
        valid_muscle_groups = [
            'Chest', 'Back', 'Legs', 'Shoulders', 'Arms', 'Core', 'Cardio',
            'chest', 'back', 'legs', 'shoulders', 'arms', 'core', 'cardio'
        ]
        muscle_valid = df['muscle_group'].isin(valid_muscle_groups).all()
        validation_results.append(("Muscle group values", muscle_valid))
        
        # Date format validation
        try:
            pd.to_datetime(df['date'])
            date_valid = True
        except:
            date_valid = False
        validation_results.append(("Date format", date_valid))
        
        # Print validation results
        all_valid = True
        for check, result in validation_results:
            status = "✅" if result else "❌"
            print(f"{status} {check}")
            if not result:
                all_valid = False
        
        print(f"\n📈 Dataset size: {len(df)} workout records")
        print(f"👥 Unique users: {df['user_id'].nunique()}")
        print(f"📅 Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"📅 Validation result: {'✅ PASSED' if all_valid else '❌ FAILED'}")
        
        return all_valid
    
    def validate_sensor_data(self, df):
        """Validate sensor/activity dataset format"""
        required_columns = [
            'user_id', 'date', 'steps', 'active_minutes'
        ]
        
        optional_columns = [
            'heart_rate_avg', 'distance_meters', 'calories_burned',
            'sleep_hours', 'sleep_quality'
        ]
        
        print("\n📱 VALIDATING SENSOR DATA:")
        print("=" * 50)
        
        # Check required columns
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            print(f"❌ Missing required columns: {missing_required}")
            return False
        else:
            print("✅ All required columns present")
        
        # Validation checks
        validation_results = []
        
        # Steps validation
        steps_valid = df['steps'].between(0, 100000).all()
        validation_results.append(("Steps range (0-100,000)", steps_valid))
        
        # Active minutes validation
        active_valid = df['active_minutes'].between(0, 1440).all()  # Max 24 hours
        validation_results.append(("Active minutes range (0-1440)", active_valid))
        
        # Heart rate validation (if present)
        if 'heart_rate_avg' in df.columns:
            hr_valid = df['heart_rate_avg'].between(40, 220).all()
            validation_results.append(("Heart rate range (40-220 bpm)", hr_valid))
        
        # Print validation results
        all_valid = True
        for check, result in validation_results:
            status = "✅" if result else "❌"
            print(f"{status} {check}")
            if not result:
                all_valid = False
        
        print(f"\n📈 Dataset size: {len(df)} sensor records")
        print(f"👥 Unique users: {df['user_id'].nunique()}")
        print(f"📅 Validation result: {'✅ PASSED' if all_valid else '❌ FAILED'}")
        
        return all_valid
    
    def preprocess_data(self, user_profiles, workout_data=None, sensor_data=None, nutrition_data=None):
        """Preprocess and clean the datasets"""
        print("\n🔧 PREPROCESSING DATA:")
        print("=" * 50)
        
        # Clean user profiles
        user_profiles = user_profiles.copy()
        
        # Standardize gender values
        user_profiles['gender'] = user_profiles['gender'].str.title()
        user_profiles.loc[user_profiles['gender'].isin(['M', 'Male']), 'gender'] = 'Male'
        user_profiles.loc[user_profiles['gender'].isin(['F', 'Female']), 'gender'] = 'Female'
        
        # Standardize activity levels
        activity_mapping = {
            'sedentary': 'Sedentary',
            'lightly active': 'Lightly Active',
            'moderately active': 'Moderately Active',
            'very active': 'Very Active',
            'extra active': 'Extra Active'
        }
        user_profiles['activity_level'] = user_profiles['activity_level'].str.lower().map(
            lambda x: activity_mapping.get(x, x.title())
        )
        
        # Standardize fitness goals
        goal_mapping = {
            'weight loss': 'Weight Loss',
            'muscle gain': 'Muscle Gain',
            'endurance': 'Endurance',
            'general fitness': 'General Fitness'
        }
        user_profiles['fitness_goal'] = user_profiles['fitness_goal'].str.lower().map(
            lambda x: goal_mapping.get(x, x.title())
        )
        
        # Calculate missing fields
        if 'bmi' not in user_profiles.columns:
            user_profiles['bmi'] = user_profiles['weight_kg'] / (user_profiles['height_cm'] / 100) ** 2
            print("✅ Calculated BMI")
        
        # Clean workout data if provided
        if workout_data is not None:
            workout_data = workout_data.copy()
            workout_data['date'] = pd.to_datetime(workout_data['date']).dt.date
            workout_data['muscle_group'] = workout_data['muscle_group'].str.title()
            print("✅ Cleaned workout data")
        
        # Clean sensor data if provided
        if sensor_data is not None:
            sensor_data = sensor_data.copy()
            sensor_data['date'] = pd.to_datetime(sensor_data['date']).dt.date
            print("✅ Cleaned sensor data")
        
        # Clean nutrition data if provided
        if nutrition_data is not None:
            nutrition_data = nutrition_data.copy()
            nutrition_data['date'] = pd.to_datetime(nutrition_data['date']).dt.date
            print("✅ Cleaned nutrition data")
        
        print("\n✅ Preprocessing complete!")
        return user_profiles, workout_data, sensor_data, nutrition_data
    
    def train_base_models_with_real_data(self, user_profiles, workout_data):
        """Train base models with real data"""
        print("\n🤖 TRAINING BASE MODELS WITH REAL DATA:")
        print("=" * 50)
        
        try:
            # Train body fat model if we have body fat data
            if 'body_fat_percentage' in user_profiles.columns:
                print("Training body fat prediction model...")
                self.fitness_predictor.train_body_fat_model(user_profiles)
                print("✅ Body fat model trained")
            else:
                print("⚠️  No body fat data found, skipping body fat model")
            
            # Train calorie burn model
            if workout_data is not None and 'calories_burned' in workout_data.columns:
                print("Training calorie burn prediction model...")
                # Merge workout data with user profiles
                merged_data = workout_data.merge(user_profiles, on='user_id')
                self.fitness_predictor.train_calorie_burn_model(merged_data, user_profiles)
                print("✅ Calorie burn model trained")
            else:
                print("⚠️  No calorie burn data found, skipping calorie burn model")
            
            # Save models
            self.fitness_predictor.save_models('models_real_data/')
            print("✅ Models saved to models_real_data/")
            
            return True
            
        except Exception as e:
            print(f"❌ Error training models: {str(e)}")
            return False
    
    def create_personalized_models_for_users(self, user_profiles, workout_data=None, 
                                           sensor_data=None, nutrition_data=None,
                                           performance_data=None):
        """Create personalized models for multiple users"""
        print("\n👥 CREATING PERSONALIZED MODELS:")
        print("=" * 50)
        
        user_ids = user_profiles['user_id'].unique()
        created_models = []
        
        for user_id in user_ids:
            print(f"\nProcessing user: {user_id}")
            
            try:
                # Create personalized model for user
                personal_model = PersonalizedFitnessModel(user_id)
                
                # Get user's data
                user_profile = user_profiles[user_profiles['user_id'] == user_id].iloc[0].to_dict()
                
                user_workouts = []
                if workout_data is not None:
                    user_workout_data = workout_data[workout_data['user_id'] == user_id]
                    for _, workout in user_workout_data.iterrows():
                        user_workouts.append(workout.to_dict())
                
                user_sensor = {}
                if sensor_data is not None:
                    user_sensor_data = sensor_data[sensor_data['user_id'] == user_id]
                    if not user_sensor_data.empty:
                        # Use average values or most recent
                        user_sensor = {
                            'steps': int(user_sensor_data['steps'].mean()),
                            'avg_heart_rate': int(user_sensor_data.get('heart_rate_avg', 80).mean()),
                            'active_minutes': int(user_sensor_data['active_minutes'].mean())
                        }
                
                user_nutrition = {}
                if nutrition_data is not None:
                    user_nutrition_data = nutrition_data[nutrition_data['user_id'] == user_id]
                    if not user_nutrition_data.empty:
                        user_nutrition = {
                            'calories_consumed': int(user_nutrition_data.get('calories_consumed', 2000).mean()),
                            'protein_g': int(user_nutrition_data.get('protein_g', 150).mean())
                        }
                
                # Performance feedback (if available)
                feedback = {}
                if performance_data is not None:
                    user_perf_data = performance_data[performance_data['user_id'] == user_id]
                    if not user_perf_data.empty:
                        feedback = {
                            'rating': int(user_perf_data.get('performance_rating', 3).mean()),
                            'energy_level': int(user_perf_data.get('energy_level', 3).mean()),
                            'soreness': int(user_perf_data.get('muscle_soreness', 3).mean()),
                            'sleep_quality': int(user_perf_data.get('sleep_quality', 3).mean())
                        }
                
                # Add daily data to personalized model
                if user_workouts or user_sensor or user_nutrition:
                    personal_model.add_daily_data(
                        user_profile, user_workouts, user_sensor, user_nutrition, feedback
                    )
                    
                    # Save the personalized model
                    personal_model.save_personalized_models()
                    created_models.append(user_id)
                    print(f"✅ Created personalized model for {user_id}")
                else:
                    print(f"⚠️  Insufficient data for {user_id}")
                    
            except Exception as e:
                print(f"❌ Error creating model for {user_id}: {str(e)}")
        
        print(f"\n✅ Created {len(created_models)} personalized models")
        return created_models

def create_sample_datasets():
    """Create sample datasets showing the required format"""
    print("📝 CREATING SAMPLE DATASET TEMPLATES:")
    print("=" * 50)
    
    # Sample user profiles
    user_profiles = pd.DataFrame({
        'user_id': ['user_001', 'user_002', 'user_003'],
        'age': [25, 30, 35],
        'gender': ['Male', 'Female', 'Male'],
        'height_cm': [175, 165, 180],
        'weight_kg': [70, 60, 85],
        'activity_level': ['Moderately Active', 'Very Active', 'Lightly Active'],
        'fitness_goal': ['Weight Loss', 'Endurance', 'Muscle Gain'],
        'body_fat_percentage': [15.5, 22.0, 18.0],  # Optional
        'workout_duration_preference': [60, 45, 90]  # Optional
    })
    
    # Sample workout data
    workout_data = pd.DataFrame({
        'user_id': ['user_001', 'user_001', 'user_002', 'user_002', 'user_003'],
        'date': ['2024-01-01', '2024-01-02', '2024-01-01', '2024-01-02', '2024-01-01'],
        'exercise': ['Push-ups', 'Running', 'Squats', 'Cycling', 'Bench Press'],
        'muscle_group': ['Chest', 'Cardio', 'Legs', 'Cardio', 'Chest'],
        'duration_minutes': [20, 30, 15, 45, 25],
        'sets': [3, 1, 4, 1, 4],
        'reps': [12, 1, 15, 1, 10],
        'calories_burned': [150, 300, 120, 400, 200],  # Optional
        'performance_rating': [4, 3, 5, 4, 3]  # Optional (1-5 scale)
    })
    
    # Sample sensor data
    sensor_data = pd.DataFrame({
        'user_id': ['user_001', 'user_002', 'user_003'],
        'date': ['2024-01-01', '2024-01-01', '2024-01-01'],
        'steps': [8500, 12000, 6000],
        'active_minutes': [65, 90, 45],
        'heart_rate_avg': [75, 85, 70],  # Optional
        'sleep_hours': [7.5, 8.0, 6.5],  # Optional
        'sleep_quality': [4, 5, 3]  # Optional (1-5 scale)
    })
    
    # Sample nutrition data
    nutrition_data = pd.DataFrame({
        'user_id': ['user_001', 'user_002', 'user_003'],
        'date': ['2024-01-01', '2024-01-01', '2024-01-01'],
        'calories_consumed': [2000, 1800, 2500],
        'protein_g': [150, 120, 180],  # Optional
        'carbs_g': [200, 180, 250],  # Optional
        'fat_g': [70, 60, 90]  # Optional
    })
    
    # Save sample datasets
    os.makedirs('sample_datasets', exist_ok=True)
    user_profiles.to_csv('sample_datasets/user_profiles.csv', index=False)
    workout_data.to_csv('sample_datasets/workout_data.csv', index=False)
    sensor_data.to_csv('sample_datasets/sensor_data.csv', index=False)
    nutrition_data.to_csv('sample_datasets/nutrition_data.csv', index=False)
    
    print("✅ Sample datasets created in 'sample_datasets/' folder")
    print("\nDataset files created:")
    print("  📊 user_profiles.csv - User demographic and fitness data")
    print("  💪 workout_data.csv - Exercise and workout records")
    print("  📱 sensor_data.csv - Activity tracker and sensor data")
    print("  🍎 nutrition_data.csv - Nutrition and calorie intake data")

def train_with_your_data():
    """Main function to train with your own data"""
    print("🎯 TRAINING WITH YOUR OWN DATA")
    print("=" * 60)
    
    trainer = RealDataTrainer()
    
    print("\n📋 STEP 1: PREPARE YOUR DATA")
    print("Your datasets should be CSV files with the following structure:")
    
    print("\n1. USER PROFILES (Required):")
    print("   - user_id: Unique identifier for each user")
    print("   - age: Age in years (15-100)")
    print("   - gender: 'Male' or 'Female'")
    print("   - height_cm: Height in centimeters (100-250)")
    print("   - weight_kg: Weight in kilograms (30-300)")
    print("   - activity_level: 'Sedentary', 'Lightly Active', etc.")
    print("   - fitness_goal: 'Weight Loss', 'Muscle Gain', etc.")
    print("   - body_fat_percentage: Body fat % (optional)")
    
    print("\n2. WORKOUT DATA (Optional but recommended):")
    print("   - user_id: Links to user profile")
    print("   - date: Workout date (YYYY-MM-DD)")
    print("   - exercise: Exercise name")
    print("   - muscle_group: 'Chest', 'Back', 'Legs', etc.")
    print("   - duration_minutes: Exercise duration")
    print("   - sets: Number of sets")
    print("   - reps: Repetitions per set")
    print("   - calories_burned: Calories burned (optional)")
    
    print("\n3. SENSOR DATA (Optional):")
    print("   - user_id: Links to user profile")
    print("   - date: Date of measurement")
    print("   - steps: Daily step count")
    print("   - active_minutes: Minutes of activity")
    print("   - heart_rate_avg: Average heart rate (optional)")
    
    print("\n📝 Want to see sample data format?")
    response = input("Create sample datasets? (y/n): ").lower().strip()
    if response == 'y':
        create_sample_datasets()
        print("\n💡 Edit the sample files with your data, then run this script again!")
        return
    
    print("\n📂 STEP 2: LOAD YOUR DATA")
    
    # Load user profiles
    user_profile_path = input("Enter path to user profiles CSV (or press Enter to skip): ").strip()
    if not user_profile_path:
        print("❌ User profiles are required. Creating sample datasets instead...")
        create_sample_datasets()
        return
    
    try:
        user_profiles = pd.read_csv(user_profile_path)
        print(f"✅ Loaded {len(user_profiles)} user profiles")
    except Exception as e:
        print(f"❌ Error loading user profiles: {e}")
        return
    
    # Validate user profiles
    if not trainer.validate_user_profile_data(user_profiles):
        print("❌ User profile validation failed. Please fix the data and try again.")
        return
    
    # Load workout data (optional)
    workout_data = None
    workout_path = input("\nEnter path to workout data CSV (or press Enter to skip): ").strip()
    if workout_path:
        try:
            workout_data = pd.read_csv(workout_path)
            if trainer.validate_workout_data(workout_data):
                print(f"✅ Loaded {len(workout_data)} workout records")
            else:
                print("❌ Workout data validation failed")
                workout_data = None
        except Exception as e:
            print(f"❌ Error loading workout data: {e}")
    
    # Load sensor data (optional)
    sensor_data = None
    sensor_path = input("\nEnter path to sensor data CSV (or press Enter to skip): ").strip()
    if sensor_path:
        try:
            sensor_data = pd.read_csv(sensor_path)
            if trainer.validate_sensor_data(sensor_data):
                print(f"✅ Loaded {len(sensor_data)} sensor records")
            else:
                print("❌ Sensor data validation failed")
                sensor_data = None
        except Exception as e:
            print(f"❌ Error loading sensor data: {e}")
    
    # Load nutrition data (optional)
    nutrition_data = None
    nutrition_path = input("\nEnter path to nutrition data CSV (or press Enter to skip): ").strip()
    if nutrition_path:
        try:
            nutrition_data = pd.read_csv(nutrition_path)
            print(f"✅ Loaded {len(nutrition_data)} nutrition records")
        except Exception as e:
            print(f"❌ Error loading nutrition data: {e}")
    
    print("\n🔧 STEP 3: PREPROCESSING DATA")
    user_profiles, workout_data, sensor_data, nutrition_data = trainer.preprocess_data(
        user_profiles, workout_data, sensor_data, nutrition_data
    )
    
    print("\n🤖 STEP 4: TRAINING MODELS")
    
    # Train base models
    if workout_data is not None:
        success = trainer.train_base_models_with_real_data(user_profiles, workout_data)
        if success:
            print("✅ Base models trained successfully")
        else:
            print("⚠️  Base model training failed, continuing with personalized models")
    
    # Create personalized models
    print("\nCreating personalized models for users...")
    created_models = trainer.create_personalized_models_for_users(
        user_profiles, workout_data, sensor_data, nutrition_data
    )
    
    print(f"\n🎉 TRAINING COMPLETE!")
    print(f"✅ Created personalized models for {len(created_models)} users")
    print(f"📁 Models saved in: personalized_models/")
    
    if created_models:
        print(f"\n💡 To test a personalized model, run:")
        print(f"python -c \"from personalized_models import PersonalizedFitnessModel; model = PersonalizedFitnessModel('{created_models[0]}'); model.load_personalized_models(); print('Model loaded successfully!')\"")

if __name__ == "__main__":
    train_with_your_data()

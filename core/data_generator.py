"""
Data Generator for Fitness Tracking System
Generates simulated data for training ML models
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class FitnessDataGenerator:
    def __init__(self, num_samples=10000):
        self.num_samples = num_samples
        np.random.seed(42)
        random.seed(42)
        
    def generate_user_profiles(self):
        """Generate synthetic user profile data"""
        data = {
            'user_id': range(1, self.num_samples + 1),
            'age': np.random.randint(18, 65, self.num_samples),
            'gender': np.random.choice(['Male', 'Female'], self.num_samples, p=[0.6, 0.4]),
            'height_cm': np.random.normal(170, 15, self.num_samples),
            'weight_kg': np.random.normal(70, 20, self.num_samples),
            'activity_level': np.random.choice(['Sedentary', 'Lightly Active', 'Moderately Active', 'Very Active', 'Extra Active'], 
                                              self.num_samples, p=[0.2, 0.3, 0.25, 0.15, 0.1]),
            'fitness_goal': np.random.choice(['Weight Loss', 'Muscle Gain', 'Endurance', 'General Fitness'], 
                                            self.num_samples, p=[0.35, 0.25, 0.2, 0.2]),
            'workout_duration_preference': np.random.randint(30, 120, self.num_samples),
            'target_body_fat_percentage': np.random.uniform(8, 25, self.num_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Calculate BMI
        df['bmi'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)
        
        # Calculate body fat percentage (using different formulas for male/female)
        df['body_fat_percentage'] = df.apply(self._calculate_body_fat, axis=1)
        
        # Calculate BMR (Basal Metabolic Rate)
        df['bmr'] = df.apply(self._calculate_bmr, axis=1)
        
        # Calculate TDEE (Total Daily Energy Expenditure)
        df['tdee'] = df.apply(self._calculate_tdee, axis=1)
        
        # Add noise to make it more realistic
        df['weight_kg'] = df['weight_kg'].clip(40, 150)
        df['height_cm'] = df['height_cm'].clip(140, 210)
        
        return df
    
    def _calculate_body_fat(self, row):
        """Calculate body fat percentage using Navy method approximation"""
        if row['gender'] == 'Male':
            # Simplified formula for males
            return (1.20 * row['bmi']) + (0.23 * row['age']) - 16.2 + np.random.normal(0, 2)
        else:
            # Simplified formula for females
            return (1.20 * row['bmi']) + (0.23 * row['age']) - 5.4 + np.random.normal(0, 2)
    
    def _calculate_bmr(self, row):
        """Calculate BMR using Mifflin-St Jeor equation"""
        if row['gender'] == 'Male':
            return (10 * row['weight_kg']) + (6.25 * row['height_cm']) - (5 * row['age']) + 5
        else:
            return (10 * row['weight_kg']) + (6.25 * row['height_cm']) - (5 * row['age']) - 161
    
    def _calculate_tdee(self, row):
        """Calculate TDEE based on activity level"""
        activity_multipliers = {
            'Sedentary': 1.2,
            'Lightly Active': 1.375,
            'Moderately Active': 1.55,
            'Very Active': 1.725,
            'Extra Active': 1.9
        }
        return row['bmr'] * activity_multipliers[row['activity_level']]
    
    def generate_workout_data(self, user_profiles):
        """Generate synthetic workout data"""
        workout_types = {
            'Chest': ['Bench Press', 'Push-ups', 'Dumbbell Flyes', 'Cable Crossover'],
            'Back': ['Pull-ups', 'Lat Pulldown', 'Barbell Row', 'Deadlift'],
            'Legs': ['Squats', 'Leg Press', 'Lunges', 'Leg Curls'],
            'Shoulders': ['Shoulder Press', 'Lateral Raises', 'Front Raises', 'Shrugs'],
            'Arms': ['Bicep Curls', 'Tricep Dips', 'Hammer Curls', 'Tricep Extensions'],
            'Core': ['Planks', 'Crunches', 'Russian Twists', 'Leg Raises'],
            'Cardio': ['Running', 'Cycling', 'Swimming', 'Jump Rope']
        }
        
        workout_data = []
        
        for _, user in user_profiles.iterrows():
            # Generate 30 days of workout data for each user
            for day in range(30):
                workout_date = datetime.now() - timedelta(days=30-day)
                
                # Select muscle groups based on fitness goal
                if user['fitness_goal'] == 'Weight Loss':
                    muscle_groups = random.sample(['Cardio', 'Core'] + random.sample(['Chest', 'Back', 'Legs'], 1), 2)
                elif user['fitness_goal'] == 'Muscle Gain':
                    muscle_groups = random.sample(['Chest', 'Back', 'Legs', 'Shoulders', 'Arms'], 2)
                elif user['fitness_goal'] == 'Endurance':
                    muscle_groups = ['Cardio'] + random.sample(['Core', 'Legs'], 1)
                else:
                    muscle_groups = random.sample(list(workout_types.keys()), 2)
                
                for muscle_group in muscle_groups:
                    exercises = random.sample(workout_types[muscle_group], min(3, len(workout_types[muscle_group])))
                    
                    for exercise in exercises:
                        workout_data.append({
                            'user_id': user['user_id'],
                            'date': workout_date,
                            'muscle_group': muscle_group,
                            'exercise': exercise,
                            'sets': random.randint(3, 5),
                            'reps': random.randint(8, 15) if muscle_group != 'Cardio' else 1,
                            'duration_minutes': random.randint(5, 20) if muscle_group == 'Cardio' else random.randint(2, 5),
                            'calories_burned': self._calculate_calories_burned(user, muscle_group, random.randint(10, 30))
                        })
        
        return pd.DataFrame(workout_data)
    
    def _calculate_calories_burned(self, user, muscle_group, duration):
        """Calculate calories burned based on activity and user profile"""
        # MET values for different activities
        met_values = {
            'Chest': 6.0,
            'Back': 6.0,
            'Legs': 7.0,
            'Shoulders': 5.5,
            'Arms': 5.0,
            'Core': 4.0,
            'Cardio': 8.0
        }
        
        met = met_values.get(muscle_group, 5.0)
        # Calories = MET * weight in kg * time in hours
        calories = met * user['weight_kg'] * (duration / 60)
        
        # Add some random variation
        return calories * np.random.uniform(0.9, 1.1)
    
    def generate_sensor_data(self, user_profiles):
        """Generate synthetic sensor data (steps, heart rate, etc.)"""
        sensor_data = []
        
        for _, user in user_profiles.iterrows():
            for day in range(30):
                date = datetime.now() - timedelta(days=30-day)
                
                # Generate hourly sensor data
                for hour in range(24):
                    # Simulate activity patterns (higher during day)
                    if 6 <= hour <= 22:
                        activity_multiplier = 1.5
                    else:
                        activity_multiplier = 0.3
                    
                    base_steps = 100 if 6 <= hour <= 22 else 10
                    
                    sensor_data.append({
                        'user_id': user['user_id'],
                        'timestamp': date + timedelta(hours=hour),
                        'steps': int(base_steps * activity_multiplier * np.random.uniform(0.5, 2)),
                        'heart_rate': int(70 + (20 * activity_multiplier * np.random.uniform(0.5, 1.5))),
                        'distance_meters': base_steps * activity_multiplier * 0.7 * np.random.uniform(0.8, 1.2),
                        'active_minutes': int(60 * activity_multiplier * np.random.uniform(0.1, 0.5))
                    })
        
        return pd.DataFrame(sensor_data)
    
    def generate_nutrition_data(self, user_profiles):
        """Generate synthetic nutrition data"""
        nutrition_data = []
        
        for _, user in user_profiles.iterrows():
            for day in range(30):
                date = datetime.now() - timedelta(days=30-day)
                
                # Calculate target calories based on goal
                if user['fitness_goal'] == 'Weight Loss':
                    target_calories = user['tdee'] - 500  # Deficit
                elif user['fitness_goal'] == 'Muscle Gain':
                    target_calories = user['tdee'] + 300  # Surplus
                else:
                    target_calories = user['tdee']
                
                # Add some variation
                actual_calories = target_calories * np.random.uniform(0.8, 1.2)
                
                nutrition_data.append({
                    'user_id': user['user_id'],
                    'date': date,
                    'calories_consumed': actual_calories,
                    'protein_g': actual_calories * 0.3 / 4,  # 30% from protein
                    'carbs_g': actual_calories * 0.4 / 4,    # 40% from carbs
                    'fat_g': actual_calories * 0.3 / 9,      # 30% from fat
                    'water_ml': 2000 + np.random.randint(-500, 1000)
                })
        
        return pd.DataFrame(nutrition_data)
    
    def generate_all_data(self):
        """Generate all synthetic data"""
        print("Generating user profiles...")
        user_profiles = self.generate_user_profiles()
        
        print("Generating workout data...")
        workout_data = self.generate_workout_data(user_profiles)
        
        print("Generating sensor data...")
        sensor_data = self.generate_sensor_data(user_profiles)
        
        print("Generating nutrition data...")
        nutrition_data = self.generate_nutrition_data(user_profiles)
        
        return {
            'user_profiles': user_profiles,
            'workout_data': workout_data,
            'sensor_data': sensor_data,
            'nutrition_data': nutrition_data
        }
    
    def save_data(self, data_dict, path='data/'):
        """Save generated data to CSV files"""
        import os
        os.makedirs(path, exist_ok=True)
        
        for name, df in data_dict.items():
            df.to_csv(f'{path}{name}.csv', index=False)
            print(f"Saved {name}.csv with {len(df)} records")

if __name__ == "__main__":
    generator = FitnessDataGenerator(num_samples=1000)
    data = generator.generate_all_data()
    generator.save_data(data)
    print("\nData generation complete!")

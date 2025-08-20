"""
Command Line Interface for Fitness Tracking System
Allows testing and interaction without Streamlit
"""

import argparse
import json
from datetime import datetime
from fitness_models import FitnessPredictor, WorkoutRecommendationEngine, CalorieTracker
from data_generator import FitnessDataGenerator

class FitnessCLI:
    def __init__(self):
        self.fitness_predictor = FitnessPredictor()
        self.workout_engine = WorkoutRecommendationEngine()
        self.calorie_tracker = CalorieTracker()
        self.data_generator = FitnessDataGenerator()
    
    def generate_data(self, num_samples=1000):
        """Generate synthetic training data"""
        print(f"Generating {num_samples} samples of training data...")
        data = self.data_generator.generate_all_data()
        self.data_generator.save_data(data)
        print("Data generation complete!")
        return data
    
    def train_models(self):
        """Train all ML models"""
        print("Training ML models...")
        
        # Check if data exists, generate if not
        try:
            import pandas as pd
            user_profiles = pd.read_csv('data/user_profiles.csv')
            workout_data = pd.read_csv('data/workout_data.csv')
        except FileNotFoundError:
            print("Training data not found. Generating new data...")
            data = self.generate_data()
            user_profiles = data['user_profiles']
            workout_data = data['workout_data']
        
        # Train models
        self.fitness_predictor.train_body_fat_model(user_profiles)
        self.fitness_predictor.train_calorie_burn_model(workout_data, user_profiles)
        
        # Save models
        self.fitness_predictor.save_models()
        print("Model training complete!")
    
    def load_models(self):
        """Load pre-trained models"""
        try:
            self.fitness_predictor.load_models()
            print("Models loaded successfully!")
            return True
        except Exception as e:
            print(f"Could not load models: {e}")
            return False
    
    def calculate_user_metrics(self, age, gender, height_cm, weight_kg, activity_level):
        """Calculate basic user metrics"""
        print("\n=== USER METRICS ===")
        
        # Basic calculations
        bmi = self.fitness_predictor.calculate_bmi(height_cm, weight_kg)
        bmr = self.fitness_predictor.calculate_bmr(age, gender, height_cm, weight_kg)
        tdee = self.fitness_predictor.calculate_tdee(bmr, activity_level)
        
        print(f"BMI: {bmi:.1f}")
        print(f"BMR: {bmr:.0f} cal/day")
        print(f"TDEE: {tdee:.0f} cal/day")
        
        # ML predictions if models are available
        try:
            body_fat = self.fitness_predictor.predict_body_fat(
                age, gender, height_cm, weight_kg, activity_level
            )
            print(f"Predicted Body Fat: {body_fat:.1f}%")
        except Exception as e:
            print(f"Could not predict body fat: {e}")
            body_fat = None
        
        return {
            'bmi': bmi,
            'bmr': bmr,
            'tdee': tdee,
            'body_fat': body_fat
        }
    
    def generate_workout_plan(self, fitness_goal, workout_duration, available_equipment=None, fitness_level='beginner'):
        """Generate and display workout plan"""
        print(f"\n=== WORKOUT PLAN ({fitness_goal.upper()}) ===")
        
        if available_equipment is None:
            available_equipment = ['bodyweight', 'dumbbells']
        
        plan = self.workout_engine.generate_workout_plan(
            fitness_goal, workout_duration, available_equipment, fitness_level
        )
        
        print(f"Total Weekly Duration: {plan['total_weekly_duration']} minutes")
        print(f"Estimated Weekly Calories: {plan['total_weekly_calories']} calories")
        print()
        
        for day_plan in plan['weekly_plan']:
            day_num = day_plan['day']
            workout_type = day_plan['type']
            duration = day_plan['estimated_duration']
            calories = day_plan['estimated_calories']
            
            print(f"Day {day_num}: {workout_type}")
            
            if workout_type == 'Rest':
                print("  Rest day - no exercises")
            else:
                print(f"  Duration: {duration} min, Calories: ~{calories}")
                for exercise in day_plan['exercises']:
                    if exercise['muscle_group'] == 'Cardio':
                        print(f"  • {exercise['name']} - {exercise['duration_minutes']} minutes")
                    else:
                        print(f"  • {exercise['name']} - {exercise['sets']} sets x {exercise['reps']} reps")
            print()
        
        return plan
    
    def set_calorie_goals(self, tdee, fitness_goal, target_body_fat=15, current_body_fat=20):
        """Calculate and display calorie goals"""
        print("\n=== CALORIE GOALS ===")
        
        goals = self.calorie_tracker.set_daily_calorie_goals(
            tdee, fitness_goal, target_body_fat, current_body_fat
        )
        
        print(f"Daily Calorie Intake Goal: {goals['calorie_intake_goal']} calories")
        print(f"Daily Calorie Burn Goal: {goals['calorie_burn_goal']} calories")
        print(f"Net Daily Calories: {goals['net_calorie_goal']} calories")
        print()
        print("Weekly Goals:")
        print(f"  Total Intake: {goals['weekly_goals']['total_intake']} calories")
        print(f"  Total Burn: {goals['weekly_goals']['total_burn']} calories")
        print(f"  Net Calories: {goals['weekly_goals']['net_calories']} calories")
        
        return goals
    
    def predict_calorie_burn(self, age, gender, weight_kg, height_cm, muscle_group, duration_minutes, sets=3, reps=10):
        """Predict calories burned for a specific exercise"""
        try:
            calories = self.fitness_predictor.predict_calorie_burn(
                age, gender, weight_kg, height_cm, muscle_group, duration_minutes, sets, reps
            )
            print(f"\nPredicted calorie burn: {calories:.0f} calories")
            print(f"Exercise: {muscle_group} for {duration_minutes} minutes ({sets} sets x {reps} reps)")
            return calories
        except Exception as e:
            print(f"Could not predict calorie burn: {e}")
            return None
    
    def simulate_sensor_data(self, steps=8000, heart_rate_avg=80, duration_minutes=60, weight_kg=70, age=25, gender='Male'):
        """Simulate calorie calculation from sensor data"""
        print(f"\n=== SENSOR DATA SIMULATION ===")
        print(f"Steps: {steps}")
        print(f"Average Heart Rate: {heart_rate_avg} bpm")
        print(f"Active Duration: {duration_minutes} minutes")
        
        calories = self.calorie_tracker.calculate_calories_from_sensors(
            steps, heart_rate_avg, duration_minutes, weight_kg, age, gender
        )
        
        print(f"Estimated Calories Burned: {calories} calories")
        return calories
    
    def interactive_mode(self):
        """Run interactive mode for user input"""
        print("🏋️ Welcome to AI Fitness Tracker CLI!")
        print("Enter your information to get personalized recommendations.\n")
        
        # Get user input
        try:
            age = int(input("Age: "))
            gender = input("Gender (Male/Female): ").strip()
            height_cm = float(input("Height (cm): "))
            weight_kg = float(input("Weight (kg): "))
            
            print("\nActivity Levels:")
            print("1. Sedentary")
            print("2. Lightly Active")
            print("3. Moderately Active")
            print("4. Very Active")
            print("5. Extra Active")
            activity_choice = int(input("Choose activity level (1-5): "))
            activity_levels = ["Sedentary", "Lightly Active", "Moderately Active", "Very Active", "Extra Active"]
            activity_level = activity_levels[activity_choice - 1]
            
            print("\nFitness Goals:")
            print("1. Weight Loss")
            print("2. Muscle Gain")
            print("3. Endurance")
            print("4. General Fitness")
            goal_choice = int(input("Choose fitness goal (1-4): "))
            goals = ["Weight Loss", "Muscle Gain", "Endurance", "General Fitness"]
            fitness_goal = goals[goal_choice - 1]
            
            workout_duration = int(input("Preferred workout duration (minutes): "))
            target_body_fat = float(input("Target body fat percentage: "))
            
        except (ValueError, IndexError):
            print("Invalid input. Please try again.")
            return
        
        # Calculate metrics
        metrics = self.calculate_user_metrics(age, gender, height_cm, weight_kg, activity_level)
        
        # Generate workout plan
        self.generate_workout_plan(fitness_goal, workout_duration)
        
        # Set calorie goals
        self.set_calorie_goals(
            metrics['tdee'], fitness_goal, target_body_fat, 
            metrics['body_fat'] or 20
        )
        
        # Simulate sensor data
        print("\nSimulating daily activity...")
        self.simulate_sensor_data(weight_kg=weight_kg, age=age, gender=gender)
        
        print("\n✅ Analysis complete! Check the results above.")

def main():
    parser = argparse.ArgumentParser(description='AI Fitness Tracker CLI')
    parser.add_argument('--generate-data', action='store_true', help='Generate training data')
    parser.add_argument('--train-models', action='store_true', help='Train ML models')
    parser.add_argument('--interactive', action='store_true', help='Run interactive mode')
    parser.add_argument('--load-models', action='store_true', help='Load existing models')
    
    # User parameters
    parser.add_argument('--age', type=int, help='User age')
    parser.add_argument('--gender', type=str, choices=['Male', 'Female'], help='User gender')
    parser.add_argument('--height', type=float, help='User height in cm')
    parser.add_argument('--weight', type=float, help='User weight in kg')
    parser.add_argument('--activity', type=str, 
                       choices=['Sedentary', 'Lightly Active', 'Moderately Active', 'Very Active', 'Extra Active'],
                       help='Activity level')
    parser.add_argument('--goal', type=str,
                       choices=['Weight Loss', 'Muscle Gain', 'Endurance', 'General Fitness'],
                       help='Fitness goal')
    parser.add_argument('--duration', type=int, default=60, help='Workout duration in minutes')
    
    args = parser.parse_args()
    
    cli = FitnessCLI()
    
    if args.generate_data:
        cli.generate_data()
        return
    
    if args.train_models:
        cli.train_models()
        return
    
    if args.load_models:
        cli.load_models()
    
    if args.interactive:
        cli.interactive_mode()
        return
    
    # If user provided specific parameters
    if all([args.age, args.gender, args.height, args.weight, args.activity, args.goal]):
        cli.load_models()
        
        metrics = cli.calculate_user_metrics(
            args.age, args.gender, args.height, args.weight, args.activity
        )
        
        cli.generate_workout_plan(args.goal, args.duration)
        
        cli.set_calorie_goals(
            metrics['tdee'], args.goal, 15, metrics['body_fat'] or 20
        )
        
        cli.simulate_sensor_data(weight_kg=args.weight, age=args.age, gender=args.gender)
    else:
        # Show usage
        parser.print_help()
        print("\nExamples:")
        print("python fitness_cli.py --generate-data")
        print("python fitness_cli.py --train-models")
        print("python fitness_cli.py --interactive")
        print("python fitness_cli.py --age 25 --gender Male --height 175 --weight 70 --activity 'Moderately Active' --goal 'Weight Loss'")

if __name__ == "__main__":
    main()

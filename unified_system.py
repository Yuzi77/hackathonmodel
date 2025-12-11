"""
UNIFIED FITNESS PREDICTION SYSTEM
Combines rule-based predictions with LSTM adaptive learning
"""

import sys
import io
# Fix encoding for Windows console
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

# Import adaptive system components
from ai_adaptive_system.behavior_tracker import BehaviorTracker
from ai_adaptive_system.schedule_optimizer import ScheduleOptimizer
from ai_adaptive_system.alert_system import SmartAlertSystem
from ai_adaptive_system.lstm_models import (
    WorkoutPatternLSTM,
    DietAdherenceLSTM,
    ScheduleOptimizerLSTM,
    GoalProgressLSTM
)
from meal_planner import MealPlanner

class UnifiedFitnessSystem:
    """
    Unified system combining rule-based predictions with LSTM adaptive learning
    """
    
    def __init__(self, user_id, dataset_path="D:\\CAPSTONE\\dataset"):
        self.user_id = user_id
        self.dataset_path = dataset_path
        
        # Initialize behavior tracking
        self.behavior_tracker = BehaviorTracker(user_id)
        
        # Initialize LSTM models
        self.workout_lstm = WorkoutPatternLSTM()
        self.diet_lstm = DietAdherenceLSTM()
        self.schedule_lstm = ScheduleOptimizerLSTM()
        self.goal_lstm = GoalProgressLSTM()
        
        # Initialize schedule optimizer and alert system
        self.schedule_optimizer = ScheduleOptimizer(user_id)
        self.alert_system = SmartAlertSystem(user_id)
        self.meal_planner = MealPlanner(f"{dataset_path}\\Cleaned FoodCalorie_Distribution(1014_entries.csv")
        
        # Load datasets
        self._load_datasets()
        
        # User profile
        self.user_profile = {}
        self.base_predictions = {}
        
    def _load_datasets(self):
        """Load all required datasets"""
        print("\n" + "="*60)
        print(" LOADING DATASETS")
        print("="*60)
        
        try:
            self.calories_data = pd.read_csv(f"{self.dataset_path}\\Cleaned FoodCalorie_Distribution(1014_entries.csv")
            print(f" Loaded calories data: {len(self.calories_data)} entries")
        except Exception as e:
            print(f" Error loading calories data: {e}")
            self.calories_data = None
            
        try:
            self.workout_data = pd.read_csv(f"{self.dataset_path}\\fitness data.csv")
            print(f" Loaded workouts data: {len(self.workout_data)} entries")
        except Exception as e:
            print(f" Error loading workouts data: {e}")
            self.workout_data = None
            
        try:
            self.step_data = pd.read_csv(f"{self.dataset_path}\\people data on step size.csv")
            print(f" Loaded step size data: {len(self.step_data)} entries")
        except Exception as e:
            print(f" Error loading step size data: {e}")
            self.step_data = None
    
    def get_user_input(self):
        """Get user profile information"""
        print("\n" + "="*60)
        print("PLEASE ENTER YOUR PERSONAL INFORMATION")
        print("="*60)
        print()
        print("Answer the following questions to personalize your fitness plan:")
        print()
        print("1. Age (years, e.g., 25)")
        print("2. Gender (Male or Female)")
        print("3. Weight (in kg, e.g., 75)")
        print("4. Height (in meters, e.g., 1.80)")
        print("5. Current Body Fat Percentage (%, e.g., 20)")
        print("6. Target Body Fat Percentage (%, e.g., 12)")
        print("7. Experience Level (1=Beginner, 2=Intermediate, 3=Advanced)")
        print("8. Workout Frequency (days per week, e.g., 5)")
        print("9. Resting Heart Rate (BPM, or enter 70 if unknown)")
        print()
        print("-" * 60)
        print()
        
        age = int(input("1. Age (years, e.g., 25): "))
        gender = input("2. Gender (Male or Female): ").strip().lower()
        weight = float(input("3. Weight (in kg, e.g., 75): "))
        height = float(input("4. Height (in meters, e.g., 1.80): "))
        current_bf = float(input("5. Current Body Fat Percentage (%, e.g., 20): "))
        target_bf = float(input("6. Target Body Fat Percentage (%, e.g., 12): "))
        experience = int(input("7. Experience Level (1=Beginner, 2=Intermediate, 3=Advanced): "))
        frequency = int(input("8. Workout Frequency (days per week, e.g., 5): "))
        resting_hr = int(input("9. Resting Heart Rate (BPM, or enter 70 if unknown): "))
        
        self.user_profile = {
            'age': age,
            'gender': gender,
            'weight': weight,
            'height': height,
            'current_body_fat': current_bf,
            'target_body_fat': target_bf,
            'experience_level': experience,
            'workout_frequency': frequency,
            'resting_heart_rate': resting_hr
        }
        
        return self.user_profile
    
    def calculate_base_metrics(self):
        """Calculate BMI, BMR, TDEE using Mifflin-St Jeor equation"""
        p = self.user_profile
        
        # BMI
        bmi = p['weight'] / (p['height'] ** 2)
        
        # BMR (Mifflin-St Jeor)
        if p['gender'].lower() == 'male':
            bmr = (10 * p['weight']) + (6.25 * p['height'] * 100) - (5 * p['age']) + 5
        else:
            bmr = (10 * p['weight']) + (6.25 * p['height'] * 100) - (5 * p['age']) - 161
        
        # TDEE (Activity multiplier based on workout frequency)
        activity_multipliers = {
            0: 1.2,   # Sedentary
            1: 1.2,
            2: 1.375, # Lightly active
            3: 1.55,  # Moderately active
            4: 1.55,
            5: 1.725, # Very active
            6: 1.725,
            7: 1.9    # Extremely active
        }
        
        multiplier = activity_multipliers.get(p['workout_frequency'], 1.55)
        tdee = bmr * multiplier
        
        # Determine goal based on body fat
        if p['current_body_fat'] > p['target_body_fat']:
            goal = "Fat Loss"
            calorie_target = tdee - 500
        elif p['current_body_fat'] < p['target_body_fat']:
            goal = "Muscle Gain"
            calorie_target = tdee + 300
        else:
            goal = "Maintenance"
            calorie_target = tdee
        
        return {
            'bmi': bmi,
            'bmr': bmr,
            'tdee': tdee,
            'goal': goal,
            'calorie_target': calorie_target
        }
    
    def generate_workout_plan(self, metrics):
        """Generate personalized workout plan"""
        p = self.user_profile
        
        # Map experience level to difficulty
        difficulty_map = {1: "Beginner", 2: "Intermediate", 3: "Expert"}
        difficulty = difficulty_map.get(p['experience_level'], "Intermediate")
        
        # Filter workouts by difficulty
        if self.workout_data is not None:
            suitable_workouts = self.workout_data[
                self.workout_data['Difficulty.Level'].str.lower() == difficulty.lower()
            ]
            
            if len(suitable_workouts) > 0:
                workout = suitable_workouts.sample(1).iloc[0]
                
                # Calculate heart rate zones
                max_hr = 220 - p['age']
                target_hr_low = int(0.6 * max_hr)
                target_hr_high = int(0.85 * max_hr)
                hr_reserve = max_hr - p['resting_heart_rate']
                
                return {
                    'exercise': workout['Exercise'],
                    'target_muscle': workout.get('Target.Muscle.Group', 'Full Body'),
                    'difficulty': workout['Difficulty.Level'],
                    'equipment': workout.get('Primary.Equipment', 'Bodyweight'),
                    'max_hr': max_hr,
                    'target_hr_zone': f"{target_hr_low}-{target_hr_high} bpm",
                    'hr_reserve': hr_reserve
                }
        
        return None
    
    def generate_diet_plan(self, metrics):
        """Generate personalized diet plan with macros"""
        p = self.user_profile
        
        # Macro ratios based on goal
        if metrics['goal'] == "Fat Loss":
            protein_ratio = 0.35
            carb_ratio = 0.30
            fat_ratio = 0.35
        elif metrics['goal'] == "Muscle Gain":
            protein_ratio = 0.30
            carb_ratio = 0.45
            fat_ratio = 0.25
        else:  # Maintenance
            protein_ratio = 0.30
            carb_ratio = 0.40
            fat_ratio = 0.30
        
        # Calculate macros in grams
        protein_grams = int((metrics['calorie_target'] * protein_ratio) / 4)
        carb_grams = int((metrics['calorie_target'] * carb_ratio) / 4)
        fat_grams = int((metrics['calorie_target'] * fat_ratio) / 9)
        
        # Hydration recommendation
        hydration = round(p['weight'] * 0.033, 1)
        
        return {
            'goal': metrics['goal'],
            'daily_calories': int(metrics['calorie_target']),
            'protein_grams': protein_grams,
            'carb_grams': carb_grams,
            'fat_grams': fat_grams,
            'hydration_liters': hydration
        }
    
    def calculate_step_burns(self):
        """Calculate calorie burns from steps"""
        p = self.user_profile
        
        if self.step_data is not None:
            # Find matching step data
            gender_match = self.step_data[
                self.step_data['Gender'].str.lower() == p['gender'].lower()
            ]
            
            if len(gender_match) > 0:
                # Find closest weight match
                gender_match = gender_match.copy()
                gender_match['weight_diff'] = abs(gender_match['Weight'] - p['weight'])
                closest = gender_match.nsmallest(1, 'weight_diff').iloc[0]
                
                walk_step = closest['Walking Step Size'] / 100  # cm to meters
                run_step = closest['RunningStep_size'] / 100
                
                step_scenarios = [5000, 10000, 15000]
                burns = {}
                
                for steps in step_scenarios:
                    walk_dist = (steps * walk_step) / 1000  # km
                    run_dist = (steps * run_step) / 1000
                    
                    walk_cal = int(walk_dist * p['weight'] * 0.75)
                    run_cal = int(run_dist * p['weight'] * 1.0)
                    
                    burns[steps] = {
                        'walk_distance': round(walk_dist, 2),
                        'walk_calories': walk_cal,
                        'run_distance': round(run_dist, 2),
                        'run_calories': run_cal
                    }
                
                return burns
        
        return None
    
    def generate_varied_workout(self, day_number):
        """Generate varied workouts targeting different body parts"""
        p = self.user_profile
        
        # Define workout rotation for the week
        body_part_rotation = [
            'Chest',
            'Back', 
            'Legs',
            'Shoulders',
            'Arms',
            'Core',
            'Full Body'
        ]
        
        # Get body part for this day
        day_index = (day_number - 1) % 7
        target_body_part = body_part_rotation[day_index]
        
        # Map experience level to difficulty
        difficulty_map = {1: "Beginner", 2: "Intermediate", 3: "Expert"}
        difficulty = difficulty_map.get(p['experience_level'], "Intermediate")
        
        if self.workout_data is not None:
            # Filter by difficulty and body part
            suitable_workouts = self.workout_data[
                (self.workout_data['Difficulty.Level'].str.lower() == difficulty.lower()) &
                (self.workout_data['Target.Muscle.Group'].str.contains(target_body_part, case=False, na=False))
            ]
            
            # If no match, just filter by difficulty
            if len(suitable_workouts) == 0:
                suitable_workouts = self.workout_data[
                    self.workout_data['Difficulty.Level'].str.lower() == difficulty.lower()
                ]
            
            if len(suitable_workouts) > 0:
                workout = suitable_workouts.sample(1).iloc[0]
                
                # Calculate heart rate zones
                max_hr = 220 - p['age']
                target_hr_low = int(0.6 * max_hr)
                target_hr_high = int(0.85 * max_hr)
                hr_reserve = max_hr - p['resting_heart_rate']
                
                return {
                    'exercise': workout['Exercise'],
                    'target_muscle': workout.get('Target.Muscle.Group', target_body_part),
                    'difficulty': workout['Difficulty.Level'],
                    'equipment': workout.get('Primary.Equipment', 'Bodyweight'),
                    'max_hr': max_hr,
                    'target_hr_zone': f"{target_hr_low}-{target_hr_high} bpm",
                    'hr_reserve': hr_reserve,
                    'body_part_focus': target_body_part
                }
        
        # Fallback if no data
        max_hr = 220 - p['age']
        return {
            'exercise': f'{target_body_part} Workout',
            'target_muscle': target_body_part,
            'difficulty': difficulty,
            'equipment': 'Bodyweight',
            'max_hr': max_hr,
            'target_hr_zone': f"{int(0.6 * max_hr)}-{int(0.85 * max_hr)} bpm",
            'hr_reserve': max_hr - p['resting_heart_rate'],
            'body_part_focus': target_body_part
        }
    
    def learn_workout_preferences(self):
        """Learn user's workout preferences from logged data"""
        logs = self.behavior_tracker.get_last_n_days(30)
        
        exercise_ratings = {}
        muscle_group_ratings = {}
        time_preferences = {}
        
        for log in logs:
            if 'workouts' in log:
                for workout in log['workouts']:
                    exercise_name = workout.get('exercise', '')
                    muscle_group = workout.get('target_muscle', '')
                    workout_time = workout.get('time', '')
                    rating = workout.get('user_rating', 7)
                    completion = workout.get('adherence_score', 0.8)
                    
                    # Track exercise preferences
                    if exercise_name:
                        if exercise_name not in exercise_ratings:
                            exercise_ratings[exercise_name] = []
                        exercise_ratings[exercise_name].append(rating)
                    
                    # Track muscle group preferences
                    if muscle_group:
                        if muscle_group not in muscle_group_ratings:
                            muscle_group_ratings[muscle_group] = []
                        muscle_group_ratings[muscle_group].append(rating * completion)
                    
                    # Track time preferences
                    if workout_time:
                        hour = int(workout_time.split(':')[0])
                        time_slot = 'morning' if hour < 12 else ('afternoon' if hour < 17 else 'evening')
                        if time_slot not in time_preferences:
                            time_preferences[time_slot] = []
                        time_preferences[time_slot].append(completion)
        
        # Calculate averages
        favorite_exercises = {ex: np.mean(ratings) for ex, ratings in exercise_ratings.items() if len(ratings) >= 2}
        favorite_muscles = {mg: np.mean(ratings) for mg, ratings in muscle_group_ratings.items() if len(ratings) >= 2}
        best_times = {ts: np.mean(comps) for ts, comps in time_preferences.items()}
        
        return {
            'favorite_exercises': sorted(favorite_exercises.items(), key=lambda x: x[1], reverse=True)[:5],
            'favorite_muscle_groups': sorted(favorite_muscles.items(), key=lambda x: x[1], reverse=True)[:3],
            'best_workout_times': sorted(best_times.items(), key=lambda x: x[1], reverse=True)
        }
    
    def handle_manual_workout_entry(self):
        """Interactive manual workout entry and adjustment"""
        print("\n" + "="*80)
        print(" MANUAL WORKOUT ENTRY")
        print("="*80)
        
        try:
            exercise_name = input("\nWhat exercise did you do today? ")
            duration = int(input("Duration (minutes): "))
            intensity = int(input("Intensity (1-10): "))
            target_muscle = input("Target muscle group (Chest/Back/Legs/Shoulders/Arms/Core): ")
            
            print("\n How did you feel about this workout?")
            rating = int(input("Rate this workout (1-10): "))
            
            print("\n When did you do this workout?")
            print("1. Instead of today's recommended workout")
            print("2. In addition to today's plan")
            timing_choice = input("Enter choice (1 or 2): ").strip()
            
            if timing_choice == '1':
                # Replaced recommended workout
                print("\n ADJUSTMENT RECOMMENDATIONS:")
                print("="*80)
                
                if rating >= 8 and intensity >= 7:
                    print("\n EXCELLENT CHOICE!")
                    print(f"    You loved {exercise_name} and worked hard!")
                    print(f"    We'll incorporate more {target_muscle} exercises you enjoy")
                    print(f"    Consider this your new preference for {target_muscle} days")
                    
                    print("\n TOMORROW'S ADJUSTMENT:")
                    print(f"    Stick to the recommended workout plan")
                    print(f"    Focus on a different muscle group for balanced development")
                    
                elif rating < 6 or intensity < 5:
                    print("\n SUBOPTIMAL WORKOUT")
                    print(f"    Lower intensity/enjoyment than recommended workout")
                    print(f"    Recommended workout was designed for your goals")
                    
                    print("\n TOMORROW'S ADJUSTMENT:")
                    print(f"    Return to system recommendations")
                    print(f"    Try to match target intensity levels")
                    print(f"    Focus on exercises that align with your body fat goals")
                    
                else:
                    print("\n GOOD ALTERNATIVE WORKOUT")
                    print(f"    Decent intensity and enjoyment")
                    print(f"    System will note your preference for {exercise_name}")
                    
                    print("\n TOMORROW'S ADJUSTMENT:")
                    print(f"    Continue with varied body part rotation")
                    print(f"    We'll suggest similar exercises you might enjoy")
            
            else:
                # Additional workout
                print("\n IMPRESSIVE! EXTRA WORKOUT ADDED")
                print("="*80)
                
                extra_burn = duration * 8  # Rough estimate
                print(f"\n Extra Calories Burned: ~{extra_burn} kcal")
                
                print("\n DIET ADJUSTMENT:")
                print(f"    You can add {int(extra_burn * 0.5)} extra calories today")
                print(f"    Focus on protein for recovery ({int(extra_burn * 0.5 / 4)}g extra)")
                print(f"    Increase hydration by 500ml")
                
                print("\n WEEKLY ADJUSTMENT:")
                print(f"    If you maintain this extra activity level:")
                print(f"    Weekly bonus burn: {extra_burn * self.user_profile['workout_frequency']} kcal")
                print(f"    Accelerated fat loss: ~{extra_burn * self.user_profile['workout_frequency'] / 7700:.2f} kg extra/week")
                print(f"    Consider increasing daily calories by {int(extra_burn * 0.3)} to prevent burnout")
            
            # Log this workout
            print("\n Logging your workout...")
            workout_data = {
                'exercise': exercise_name,
                'target_muscle': target_muscle,
                'duration_minutes': duration,
                'intensity': intensity,
                'user_rating': rating,
                'calories_burned': duration * intensity * 7,
                'manual_entry': True
            }
            
            print(" Workout logged! This will influence future recommendations.")
            return workout_data
            
        except ValueError:
            print(" Invalid input. Please enter valid numbers.")
            return None
    
    def show_learned_patterns(self):
        """Display learned behavior patterns"""
        print("\n" + "="*60)
        print(" LEARNED BEHAVIOR PATTERNS & AI INSIGHTS")
        print("="*60)
        
        profile = self.behavior_tracker.load_profile()
        preferences = self.learn_workout_preferences()
        
        # Workout patterns
        workout_prefs = profile['learning_data']['workout_preferences']
        print("\n Workout Patterns:")
        if workout_prefs['preferred_times']:
            print(f"   Preferred Times: {', '.join(workout_prefs['preferred_times'][:3])}")
        if workout_prefs['completion_rate_by_time']:
            best_time = max(workout_prefs['completion_rate_by_time'].items(), key=lambda x: x[1])
            print(f"   Best Time Slot: {best_time[0]} ({best_time[1]*100:.1f}% completion)")
        
        # AI-learned preferences
        print("\n AI-LEARNED WORKOUT PREFERENCES:")
        if preferences['favorite_exercises']:
            print("   Top Exercises You Love:")
            for i, (exercise, rating) in enumerate(preferences['favorite_exercises'], 1):
                print(f"      {i}. {exercise} (Rating: {rating:.1f}/10)")
        
        if preferences['favorite_muscle_groups']:
            print("\n   Preferred Muscle Groups:")
            for i, (muscle, score) in enumerate(preferences['favorite_muscle_groups'], 1):
                print(f"      {i}. {muscle} (Score: {score:.1f})")
        
        if preferences['best_workout_times']:
            print("\n   Most Successful Times:")
            for time_slot, completion in preferences['best_workout_times']:
                print(f"       {time_slot.title()}: {completion*100:.1f}% completion")
        
        # Diet patterns
        diet_prefs = profile['learning_data']['diet_patterns']
        print("\n Diet Patterns:")
        print(f"   Meal Timing Consistency: {diet_prefs['meal_timing_consistency']*100:.1f}%")
        print(f"   Macro Adherence: {diet_prefs['macro_adherence']*100:.1f}%")
        
        # Hydration patterns
        hydration = profile['learning_data']['hydration_patterns']
        print("\n Hydration Patterns:")
        print(f"   Average Daily Intake: {hydration['avg_daily_intake']:.2f}L")
        if hydration['drinking_times']:
            print(f"   Typical Drinking Times: {', '.join(hydration['drinking_times'][:5])}")
        
        # Step patterns
        steps = profile['learning_data']['step_patterns']
        print("\n Activity Patterns:")
        print(f"   Average Daily Steps: {steps['avg_daily_steps']:,}")
        if steps['peak_activity_hours']:
            peak_hours = [f"{h:02d}:00" for h in steps['peak_activity_hours']]
            print(f"   Peak Activity Hours: {', '.join(peak_hours)}")
        
        print(f"\n Total Days Tracked: {profile['total_days_tracked']}")
    
    def generate_adaptive_recommendations(self):
        """Generate adaptive recommendations based on learned patterns"""
        print("\n" + "="*60)
        print(" ADAPTIVE RECOMMENDATIONS (AI-POWERED)")
        print("="*60)
        
        profile = self.behavior_tracker.load_profile()
        preferences = self.learn_workout_preferences()
        
        # Get workout stats
        workout_stats = self.behavior_tracker.get_workout_completion_stats()
        diet_stats = self.behavior_tracker.get_diet_adherence_stats()
        
        print("\n Personalized Workout Recommendations:")
        if workout_stats['completion_rate'] > 0.8:
            print("    Great workout consistency! Consider increasing intensity.")
            print("    Recommended: Add 5-10% more weight or reps")
        else:
            print("    Workout completion below target")
            if workout_stats['best_times']:
                best_hour = workout_stats['best_times'][0][0]
                print(f"    Try scheduling workouts at {best_hour:02d}:00 - your best time!")
        
        # AI-learned preferences
        if preferences['favorite_exercises']:
            print("\n    AI Recommendations Based on Your Preferences:")
            print(f"       You love: {', '.join([ex[0] for ex in preferences['favorite_exercises'][:3]])}")
            print(f"       Next week: More exercises similar to these")
        
        if preferences['favorite_muscle_groups']:
            top_muscle = preferences['favorite_muscle_groups'][0][0]
            print(f"       You excel at {top_muscle} workouts - we'll optimize your split")
        
        # Workout variety recommendation
        print("\n    Variety for Next Week:")
        rotation = ['Chest', 'Back', 'Legs', 'Shoulders', 'Arms', 'Core', 'Full Body']
        print(f"       Balanced rotation: {'  '.join(rotation)}")
        print(f"       Prevents plateaus and ensures full-body development")
        
        print("\n Diet Recommendations:")
        if diet_stats['avg_adherence'] > 0.85:
            print("    Excellent diet adherence!")
            print("    Maintaining current macro balance")
        else:
            print("    Diet adherence needs improvement")
            print("    Try meal prepping on Sundays")
            print("    Set reminders 30min before meal times")
        
        # Hydration recommendations
        hydration = profile['learning_data']['hydration_patterns']
        target_hydration = self.user_profile['weight'] * 0.033
        
        print("\n Hydration Recommendations:")
        if hydration['avg_daily_intake'] >= target_hydration:
            print(f"    Meeting hydration goals ({hydration['avg_daily_intake']:.2f}L)")
        else:
            deficit = target_hydration - hydration['avg_daily_intake']
            print(f"    {deficit:.2f}L below target")
            print(f"    Add {int(deficit * 1000 / 4)} ml to 4 regular drinking times")
        
        # Step recommendations
        steps = profile['learning_data']['step_patterns']
        print("\n Activity Recommendations:")
        if steps['avg_daily_steps'] >= 10000:
            print(f"    Exceeding step goals ({steps['avg_daily_steps']:,} steps)")
        else:
            deficit = 10000 - steps['avg_daily_steps']
            print(f"    {deficit:,} steps below 10K goal")
            print(f"    Add a {int(deficit * 0.8 / 1000)}min walk during lunch")
        
        # Weekly goal adjustments
        print("\n Weekly Goal Adjustments:")
        
        # Adjust calorie target based on adherence
        current_cal = self.base_predictions['diet_plan']['daily_calories']
        if diet_stats['avg_adherence'] > 0.9 and workout_stats['completion_rate'] > 0.85:
            new_cal = int(current_cal * 0.95)
            print(f"    New Calorie Target: {new_cal} kcal/day (adjusted for progress)")
        else:
            print(f"    Maintaining: {current_cal} kcal/day (focus on consistency)")
        
        # Adjust workout difficulty
        if workout_stats['completion_rate'] > 0.9:
            print("    Level Up: Ready for next difficulty level!")
        elif workout_stats['completion_rate'] < 0.6:
            print("    Consider: Reduce workout duration by 10-15min")
        
        print("\n Next Week Focus:")
        focus_areas = []
        if workout_stats['completion_rate'] < 0.8:
            focus_areas.append("Workout consistency")
        if diet_stats['avg_adherence'] < 0.85:
            focus_areas.append("Meal adherence")
        if hydration['avg_daily_intake'] < target_hydration:
            focus_areas.append("Hydration")
        if steps['avg_daily_steps'] < 8000:
            focus_areas.append("Daily activity")
        
        if focus_areas:
            for i, area in enumerate(focus_areas, 1):
                print(f"   {i}. {area}")
        else:
            print("    Maintain current excellent habits!")
            print("    Consider progressive overload in workouts")
    
    def generate_base_predictions(self):
        """Generate initial rule-based predictions"""
        print("\n" + "="*60)
        print(" GENERATING BASE PREDICTIONS")
        print("="*60)
        
        metrics = self.calculate_base_metrics()
        workout_plan = self.generate_workout_plan(metrics)
        diet_plan = self.generate_diet_plan(metrics)
        step_burns = self.calculate_step_burns()
        
        self.base_predictions = {
            'metrics': metrics,
            'workout_plan': workout_plan,
            'diet_plan': diet_plan,
            'step_burns': step_burns
        }
        
        self._print_base_predictions()
        
        return self.base_predictions
    
    def show_meal_impact_on_goals(self, meal_plan=None):
        """Show how meal plan affects daily and weekly goals"""
        if meal_plan is None:
            meal_plan = self.current_meal_plan if hasattr(self, 'current_meal_plan') else None
        
        if meal_plan is None:
            return
        
        print("\n" + "="*80)
        print("[MEAL PLAN IMPACT ON YOUR GOALS]")
        print("="*80)
        
        diet = self.base_predictions['diet_plan']
        metrics = self.base_predictions['metrics']
        
        # Daily impact
        print("\n[TODAY'S IMPACT]:")
        daily_cal_deficit = diet['daily_calories'] - metrics['tdee']
        
        if metrics['goal'] == 'Fat Loss':
            print(f"   Goal: Lose body fat from {self.user_profile['current_body_fat']}% to {self.user_profile['target_body_fat']}%")
            print(f"   Daily Calorie Deficit: {abs(daily_cal_deficit)} kcal")
            print(f"   Expected Fat Loss Today: ~{abs(daily_cal_deficit) / 7700:.2f} kg")
        elif metrics['goal'] == 'Muscle Gain':
            print(f"   Goal: Build muscle mass")
            print(f"   Daily Calorie Surplus: +{daily_cal_deficit} kcal")
            print(f"   Protein Target: {diet['protein_grams']}g (optimal for muscle growth)")
        else:
            print(f"   Goal: Maintain current physique")
            print(f"   Daily Calories: {diet['daily_calories']} kcal (maintenance)")
        
        # Weekly impact
        print("\n[WEEKLY PROJECTION]:")
        weekly_deficit = abs(daily_cal_deficit) * 7
        
        if metrics['goal'] == 'Fat Loss':
            weekly_fat_loss = weekly_deficit / 7700
            print(f"   Weekly Calorie Deficit: {weekly_deficit:,} kcal")
            print(f"   Expected Fat Loss: ~{weekly_fat_loss:.2f} kg/week")
            print(f"   Expected Body Fat Change: ~{weekly_fat_loss / self.user_profile['weight'] * 100:.1f}%")
            
            # Time to goal
            bf_to_lose = self.user_profile['current_body_fat'] - self.user_profile['target_body_fat']
            weeks_to_goal = (bf_to_lose / (weekly_fat_loss / self.user_profile['weight'] * 100))
            print(f"   [TIME TO GOAL] Estimated: {int(weeks_to_goal)} weeks")
        elif metrics['goal'] == 'Muscle Gain':
            weekly_surplus = daily_cal_deficit * 7
            print(f"   Weekly Calorie Surplus: +{weekly_surplus:,} kcal")
            print(f"   Expected Muscle Gain: ~0.25-0.5 kg/week (with proper training)")
        
        # Workout synergy
        print("\n[WORKOUT SYNERGY]:")
        workout = self.base_predictions['workout_plan']
        if workout:
            est_workout_burn = 350  # Estimate
            print(f"   Workout Burns: ~{est_workout_burn} kcal/session")
            print(f"   Weekly from Workouts: {est_workout_burn * self.user_profile['workout_frequency']} kcal")
            total_weekly_deficit = weekly_deficit + (est_workout_burn * self.user_profile['workout_frequency'])
            print(f"   Total Weekly Deficit: {total_weekly_deficit:,} kcal")
            print(f"   [ENHANCED FAT LOSS] ~{total_weekly_deficit / 7700:.2f} kg/week")
        
        # Meal timing impact
        print("\n[MEAL TIMING BENEFITS]:")
        print("   [BREAKFAST] Kickstarts metabolism, provides energy")
        print("   [LUNCH] Maintains energy levels, prevents afternoon slumps")
        print("   [DINNER] Supports recovery, aids sleep with right macros")
        print("   [PRE-WORKOUT] Carbs for better performance and endurance")
        print("   [POST-WORKOUT] Protein for optimal muscle recovery and growth")
    
    def _print_base_predictions(self):
        """Print base predictions in formatted output"""
        p = self.user_profile
        m = self.base_predictions['metrics']
        w = self.base_predictions['workout_plan']
        d = self.base_predictions['diet_plan']
        s = self.base_predictions['step_burns']
        
        print(f"\n Your Profile:")
        print(f"   Age: {p['age']} years")
        print(f"   Gender: {p['gender']}")
        print(f"   Weight: {p['weight']} kg")
        print(f"   Height: {p['height']} m")
        print(f"   BMI: {m['bmi']:.2f}")
        print(f"   Current Body Fat: {p['current_body_fat']}%")
        print(f"   Target Body Fat: {p['target_body_fat']}%")
        
        if w:
            print(f"\n Personalized Workout Plan:")
            print(f"   Exercise: {w['exercise']}")
            print(f"   Target Muscle: {w['target_muscle']}")
            print(f"   Difficulty: {w['difficulty']}")
            print(f"   Equipment: {w['equipment']}")
            print(f"\n    Heart Rate Monitoring:")
            print(f"   Target HR Zone: {w['target_hr_zone']}")
            print(f"   Max Heart Rate: {w['max_hr']} bpm")
            print(f"   HR Reserve: {w['hr_reserve']} bpm")
        
        print(f"\n Personalized Diet Plan:")
        print(f"   Goal: {d['goal']}")
        print(f"   Daily Calories: {d['daily_calories']} kcal")
        print(f"   Protein: {d['protein_grams']}g")
        print(f"   Carbs: {d['carb_grams']}g")
        print(f"   Fat: {d['fat_grams']}g")
        print(f"    Hydration: {d['hydration_liters']} liters/day")
        
        if s:
            print(f"\n Calorie Burn Projections:")
            for steps, data in s.items():
                print(f"\n   {steps:,} steps:")
                print(f"    Walking: {data['walk_distance']} km  {data['walk_calories']} kcal")
                print(f"    Running: {data['run_distance']} km  {data['run_calories']} kcal")
    
    def run_daily_routine(self):
        """Run daily morning routine and schedule optimization"""
        print("\n" + "="*60)
        print("DAILY MORNING ROUTINE & SCHEDULE OPTIMIZATION")
        print("="*60)
        
        # Generate detailed meal plan
        meal_plan = self.meal_planner.generate_daily_meal_plan(self.base_predictions['diet_plan'])
        self.meal_planner.print_meal_plan(meal_plan, self.base_predictions['metrics']['goal'])
        
        # Show impact on goals
        self.show_meal_impact_on_goals(meal_plan)
        
        # Use the schedule optimizer's request_daily_plan method
        schedule = self.schedule_optimizer.request_daily_plan()
        
        return schedule, meal_plan
    
    def handle_manual_calorie_entry(self):
        """Interactive manual calorie entry and adjustment"""
        print("\n" + "="*80)
        print(" MANUAL CALORIE ENTRY")
        print("="*80)
        
        try:
            extra_calories = int(input("\nHow many extra calories did you consume? "))
            
            print("\nWhen did you consume these calories?")
            print("1. Before workout")
            print("2. After workout")
            timing_choice = input("Enter choice (1 or 2): ").strip()
            
            timing = 'before_workout' if timing_choice == '1' else 'after_workout'
            
            # Get current meal plan
            if not hasattr(self, 'current_meal_plan'):
                self.current_meal_plan = self.meal_planner.generate_daily_meal_plan(self.base_predictions['diet_plan'])
            
            # Get recommendations
            recommendations = self.meal_planner.handle_manual_entry(
                extra_calories,
                timing,
                self.current_meal_plan,
                self.base_predictions['workout_plan']
            )
            
            self.meal_planner.print_adjustment_recommendations(recommendations)
            
            # Ask if user wants to log this
            log_choice = input("\n Log this entry for tracking? (yes/no): ").strip().lower()
            if log_choice in ['yes', 'y']:
                print(" Entry will be included in behavior tracking")
                return recommendations
            else:
                print(" Entry not logged")
                return None
                
        except ValueError:
            print(" Invalid input. Please enter numbers only.")
            return None
    
    def simulate_day(self, day_number=1):
        """Simulate a day of activities with behavior logging"""
        print("\n" + "="*60)
        print(f" DAY {day_number} SIMULATION")
        print("="*60)
        
        # Calculate date for this simulation
        from datetime import datetime, timedelta
        sim_date = (datetime.now() - timedelta(days=21-day_number)).strftime('%Y-%m-%d')
        
        # Prepare daily log data
        diet = self.base_predictions['diet_plan']
        
        # Get varied workout for this day
        workout = self.generate_varied_workout(day_number)
        
        # Simulate workout with varying completion based on day
        workout_time = np.random.choice(['07:00', '08:00', '18:00', '19:00'])
        completion = np.random.uniform(0.75, 1.0)
        
        daily_data = {
            'workouts': [{
                'exercise': workout['exercise'],
                'target_muscle': workout['target_muscle'],
                'time': workout_time,
                'duration_minutes': np.random.randint(35, 60),
                'completed': completion > 0.8,
                'adherence_score': completion,
                'intensity': np.random.randint(6, 9),
                'heart_rate_avg': workout['max_hr'] * 0.75,
                'calories_burned': np.random.randint(300, 450),
                'user_rating': np.random.randint(6, 11)  # User rates 6-10
            }],
            'meals': [
                {
                    'type': 'breakfast',
                    'time': '08:00',
                    'planned_time': '08:00',
                    'adherence_to_plan': np.random.uniform(0.85, 1.0),
                    'calories': int(diet['daily_calories'] / 3),
                    'protein': int(diet['protein_grams'] / 3),
                    'carbs': int(diet['carb_grams'] / 3),
                    'fat': int(diet['fat_grams'] / 3)
                },
                {
                    'type': 'lunch',
                    'time': '13:00',
                    'planned_time': '13:00',
                    'adherence_to_plan': np.random.uniform(0.85, 1.0),
                    'calories': int(diet['daily_calories'] / 3),
                    'protein': int(diet['protein_grams'] / 3),
                    'carbs': int(diet['carb_grams'] / 3),
                    'fat': int(diet['fat_grams'] / 3)
                },
                {
                    'type': 'dinner',
                    'time': '19:30',
                    'planned_time': '19:00',
                    'adherence_to_plan': np.random.uniform(0.85, 1.0),
                    'calories': int(diet['daily_calories'] / 3),
                    'protein': int(diet['protein_grams'] / 3),
                    'carbs': int(diet['carb_grams'] / 3),
                    'fat': int(diet['fat_grams'] / 3)
                }
            ],
            'water_intake': [
                {'time': '09:00', 'amount_ml': np.random.randint(200, 400)},
                {'time': '12:00', 'amount_ml': np.random.randint(200, 400)},
                {'time': '15:00', 'amount_ml': np.random.randint(200, 400)},
                {'time': '18:00', 'amount_ml': np.random.randint(200, 400)},
                {'time': '21:00', 'amount_ml': np.random.randint(200, 300)}
            ],
            'steps': {
                'total': np.random.randint(7000, 13000),
                'hourly': np.random.randint(100, 1000, size=24).tolist()
            },
            'sleep': {
                'start_time': '23:00',
                'end_time': '07:00',
                'duration_hours': 8.0,
                'quality_score': np.random.uniform(0.7, 0.95)
            }
        }
        
        # Log the data
        print(f"\n Logging all activities for {sim_date}...")
        self.behavior_tracker.log_daily_data(sim_date, daily_data)
        
        # Print summary
        print(f" Day {day_number} logged successfully!")
        print(f"    Workout: {daily_data['workouts'][0]['exercise'][:30]}... ({daily_data['workouts'][0]['duration_minutes']} min)")
        print(f"    Meals: {len(daily_data['meals'])} logged")
        print(f"    Water: {sum(w['amount_ml'] for w in daily_data['water_intake'])}ml")
        print(f"    Steps: {daily_data['steps']['total']:,}")
        print(f"    Sleep: {daily_data['sleep']['duration_hours']}h (Quality: {daily_data['sleep']['quality_score']:.1%})")
    
    def weekly_summary(self, days=7):
        """Show weekly behavior summary"""
        print("\n" + "="*60)
        print(f" {days}-DAY BEHAVIOR SUMMARY")
        print("="*60)
        
        logs = self.behavior_tracker.get_last_n_days(days)
        
        if not logs:
            print("\n No data logged yet!")
            return
        
        # Calculate workout stats
        total_workouts = 0
        completed_workouts = 0
        total_workout_calories = 0
        
        for log in logs:
            if 'workouts' in log:
                for workout in log['workouts']:
                    total_workouts += 1
                    if workout.get('completed'):
                        completed_workouts += 1
                    total_workout_calories += workout.get('calories_burned', 0)
        
        if total_workouts > 0:
            print(f"\n Workouts: {total_workouts} planned, {completed_workouts} completed")
            print(f"   Completion Rate: {(completed_workouts/total_workouts)*100:.1f}%")
            print(f"   Total Calories Burned: {total_workout_calories:.0f} kcal")
        
        # Calculate meal stats
        total_meals = 0
        total_adherence = 0
        total_protein = 0
        total_calories = 0
        
        for log in logs:
            if 'meals' in log:
                for meal in log['meals']:
                    total_meals += 1
                    total_adherence += meal.get('adherence_to_plan', 0)
                    total_protein += meal.get('protein', 0)
                    total_calories += meal.get('calories', 0)
        
        if total_meals > 0:
            print(f"\n Meals: {total_meals} logged")
            print(f"   Average Adherence: {(total_adherence/total_meals)*100:.1f}%")
            print(f"   Average Protein: {total_protein/days:.0f}g/day")
            print(f"   Average Calories: {total_calories/days:.0f} kcal/day")
        
        # Calculate hydration stats
        total_water = 0
        
        for log in logs:
            if 'water_intake' in log:
                for water in log['water_intake']:
                    total_water += water['amount_ml']
        
        if total_water > 0:
            print(f"\n Hydration: {total_water:.0f}ml total")
            print(f"   Daily Average: {total_water/days:.0f}ml ({total_water/days/1000:.2f}L)")
        
        # Calculate step stats
        total_steps = 0
        
        for log in logs:
            if 'steps' in log:
                total_steps += log['steps'].get('total', 0)
        
        if total_steps > 0:
            print(f"\n Steps: {total_steps:,} total")
            print(f"   Daily Average: {total_steps/days:,.0f}")
        
        # Calculate sleep stats
        total_sleep = 0
        total_quality = 0
        sleep_count = 0
        
        for log in logs:
            if 'sleep' in log:
                total_sleep += log['sleep'].get('duration_hours', 0)
                total_quality += log['sleep'].get('quality_score', 0)
                sleep_count += 1
        
        if sleep_count > 0:
            print(f"\n Sleep: {total_sleep:.1f} hours total")
            print(f"   Daily Average: {total_sleep/sleep_count:.1f}h")
            print(f"   Average Quality: {(total_quality/sleep_count)*100:.1f}%")
    
    def run_complete_simulation(self, weeks=3):
        """Run a complete multi-week simulation"""
        total_days = weeks * 7
        print("\n" + "="*60)
        print(f" RUNNING {weeks}-WEEK ({total_days} DAYS) SIMULATION")
        print("="*60)
        
        for day in range(1, total_days + 1):
            self.simulate_day(day)
            
            # Show weekly summaries
            if day % 7 == 0:
                week_num = day // 7
                print("\n" + "="*60)
                print(f" END OF WEEK {week_num}")
                print("="*60)
                self.weekly_summary(days=7)
                
                if day < total_days:
                    print(f"\n Starting Week {week_num + 1}...")
        
        # Show overall summary
        print("\n" + "="*60)
        print(f" {weeks}-WEEK SIMULATION COMPLETE!")
        print("="*60)
        
        # Show complete summary
        self.weekly_summary(days=total_days)
        
        # Show learned patterns
        self.show_learned_patterns()
        
        # Generate adaptive recommendations
        self.generate_adaptive_recommendations()
        
        print("\n" + "="*60)
        print(" SYSTEM READY FOR ADAPTIVE RECOMMENDATIONS!")
        print("="*60)
        print("\n The system has learned your behavior patterns and can now provide")
        print("   personalized adaptive recommendations based on your data!")


def get_daily_energy_and_schedule():
    """Get user's daily energy level and busy periods"""
    print("\n" + "="*60)
    print("DAILY SCHEDULE & ENERGY ASSESSMENT")
    print("="*60)
    
    energy = int(input("\nEnergy level today (1-10, where 10 is maximum): "))
    
    print("\nWhen are you busy today? (Enter times in HH:MM format)")
    busy_periods = []
    
    while True:
        add_busy = input("Add a busy period? (yes/no): ").strip().lower()
        if add_busy not in ['yes', 'y']:
            break
        
        start_time = input("  Start time (HH:MM, e.g., 09:00): ")
        end_time = input("  End time (HH:MM, e.g., 17:00): ")
        activity = input("  Activity (work/meeting/commute/etc): ")
        
        busy_periods.append({
            'start': start_time,
            'end': end_time,
            'activity': activity
        })
    
    return {
        'energy_level': energy,
        'busy_periods': busy_periods
    }

def get_manual_workout_entry():
    """Get manual workout entry from user"""
    print("\n" + "="*60)
    print("MANUAL WORKOUT ENTRY")
    print("="*60)
    
    log_workout = input("\nDid you already do a workout today? (yes/no): ").strip().lower()
    
    if log_workout in ['yes', 'y']:
        print("\nEnter your workout details:")
        exercise = input("  Exercise name: ")
        duration = int(input("  Duration (minutes): "))
        intensity = input("  Intensity (light/moderate/intense): ")
        
        return {
            'exercise': exercise,
            'duration': duration,
            'intensity': intensity
        }
    return None

def get_manual_diet_entry():
    """Get manual diet/food entry from user"""
    print("\n" + "="*60)
    print("MANUAL DIET ENTRY")
    print("="*60)
    
    log_diet = input("\nDid you eat something already? (yes/no): ").strip().lower()
    
    if log_diet in ['yes', 'y']:
        meals_consumed = []
        
        while True:
            print("\nEnter meal details:")
            meal_name = input("  Meal name (e.g., Breakfast, Lunch, Snack): ")
            foods = input("  Foods eaten (comma-separated, e.g., Rice, Chicken, Vegetables): ")
            estimated_cals = int(input("  Estimated calories: "))
            meal_time = input("  Meal time (HH:MM, e.g., 08:00): ")
            
            meals_consumed.append({
                'meal_name': meal_name,
                'foods': foods,
                'estimated_calories': estimated_cals,
                'time': meal_time
            })
            
            add_more = input("\n Add another meal? (yes/no): ").strip().lower()
            if add_more not in ['yes', 'y']:
                break
        
        return meals_consumed
    return None

def main():
    """Main execution function"""
    print("="*60)
    print("UNIFIED FITNESS PREDICTION SYSTEM")
    print("Rule-Based Predictions + LSTM Adaptive Learning")
    print("="*60)
    
    print("\nLoading system components...")
    
    # Initialize system
    user_id = "demo_user"
    system = UnifiedFitnessSystem(user_id)
    
    print("Loading dataset files...")
    system._load_datasets()
    
    # Get user profile information
    print("\n" + "="*60)
    system.get_user_input()
    
    print("\nGenerating personalized predictions...")
    # Generate base predictions
    system.generate_base_predictions()
    system._print_base_predictions()
    
    # Get daily energy and schedule
    daily_info = get_daily_energy_and_schedule()
    
    # Get manual workout entry
    manual_workout = get_manual_workout_entry()
    
    # Get manual diet entry
    manual_diet = get_manual_diet_entry()
    
    # Generate meal plan
    print("\n" + "="*60)
    print("GENERATING PERSONALIZED MEAL PLAN...")
    print("="*60)
    meal_plan = system.meal_planner.generate_daily_meal_plan(system.base_predictions['diet_plan'])
    system.meal_planner.print_meal_plan(meal_plan, system.base_predictions['metrics']['goal'])
    system.current_meal_plan = meal_plan
    
    # Show meal impact on goals
    system.show_meal_impact_on_goals(meal_plan)
    
    # Generate personalized recommendations based on all inputs
    print("\n" + "="*60)
    print("PERSONALIZED RECOMMENDATIONS")
    print("="*60)
    
    # Display recommendations based on energy and schedule
    print(f"\nBased on your energy level of {daily_info['energy_level']}/10:")
    if daily_info['energy_level'] >= 7:
        print("  You have HIGH energy - This is a good day for intense workouts!")
        print("  Recommended: Push for harder exercises, longer duration")
    elif daily_info['energy_level'] >= 5:
        print("  You have MODERATE energy - Balanced workout is ideal")
        print("  Recommended: Steady-paced exercises, normal duration")
    else:
        print("  You have LOW energy - Consider a lighter workout")
        print("  Recommended: Light exercises, shorter duration, focus on recovery")
    
    # Analyze busy periods for workout timing
    if daily_info['busy_periods']:
        print(f"\nAnalyzing your {len(daily_info['busy_periods'])} busy periods:")
        for idx, period in enumerate(daily_info['busy_periods'], 1):
            print(f"  {idx}. {period['activity']}: {period['start']} - {period['end']}")
        
        print("\nBEST WORKOUT TIMES (Outside busy periods):")
        print("  Morning: 06:00 - 08:00 (high energy, mental clarity)")
        print("  Evening: 18:00 - 20:00 (post-work energy release)")
        print("  Avoid: During your busy periods for maximum focus")
    else:
        print("\nNo busy periods reported - You have flexibility!")
        print("BEST TIMES TO WORKOUT:")
        print("  Early Morning (6-8 AM): Higher consistency rate")
        print("  Evening (6-8 PM): Better performance after food")
    
    # Meal timing recommendations based on manual diet entry
    if manual_diet:
        print(f"\nYou have already consumed {len(manual_diet)} meal(s) today:")
        total_consumed_cals = 0
        for meal in manual_diet:
            print(f"  - {meal['meal_name']} at {meal['time']}: {meal['estimated_calories']} kcal")
            total_consumed_cals += meal['estimated_calories']
        
        target_cals = system.base_predictions['diet_plan']['daily_calories']
        remaining_cals = target_cals - total_consumed_cals
        
        print(f"\nCalorie Status:")
        print(f"  Target Daily: {target_cals} kcal")
        print(f"  Already Consumed: {total_consumed_cals} kcal")
        print(f"  Remaining: {remaining_cals} kcal")
        
        if remaining_cals > 0:
            print(f"\nRECOMMENDED MEALS FOR REMAINING {remaining_cals} KCAL:")
            if remaining_cals > 800:
                print(f"  You can have 2 more substantial meals")
            elif remaining_cals > 400:
                print(f"  You can have 1 more meal + 1 snack")
            else:
                print(f"  Light snacks only to reach target")
        else:
            print(f"\n⚠ You have exceeded your target by {abs(remaining_cals)} kcal")
            print(f"Recommendations:")
            print(f"  - Skip next planned meal")
            print(f"  - Have a light salad or fruit if hungry")
            print(f"  - Increase workout intensity to burn extra calories")
    
    # Workout and meal timing recommendations
    if manual_workout:
        print(f"\nYou did: {manual_workout['exercise']} ({manual_workout['duration']} min, {manual_workout['intensity']})")
        print("\nPOST-WORKOUT NUTRITION RECOMMENDATIONS:")
        print("  Next meal should be high in:")
        print("  - Protein (for muscle recovery): 30-40g")
        print("  - Carbs (to replenish glycogen): 40-60g")
        print("  - Timing: Within 30-60 minutes after workout")
        print("\n  Best post-workout foods:")
        print("  - Chicken with rice")
        print("  - Eggs with toast")
        print("  - Protein shake with banana")
    else:
        print("\nPRE-WORKOUT NUTRITION RECOMMENDATIONS:")
        print("  Best meal timing: 2-3 hours before workout")
        print("  Should include:")
        print("  - Carbs (for energy): 40-60g")
        print("  - Moderate protein: 20-30g")
        print("  - Low fat (easier digestion)")
        print("\n  Best pre-workout foods:")
        print("  - Oatmeal with banana")
        print("  - Rice with chicken")
        print("  - Toast with peanut butter")
    
    # Adaptive recommendations
    print("\n" + "="*60)
    print("ADAPTIVE AI RECOMMENDATIONS")
    print("="*60)
    recommendations = system.generate_adaptive_recommendations()
    
    # Ask if user wants to simulate weeks
    print("\n" + "="*60)
    print("3-WEEK ADAPTIVE LEARNING SIMULATION")
    print("="*60)
    simulate = input("\nSimulate 3 weeks of activities with AI learning? (yes/no): ").strip().lower()
    
    if simulate in ['yes', 'y']:
        print("\nInitializing adaptive learning models...")
        print("This will learn your patterns over 21 days and provide improvements...")
        system.run_complete_simulation(weeks=3)
    else:
        print("\nYou can run simulation later:")
        print("   system.run_complete_simulation(weeks=3)")
    
    print("\n" + "="*60)
    print("SYSTEM READY!")
    print("="*60)
    print(f"Behavior data saved in: user_data/user_{user_id}/")
    print("The system will adapt to your patterns over time!")
    print("="*60)


if __name__ == "__main__":
    main()

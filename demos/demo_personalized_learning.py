"""
Demo Script: Personalized Fitness Learning
Demonstrates how the system learns and adapts to user preferences
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from personalized_models import PersonalizedFitnessModel, PersonalizedWorkoutRecommendationEngine

def simulate_user_journey(user_id, days=14):
    """Simulate a user's fitness journey over multiple days"""
    print(f"\n🚀 Starting personalized fitness journey for User {user_id}")
    print("=" * 60)
    
    # Create personalized model
    personal_model = PersonalizedFitnessModel(user_id)
    workout_engine = PersonalizedWorkoutRecommendationEngine(personal_model)
    
    # User profile
    user_profile = {
        'age': 28,
        'gender': 'Male',
        'height_cm': 175,
        'weight_kg': 75,
        'activity_level': 'Moderately Active',
        'fitness_goal': 'Weight Loss'
    }
    
    print(f"👤 User Profile: {user_profile['age']}yr {user_profile['gender']}, "
          f"{user_profile['height_cm']}cm, {user_profile['weight_kg']}kg")
    print(f"🎯 Goal: {user_profile['fitness_goal']}")
    print()
    
    # Simulate daily data collection
    for day in range(days):
        current_date = datetime.now() - timedelta(days=days-day)
        print(f"📅 Day {day+1} ({current_date.strftime('%Y-%m-%d')})")
        
        # Simulate user preferences evolving over time
        if day < 3:
            # First few days: user prefers cardio and core
            preferred_exercises = ['Cardio', 'Core']
            performance_rating = 2 + day  # Getting better
            energy_level = 2 + day
            muscle_soreness = 4 - day  # Less sore as time goes on
        elif day < 7:
            # Week 1: User starts enjoying strength training
            preferred_exercises = ['Cardio', 'Core', 'Chest']
            performance_rating = 4
            energy_level = 4
            muscle_soreness = 2
        else:
            # Week 2: User really gets into weights, less cardio
            preferred_exercises = ['Chest', 'Back', 'Legs']
            performance_rating = 4 if np.random.random() > 0.2 else 5
            energy_level = 4 if np.random.random() > 0.3 else 5
            muscle_soreness = 1 if np.random.random() > 0.3 else 2
        
        # Generate workout data based on preferences
        workout_data = []
        for muscle_group in preferred_exercises[:2]:  # Do 2 muscle groups per day
            workout_data.append({
                'muscle_group': muscle_group,
                'duration_minutes': np.random.randint(15, 30),
                'sets': np.random.randint(3, 5),
                'reps': np.random.randint(10, 15),
                'calories_burned': np.random.randint(80, 150)
            })
        
        # Simulate sensor data
        sensor_data = {
            'steps': np.random.randint(7000, 12000),
            'avg_heart_rate': np.random.randint(75, 95),
            'active_minutes': np.random.randint(45, 90)
        }
        
        # Simulate nutrition data
        nutrition_data = {
            'calories_consumed': np.random.randint(1800, 2200),
            'protein_g': np.random.randint(120, 160)
        }
        
        # Performance feedback
        performance_feedback = {
            'rating': performance_rating,
            'energy_level': energy_level,
            'soreness': muscle_soreness,
            'sleep_quality': np.random.randint(3, 5)
        }
        
        # Add body fat measurement every few days
        user_metrics = user_profile.copy()
        if day % 3 == 0 and day > 0:
            # Simulate gradual body fat reduction
            user_metrics['actual_body_fat'] = max(12, 18 - (day * 0.2))
        
        # Feed data to personalized model
        personal_model.add_daily_data(
            user_metrics, workout_data, sensor_data, nutrition_data, performance_feedback
        )
        
        # Show learning progress
        print(f"  💪 Workouts: {', '.join([ex['muscle_group'] for ex in workout_data])}")
        print(f"  📊 Performance: {performance_rating}/5, Energy: {energy_level}/5, Soreness: {muscle_soreness}/5")
        print(f"  🏃 Activity: {sensor_data['steps']} steps, {sensor_data['active_minutes']} active min")
        
        # Show model adaptation every few days
        if (day + 1) % 3 == 0 or day == days - 1:
            print(f"\n  🧠 AI Learning Status (Day {day+1}):")
            
            # Show exercise preferences
            prefs = personal_model.preference_weights['exercise_preference']
            if prefs:
                sorted_prefs = sorted(prefs.items(), key=lambda x: x[1], reverse=True)
                print(f"     Favorite Exercises: {', '.join([f'{ex}({score:.1f})' for ex, score in sorted_prefs[:3]])}")
            
            # Show intensity adjustment
            intensity = personal_model.preference_weights['intensity_preference']
            print(f"     Intensity Preference: {intensity:.2f}x")
            
            # Show recovery needs
            recovery = personal_model.preference_weights['recovery_time']
            print(f"     Recovery Needs: {recovery:.2f}x")
            
            # Generate personalized recommendations
            recommendations = personal_model.get_personalized_recommendations(
                user_profile['fitness_goal'], ['dumbbells', 'bodyweight'], 'intermediate'
            )
            
            if recommendations.get('preferred_exercises'):
                print(f"     🎯 Recommended Focus: {', '.join(recommendations['preferred_exercises'][:2])}")
            
            if recommendations.get('recovery_suggestions'):
                print(f"     💡 Recovery Tips: {len(recommendations['recovery_suggestions'])} suggestions")
        
        print()
    
    print("🎉 Journey Complete! Final AI State:")
    print("=" * 40)
    
    # Final model state
    history_length = len(personal_model.user_data_history)
    print(f"📊 Total Data Points: {history_length} days")
    
    # Show final preferences
    final_prefs = personal_model.preference_weights['exercise_preference']
    if final_prefs:
        print(f"🏋️ Final Exercise Preferences:")
        sorted_prefs = sorted(final_prefs.items(), key=lambda x: x[1], reverse=True)
        for exercise, score in sorted_prefs:
            print(f"   {exercise}: {score:.2f}x preference")
    
    # Show performance trend
    if history_length >= 5:
        recent_performance = personal_model.user_data_history['performance_rating'].tail(5).mean()
        print(f"📈 Recent Performance Average: {recent_performance:.1f}/5")
    
    # Generate final personalized workout plan
    print(f"\n🏋️ Generating Final Personalized Workout Plan...")
    final_plan = workout_engine.generate_personalized_workout_plan(
        user_profile['fitness_goal'], 60, ['dumbbells', 'bodyweight'], 'intermediate'
    )
    
    print(f"Weekly Duration: {final_plan['total_weekly_duration']} minutes")
    print(f"Weekly Calories: {final_plan['total_weekly_calories']} calories")
    
    # Show personalization details
    if 'personalization_notes' in final_plan:
        notes = final_plan['personalization_notes']
        if notes.get('preferred_exercises'):
            print(f"✨ Focused on favorites: {', '.join(notes['preferred_exercises'])}")
        if notes.get('recovery_suggestions'):
            print(f"💡 Recovery recommendations: {len(notes['recovery_suggestions'])} tips")
    
    # Save the personalized model
    personal_model.save_personalized_models()
    print(f"\n💾 Personalized models saved for User {user_id}")
    
    return personal_model, workout_engine

def compare_base_vs_personalized():
    """Compare base model vs personalized model recommendations"""
    print("\n🔬 COMPARISON: Base Model vs Personalized Model")
    print("=" * 60)
    
    # Create a user with some data
    user_model, workout_engine = simulate_user_journey("demo_user", days=10)
    
    # Import base models for comparison
    from fitness_models import WorkoutRecommendationEngine as BaseWorkoutEngine
    base_engine = BaseWorkoutEngine()
    
    # Generate plans with both systems
    print("\n📋 BASE MODEL RECOMMENDATIONS:")
    base_plan = base_engine.generate_workout_plan(
        'Weight Loss', 60, ['dumbbells', 'bodyweight'], 'intermediate'
    )
    
    print("Weekly Plan Structure:")
    for day_plan in base_plan['weekly_plan'][:3]:  # Show first 3 days
        if day_plan['type'] != 'Rest':
            exercises = [ex['name'] for ex in day_plan['exercises'][:2]]
            print(f"  Day {day_plan['day']}: {', '.join(exercises)}")
    
    print(f"\n✨ PERSONALIZED MODEL RECOMMENDATIONS:")
    personal_plan = workout_engine.generate_personalized_workout_plan(
        'Weight Loss', 60, ['dumbbells', 'bodyweight'], 'intermediate'
    )
    
    print("Weekly Plan Structure:")
    for day_plan in personal_plan['weekly_plan'][:3]:  # Show first 3 days
        if day_plan['type'] != 'Rest':
            exercises = [ex['name'] for ex in day_plan['exercises'][:2]]
            personalized_markers = ["⭐" if ex.get('personalization_score', 1.0) > 1.0 else "" 
                                   for ex in day_plan['exercises'][:2]]
            exercise_display = [f"{ex}{marker}" for ex, marker in zip(exercises, personalized_markers)]
            print(f"  Day {day_plan['day']}: {', '.join(exercise_display)}")
    
    # Show the differences
    print(f"\n📊 COMPARISON SUMMARY:")
    print(f"Base Model Weekly Duration: {base_plan['total_weekly_duration']} min")
    print(f"Personalized Weekly Duration: {personal_plan['total_weekly_duration']} min")
    print(f"Base Model Weekly Calories: {base_plan['total_weekly_calories']} cal")
    print(f"Personalized Weekly Calories: {personal_plan['total_weekly_calories']} cal")
    
    if 'personalization_notes' in personal_plan:
        notes = personal_plan['personalization_notes']
        print(f"\n🎯 PERSONALIZATION FEATURES:")
        print(f"   Intensity Adjustment: {notes.get('recommended_intensity', 1.0):.2f}x")
        if notes.get('preferred_exercises'):
            print(f"   Favorite Exercises: {', '.join(notes['preferred_exercises'])}")
        if notes.get('recovery_suggestions'):
            print(f"   Recovery Recommendations: {len(notes['recovery_suggestions'])} tips")

def demonstrate_continuous_learning():
    """Show how the model continuously learns and adapts"""
    print("\n🔄 CONTINUOUS LEARNING DEMONSTRATION")
    print("=" * 60)
    
    # Simulate user changing preferences over time
    user_model = PersonalizedFitnessModel("adaptive_user")
    
    # Phase 1: User prefers cardio (Days 1-5)
    print("📅 Phase 1: User prefers cardio workouts")
    for day in range(5):
        workout_data = [
            {'muscle_group': 'Cardio', 'duration_minutes': 25, 'sets': 1, 'reps': 1, 'calories_burned': 200},
            {'muscle_group': 'Core', 'duration_minutes': 15, 'sets': 3, 'reps': 15, 'calories_burned': 80}
        ]
        
        user_model.add_daily_data(
            {'age': 30, 'gender': 'Female', 'height_cm': 165, 'weight_kg': 65, 'activity_level': 'Very Active'},
            workout_data,
            {'steps': 10000, 'avg_heart_rate': 85, 'active_minutes': 40},
            {'calories_consumed': 1800, 'protein_g': 120},
            {'rating': 4, 'energy_level': 4, 'soreness': 2, 'sleep_quality': 4}
        )
    
    # Check preferences after phase 1
    prefs_phase1 = user_model.preference_weights['exercise_preference']
    print(f"   Cardio preference: {prefs_phase1.get('Cardio', 1.0):.2f}x")
    print(f"   Core preference: {prefs_phase1.get('Core', 1.0):.2f}x")
    
    # Phase 2: User switches to strength training (Days 6-10)
    print("\n📅 Phase 2: User switches to strength training")
    for day in range(5):
        workout_data = [
            {'muscle_group': 'Chest', 'duration_minutes': 20, 'sets': 4, 'reps': 12, 'calories_burned': 120},
            {'muscle_group': 'Back', 'duration_minutes': 20, 'sets': 4, 'reps': 12, 'calories_burned': 120}
        ]
        
        user_model.add_daily_data(
            {'age': 30, 'gender': 'Female', 'height_cm': 165, 'weight_kg': 65, 'activity_level': 'Very Active'},
            workout_data,
            {'steps': 8000, 'avg_heart_rate': 90, 'active_minutes': 40},
            {'calories_consumed': 2000, 'protein_g': 140},
            {'rating': 5, 'energy_level': 5, 'soreness': 2, 'sleep_quality': 4}
        )
    
    # Check preferences after phase 2
    prefs_phase2 = user_model.preference_weights['exercise_preference']
    print(f"   Cardio preference: {prefs_phase2.get('Cardio', 1.0):.2f}x")
    print(f"   Chest preference: {prefs_phase2.get('Chest', 1.0):.2f}x")
    print(f"   Back preference: {prefs_phase2.get('Back', 1.0):.2f}x")
    
    # Phase 3: Model retraining occurs
    print("\n🧠 Phase 3: Model adapts to new preferences")
    print(f"   Data points collected: {len(user_model.user_data_history)}")
    print(f"   Intensity preference: {user_model.preference_weights['intensity_preference']:.2f}x")
    print(f"   Recovery time: {user_model.preference_weights['recovery_time']:.2f}x")
    
    # Generate recommendations showing adaptation
    workout_engine = PersonalizedWorkoutRecommendationEngine(user_model)
    adapted_plan = workout_engine.generate_personalized_workout_plan(
        'Muscle Gain', 50, ['dumbbells', 'barbell'], 'intermediate'
    )
    
    print(f"\n🎯 Adapted Recommendations:")
    if 'personalization_notes' in adapted_plan:
        notes = adapted_plan['personalization_notes']
        if notes.get('preferred_exercises'):
            print(f"   Now focusing on: {', '.join(notes['preferred_exercises'])}")
        print(f"   Intensity level: {notes.get('recommended_intensity', 1.0):.2f}x")

if __name__ == "__main__":
    print("🤖 PERSONALIZED FITNESS AI DEMONSTRATION")
    print("This demo shows how the AI learns from user data and adapts recommendations\n")
    
    # Demo 1: User journey
    simulate_user_journey("demo_user_1", days=14)
    
    # Demo 2: Base vs Personalized comparison
    compare_base_vs_personalized()
    
    # Demo 3: Continuous learning
    demonstrate_continuous_learning()
    
    print("\n🎉 DEMO COMPLETE!")
    print("Key Features Demonstrated:")
    print("✅ Daily data collection and learning")
    print("✅ Exercise preference tracking")
    print("✅ Performance-based intensity adjustment")
    print("✅ Recovery time optimization")
    print("✅ Personalized workout generation")
    print("✅ Continuous model adaptation")
    print("✅ User-specific model persistence")
    
    print(f"\n📁 Personalized models saved in: personalized_models/")
    print("Run the enhanced Streamlit app: streamlit run personalized_fitness_app.py")

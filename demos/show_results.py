#!/usr/bin/env python3
"""
Display the results of the personalized fitness model training
"""

from personalized_models import PersonalizedFitnessModel, PersonalizedWorkoutRecommendationEngine
import pandas as pd

def show_model_results():
    """Display the learned preferences and model state"""
    
    # Load the trained personalized model
    model = PersonalizedFitnessModel('demo_user_1')
    
    if model.load_personalized_models():
        print("🤖 PERSONALIZED FITNESS MODEL RESULTS")
        print("=" * 50)
        
        # Basic model info
        print(f"👤 User ID: {model.user_id}")
        print(f"📅 Training Days: {len(model.user_data_history)} days")
        print(f"🔄 Last Retrain: {model.last_retrain_date}")
        
        # Show data collection timeline
        if len(model.user_data_history) > 0:
            print(f"\n📊 DATA COLLECTION TIMELINE:")
            print(f"   First Day: {model.user_data_history['date'].iloc[0]}")
            print(f"   Last Day: {model.user_data_history['date'].iloc[-1]}")
            
            # Performance metrics
            avg_performance = model.user_data_history['performance_rating'].mean()
            avg_energy = model.user_data_history['energy_level'].mean()
            avg_soreness = model.user_data_history['muscle_soreness'].mean()
            
            print(f"\n📈 PERFORMANCE SUMMARY:")
            print(f"   Average Performance: {avg_performance:.1f}/5")
            print(f"   Average Energy Level: {avg_energy:.1f}/5") 
            print(f"   Average Muscle Soreness: {avg_soreness:.1f}/5")
            
            # Activity summary
            avg_steps = model.user_data_history['steps'].mean()
            avg_duration = model.user_data_history['workout_duration'].mean()
            completion_rate = (model.user_data_history['workout_completed'].sum() / len(model.user_data_history)) * 100
            
            print(f"\n🏃 ACTIVITY SUMMARY:")
            print(f"   Average Daily Steps: {avg_steps:.0f}")
            print(f"   Average Workout Duration: {avg_duration:.0f} minutes")
            print(f"   Workout Completion Rate: {completion_rate:.1f}%")
        
        # Exercise preferences learned
        print(f"\n💪 LEARNED EXERCISE PREFERENCES:")
        exercise_prefs = model.preference_weights['exercise_preference']
        if exercise_prefs:
            sorted_prefs = sorted(exercise_prefs.items(), key=lambda x: x[1], reverse=True)
            for exercise, preference in sorted_prefs:
                enthusiasm = "🔥" if preference > 1.5 else "👍" if preference > 1.2 else "👌"
                print(f"   {exercise}: {preference:.2f}x {enthusiasm}")
        else:
            print("   No exercise preferences learned yet")
        
        # Adaptive preferences
        print(f"\n🎯 ADAPTIVE PREFERENCES:")
        print(f"   Intensity Preference: {model.preference_weights['intensity_preference']:.2f}x")
        print(f"   Recovery Time Needs: {model.preference_weights['recovery_time']:.2f}x")
        
        # Time preferences
        time_prefs = model.preference_weights.get('time_preference', {})
        if time_prefs:
            print(f"   Preferred Workout Times: {', '.join(time_prefs.keys())}")
        
        # Generate current recommendations
        print(f"\n🎯 CURRENT PERSONALIZED RECOMMENDATIONS:")
        recommendations = model.get_personalized_recommendations(
            'Weight Loss', ['dumbbells', 'bodyweight'], 'intermediate'
        )
        
        if recommendations.get('preferred_exercises'):
            print(f"   Focus On: {', '.join(recommendations['preferred_exercises'][:3])}")
        
        print(f"   Recommended Intensity: {recommendations.get('recommended_intensity', 1.0):.2f}x")
        
        if recommendations.get('optimal_workout_time'):
            print(f"   Best Workout Time: {recommendations['optimal_workout_time'].title()}")
        
        if recommendations.get('recovery_suggestions'):
            print(f"   Recovery Suggestions: {len(recommendations['recovery_suggestions'])} tips")
            for i, suggestion in enumerate(recommendations['recovery_suggestions'][:2], 1):
                print(f"      {i}. {suggestion}")
        
        # Show model evolution over time
        if len(model.user_data_history) >= 5:
            print(f"\n📈 LEARNING PROGRESSION:")
            
            # Early performance vs recent performance
            early_perf = model.user_data_history['performance_rating'].head(3).mean()
            recent_perf = model.user_data_history['performance_rating'].tail(3).mean()
            improvement = recent_perf - early_perf
            
            print(f"   Early Performance (Days 1-3): {early_perf:.1f}/5")
            print(f"   Recent Performance (Last 3): {recent_perf:.1f}/5")
            if improvement > 0:
                print(f"   Improvement: +{improvement:.1f} points 📈")
            elif improvement < 0:
                print(f"   Change: {improvement:.1f} points 📉")
            else:
                print(f"   Performance: Stable ➡️")
        
        # Generate personalized workout plan
        workout_engine = PersonalizedWorkoutRecommendationEngine(model)
        print(f"\n🏋️ SAMPLE PERSONALIZED WORKOUT PLAN:")
        
        plan = workout_engine.generate_personalized_workout_plan(
            'Weight Loss', 60, ['dumbbells', 'bodyweight'], 'intermediate'
        )
        
        print(f"   Weekly Duration: {plan['total_weekly_duration']} minutes")
        print(f"   Weekly Calories: {plan['total_weekly_calories']} calories")
        
        # Show first 3 days of the plan
        print(f"   Sample Days:")
        for day in plan['weekly_plan'][:3]:
            if day['type'] != 'Rest':
                exercises = [ex['name'] for ex in day['exercises'][:2]]
                personalized = sum(1 for ex in day['exercises'] if ex.get('personalization_score', 1.0) > 1.0)
                star = f" (⭐{personalized} personalized)" if personalized > 0 else ""
                print(f"      Day {day['day']}: {', '.join(exercises)}{star}")
            else:
                print(f"      Day {day['day']}: Rest Day 🛌")
        
        print(f"\n🧠 AI MODEL STATUS:")
        print(f"   Incremental Learning: ✅ Active")
        print(f"   Full Model Training: {'✅ Complete' if len(model.user_data_history) >= 7 else '⏳ Needs more data'}")
        print(f"   Personalization Level: {'🔥 High' if len(model.user_data_history) >= 10 else '👍 Medium' if len(model.user_data_history) >= 5 else '🆕 Building'}")
        
        # Body fat tracking if available
        body_fat_measurements = model.user_data_history['actual_body_fat'].dropna()
        if len(body_fat_measurements) >= 2:
            initial_bf = body_fat_measurements.iloc[0]
            latest_bf = body_fat_measurements.iloc[-1]
            change = latest_bf - initial_bf
            print(f"\n📏 BODY COMPOSITION TRACKING:")
            print(f"   Initial Body Fat: {initial_bf:.1f}%")
            print(f"   Latest Body Fat: {latest_bf:.1f}%")
            if change < 0:
                print(f"   Progress: {abs(change):.1f}% reduction! 🎉")
            elif change > 0:
                print(f"   Change: +{change:.1f}% 📊")
            else:
                print(f"   Status: Stable 💚")
    
    else:
        print("❌ No personalized model found for demo_user_1")
        print("Run 'python demo_personalized_learning.py' first to train the model")

if __name__ == "__main__":
    show_model_results()

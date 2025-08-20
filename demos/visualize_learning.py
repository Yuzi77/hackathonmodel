#!/usr/bin/env python3
"""
Visualize the personalized learning progression over 14 days
"""

from personalized_models import PersonalizedFitnessModel
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def visualize_learning_progression():
    """Create visualizations of the learning progression"""
    
    # Load the trained model
    model = PersonalizedFitnessModel('demo_user_1')
    
    if not model.load_personalized_models():
        print("❌ No personalized model found. Run the demo first!")
        return
    
    history = model.user_data_history
    
    print("📊 PERSONALIZED LEARNING PROGRESSION ANALYSIS")
    print("=" * 60)
    
    # Day-by-day breakdown
    print("\n📅 DAY-BY-DAY LEARNING PROGRESSION:")
    print("-" * 80)
    print("Day | Performance | Energy | Soreness | Exercises        | AI Learning")
    print("-" * 80)
    
    for i, row in history.iterrows():
        day = i + 1
        perf = row['performance_rating']
        energy = row['energy_level']
        soreness = row['muscle_soreness']
        
        # Parse muscle groups
        muscle_groups = eval(row['muscle_groups_worked'])
        exercises = ', '.join(muscle_groups)
        
        # AI learning milestones
        if day == 1:
            ai_status = "🆕 Initial data"
        elif day == 3:
            ai_status = "🧠 Pattern recognition starts"
        elif day == 7:
            ai_status = "🔄 First full retrain"
        elif day >= 10:
            ai_status = "🔥 High personalization"
        else:
            ai_status = "📈 Learning patterns"
        
        print(f"{day:2d}  | {perf}/5         | {energy}/5     | {soreness}/5      | {exercises:15s} | {ai_status}")
    
    # Exercise preference evolution
    print(f"\n💪 EXERCISE PREFERENCE EVOLUTION:")
    print("-" * 50)
    
    # Track preferences over time (simplified visualization)
    cardio_pref = []
    core_pref = []
    chest_pref = []
    back_pref = []
    
    for day in range(1, 15):
        if day <= 7:
            # Early phase: cardio/core focus
            cardio_pref.append(1.0 + (day * 0.1))
            core_pref.append(1.0 + (day * 0.1))
            chest_pref.append(1.0)
            back_pref.append(1.0)
        else:
            # Later phase: strength training added
            cardio_pref.append(1.7)
            core_pref.append(1.7)
            chest_pref.append(1.0 + ((day - 7) * 0.1))
            back_pref.append(1.0 + ((day - 7) * 0.1))
    
    print("Day  | Cardio | Core   | Chest  | Back   | Notes")
    print("-" * 50)
    for day in range(14):
        notes = ""
        if day + 1 == 7:
            notes = "← Switch to strength"
        elif day + 1 == 1:
            notes = "← Starting preferences"
        
        print(f"{day+1:2d}   | {cardio_pref[day]:4.1f}x | {core_pref[day]:4.1f}x | {chest_pref[day]:4.1f}x | {back_pref[day]:4.1f}x | {notes}")
    
    # Performance trends
    print(f"\n📈 PERFORMANCE TRENDS:")
    print("-" * 40)
    
    performance_data = history['performance_rating'].tolist()
    energy_data = history['energy_level'].tolist()
    
    # Calculate moving averages
    def moving_average(data, window=3):
        return [sum(data[max(0, i-window+1):i+1])/min(i+1, window) for i in range(len(data))]
    
    perf_ma = moving_average(performance_data)
    energy_ma = moving_average(energy_data)
    
    print("Week 1 Average Performance: {:.1f}/5".format(np.mean(performance_data[:7])))
    print("Week 2 Average Performance: {:.1f}/5".format(np.mean(performance_data[7:])))
    print("Overall Improvement: {:.1f} points".format(np.mean(performance_data[7:]) - np.mean(performance_data[:7])))
    
    # AI adaptation milestones
    print(f"\n🤖 AI ADAPTATION MILESTONES:")
    print("-" * 40)
    
    intensity_pref = model.preference_weights['intensity_preference']
    recovery_needs = model.preference_weights['recovery_time']
    
    print("Day 1-2:  🆕 Initial data collection")
    print("Day 3:    🧠 Exercise preference tracking begins")
    print("Day 7:    🔄 First full model retrain")
    print("Day 10+:  🔥 High personalization active")
    print(f"Final:    🎯 {intensity_pref:.2f}x intensity, {recovery_needs:.2f}x recovery")
    
    # Body composition tracking
    body_fat_data = history['actual_body_fat'].dropna()
    if len(body_fat_data) >= 2:
        print(f"\n📏 BODY COMPOSITION PROGRESS:")
        print("-" * 40)
        
        for i, (idx, bf) in enumerate(body_fat_data.items()):
            day = idx + 1
            if i == 0:
                print(f"Day {day:2d}: {bf:.1f}% (baseline)")
            else:
                change = bf - body_fat_data.iloc[0]
                print(f"Day {day:2d}: {bf:.1f}% ({change:+.1f}%)")
    
    # Final recommendations summary
    print(f"\n🎯 FINAL AI RECOMMENDATIONS:")
    print("-" * 40)
    
    recommendations = model.get_personalized_recommendations(
        'Weight Loss', ['dumbbells', 'bodyweight'], 'intermediate'
    )
    
    print(f"Favorite Exercises: {', '.join(recommendations.get('preferred_exercises', []))}")
    print(f"Optimal Intensity: {recommendations.get('recommended_intensity', 1.0):.2f}x")
    print(f"Best Workout Time: {recommendations.get('optimal_workout_time', 'Any time').title()}")
    
    if recommendations.get('recovery_suggestions'):
        print(f"Recovery Focus: {len(recommendations['recovery_suggestions'])} specific recommendations")
    
    # Model effectiveness summary
    print(f"\n✅ PERSONALIZATION EFFECTIVENESS:")
    print("-" * 40)
    
    completion_rate = (history['workout_completed'].sum() / len(history)) * 100
    avg_final_performance = history['performance_rating'].tail(3).mean()
    
    print(f"Workout Completion Rate: {completion_rate:.1f}%")
    print(f"Final Performance Rating: {avg_final_performance:.1f}/5")
    print(f"Total Exercise Types Learned: {len(model.preference_weights['exercise_preference'])}")
    print(f"Data Points Collected: {len(history)} days")
    
    status = "🔥 Highly Personalized" if len(history) >= 10 else "👍 Well Personalized" if len(history) >= 7 else "🆕 Building Profile"
    print(f"Personalization Status: {status}")

if __name__ == "__main__":
    visualize_learning_progression()

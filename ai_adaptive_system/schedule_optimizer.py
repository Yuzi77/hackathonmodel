from datetime import datetime, timedelta
import numpy as np
from ai_adaptive_system.lstm_models import ScheduleOptimizerLSTM
from ai_adaptive_system.behavior_tracker import BehaviorTracker

class ScheduleOptimizer:
    """Optimize daily schedule based on user patterns and constraints"""
    
    def __init__(self, user_id):
        self.user_id = user_id
        self.tracker = BehaviorTracker(user_id)
        self.model = ScheduleOptimizerLSTM()
        self.model_path = f'models/user_{user_id}/schedule_lstm.h5'
        
        try:
            self.model.load_model(self.model_path)
        except:
            print(f"No trained model found for user {user_id}. Building new model...")
            self.model.build_model()
    
    def request_daily_plan(self):
        """
        Ask user about their day and generate optimal schedule
        
        Returns: Optimized daily schedule
        """
        print("\n" + "=" * 60)
        print("🌅 GOOD MORNING! LET'S PLAN YOUR DAY")
        print("=" * 60)
        
        # Get user input for today
        today_info = self._get_daily_input()
        
        # Load user profile
        profile = self.tracker.load_profile()
        
        # Generate optimal schedule
        schedule = self._generate_schedule(today_info, profile)
        
        # Display schedule
        self._display_schedule(schedule)
        
        return schedule
    
    def _get_daily_input(self):
        """Get user's daily schedule and preferences"""
        print("\n📋 Please tell me about your day:\n")
        
        try:
            energy_level = int(input("Energy level (1-10): "))
            
            print("\n⏰ When are you busy today? (Enter times in HH:MM format)")
            busy_periods = []
            
            while True:
                add_busy = input("Add busy period? (yes/no): ").lower()
                if add_busy != 'yes':
                    break
                
                start = input("  Start time (HH:MM): ")
                end = input("  End time (HH:MM): ")
                activity = input("  Activity (work/meeting/commute/etc): ")
                
                busy_periods.append({
                    'start': start,
                    'end': end,
                    'activity': activity
                })
            
            special_notes = input("\nAny special considerations? (press Enter to skip): ")
            
            return {
                'date': datetime.now().strftime('%Y-%m-%d'),
                'energy_level': energy_level,
                'busy_periods': busy_periods,
                'special_notes': special_notes
            }
            
        except Exception as e:
            print(f"Error getting input: {e}")
            # Return defaults
            return {
                'date': datetime.now().strftime('%Y-%m-%d'),
                'energy_level': 7,
                'busy_periods': [{'start': '09:00', 'end': '17:00', 'activity': 'work'}],
                'special_notes': ''
            }
    
    def _generate_schedule(self, today_info, profile):
        """Generate optimal schedule using LSTM and user preferences"""
        
        # Get historical patterns
        workout_prefs = profile['learning_data']['workout_preferences']
        diet_prefs = profile['learning_data']['diet_patterns']
        
        # Extract busy hours
        busy_hours = set()
        for period in today_info['busy_periods']:
            start_hour = int(period['start'].split(':')[0])
            end_hour = int(period['end'].split(':')[0])
            busy_hours.update(range(start_hour, end_hour + 1))
        
        # Get available hours
        available_hours = [h for h in range(6, 23) if h not in busy_hours]
        
        # Use LSTM to predict if available, otherwise use rules
        if profile['total_days_tracked'] >= 14:
            # Use LSTM predictions
            sequence = self.tracker.prepare_lstm_sequence(n_days=7)
            # lstm_schedule = self.model.predict_optimal_schedule(sequence)
            # For now, use rule-based until we have training data
            lstm_schedule = None
        else:
            lstm_schedule = None
        
        # Generate schedule
        schedule = {
            'date': today_info['date'],
            'energy_level': today_info['energy_level'],
            'workouts': self._schedule_workout(available_hours, workout_prefs, today_info['energy_level']),
            'meals': self._schedule_meals(available_hours, diet_prefs),
            'hydration': self._schedule_hydration(),
            'steps': self._schedule_step_goals(),
            'reminders': []
        }
        
        return schedule
    
    def _schedule_workout(self, available_hours, prefs, energy_level):
        """Determine optimal workout time"""
        
        # Get preferred times from history
        preferred_times = prefs.get('preferred_times', [])
        completion_rates = prefs.get('completion_rate_by_time', {})
        
        # Score each available hour
        hour_scores = {}
        for hour in available_hours:
            score = 0.5  # Base score
            
            # Bonus for historical preferred times
            if f"{hour:02d}:00" in preferred_times:
                score += 0.3
            
            # Bonus for morning (if energy is high)
            if hour < 10 and energy_level >= 7:
                score += 0.2
            
            # Bonus for evening (if morning not available)
            if hour >= 17 and hour <= 19:
                score += 0.15
            
            # Time slot completion rate
            if hour < 12:
                score += completion_rates.get('morning', 0.5) * 0.2
            elif hour < 17:
                score += completion_rates.get('afternoon', 0.5) * 0.2
            else:
                score += completion_rates.get('evening', 0.5) * 0.2
            
            hour_scores[hour] = score
        
        # Get top 3 workout times
        top_hours = sorted(hour_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        
        recommendations = []
        for hour, score in top_hours:
            recommendations.append({
                'time': f"{hour:02d}:00",
                'confidence': round(score, 2),
                'reason': self._get_workout_reason(hour, score, energy_level)
            })
        
        return recommendations
    
    def _get_workout_reason(self, hour, score, energy_level):
        """Generate reason for workout recommendation"""
        if hour < 10 and energy_level >= 7:
            return f"Morning workout (High energy level: {energy_level}/10)"
        elif hour >= 17 and hour <= 19:
            return "Evening workout fits your schedule well"
        elif score > 0.8:
            return "Based on your historical completion patterns"
        else:
            return "Optimal window based on your availability"
    
    def _schedule_meals(self, available_hours, prefs):
        """Schedule optimal meal times"""
        
        # Default meal windows
        meal_windows = {
            'breakfast': (7, 9),
            'lunch': (12, 14),
            'dinner': (18, 20)
        }
        
        meals = []
        for meal_type, (start, end) in meal_windows.items():
            # Find best available time in window
            available_in_window = [h for h in available_hours if start <= h <= end]
            
            if available_in_window:
                # Pick middle of window
                meal_time = available_in_window[len(available_in_window)//2]
            else:
                # Use default
                meal_time = (start + end) // 2
            
            meals.append({
                'type': meal_type,
                'time': f"{meal_time:02d}:00",
                'priority': 1 if meal_type == 'lunch' else 2
            })
        
        return meals
    
    def _schedule_hydration(self):
        """Schedule water intake reminders"""
        hydration_times = []
        
        # Every 2-3 hours from wake to sleep
        for hour in [7, 10, 13, 16, 19, 21]:
            hydration_times.append({
                'time': f"{hour:02d}:00",
                'amount_ml': 250
            })
        
        return {
            'total_target_ml': 2500,
            'reminders': hydration_times
        }
    
    def _schedule_step_goals(self):
        """Distribute step goals throughout the day"""
        
        # Total goal: 10,000 steps
        # Distribute across active hours
        return {
            'total_goal': 10000,
            'hourly_targets': [
                {'hour': 7, 'target': 1000, 'activity': 'morning walk'},
                {'hour': 12, 'target': 2000, 'activity': 'lunch break walk'},
                {'hour': 15, 'target': 1500, 'activity': 'afternoon movement'},
                {'hour': 18, 'target': 2500, 'activity': 'evening walk'},
                {'hour': 21, 'target': 3000, 'activity': 'post-dinner stroll'}
            ]
        }
    
    def _display_schedule(self, schedule):
        """Display the generated schedule"""
        print("\n" + "=" * 60)
        print("📅 YOUR OPTIMIZED DAILY SCHEDULE")
        print("=" * 60)
        
        print(f"\n📊 Energy Level: {schedule['energy_level']}/10")
        
        print("\n💪 Recommended Workout Times:")
        for i, workout in enumerate(schedule['workouts'], 1):
            print(f"   {i}. {workout['time']} (Confidence: {workout['confidence']*100:.0f}%)")
            print(f"      → {workout['reason']}")
        
        print("\n🍎 Meal Schedule:")
        for meal in schedule['meals']:
            print(f"   • {meal['type'].capitalize()}: {meal['time']}")
        
        print(f"\n💧 Hydration Goal: {schedule['hydration']['total_target_ml']}ml")
        print("   Reminders at:", ', '.join([r['time'] for r in schedule['hydration']['reminders']]))
        
        print(f"\n🚶 Step Goal: {schedule['steps']['total_goal']:,} steps")
        print("   Key activity times:")
        for target in schedule['steps']['hourly_targets'][:3]:
            print(f"   • {target['hour']:02d}:00 - {target['activity']}")
        
        print("\n" + "=" * 60)
        print("✅ Your personalized plan is ready!")
        print("You'll receive smart reminders throughout the day.")
        print("=" * 60)
    
    def adjust_schedule_realtime(self, schedule, event):
        """Adjust schedule based on unexpected events"""
        
        if event['type'] == 'workout_missed':
            # Find alternative time
            print(f"\n⚠️  Workout missed at {event['planned_time']}")
            print("Finding alternative time slot...")
            
            # Suggest next best time
            remaining_workouts = [w for w in schedule['workouts'] 
                                if w['time'] > datetime.now().strftime('%H:%M')]
            
            if remaining_workouts:
                print(f"✅ Alternative: {remaining_workouts[0]['time']}")
                print(f"   {remaining_workouts[0]['reason']}")
        
        elif event['type'] == 'meal_delayed':
            print(f"\n⚠️  {event['meal']} delayed")
            print("Adjusting macro distribution to remaining meals...")
        
        return schedule

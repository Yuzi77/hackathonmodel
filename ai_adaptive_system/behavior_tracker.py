import json
import os
from datetime import datetime, timedelta
import numpy as np

class BehaviorTracker:
    """Track and store user behavior patterns"""
    
    def __init__(self, user_id, data_dir='user_data'):
        self.user_id = user_id
        self.data_dir = data_dir
        self.user_path = os.path.join(data_dir, f'user_{user_id}')
        self.daily_logs_path = os.path.join(self.user_path, 'daily_logs')
        self.profile_path = os.path.join(self.user_path, 'behavior_profile.json')
        
        self._initialize_storage()
    
    def _initialize_storage(self):
        """Create user data directories"""
        os.makedirs(self.daily_logs_path, exist_ok=True)
        
        if not os.path.exists(self.profile_path):
            self._create_initial_profile()
    
    def _create_initial_profile(self):
        """Create initial behavior profile"""
        initial_profile = {
            'user_id': self.user_id,
            'created_at': datetime.now().isoformat(),
            'learning_data': {
                'workout_preferences': {
                    'preferred_times': [],
                    'completion_rate_by_time': {},
                    'preferred_duration': 45,
                    'preferred_types': []
                },
                'diet_patterns': {
                    'meal_timing_consistency': 0.0,
                    'macro_adherence': 0.0,
                    'preferred_foods': [],
                    'hunger_peaks': []
                },
                'hydration_patterns': {
                    'avg_daily_intake': 0.0,
                    'drinking_times': [],
                    'reminder_response_rate': 0.0
                },
                'step_patterns': {
                    'avg_daily_steps': 0,
                    'peak_activity_hours': [],
                    'sedentary_hours': []
                }
            },
            'total_days_tracked': 0,
            'last_updated': datetime.now().isoformat()
        }
        
        self._save_profile(initial_profile)
    
    def log_daily_data(self, date, data):
        """
        Log daily data for a user
        
        Args:
            date: str in format 'YYYY-MM-DD'
            data: dict containing daily log data
        """
        log_file = os.path.join(self.daily_logs_path, f'{date}.json')
        
        daily_log = {
            'date': date,
            'user_id': self.user_id,
            'timestamp': datetime.now().isoformat(),
            **data
        }
        
        with open(log_file, 'w') as f:
            json.dump(daily_log, f, indent=2)
        
        # Update behavior profile
        self._update_profile_from_log(daily_log)
        
        return daily_log
    
    def get_daily_log(self, date):
        """Retrieve daily log for specific date"""
        log_file = os.path.join(self.daily_logs_path, f'{date}.json')
        
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                return json.load(f)
        return None
    
    def get_last_n_days(self, n=7):
        """Get logs for last n days"""
        logs = []
        today = datetime.now()
        
        for i in range(n):
            date = (today - timedelta(days=i)).strftime('%Y-%m-%d')
            log = self.get_daily_log(date)
            if log:
                logs.append(log)
        
        return logs[::-1]  # Reverse to chronological order
    
    def _update_profile_from_log(self, daily_log):
        """Update behavior profile based on new daily log"""
        profile = self.load_profile()
        
        # Update workout preferences
        if 'workouts' in daily_log and daily_log['workouts']:
            for workout in daily_log['workouts']:
                if workout.get('completed'):
                    workout_time = workout['time']
                    hour = int(workout_time.split(':')[0])
                    
                    # Track preferred times
                    if f"{hour:02d}:00" not in profile['learning_data']['workout_preferences']['preferred_times']:
                        profile['learning_data']['workout_preferences']['preferred_times'].append(f"{hour:02d}:00")
                    
                    # Update completion rates
                    time_slot = 'morning' if hour < 12 else ('afternoon' if hour < 17 else 'evening')
                    current_rate = profile['learning_data']['workout_preferences']['completion_rate_by_time'].get(time_slot, 0.5)
                    adherence = workout.get('adherence_score', 1.0)
                    # Moving average
                    profile['learning_data']['workout_preferences']['completion_rate_by_time'][time_slot] = \
                        (current_rate * 0.9) + (adherence * 0.1)
        
        # Update diet patterns
        if 'meals' in daily_log:
            meals = daily_log['meals']
            if meals:
                # Calculate meal timing consistency
                meal_times = [int(m['time'].split(':')[0]) for m in meals]
                if len(meal_times) > 0:
                    consistency = 1.0 / (1.0 + np.std(meal_times))
                    profile['learning_data']['diet_patterns']['meal_timing_consistency'] = \
                        (profile['learning_data']['diet_patterns']['meal_timing_consistency'] * 0.9) + (consistency * 0.1)
                
                # Track macro adherence
                adherence_scores = [m.get('adherence_to_plan', 0.8) for m in meals]
                avg_adherence = np.mean(adherence_scores)
                profile['learning_data']['diet_patterns']['macro_adherence'] = \
                    (profile['learning_data']['diet_patterns']['macro_adherence'] * 0.9) + (avg_adherence * 0.1)
        
        # Update hydration patterns
        if 'water_intake' in daily_log and daily_log['water_intake']:
            total_water = sum(w['amount_ml'] for w in daily_log['water_intake']) / 1000  # Convert to liters
            profile['learning_data']['hydration_patterns']['avg_daily_intake'] = \
                (profile['learning_data']['hydration_patterns']['avg_daily_intake'] * 0.9) + (total_water * 0.1)
            
            drinking_times = [int(w['time'].split(':')[0]) for w in daily_log['water_intake']]
            for hour in drinking_times:
                time_str = f"{hour:02d}:00"
                if time_str not in profile['learning_data']['hydration_patterns']['drinking_times']:
                    profile['learning_data']['hydration_patterns']['drinking_times'].append(time_str)
        
        # Update step patterns
        if 'steps' in daily_log:
            total_steps = daily_log['steps'].get('total', 0)
            profile['learning_data']['step_patterns']['avg_daily_steps'] = \
                int((profile['learning_data']['step_patterns']['avg_daily_steps'] * 0.9) + (total_steps * 0.1))
            
            # Analyze hourly steps to find peak activity
            if 'hourly' in daily_log['steps']:
                hourly = daily_log['steps']['hourly']
                peak_hours = np.argsort(hourly)[-3:]  # Top 3 active hours
                profile['learning_data']['step_patterns']['peak_activity_hours'] = peak_hours.tolist()
                
                # Find sedentary hours (< 100 steps/hour)
                sedentary = [i for i, steps in enumerate(hourly) if steps < 100]
                profile['learning_data']['step_patterns']['sedentary_hours'] = sedentary
        
        # Update metadata
        profile['total_days_tracked'] += 1
        profile['last_updated'] = datetime.now().isoformat()
        
        self._save_profile(profile)
    
    def load_profile(self):
        """Load behavior profile"""
        with open(self.profile_path, 'r') as f:
            return json.load(f)
    
    def _save_profile(self, profile):
        """Save behavior profile"""
        with open(self.profile_path, 'w') as f:
            json.dump(profile, f, indent=2)
    
    def get_workout_completion_stats(self):
        """Get workout completion statistics"""
        logs = self.get_last_n_days(30)
        
        total_workouts = 0
        completed_workouts = 0
        times_completed = {}
        
        for log in logs:
            if 'workouts' in log:
                for workout in log['workouts']:
                    total_workouts += 1
                    if workout.get('completed'):
                        completed_workouts += 1
                        hour = int(workout['time'].split(':')[0])
                        times_completed[hour] = times_completed.get(hour, 0) + 1
        
        completion_rate = completed_workouts / total_workouts if total_workouts > 0 else 0
        
        return {
            'total_workouts_planned': total_workouts,
            'completed': completed_workouts,
            'completion_rate': completion_rate,
            'best_times': sorted(times_completed.items(), key=lambda x: x[1], reverse=True)[:3]
        }
    
    def get_diet_adherence_stats(self):
        """Get diet adherence statistics"""
        logs = self.get_last_n_days(30)
        
        adherence_scores = []
        calorie_variance = []
        
        for log in logs:
            if 'meals' in log:
                for meal in log['meals']:
                    if 'adherence_to_plan' in meal:
                        adherence_scores.append(meal['adherence_to_plan'])
        
        avg_adherence = np.mean(adherence_scores) if adherence_scores else 0
        
        return {
            'avg_adherence': avg_adherence,
            'total_meals_logged': len(adherence_scores),
            'adherence_trend': 'improving' if avg_adherence > 0.75 else 'needs_attention'
        }
    
    def prepare_lstm_sequence(self, n_days=14):
        """
        Prepare sequence data for LSTM models
        
        Returns sequences formatted for LSTM input
        """
        logs = self.get_last_n_days(n_days)
        
        workout_sequence = []
        diet_sequence = []
        
        for log in logs:
            # Extract features for each day
            day_features = self._extract_day_features(log)
            workout_sequence.append(day_features['workout'])
            diet_sequence.append(day_features['diet'])
        
        return {
            'workout': np.array(workout_sequence),
            'diet': np.array(diet_sequence)
        }
    
    def _extract_day_features(self, log):
        """Extract numerical features from daily log"""
        date = datetime.fromisoformat(log['timestamp'])
        
        # Workout features
        workout_completed = 0
        workout_time = 12  # Default noon
        workout_duration = 0
        workout_intensity = 0
        
        if 'workouts' in log and log['workouts']:
            workout = log['workouts'][0]
            workout_completed = 1 if workout.get('completed') else 0
            workout_time = int(workout['time'].split(':')[0])
            workout_duration = workout.get('duration', 0)
            intensity_map = {'low': 0.3, 'medium': 0.6, 'high': 0.9}
            workout_intensity = intensity_map.get(workout.get('intensity', 'medium'), 0.6)
        
        # Diet features
        total_calories = 0
        total_protein = 0
        avg_adherence = 0
        
        if 'meals' in log and log['meals']:
            meals = log['meals']
            total_calories = sum(m.get('calories', 0) for m in meals)
            total_protein = sum(m.get('protein', 0) for m in meals)
            adherence_scores = [m.get('adherence_to_plan', 0.8) for m in meals]
            avg_adherence = np.mean(adherence_scores)
        
        # Steps
        total_steps = log.get('steps', {}).get('total', 0)
        
        workout_features = [
            date.weekday() / 7,  # Normalized day of week
            workout_time / 24,   # Normalized hour
            workout_completed,
            workout_duration / 120,  # Normalized to 2 hours
            workout_intensity,
            total_steps / 15000,  # Normalized to 15k steps
            0.5,  # Placeholder for weather
            0.5,  # Placeholder for stress level
            0.75,  # Placeholder for sleep quality
            0,  # Placeholder for other features...
            0, 0, 0, 0, 0
        ]
        
        diet_features = [
            date.weekday() / 7,
            workout_time / 24,
            total_calories / 3000,
            total_protein / 200,
            avg_adherence,
            0.5,  # Placeholder features...
            0, 0, 0, 0, 0, 0
        ]
        
        return {
            'workout': workout_features,
            'diet': diet_features
        }

from datetime import datetime, timedelta
import json
from ai_adaptive_system.behavior_tracker import BehaviorTracker

class SmartAlertSystem:
    """Context-aware alert and reminder system"""
    
    def __init__(self, user_id):
        self.user_id = user_id
        self.tracker = BehaviorTracker(user_id)
        self.alert_history = []
        self.dismissed_count = {}
    
    def check_and_send_alerts(self, schedule, current_time=None):
        """
        Check what alerts should be sent based on current time and schedule
        
        Args:
            schedule: Daily schedule from ScheduleOptimizer
            current_time: datetime object (defaults to now)
        """
        if current_time is None:
            current_time = datetime.now()
        
        alerts = []
        
        # Check context (don't disturb)
        if self._is_do_not_disturb(current_time, schedule):
            return []
        
        # Check workout reminders
        workout_alerts = self._check_workout_reminders(schedule, current_time)
        alerts.extend(workout_alerts)
        
        # Check meal reminders
        meal_alerts = self._check_meal_reminders(schedule, current_time)
        alerts.extend(meal_alerts)
        
        # Check hydration reminders
        hydration_alerts = self._check_hydration_reminders(schedule, current_time)
        alerts.extend(hydration_alerts)
        
        # Check step count reminders
        step_alerts = self._check_step_reminders(schedule, current_time)
        alerts.extend(step_alerts)
        
        # Check protein intake
        protein_alerts = self._check_protein_reminders(schedule, current_time)
        alerts.extend(protein_alerts)
        
        return alerts
    
    def _is_do_not_disturb(self, current_time, schedule):
        """Check if user is in do-not-disturb period"""
        profile = self.tracker.load_profile()
        
        # Get last 7 days logs to determine sleep schedule
        logs = self.tracker.get_last_n_days(7)
        
        # Estimate sleep hours (default 23:00 - 07:00)
        sleep_start = 23
        sleep_end = 7
        
        if logs:
            # Calculate average sleep times from logs
            wake_times = []
            sleep_times = []
            for log in logs:
                if 'schedule' in log:
                    if 'wake_time' in log['schedule']:
                        wake_times.append(int(log['schedule']['wake_time'].split(':')[0]))
                    if 'sleep_time' in log['schedule']:
                        sleep_times.append(int(log['schedule']['sleep_time'].split(':')[0]))
            
            if wake_times:
                sleep_end = int(sum(wake_times) / len(wake_times))
            if sleep_times:
                sleep_start = int(sum(sleep_times) / len(sleep_times))
        
        # Check if current time is in sleep window
        current_hour = current_time.hour
        if sleep_start < sleep_end:
            return sleep_start <= current_hour or current_hour < sleep_end
        else:
            return sleep_start <= current_hour < 24 or 0 <= current_hour < sleep_end
    
    def _check_workout_reminders(self, schedule, current_time):
        """Check if workout reminders should be sent"""
        alerts = []
        
        if 'workouts' not in schedule or not schedule['workouts']:
            return alerts
        
        best_workout = schedule['workouts'][0]
        workout_time = datetime.strptime(f"{schedule['date']} {best_workout['time']}", '%Y-%m-%d %H:%M')
        
        # 30 minute pre-workout reminder
        pre_workout_time = workout_time - timedelta(minutes=30)
        if abs((current_time - pre_workout_time).total_seconds()) < 60:  # Within 1 minute
            alerts.append({
                'type': 'workout_reminder',
                'priority': 'high',
                'time': current_time.strftime('%H:%M'),
                'message': f"🏋️ Workout starts in 30 minutes ({best_workout['time']})!\n"
                          f"   {best_workout['reason']}\n"
                          f"   Confidence: {best_workout['confidence']*100:.0f}%\n"
                          f"   💡 Tip: Have a light snack now for better performance."
            })
        
        # Check if workout was missed
        if current_time > workout_time + timedelta(hours=1):
            # Check if workout was logged
            today_log = self.tracker.get_daily_log(schedule['date'])
            workout_done = False
            
            if today_log and 'workouts' in today_log:
                workout_done = any(w.get('completed') for w in today_log['workouts'])
            
            if not workout_done and self._should_send_missed_alert('workout'):
                # Suggest alternative time
                remaining_workouts = [w for w in schedule['workouts'][1:] if w['time'] > current_time.strftime('%H:%M')]
                
                if remaining_workouts:
                    alerts.append({
                        'type': 'workout_missed',
                        'priority': 'medium',
                        'time': current_time.strftime('%H:%M'),
                        'message': f"📅 Morning workout didn't happen? No worries!\n"
                                  f"   Alternative time: {remaining_workouts[0]['time']}\n"
                                  f"   {remaining_workouts[0]['reason']}"
                    })
        
        return alerts
    
    def _check_meal_reminders(self, schedule, current_time):
        """Check meal timing reminders"""
        alerts = []
        
        if 'meals' not in schedule:
            return alerts
        
        for meal in schedule['meals']:
            meal_time = datetime.strptime(f"{schedule['date']} {meal['time']}", '%Y-%m-%d %H:%M')
            
            # 15 minute reminder for high priority meals
            if meal['priority'] == 1:
                reminder_time = meal_time - timedelta(minutes=15)
                if abs((current_time - reminder_time).total_seconds()) < 60:
                    alerts.append({
                        'type': 'meal_reminder',
                        'priority': 'medium',
                        'time': current_time.strftime('%H:%M'),
                        'message': f"🍽️  {meal['type'].capitalize()} time in 15 minutes!\n"
                                  f"   Scheduled: {meal['time']}\n"
                                  f"   🎯 Remember to log your macros"
                    })
        
        return alerts
    
    def _check_hydration_reminders(self, schedule, current_time):
        """Check hydration reminders"""
        alerts = []
        
        if 'hydration' not in schedule:
            return alerts
        
        current_hour = current_time.hour
        current_minute = current_time.minute
        
        # Check if it's time for hydration reminder
        for reminder in schedule['hydration']['reminders']:
            reminder_hour = int(reminder['time'].split(':')[0])
            
            if reminder_hour == current_hour and current_minute < 5:  # First 5 minutes of the hour
                
                # Check how long since last water intake
                today_log = self.tracker.get_daily_log(schedule['date'])
                last_water_time = None
                
                if today_log and 'water_intake' in today_log:
                    water_logs = today_log['water_intake']
                    if water_logs:
                        last_water_time = max([w['time'] for w in water_logs])
                
                # Calculate total water intake so far
                total_intake = 0
                if today_log and 'water_intake' in today_log:
                    total_intake = sum(w['amount_ml'] for w in today_log['water_intake'])
                
                target = schedule['hydration']['total_target_ml']
                remaining = target - total_intake
                
                if remaining > 0 and self._should_send_missed_alert('hydration'):
                    alerts.append({
                        'type': 'hydration_reminder',
                        'priority': 'medium' if remaining < 1000 else 'low',
                        'time': current_time.strftime('%H:%M'),
                        'message': f"💧 Time to hydrate!\n"
                                  f"   Today's intake: {total_intake}ml / {target}ml\n"
                                  f"   Still need: {remaining}ml\n"
                                  f"   Drink {reminder['amount_ml']}ml now"
                    })
        
        return alerts
    
    def _check_step_reminders(self, schedule, current_time):
        """Check step count progress"""
        alerts = []
        
        if 'steps' not in schedule:
            return alerts
        
        # Get today's step log
        today_log = self.tracker.get_daily_log(schedule['date'])
        current_steps = 0
        
        if today_log and 'steps' in today_log:
            current_steps = today_log['steps'].get('total', 0)
        
        # Calculate expected steps by this time
        current_hour = current_time.hour
        expected_pace = (schedule['steps']['total_goal'] / 16) * max(0, current_hour - 6)  # Active hours 6-22
        
        if current_steps < expected_pace * 0.8 and current_hour in [12, 15, 18]:
            deficit = int(expected_pace - current_steps)
            
            if self._should_send_missed_alert('steps'):
                alerts.append({
                    'type': 'step_reminder',
                    'priority': 'low',
                    'time': current_time.strftime('%H:%M'),
                    'message': f"🚶 Step count check-in!\n"
                              f"   Current: {current_steps:,} steps\n"
                              f"   Expected by now: {int(expected_pace):,} steps\n"
                              f"   💡 A {deficit//100*10}-minute walk can get you back on track!"
                })
        
        return alerts
    
    def _check_protein_reminders(self, schedule, current_time):
        """Check protein intake progress"""
        alerts = []
        
        # Get today's meals and calculate protein
        today_log = self.tracker.get_daily_log(schedule['date'])
        total_protein = 0
        
        if today_log and 'meals' in today_log:
            total_protein = sum(m.get('protein', 0) for m in today_log['meals'])
        
        # Get target protein (from user profile or default)
        profile = self.tracker.load_profile()
        # Default target: 180g (will be personalized)
        target_protein = 180
        
        # Check at specific times (after breakfast, lunch, before dinner)
        current_hour = current_time.hour
        
        if current_hour == 13:  # After lunch
            expected_protein = target_protein * 0.4  # Should have 40% by lunch
            if total_protein < expected_protein and self._should_send_missed_alert('protein'):
                alerts.append({
                    'type': 'protein_reminder',
                    'priority': 'medium',
                    'time': current_time.strftime('%H:%M'),
                    'message': f"🥩 Protein check-in!\n"
                              f"   Current: {total_protein:.0f}g / {target_protein}g\n"
                              f"   You need {expected_protein - total_protein:.0f}g more by dinner\n"
                              f"   💡 Add protein-rich foods to your next meal"
                })
        
        elif current_hour == 20:  # Evening
            remaining = target_protein - total_protein
            if remaining > 20 and self._should_send_missed_alert('protein'):
                alerts.append({
                    'type': 'protein_reminder',
                    'priority': 'high',
                    'time': current_time.strftime('%H:%M'),
                    'message': f"🥩 Protein target alert!\n"
                              f"   Today: {total_protein:.0f}g / {target_protein}g\n"
                              f"   Still need: {remaining:.0f}g\n"
                              f"   💡 Consider a protein shake or snack before bed"
                })
        
        return alerts
    
    def _should_send_missed_alert(self, alert_type):
        """Check if we should send alert based on dismissal history"""
        
        # Don't spam - limit alerts of same type
        if alert_type in self.dismissed_count:
            if self.dismissed_count[alert_type] >= 3:
                # User dismissed 3 times, reduce frequency
                return False
        
        return True
    
    def log_alert_response(self, alert_type, action):
        """Log user response to alert"""
        
        if action == 'dismissed':
            self.dismissed_count[alert_type] = self.dismissed_count.get(alert_type, 0) + 1
        elif action == 'completed':
            # Reset dismissal count on completion
            self.dismissed_count[alert_type] = 0
        
        self.alert_history.append({
            'alert_type': alert_type,
            'action': action,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_motivational_message(self, context):
        """Generate motivational messages based on progress"""
        
        messages = {
            'workout_complete': [
                "🔥 Workout crushed! You're building momentum!",
                "💪 That's what I'm talking about! Keep it up!",
                "✨ Another workout in the books. You're unstoppable!"
            ],
            'goal_achieved': [
                "🎯 Goal smashed! You're on fire today!",
                "⭐ Incredible! You hit your target!",
                "🏆 Goal achieved! This is your week!"
            ],
            'streak': [
                "🔥 {days}-day streak! Don't break the chain!",
                "💯 {days} days strong! Consistency is key!",
                "⚡ {days} consecutive days! You're a machine!"
            ]
        }
        
        if context['type'] in messages:
            import random
            message = random.choice(messages[context['type']])
            
            if '{days}' in message and 'days' in context:
                message = message.format(days=context['days'])
            
            return message
        
        return "Keep going! You're doing great! 💪"
    
    def send_alert(self, alert):
        """
        Send alert to user (in production, this would integrate with notification system)
        
        For now, just print to console
        """
        priority_emoji = {
            'critical': '🚨',
            'high': '⚠️',
            'medium': '📢',
            'low': '💬'
        }
        
        emoji = priority_emoji.get(alert['priority'], '📢')
        
        print(f"\n{emoji} [{alert['priority'].upper()}] {alert['time']}")
        print(alert['message'])
        print()

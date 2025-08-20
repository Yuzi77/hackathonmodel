"""
Main Fitness Tracking Application
Interactive interface for users to input data and get recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import os

from data_generator import FitnessDataGenerator
from fitness_models import FitnessPredictor, WorkoutRecommendationEngine, CalorieTracker

class FitnessApp:
    def __init__(self):
        self.fitness_predictor = FitnessPredictor()
        self.workout_engine = WorkoutRecommendationEngine()
        self.calorie_tracker = CalorieTracker()
        self.data_generator = FitnessDataGenerator()
        
        # Initialize session state
        if 'user_data' not in st.session_state:
            st.session_state.user_data = {}
        if 'models_trained' not in st.session_state:
            st.session_state.models_trained = False
        if 'workout_plan' not in st.session_state:
            st.session_state.workout_plan = None
        if 'daily_logs' not in st.session_state:
            st.session_state.daily_logs = []
    
    def train_models(self):
        """Train ML models using generated data"""
        if st.session_state.models_trained:
            return
        
        with st.spinner("Generating training data and training models..."):
            # Generate data
            data = self.data_generator.generate_all_data()
            
            # Train models
            self.fitness_predictor.train_body_fat_model(data['user_profiles'])
            self.fitness_predictor.train_calorie_burn_model(data['workout_data'], data['user_profiles'])
            
            # Save models
            self.fitness_predictor.save_models()
            
            st.session_state.models_trained = True
            st.success("Models trained successfully!")
    
    def load_models_if_exist(self):
        """Load models if they exist"""
        try:
            self.fitness_predictor.load_models()
            st.session_state.models_trained = True
        except:
            pass
    
    def user_input_form(self):
        """Create user input form"""
        st.header("📊 Personal Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", min_value=18, max_value=80, value=25)
            height = st.number_input("Height (cm)", min_value=140, max_value=220, value=170)
            weight = st.number_input("Weight (kg)", min_value=40, max_value=200, value=70)
            
        with col2:
            gender = st.selectbox("Gender", ["Male", "Female"])
            activity_level = st.selectbox(
                "Activity Level", 
                ["Sedentary", "Lightly Active", "Moderately Active", "Very Active", "Extra Active"]
            )
            fitness_goal = st.selectbox(
                "Fitness Goal", 
                ["Weight Loss", "Muscle Gain", "Endurance", "General Fitness"]
            )
        
        col3, col4 = st.columns(2)
        with col3:
            workout_duration = st.slider("Preferred Workout Duration (minutes)", 30, 120, 60)
        with col4:
            target_body_fat = st.slider("Target Body Fat %", 8.0, 35.0, 15.0)
        
        available_equipment = st.multiselect(
            "Available Equipment",
            ["bodyweight", "dumbbells", "barbell", "machine", "cable", "bike", "rope", "pool"],
            default=["bodyweight", "dumbbells"]
        )
        
        fitness_level = st.selectbox("Fitness Level", ["beginner", "intermediate", "advanced"])
        
        if st.button("Calculate & Generate Plan"):
            user_data = {
                'age': age,
                'gender': gender,
                'height_cm': height,
                'weight_kg': weight,
                'activity_level': activity_level,
                'fitness_goal': fitness_goal,
                'workout_duration_preference': workout_duration,
                'target_body_fat_percentage': target_body_fat,
                'available_equipment': available_equipment,
                'fitness_level': fitness_level
            }
            
            st.session_state.user_data = user_data
            self.calculate_metrics(user_data)
            self.generate_workout_plan(user_data)
    
    def calculate_metrics(self, user_data):
        """Calculate user metrics"""
        # Basic calculations
        bmi = self.fitness_predictor.calculate_bmi(user_data['height_cm'], user_data['weight_kg'])
        bmr = self.fitness_predictor.calculate_bmr(
            user_data['age'], user_data['gender'], 
            user_data['height_cm'], user_data['weight_kg']
        )
        tdee = self.fitness_predictor.calculate_tdee(bmr, user_data['activity_level'])
        
        # ML predictions if models are trained
        if st.session_state.models_trained:
            try:
                predicted_body_fat = self.fitness_predictor.predict_body_fat(
                    user_data['age'], user_data['gender'], 
                    user_data['height_cm'], user_data['weight_kg'], 
                    user_data['activity_level']
                )
            except Exception as e:
                predicted_body_fat = None
                st.warning(f"Could not predict body fat: {str(e)}")
        else:
            predicted_body_fat = None
        
        # Set calorie goals
        calorie_goals = self.calorie_tracker.set_daily_calorie_goals(
            tdee, user_data['fitness_goal'], 
            user_data['target_body_fat_percentage'], 
            predicted_body_fat or 20  # Default if prediction fails
        )
        
        # Display results
        st.header("📈 Your Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("BMI", f"{bmi:.1f}")
        with col2:
            st.metric("BMR", f"{bmr:.0f} cal/day")
        with col3:
            st.metric("TDEE", f"{tdee:.0f} cal/day")
        with col4:
            if predicted_body_fat:
                st.metric("Est. Body Fat", f"{predicted_body_fat:.1f}%")
            else:
                st.metric("Est. Body Fat", "N/A")
        
        # Calorie goals
        st.subheader("🎯 Daily Calorie Goals")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Calorie Intake Goal", f"{calorie_goals['calorie_intake_goal']} cal")
        with col2:
            st.metric("Calorie Burn Goal", f"{calorie_goals['calorie_burn_goal']} cal")
        with col3:
            st.metric("Net Calories", f"{calorie_goals['net_calorie_goal']} cal")
        
        # Store in session state
        st.session_state.user_data.update({
            'bmi': bmi,
            'bmr': bmr,
            'tdee': tdee,
            'predicted_body_fat': predicted_body_fat,
            'calorie_goals': calorie_goals
        })
    
    def generate_workout_plan(self, user_data):
        """Generate personalized workout plan"""
        st.header("🏋️ Your Workout Plan")
        
        workout_plan = self.workout_engine.generate_workout_plan(
            user_data['fitness_goal'],
            user_data['workout_duration_preference'],
            user_data['available_equipment'],
            user_data['fitness_level']
        )
        
        st.session_state.workout_plan = workout_plan
        
        # Display weekly overview
        st.subheader("📅 Weekly Overview")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Weekly Duration", f"{workout_plan['total_weekly_duration']} min")
        with col2:
            st.metric("Estimated Weekly Calories", f"{workout_plan['total_weekly_calories']} cal")
        
        # Display daily workouts
        for day_plan in workout_plan['weekly_plan']:
            if day_plan['type'] == 'Rest':
                st.info(f"**Day {day_plan['day']}: Rest Day** 🛌")
            else:
                with st.expander(f"**Day {day_plan['day']}: {day_plan['type']}** ({day_plan['estimated_duration']} min, ~{day_plan['estimated_calories']} cal)"):
                    for exercise in day_plan['exercises']:
                        if exercise['muscle_group'] == 'Cardio':
                            st.write(f"• **{exercise['name']}** - {exercise['duration_minutes']} minutes")
                        else:
                            st.write(f"• **{exercise['name']}** - {exercise['sets']} sets x {exercise['reps']} reps ({exercise['duration_minutes']} min)")
    
    def daily_tracker(self):
        """Daily workout and calorie tracker"""
        st.header("📱 Daily Tracker")
        
        if not st.session_state.user_data:
            st.warning("Please fill out your information first!")
            return
        
        today = datetime.now().date()
        
        # Get today's workout
        if st.session_state.workout_plan:
            day_of_week = today.weekday() + 1  # 1-7
            if day_of_week > 7:
                day_of_week = 1
            
            today_workout = self.workout_engine.get_daily_workout(st.session_state.workout_plan, day_of_week)
            
            if today_workout and today_workout['type'] != 'Rest':
                st.subheader(f"💪 Today's Workout: {today_workout['type']}")
                
                completed_exercises = []
                for i, exercise in enumerate(today_workout['exercises']):
                    col1, col2, col3 = st.columns([3, 1, 1])
                    
                    with col1:
                        if exercise['muscle_group'] == 'Cardio':
                            st.write(f"**{exercise['name']}** - {exercise['duration_minutes']} minutes")
                        else:
                            st.write(f"**{exercise['name']}** - {exercise['sets']} sets x {exercise['reps']} reps")
                    
                    with col2:
                        completed = st.checkbox("Done", key=f"exercise_{i}")
                        if completed:
                            completed_exercises.append(exercise)
                    
                    with col3:
                        if st.session_state.models_trained and completed:
                            try:
                                calories = self.fitness_predictor.predict_calorie_burn(
                                    st.session_state.user_data['age'],
                                    st.session_state.user_data['gender'],
                                    st.session_state.user_data['weight_kg'],
                                    st.session_state.user_data['height_cm'],
                                    exercise['muscle_group'],
                                    exercise['duration_minutes'],
                                    exercise['sets'],
                                    exercise['reps']
                                )
                                st.write(f"~{calories:.0f} cal")
                            except:
                                st.write("- cal")
            else:
                st.info("Today is a rest day! 🛌")
        
        # Sensor data input
        st.subheader("📊 Daily Activity")
        
        col1, col2 = st.columns(2)
        with col1:
            steps = st.number_input("Steps Today", min_value=0, value=8000)
            heart_rate_avg = st.number_input("Average Heart Rate", min_value=60, max_value=200, value=80)
        
        with col2:
            active_minutes = st.number_input("Active Minutes", min_value=0, value=30)
            calories_consumed = st.number_input("Calories Consumed", min_value=0, value=2000)
        
        if st.button("Log Today's Data"):
            # Calculate calories from sensor data
            calories_burned = self.calorie_tracker.calculate_calories_from_sensors(
                steps, heart_rate_avg, active_minutes,
                st.session_state.user_data['weight_kg'],
                st.session_state.user_data['age'],
                st.session_state.user_data['gender']
            )
            
            log_entry = {
                'date': today.isoformat(),
                'steps': steps,
                'heart_rate_avg': heart_rate_avg,
                'active_minutes': active_minutes,
                'calories_consumed': calories_consumed,
                'calories_burned': calories_burned,
                'completed_exercises': len([e for e in completed_exercises]) if 'completed_exercises' in locals() else 0
            }
            
            st.session_state.daily_logs.append(log_entry)
            st.success("Daily data logged successfully!")
            
            # Show daily summary
            goals = st.session_state.user_data.get('calorie_goals', {})
            
            col1, col2, col3 = st.columns(3)
            with col1:
                intake_goal = goals.get('calorie_intake_goal', 2000)
                intake_status = "✅" if abs(calories_consumed - intake_goal) < 200 else "⚠️"
                st.metric(f"Calorie Intake {intake_status}", f"{calories_consumed}", f"{calories_consumed - intake_goal:+}")
            
            with col2:
                burn_goal = goals.get('calorie_burn_goal', 300)
                burn_status = "✅" if calories_burned >= burn_goal else "⚠️"
                st.metric(f"Calories Burned {burn_status}", f"{calories_burned}", f"{calories_burned - burn_goal:+}")
            
            with col3:
                net_calories = calories_consumed - calories_burned
                net_goal = goals.get('net_calorie_goal', 1700)
                net_status = "✅" if abs(net_calories - net_goal) < 200 else "⚠️"
                st.metric(f"Net Calories {net_status}", f"{net_calories}", f"{net_calories - net_goal:+}")
    
    def progress_visualization(self):
        """Show user progress over time"""
        st.header("📈 Progress Tracking")
        
        if not st.session_state.daily_logs:
            st.info("No data logged yet. Start tracking your daily activities!")
            return
        
        # Convert logs to DataFrame
        df = pd.DataFrame(st.session_state.daily_logs)
        df['date'] = pd.to_datetime(df['date'])
        
        # Calories chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['calories_consumed'],
            mode='lines+markers', name='Calories Consumed',
            line=dict(color='red')
        ))
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['calories_burned'],
            mode='lines+markers', name='Calories Burned',
            line=dict(color='orange')
        ))
        fig.update_layout(title="Daily Calorie Tracking", xaxis_title="Date", yaxis_title="Calories")
        st.plotly_chart(fig, use_container_width=True)
        
        # Activity chart
        col1, col2 = st.columns(2)
        
        with col1:
            fig_steps = px.line(df, x='date', y='steps', title='Daily Steps')
            st.plotly_chart(fig_steps, use_container_width=True)
        
        with col2:
            fig_hr = px.line(df, x='date', y='heart_rate_avg', title='Average Heart Rate')
            st.plotly_chart(fig_hr, use_container_width=True)
        
        # Summary stats
        st.subheader("📊 Summary Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Avg Daily Steps", f"{df['steps'].mean():.0f}")
        with col2:
            st.metric("Avg Heart Rate", f"{df['heart_rate_avg'].mean():.0f} bpm")
        with col3:
            st.metric("Avg Calories In", f"{df['calories_consumed'].mean():.0f}")
        with col4:
            st.metric("Avg Calories Out", f"{df['calories_burned'].mean():.0f}")
    
    def run(self):
        """Run the Streamlit app"""
        st.set_page_config(
            page_title="AI Fitness Tracker",
            page_icon="💪",
            layout="wide"
        )
        
        st.title("🏋️ AI-Powered Fitness Tracker")
        st.markdown("Your personalized fitness companion with ML-powered recommendations!")
        
        # Load existing models
        self.load_models_if_exist()
        
        # Sidebar for navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Choose a page",
            ["Profile & Setup", "Daily Tracker", "Progress", "Model Training"]
        )
        
        if page == "Profile & Setup":
            self.user_input_form()
        elif page == "Daily Tracker":
            self.daily_tracker()
        elif page == "Progress":
            self.progress_visualization()
        elif page == "Model Training":
            st.header("🤖 Model Training")
            st.write("Train the ML models on simulated data to get personalized predictions.")
            
            if st.session_state.models_trained:
                st.success("✅ Models are already trained!")
                if st.button("Retrain Models"):
                    st.session_state.models_trained = False
                    self.train_models()
            else:
                if st.button("Train Models"):
                    self.train_models()
        
        # Footer
        st.markdown("---")
        st.markdown("Built with ❤️ using Streamlit, TensorFlow, and Scikit-learn")


if __name__ == "__main__":
    app = FitnessApp()
    app.run()

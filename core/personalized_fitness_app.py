"""
Enhanced Fitness Tracking Application with Personalized Continuous Learning
Integrates the PersonalizedFitnessModel for adaptive recommendations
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
from personalized_models import PersonalizedFitnessModel, PersonalizedWorkoutRecommendationEngine
from food_recognition import FoodRecognitionSystem

class PersonalizedFitnessApp:
    def __init__(self):
        # Original models for fallback
        self.fitness_predictor = FitnessPredictor()
        self.workout_engine = WorkoutRecommendationEngine()
        self.calorie_tracker = CalorieTracker()
        self.data_generator = FitnessDataGenerator()
        
        # Initialize session state
        if 'user_id' not in st.session_state:
            st.session_state.user_id = None
        if 'personalized_model' not in st.session_state:
            st.session_state.personalized_model = None
        if 'personalized_workout_engine' not in st.session_state:
            st.session_state.personalized_workout_engine = None
        if 'user_data' not in st.session_state:
            st.session_state.user_data = {}
        if 'models_trained' not in st.session_state:
            st.session_state.models_trained = False
        if 'workout_plan' not in st.session_state:
            st.session_state.workout_plan = None
        if 'daily_logs' not in st.session_state:
            st.session_state.daily_logs = []
        if 'personalization_active' not in st.session_state:
            st.session_state.personalization_active = False
    
    def initialize_user_session(self):
        """Initialize or load personalized models for user"""
        if st.session_state.user_id and not st.session_state.personalized_model:
            # Create personalized model for user
            st.session_state.personalized_model = PersonalizedFitnessModel(st.session_state.user_id)
            st.session_state.personalized_workout_engine = PersonalizedWorkoutRecommendationEngine(
                st.session_state.personalized_model
            )
            
            # Try to load existing personalized models
            if st.session_state.personalized_model.load_personalized_models():
                st.session_state.personalization_active = True
                st.success(f"✅ Personalized models loaded for User {st.session_state.user_id}")
            else:
                st.info(f"🆕 New personalized models initialized for User {st.session_state.user_id}")
    
    def user_login_form(self):
        """User login/selection form"""
        st.sidebar.header("👤 User Login")
        
        # User ID input
        user_id = st.sidebar.text_input(
            "Enter User ID (or create new)", 
            value=st.session_state.user_id or "",
            help="Enter your unique user ID to access personalized models"
        )
        
        if st.sidebar.button("Login/Create User"):
            if user_id:
                st.session_state.user_id = user_id
                st.session_state.personalized_model = None  # Reset to reload
                self.initialize_user_session()
                st.rerun()
        
        # Show current user
        if st.session_state.user_id:
            st.sidebar.success(f"Current User: {st.session_state.user_id}")
            if st.session_state.personalization_active:
                data_points = len(st.session_state.personalized_model.user_data_history)
                st.sidebar.info(f"📊 {data_points} days of personal data")
            
            if st.sidebar.button("Logout"):
                # Save models before logout
                if st.session_state.personalized_model:
                    st.session_state.personalized_model.save_personalized_models()
                
                # Reset session
                st.session_state.user_id = None
                st.session_state.personalized_model = None
                st.session_state.personalized_workout_engine = None
                st.session_state.personalization_active = False
                st.rerun()
    
    def train_base_models(self):
        """Train base ML models using generated data"""
        if st.session_state.models_trained:
            return
        
        with st.spinner("Generating training data and training base models..."):
            # Generate data
            data = self.data_generator.generate_all_data()
            
            # Train models
            self.fitness_predictor.train_body_fat_model(data['user_profiles'])
            self.fitness_predictor.train_calorie_burn_model(data['workout_data'], data['user_profiles'])
            
            # Save models
            self.fitness_predictor.save_models()
            
            st.session_state.models_trained = True
            st.success("Base models trained successfully!")
    
    def load_base_models_if_exist(self):
        """Load base models if they exist"""
        try:
            self.fitness_predictor.load_models()
            st.session_state.models_trained = True
        except:
            pass
    
    def user_input_form(self):
        """Create user input form with personalization"""
        if not st.session_state.user_id:
            st.warning("⚠️ Please login with a User ID to access personalized features")
            return
        
        st.header("📊 Personal Information")
        
        # Show personalization status
        if st.session_state.personalization_active:
            col1, col2 = st.columns(2)
            with col1:
                st.success("🎯 Personalized recommendations active")
            with col2:
                data_days = len(st.session_state.personalized_model.user_data_history)
                st.metric("Days of Personal Data", data_days)
        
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
        
        # Personalized recommendations section
        if st.session_state.personalization_active:
            st.subheader("🎯 Personalized Insights")
            recommendations = st.session_state.personalized_model.get_personalized_recommendations(
                fitness_goal, available_equipment, fitness_level
            )
            
            col1, col2, col3 = st.columns(3)
            with col1:
                if recommendations.get('preferred_exercises'):
                    st.info(f"**Favorite Exercises:** {', '.join(recommendations['preferred_exercises'][:2])}")
                else:
                    st.info("**Building preferences...** Keep logging workouts!")
            
            with col2:
                if recommendations.get('optimal_workout_time'):
                    st.info(f"**Best Workout Time:** {recommendations['optimal_workout_time'].title()}")
                else:
                    st.info("**Learning your schedule...**")
            
            with col3:
                intensity = recommendations.get('recommended_intensity', 1.0)
                if intensity > 1.2:
                    st.success(f"**High Intensity** ({intensity:.1f}x)")
                elif intensity < 0.8:
                    st.warning(f"**Recovery Mode** ({intensity:.1f}x)")
                else:
                    st.info(f"**Normal Intensity** ({intensity:.1f}x)")
        
        if st.button("Calculate & Generate Personalized Plan"):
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
            self.calculate_personalized_metrics(user_data)
            self.generate_personalized_workout_plan(user_data)
    
    def calculate_personalized_metrics(self, user_data):
        """Calculate user metrics with personalization"""
        # Basic calculations
        bmi = self.fitness_predictor.calculate_bmi(user_data['height_cm'], user_data['weight_kg'])
        bmr = self.fitness_predictor.calculate_bmr(
            user_data['age'], user_data['gender'], 
            user_data['height_cm'], user_data['weight_kg']
        )
        tdee = self.fitness_predictor.calculate_tdee(bmr, user_data['activity_level'])
        
        # Personalized predictions if available
        if st.session_state.personalization_active:
            try:
                predicted_body_fat = st.session_state.personalized_model.predict_personalized_body_fat(
                    user_data['age'], user_data['gender'], 
                    user_data['height_cm'], user_data['weight_kg'], 
                    user_data['activity_level']
                )
                prediction_source = "Personalized Model"
            except Exception as e:
                st.warning(f"Personalized prediction failed: {str(e)}")
                predicted_body_fat = None
                prediction_source = "Base Model"
        else:
            predicted_body_fat = None
            prediction_source = "Base Model"
        
        # Fallback to base model if needed
        if predicted_body_fat is None and st.session_state.models_trained:
            try:
                predicted_body_fat = self.fitness_predictor.predict_body_fat(
                    user_data['age'], user_data['gender'], 
                    user_data['height_cm'], user_data['weight_kg'], 
                    user_data['activity_level']
                )
                prediction_source = "Base Model"
            except Exception as e:
                predicted_body_fat = None
                st.warning(f"Could not predict body fat: {str(e)}")
        
        # Set calorie goals
        calorie_goals = self.calorie_tracker.set_daily_calorie_goals(
            tdee, user_data['fitness_goal'], 
            user_data['target_body_fat_percentage'], 
            predicted_body_fat or 20
        )
        
        # Display results
        st.header("📈 Your Personalized Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("BMI", f"{bmi:.1f}")
        with col2:
            st.metric("BMR", f"{bmr:.0f} cal/day")
        with col3:
            st.metric("TDEE", f"{tdee:.0f} cal/day")
        with col4:
            if predicted_body_fat:
                st.metric("Est. Body Fat", f"{predicted_body_fat:.1f}%", 
                         help=f"Predicted using: {prediction_source}")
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
    
    def generate_personalized_workout_plan(self, user_data):
        """Generate personalized workout plan"""
        st.header("🏋️ Your Personalized Workout Plan")
        
        if st.session_state.personalization_active:
            # Use personalized workout engine
            workout_plan = st.session_state.personalized_workout_engine.generate_personalized_workout_plan(
                user_data['fitness_goal'],
                user_data['workout_duration_preference'],
                user_data['available_equipment'],
                user_data['fitness_level']
            )
            st.success("✨ Plan generated using your personal preferences!")
        else:
            # Use base workout engine
            workout_plan = self.workout_engine.generate_workout_plan(
                user_data['fitness_goal'],
                user_data['workout_duration_preference'],
                user_data['available_equipment'],
                user_data['fitness_level']
            )
            st.info("📋 Using general workout template. Log workouts to unlock personalization!")
        
        st.session_state.workout_plan = workout_plan
        
        # Display weekly overview
        st.subheader("📅 Weekly Overview")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Weekly Duration", f"{workout_plan['total_weekly_duration']} min")
        with col2:
            st.metric("Estimated Weekly Calories", f"{workout_plan['total_weekly_calories']} cal")
        
        # Show personalization insights if available
        if 'personalization_notes' in workout_plan:
            st.subheader("🎯 Personalization Details")
            notes = workout_plan['personalization_notes']
            
            if notes.get('preferred_exercises'):
                st.write(f"**Focusing on your favorites:** {', '.join(notes['preferred_exercises'])}")
            if notes.get('optimal_workout_time'):
                st.write(f"**Optimized for:** {notes['optimal_workout_time']} workouts")
            if notes.get('recovery_suggestions'):
                st.write("**Recovery recommendations:**")
                for suggestion in notes['recovery_suggestions']:
                    st.write(f"• {suggestion}")
        
        # Display daily workouts
        for day_plan in workout_plan['weekly_plan']:
            if day_plan['type'] == 'Rest':
                st.info(f"**Day {day_plan['day']}: Rest Day** 🛌")
                if 'personalization_notes' in day_plan:
                    for note in day_plan['personalization_notes']:
                        st.write(f"💡 {note}")
            else:
                # Show expected performance if available
                performance_info = ""
                if 'expected_performance' in day_plan:
                    perf = day_plan['expected_performance']
                    if perf >= 4:
                        performance_info = " 🔥 (High energy expected)"
                    elif perf <= 2:
                        performance_info = " 😴 (Low energy expected)"
                
                with st.expander(f"**Day {day_plan['day']}: {day_plan['type']}** ({day_plan['estimated_duration']} min, ~{day_plan['estimated_calories']} cal){performance_info}"):
                    for exercise in day_plan['exercises']:
                        if exercise['muscle_group'] == 'Cardio':
                            st.write(f"• **{exercise['name']}** - {exercise['duration_minutes']} minutes")
                        else:
                            personalized_marker = "⭐" if exercise.get('personalization_score', 1.0) > 1.0 else ""
                            st.write(f"• **{exercise['name']}** {personalized_marker} - {exercise['sets']} sets x {exercise['reps']} reps ({exercise['duration_minutes']} min)")
                    
                    if 'personalization_notes' in day_plan:
                        st.caption(f"📝 {day_plan['personalization_notes']}")
    
    def enhanced_daily_tracker(self):
        """Enhanced daily tracker with personalized learning"""
        st.header("📱 Daily Tracker & Learning")
        
        if not st.session_state.user_id:
            st.warning("⚠️ Please login to track your progress and enable personalized learning")
            return
        
        if not st.session_state.user_data:
            st.warning("Please fill out your information first!")
            return
        
        today = datetime.now().date()
        
        # Performance feedback section
        st.subheader("🎯 Daily Performance Feedback")
        st.write("Help your AI learn by rating today's experience:")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            performance_rating = st.select_slider(
                "Workout Performance", 
                options=[1, 2, 3, 4, 5],
                value=3,
                format_func=lambda x: ["😞 Poor", "😕 Below Average", "😐 Average", "😊 Good", "🔥 Excellent"][x-1]
            )
        with col2:
            energy_level = st.select_slider(
                "Energy Level",
                options=[1, 2, 3, 4, 5],
                value=3,
                format_func=lambda x: ["😴 Very Low", "😪 Low", "😐 Normal", "😃 High", "⚡ Very High"][x-1]
            )
        with col3:
            muscle_soreness = st.select_slider(
                "Muscle Soreness",
                options=[1, 2, 3, 4, 5],
                value=2,
                format_func=lambda x: ["😌 None", "🙂 Light", "😐 Moderate", "😣 High", "😰 Very High"][x-1]
            )
        with col4:
            sleep_quality = st.select_slider(
                "Sleep Quality",
                options=[1, 2, 3, 4, 5],
                value=3,
                format_func=lambda x: ["😵 Terrible", "😴 Poor", "😐 Average", "😊 Good", "🌟 Excellent"][x-1]
            )
        
        # Get today's workout
        if st.session_state.workout_plan:
            day_of_week = today.weekday() + 1
            if day_of_week > 7:
                day_of_week = 1
            
            if st.session_state.personalization_active:
                today_workout = st.session_state.personalized_workout_engine.user_model.workout_engine.get_daily_workout(
                    st.session_state.workout_plan, day_of_week
                )
            else:
                today_workout = self.workout_engine.get_daily_workout(st.session_state.workout_plan, day_of_week)
            
            if today_workout and today_workout['type'] != 'Rest':
                st.subheader(f"💪 Today's Workout: {today_workout['type']}")
                
                completed_exercises = []
                for i, exercise in enumerate(today_workout['exercises']):
                    col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
                    
                    with col1:
                        personalized_marker = "⭐" if exercise.get('personalization_score', 1.0) > 1.0 else ""
                        if exercise['muscle_group'] == 'Cardio':
                            st.write(f"**{exercise['name']}** {personalized_marker} - {exercise['duration_minutes']} minutes")
                        else:
                            st.write(f"**{exercise['name']}** {personalized_marker} - {exercise['sets']} sets x {exercise['reps']} reps")
                    
                    with col2:
                        completed = st.checkbox("Done", key=f"exercise_{i}")
                    
                    with col3:
                        if completed:
                            actual_duration = st.number_input(
                                "Minutes", min_value=1, max_value=60, 
                                value=exercise['duration_minutes'], key=f"duration_{i}"
                            )
                        else:
                            actual_duration = exercise['duration_minutes']
                    
                    with col4:
                        if completed:
                            # Use personalized calorie prediction if available
                            if st.session_state.personalization_active:
                                try:
                                    calories = st.session_state.personalized_model.predict_personalized_calorie_burn(
                                        st.session_state.user_data['age'],
                                        st.session_state.user_data['gender'],
                                        st.session_state.user_data['weight_kg'],
                                        st.session_state.user_data['height_cm'],
                                        exercise['muscle_group'],
                                        actual_duration,
                                        exercise['sets'],
                                        exercise['reps']
                                    )
                                    st.write(f"~{calories:.0f} cal ⭐")
                                except:
                                    st.write("- cal")
                            else:
                                st.write("- cal")
                    
                    if completed:
                        exercise_data = exercise.copy()
                        exercise_data['duration_minutes'] = actual_duration
                        exercise_data['calories_burned'] = calories if 'calories' in locals() else 100
                        completed_exercises.append(exercise_data)
            else:
                st.info("Today is a rest day! 🛌")
                completed_exercises = []
        else:
            completed_exercises = []
        
        # Food Tracking Section - NEW IMAGE RECOGNITION FEATURE
        st.subheader("🍎 Food Tracking & Calorie Detection")
        
        # Initialize food recognition system
        if 'food_recognition_system' not in st.session_state:
            st.session_state.food_recognition_system = FoodRecognitionSystem()
        
        # Choice between image upload and manual input
        tracking_method = st.radio(
            "Choose calorie tracking method:",
            ["📷 Upload Food Images (AI Detection)", "✏️ Manual Calorie Input"],
            horizontal=True
        )
        
        total_calories_from_food = 0
        total_protein = 0
        total_carbs = 0
        total_fat = 0
        meal_details = []
        
        if tracking_method == "📷 Upload Food Images (AI Detection)":
            st.write("Upload images of your meals and let AI estimate the calories!")
            
            # Allow multiple image uploads
            uploaded_files = st.file_uploader(
                "Upload food images", 
                type=['jpg', 'jpeg', 'png'],
                accept_multiple_files=True,
                help="Upload clear photos of your food items. AI will identify and estimate calories."
            )
            
            if uploaded_files:
                st.write(f"Processing {len(uploaded_files)} food images...")
                
                for i, uploaded_file in enumerate(uploaded_files):
                    with st.expander(f"Image {i+1}: {uploaded_file.name}"):
                        # Display the image
                        st.image(uploaded_file, width=300)
                        
                        # Process with food recognition
                        try:
                            # Get food identification
                            food_results = st.session_state.food_recognition_system.identify_food(
                                uploaded_file, confidence_threshold=0.3
                            )
                            
                            if 'error' in food_results:
                                st.error(f"Error processing image: {food_results['error']}")
                                continue
                            
                            detected_foods = food_results.get('detected_foods', [])
                            
                            if detected_foods:
                                st.success(f"🔍 Detected {len(detected_foods)} food item(s)")
                                
                                # Show detection results
                                for j, food_item in enumerate(detected_foods):
                                    food_name = food_item['food_name']
                                    confidence = food_item['confidence']
                                    nutrition = food_item['nutritional_info']
                                    
                                    col1, col2, col3 = st.columns([2, 1, 1])
                                    
                                    with col1:
                                        st.write(f"**{food_name}** (Confidence: {confidence:.1%})")
                                    
                                    with col2:
                                        # Allow user to adjust serving size
                                        serving_multiplier = st.number_input(
                                            f"Serving size", 
                                            min_value=0.1, max_value=5.0, value=1.0, step=0.1,
                                            key=f"serving_{i}_{j}",
                                            help="1.0 = standard serving, 0.5 = half serving, 2.0 = double serving"
                                        )
                                    
                                    with col3:
                                        include_food = st.checkbox(
                                            "Include", value=True, key=f"include_{i}_{j}"
                                        )
                                    
                                    if include_food:
                                        # Calculate adjusted calories
                                        calories = nutrition['calories_per_serving'] * serving_multiplier
                                        protein = nutrition['protein_g'] * serving_multiplier
                                        carbs = nutrition['carbs_g'] * serving_multiplier
                                        fat = nutrition['fat_g'] * serving_multiplier
                                        
                                        # Add to totals
                                        total_calories_from_food += calories
                                        total_protein += protein
                                        total_carbs += carbs
                                        total_fat += fat
                                        
                                        # Store meal details
                                        meal_details.append({
                                            'food_name': food_name,
                                            'serving_size': f"{serving_multiplier:.1f}x",
                                            'calories': round(calories),
                                            'confidence': confidence,
                                            'source': 'AI Detection'
                                        })
                                        
                                        # Show nutritional breakdown
                                        st.info(
                                            f"📊 {calories:.0f} cal • "
                                            f"{protein:.1f}g protein • "
                                            f"{carbs:.1f}g carbs • "
                                            f"{fat:.1f}g fat"
                                        )
                            else:
                                st.warning("No food detected with sufficient confidence. Try a clearer image or use manual input.")
                                
                        except Exception as e:
                            st.error(f"Error processing image: {str(e)}")
            
            # Show total from images
            if total_calories_from_food > 0:
                st.subheader("📊 Total from Food Images")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Calories", f"{total_calories_from_food:.0f}")
                with col2:
                    st.metric("Protein", f"{total_protein:.1f}g")
                with col3:
                    st.metric("Carbs", f"{total_carbs:.1f}g")
                with col4:
                    st.metric("Fat", f"{total_fat:.1f}g")
                
                # Show meal breakdown
                if meal_details:
                    with st.expander("📝 Detected Meal Breakdown"):
                        for meal in meal_details:
                            st.write(
                                f"• **{meal['food_name']}** ({meal['serving_size']}) - "
                                f"{meal['calories']} cal (Confidence: {meal['confidence']:.1%})"
                            )
            
            # Allow additional manual calories if needed
            st.write("**Additional Manual Entry** (if AI missed something):")
            additional_calories = st.number_input(
                "Additional calories", min_value=0, value=0, 
                help="Add any calories that AI didn't detect"
            )
            
            # Final calorie count
            calories_consumed = int(total_calories_from_food + additional_calories)
            
        else:  # Manual calorie input (original method)
            st.write("Enter your daily calorie intake manually:")
            calories_consumed = st.number_input("Total Calories Consumed", min_value=0, value=2000)
            
            # Optional: Allow users to add foods to database
            with st.expander("➕ Add New Food to Database"):
                st.write("Help improve AI accuracy by adding new foods:")
                
                col1, col2 = st.columns(2)
                with col1:
                    new_food_name = st.text_input("Food Name")
                    calories_per_100g = st.number_input("Calories per 100g", min_value=1, value=100)
                    serving_size_g = st.number_input("Standard Serving Size (g)", min_value=1, value=100)
                
                with col2:
                    protein_g = st.number_input("Protein per 100g", min_value=0.0, value=5.0)
                    carbs_g = st.number_input("Carbs per 100g", min_value=0.0, value=15.0)
                    fat_g = st.number_input("Fat per 100g", min_value=0.0, value=2.0)
                
                if st.button("Add Food to Database") and new_food_name:
                    try:
                        st.session_state.food_recognition_system.add_food_to_database(
                            new_food_name, calories_per_100g, serving_size_g, 
                            protein_g, carbs_g, fat_g
                        )
                        st.success(f"Added '{new_food_name}' to food database!")
                    except Exception as e:
                        st.error(f"Error adding food: {str(e)}")
        
        # Sensor data input
        st.subheader("📊 Daily Activity")
        
        col1, col2 = st.columns(2)
        with col1:
            steps = st.number_input("Steps Today", min_value=0, value=8000)
            heart_rate_avg = st.number_input("Average Heart Rate", min_value=60, max_value=200, value=80)
        
        with col2:
            active_minutes = st.number_input("Active Minutes", min_value=0, value=30)
            # Show final calorie count (read-only for image tracking)
            if tracking_method == "📷 Upload Food Images (AI Detection)":
                st.metric("Total Calories Consumed", f"{calories_consumed} cal")
            else:
                st.write(f"**Calories Consumed:** {calories_consumed}")
        
        # Optional body measurements
        st.subheader("📏 Optional Measurements")
        col1, col2 = st.columns(2)
        with col1:
            actual_body_fat = st.number_input(
                "Body Fat % (if measured)", min_value=5.0, max_value=50.0, value=None,
                help="Enter if you have measured your body fat today"
            )
        with col2:
            current_weight = st.number_input(
                "Current Weight (kg)", min_value=30.0, max_value=200.0, 
                value=st.session_state.user_data.get('weight_kg', 70.0)
            )
        
        if st.button("🚀 Log Today's Data & Update AI"):
            # Calculate calories from sensor data
            calories_burned = self.calorie_tracker.calculate_calories_from_sensors(
                steps, heart_rate_avg, active_minutes,
                st.session_state.user_data['weight_kg'],
                st.session_state.user_data['age'],
                st.session_state.user_data['gender']
            )
            
            # Prepare data for personalized learning
            user_metrics = st.session_state.user_data.copy()
            if actual_body_fat:
                user_metrics['actual_body_fat'] = actual_body_fat
            user_metrics['weight_kg'] = current_weight
            
            sensor_data = {
                'steps': steps,
                'avg_heart_rate': heart_rate_avg,
                'active_minutes': active_minutes
            }
            
            nutrition_data = {
                'calories_consumed': calories_consumed,
                'protein_g': calories_consumed * 0.3 / 4  # Estimate
            }
            
            performance_feedback = {
                'rating': performance_rating,
                'energy_level': energy_level,
                'soreness': muscle_soreness,
                'sleep_quality': sleep_quality
            }
            
            # Add data to personalized model for learning
            if st.session_state.personalization_active:
                st.session_state.personalized_model.add_daily_data(
                    user_metrics, completed_exercises, sensor_data, nutrition_data, performance_feedback
                )
                st.success("✨ Your AI has learned from today's data!")
                
                # Save the updated model
                st.session_state.personalized_model.save_personalized_models()
            else:
                st.info("📝 Data logged! Login and use the system for 3+ days to enable AI learning.")
            
            # Regular logging
            log_entry = {
                'date': today.isoformat(),
                'steps': steps,
                'heart_rate_avg': heart_rate_avg,
                'active_minutes': active_minutes,
                'calories_consumed': calories_consumed,
                'calories_burned': calories_burned,
                'completed_exercises': len(completed_exercises),
                'performance_rating': performance_rating,
                'energy_level': energy_level,
                'muscle_soreness': muscle_soreness,
                'sleep_quality': sleep_quality
            }
            
            st.session_state.daily_logs.append(log_entry)
            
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
            
            # Show learning progress
            if st.session_state.personalization_active:
                st.subheader("🧠 AI Learning Progress")
                data_days = len(st.session_state.personalized_model.user_data_history)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Days of Data", data_days)
                with col2:
                    if data_days >= 7:
                        st.success("Full Personalization Active!")
                    elif data_days >= 3:
                        st.info("Learning Your Patterns...")
                    else:
                        st.warning("Collecting Initial Data...")
                with col3:
                    retrains = st.session_state.personalized_model.last_retrain_date
                    if retrains:
                        st.info(f"Last Retrain: {retrains}")
                    else:
                        st.info("No Retrains Yet")
    
    def progress_visualization(self):
        """Enhanced progress visualization with personalization insights"""
        st.header("📈 Progress Tracking & AI Insights")
        
        if not st.session_state.user_id:
            st.warning("⚠️ Please login to view personalized progress")
            return
        
        # Show personalized insights if available
        if st.session_state.personalization_active and len(st.session_state.personalized_model.user_data_history) > 0:
            st.subheader("🎯 Personalized Insights")
            
            history = st.session_state.personalized_model.user_data_history
            
            col1, col2, col3 = st.columns(3)
            with col1:
                avg_performance = history['performance_rating'].tail(7).mean()
                if avg_performance >= 4:
                    st.success(f"Excellent Performance! ({avg_performance:.1f}/5)")
                elif avg_performance <= 2:
                    st.warning(f"Consider easier workouts ({avg_performance:.1f}/5)")
                else:
                    st.info(f"Good Progress ({avg_performance:.1f}/5)")
            
            with col2:
                workout_completion = (history['workout_completed'].sum() / len(history)) * 100
                st.metric("Workout Completion Rate", f"{workout_completion:.1f}%")
            
            with col3:
                if history['actual_body_fat'].notna().sum() >= 2:
                    bf_change = history['actual_body_fat'].dropna().iloc[-1] - history['actual_body_fat'].dropna().iloc[0]
                    st.metric("Body Fat Change", f"{bf_change:+.1f}%")
                else:
                    st.info("Add body fat measurements!")
            
            # Preference analysis
            prefs = st.session_state.personalized_model.preference_weights
            if prefs['exercise_preference']:
                st.subheader("💪 Your Exercise Preferences")
                pref_df = pd.DataFrame(list(prefs['exercise_preference'].items()), 
                                     columns=['Muscle Group', 'Preference Score'])
                fig = px.bar(pref_df, x='Muscle Group', y='Preference Score', 
                           title="Muscle Group Preferences (Based on Completed Workouts)")
                st.plotly_chart(fig, use_container_width=True)
        
        # Regular progress visualization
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
        
        # Performance tracking if available
        if 'performance_rating' in df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                fig_perf = px.line(df, x='date', y='performance_rating', 
                                 title='Workout Performance Over Time',
                                 range_y=[1, 5])
                st.plotly_chart(fig_perf, use_container_width=True)
            
            with col2:
                fig_energy = px.line(df, x='date', y='energy_level', 
                                   title='Energy Level Over Time',
                                   range_y=[1, 5])
                st.plotly_chart(fig_energy, use_container_width=True)
        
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
        """Run the enhanced Streamlit app"""
        st.set_page_config(
            page_title="Personalized AI Fitness Tracker",
            page_icon="🤖",
            layout="wide"
        )
        
        st.title("🤖 Personalized AI Fitness Tracker")
        st.markdown("Your AI learns from your daily activities and adapts recommendations just for you!")
        
        # Load existing base models
        self.load_base_models_if_exist()
        
        # User login sidebar
        self.user_login_form()
        
        # Initialize user session if logged in
        if st.session_state.user_id:
            self.initialize_user_session()
        
        # Sidebar for navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Choose a page",
            ["Profile & Setup", "Daily Tracker & Learning", "🍎 Food Recognition & AI", "Progress & AI Insights", "Model Training"]
        )
        
        if page == "Profile & Setup":
            self.user_input_form()
        elif page == "Daily Tracker & Learning":
            self.enhanced_daily_tracker()
        elif page == "🍎 Food Recognition & AI":
            self.food_recognition_page()
        elif page == "Progress & AI Insights":
            self.progress_visualization()
        elif page == "Model Training":
            st.header("🤖 Model Training")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Base Models")
                st.write("Train general models on simulated data (required once)")
                
                if st.session_state.models_trained:
                    st.success("✅ Base models are trained!")
                    if st.button("Retrain Base Models"):
                        st.session_state.models_trained = False
                        self.train_base_models()
                else:
                    if st.button("Train Base Models"):
                        self.train_base_models()
            
            with col2:
                st.subheader("Personalized AI")
                if st.session_state.user_id:
                    if st.session_state.personalization_active:
                        data_days = len(st.session_state.personalized_model.user_data_history)
                        st.success(f"✅ Learning from {data_days} days of your data!")
                        
                        if st.button("Save Personalized Models"):
                            st.session_state.personalized_model.save_personalized_models()
                            st.success("Models saved!")
                        
                        if st.button("Reset Personal Data") and st.checkbox("Confirm Reset"):
                            st.session_state.personalized_model.user_data_history = pd.DataFrame()
                            st.session_state.personalized_model.preference_weights = {
                                'exercise_preference': {},
                                'time_preference': {},
                                'intensity_preference': 1.0,
                                'recovery_time': 1.0
                            }
                            st.success("Personal data reset!")
                    else:
                        st.info("🆕 Ready to learn from your data!")
                        st.write("Use Daily Tracker for 3+ days to activate personalized AI")
                else:
                    st.warning("⚠️ Please login to access personalized AI")
        
        # Footer
        st.markdown("---")
        st.markdown("Built with ❤️ using Streamlit, TensorFlow, Scikit-learn, and Continuous Learning AI")


if __name__ == "__main__":
    app = PersonalizedFitnessApp()
    app.run()

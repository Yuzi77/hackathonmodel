# 📊 Data Requirements Guide - Train with Your Own Dataset

## 🎯 **Overview**

You can absolutely train the personalized fitness model with your own real-world data! This guide explains exactly what data you need, how to format it, and how to use it.

## 📋 **Required Data Types**

### 1. **USER PROFILES** (Required)
This is the main user demographic and fitness information.

**Required Columns:**
- `user_id` - Unique identifier for each user (string)
- `age` - Age in years (integer, 15-100)
- `gender` - 'Male', 'Female', 'M', 'F' (string)
- `height_cm` - Height in centimeters (float, 100-250)
- `weight_kg` - Weight in kilograms (float, 30-300)
- `activity_level` - Activity level (string):
  - 'Sedentary'
  - 'Lightly Active'
  - 'Moderately Active'
  - 'Very Active'
  - 'Extra Active'
- `fitness_goal` - Primary fitness goal (string):
  - 'Weight Loss'
  - 'Muscle Gain'
  - 'Endurance'
  - 'General Fitness'

**Optional Columns:**
- `body_fat_percentage` - Body fat percentage (float, 5-50)
- `bmi` - Body Mass Index (auto-calculated if missing)
- `workout_duration_preference` - Preferred workout length in minutes
- `target_body_fat_percentage` - Goal body fat percentage

### 2. **WORKOUT DATA** (Highly Recommended)
Individual exercise and workout records.

**Required Columns:**
- `user_id` - Links to user profile (string)
- `date` - Workout date (YYYY-MM-DD format)
- `exercise` - Name of the exercise (string)
- `muscle_group` - Target muscle group (string):
  - 'Chest', 'Back', 'Legs', 'Shoulders', 'Arms', 'Core', 'Cardio'
- `duration_minutes` - Exercise duration (integer, 1-300)
- `sets` - Number of sets (integer, 1-20)
- `reps` - Repetitions per set (integer, 1-100)

**Optional Columns:**
- `calories_burned` - Calories burned during exercise
- `weight_used` - Weight used for resistance exercises (kg)
- `difficulty` - Exercise difficulty (1-5 scale)
- `completed` - Whether exercise was completed (boolean)
- `performance_rating` - User's performance rating (1-5 scale)

### 3. **SENSOR DATA** (Recommended)
Activity tracker and sensor measurements.

**Required Columns:**
- `user_id` - Links to user profile (string)
- `date` - Date of measurement (YYYY-MM-DD)
- `steps` - Daily step count (integer, 0-100,000)
- `active_minutes` - Minutes of active movement (integer, 0-1440)

**Optional Columns:**
- `heart_rate_avg` - Average heart rate (integer, 40-220 bpm)
- `distance_meters` - Distance traveled in meters
- `calories_burned` - Calories burned from activity
- `sleep_hours` - Hours of sleep (float)
- `sleep_quality` - Sleep quality rating (1-5 scale)

### 4. **NUTRITION DATA** (Optional)
Dietary intake and nutrition information.

**Optional Columns:**
- `user_id` - Links to user profile (string)
- `date` - Date of nutrition data (YYYY-MM-DD)
- `calories_consumed` - Daily caloric intake
- `protein_g` - Protein intake in grams
- `carbs_g` - Carbohydrate intake in grams
- `fat_g` - Fat intake in grams
- `water_ml` - Water consumption in milliliters

## 📁 **Data Sources You Can Use**

### **Fitness Apps & Trackers:**
- **MyFitnessPal** - Nutrition and workout data
- **Fitbit** - Steps, heart rate, sleep, activity
- **Apple Health** - Comprehensive health data
- **Google Fit** - Activity and workout tracking
- **Strava** - Exercise and performance data
- **Garmin** - Comprehensive fitness tracking
- **Samsung Health** - Activity and health metrics

### **Manual Data Collection:**
- Workout logs (Excel spreadsheets)
- Body measurement records
- Performance tracking sheets
- Food diaries
- Activity journals

### **Gym Management Systems:**
- Equipment usage logs
- Class attendance records
- Personal trainer assessments
- Body composition measurements

## 🛠️ **How to Format Your Data**

### **CSV Format Requirements:**
1. **File Format**: CSV (Comma Separated Values)
2. **Encoding**: UTF-8
3. **Headers**: First row must contain column names
4. **Date Format**: YYYY-MM-DD (e.g., 2024-01-15)
5. **No Empty Required Fields**: All required columns must have values

### **Example Data Structure:**

**user_profiles.csv:**
```csv
user_id,age,gender,height_cm,weight_kg,activity_level,fitness_goal,body_fat_percentage
john_doe,28,Male,175,75,Moderately Active,Weight Loss,18.5
jane_smith,32,Female,165,60,Very Active,Endurance,22.0
mike_jones,25,Male,180,85,Lightly Active,Muscle Gain,15.2
```

**workout_data.csv:**
```csv
user_id,date,exercise,muscle_group,duration_minutes,sets,reps,calories_burned
john_doe,2024-01-01,Push-ups,Chest,15,3,12,120
john_doe,2024-01-01,Running,Cardio,30,1,1,300
jane_smith,2024-01-01,Squats,Legs,20,4,15,150
```

**sensor_data.csv:**
```csv
user_id,date,steps,active_minutes,heart_rate_avg,sleep_hours
john_doe,2024-01-01,8500,65,75,7.5
jane_smith,2024-01-01,12000,90,82,8.0
mike_jones,2024-01-01,6000,45,70,6.5
```

## 🚀 **How to Train with Your Data**

### **Method 1: Interactive Training Script**
```bash
python train_with_own_data.py
```
The script will guide you through:
1. Data validation and cleaning
2. Model training setup
3. Personalized model creation
4. Results validation

### **Method 2: Generate Sample Data First**
```bash
python train_with_own_data.py
# Choose "y" when asked to create sample datasets
# Edit the sample files with your data
# Run again to train with your data
```

### **Method 3: Direct Integration**
```python
from train_with_own_data import RealDataTrainer
import pandas as pd

# Load your data
user_profiles = pd.read_csv('your_user_data.csv')
workout_data = pd.read_csv('your_workout_data.csv')

# Create trainer and validate data
trainer = RealDataTrainer()
if trainer.validate_user_profile_data(user_profiles):
    # Train models with your data
    trainer.train_base_models_with_real_data(user_profiles, workout_data)
    trainer.create_personalized_models_for_users(user_profiles, workout_data)
```

## 📊 **Data Quality Requirements**

### **Minimum Data Requirements:**
- **Users**: At least 3-5 users for meaningful training
- **Time Period**: At least 1 week of data per user
- **Workout Records**: 5-10 workouts per user minimum
- **Data Completeness**: No missing values in required fields

### **Optimal Data Requirements:**
- **Users**: 10-100+ users for robust training
- **Time Period**: 2-4 weeks of continuous data per user
- **Workout Records**: 20+ workouts per user
- **Sensor Data**: Daily activity measurements
- **Performance Feedback**: User ratings and feedback

## ⚠️ **Data Privacy & Security**

### **Privacy Considerations:**
- All data processing is done locally on your machine
- No data is sent to external servers
- User IDs can be anonymized (user_001, user_002, etc.)
- Personal information is only used for model training

### **Data Anonymization:**
```python
# Example: Anonymize user IDs
df['user_id'] = 'user_' + df['user_id'].astype('category').cat.codes.astype(str).str.zfill(3)
```

## 🔧 **Data Preprocessing**

The system automatically handles:
- **Data Cleaning**: Standardizes formats and values
- **Missing Value Handling**: Calculates BMI, estimates missing fields
- **Validation**: Checks data ranges and formats
- **Type Conversion**: Converts dates and numeric fields
- **Standardization**: Normalizes categorical values

## 📈 **Expected Training Results**

### **With Minimal Data** (3-5 users, 1 week):
- Basic personalized models
- General fitness recommendations
- Simple preference tracking

### **With Good Data** (10+ users, 2+ weeks):
- Robust personalized models
- Accurate calorie burn predictions
- Detailed preference learning
- Performance-based adjustments

### **With Rich Data** (50+ users, 4+ weeks):
- Highly accurate predictions
- Advanced personalization features
- Population-level insights
- Comprehensive recommendation engine

## 🛠️ **Troubleshooting Common Issues**

### **Data Validation Errors:**
```
❌ Missing required columns: ['age', 'gender']
```
**Solution**: Ensure all required columns are present with correct names

### **Data Range Errors:**
```
❌ Age range (15-100)
```
**Solution**: Check for unrealistic values (age = 150, weight = 5, etc.)

### **Date Format Errors:**
```
❌ Date format
```
**Solution**: Use YYYY-MM-DD format (2024-01-15, not 1/15/24)

### **Missing Data:**
```
⚠️ Insufficient data for user_123
```
**Solution**: Ensure each user has at least some workout or sensor data

## 📋 **Data Export Guides**

### **From MyFitnessPal:**
1. Go to Settings → Privacy → Export Data
2. Download CSV files
3. Map columns to required format

### **From Fitbit:**
1. Visit fitbit.com/export
2. Request data export
3. Extract relevant CSV files

### **From Apple Health:**
1. Open Health app → Profile → Export All Health Data
2. Extract and convert XML to CSV
3. Filter relevant metrics

### **From Google Fit:**
1. Visit takeout.google.com
2. Select Google Fit data
3. Download and extract CSVs

## 🎯 **Next Steps**

1. **Prepare Your Data**: Format according to requirements
2. **Validate Data**: Run validation checks
3. **Train Models**: Use the training script
4. **Test Results**: Verify personalized recommendations
5. **Integrate**: Use trained models in the fitness app

## 💡 **Pro Tips**

- Start with sample data to understand the format
- Include performance ratings for better personalization
- More data = better personalized recommendations
- Regular model retraining improves accuracy
- Body fat measurements greatly improve body composition tracking

---

**Ready to train with your data?** Run `python train_with_own_data.py` to get started!

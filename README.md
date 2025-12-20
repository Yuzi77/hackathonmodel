# Unified Fitness Prediction System - API Documentation

## Overview
This is a comprehensive fitness prediction and planning system that combines rule-based predictions with LSTM adaptive learning. It provides personalized workout plans, diet recommendations, and tracks user behavior over time.

---

## System Architecture

The system consists of the following main components:

- **UnifiedFitnessSystem**: Main orchestrator class
- **BehaviorTracker**: Tracks user fitness behavior and patterns
- **LSTM Models**: Adaptive learning models for predictions
  - WorkoutPatternLSTM
  - DietAdherenceLSTM
  - ScheduleOptimizerLSTM
  - GoalProgressLSTM
- **MealPlanner**: Generates meal plans with real food recommendations
- **ScheduleOptimizer**: Optimizes workout and meal schedules
- **SmartAlertSystem**: Provides intelligent reminders and alerts

---

## Required Input Parameters

### 1. User Profile Information (Required)

When initializing the system, you need to provide the following user information:

#### Personal Metrics
| Parameter | Type | Range | Unit | Example | Description |
|-----------|------|-------|------|---------|-------------|
| `age` | int | 13-100 | years | 25 | User's age |
| `gender` | string | "male" or "female" | - | "male" | User's biological gender |
| `weight` | float | 30-300 | kg | 75.5 | Current body weight |
| `height` | float | 1.0-2.5 | meters | 1.80 | User's height |
| `current_body_fat` | float | 5-50 | percentage (%) | 20 | Current body fat percentage |
| `target_body_fat` | float | 5-50 | percentage (%) | 12 | Target body fat percentage |

#### Fitness Parameters
| Parameter | Type | Range | Unit | Example | Description |
|-----------|------|-------|------|---------|-------------|
| `experience_level` | int | 1-3 | level | 2 | 1=Beginner, 2=Intermediate, 3=Advanced |
| `workout_frequency` | int | 0-7 | days/week | 5 | Number of workout days per week |
| `resting_heart_rate` | int | 40-100 | bpm | 70 | Resting heart rate (or 70 if unknown) |

#### User Identifier
| Parameter | Type | Format | Example | Description |
|-----------|------|--------|---------|-------------|
| `user_id` | string | alphanumeric | "user_demo_1" | Unique identifier for the user |

---

## 2. Dataset Paths (Required)

The system requires the following datasets to be available:

### Dataset Configuration
```python
dataset_path = "D:\\CAPSTONE\\dataset"
```

**Required CSV Files:**

1. **Cleaned FoodCalorie_Distribution(1014_entries.csv**
   - Contains food items with nutritional information
   - Used by MealPlanner for meal recommendations
   - Required columns: food_name, calories, protein, carbs, fats

2. **fitness data.csv**
   - Contains workout exercises with difficulty levels
   - Required columns: Exercise, Difficulty.Level, Target.Muscle.Group, Primary.Equipment

3. **people data on step size.csv**
   - Contains step size data for calorie burn calculations
   - Required columns: Gender, Weight, Walking Step Size, RunningStep_size

4. **gym members exercise tracking.csv** (optional)
   - Additional workout reference data

---

## 3. Daily Log Input (Optional but Recommended)

For adaptive learning, users should log daily activities. These are stored as JSON files per user:

### Path Structure
```
user_data/
└── user_{user_id}/
    ├── behavior_profile.json
    └── daily_logs/
        ├── 2025-12-20.json
        ├── 2025-12-21.json
        └── ...
```

### Daily Log Format (YYYY-MM-DD.json)
```json
{
  "date": "2025-12-20",
  "user_id": "user_demo_1",
  "workouts": [
    {
      "time": "07:30",
      "type": "Running",
      "duration_minutes": 45,
      "distance_km": 5.5,
      "intensity": "moderate",
      "heart_rate_avg": 140,
      "calories_burned": 450
    }
  ],
  "meals": [
    {
      "time": "08:00",
      "meal_type": "breakfast",
      "items": [
        {
          "food": "Oatmeal with Banana",
          "serving": "1 cup",
          "calories": 350,
          "protein": 12,
          "carbs": 60,
          "fats": 8
        }
      ],
      "total_calories": 350,
      "total_protein": 12,
      "total_carbs": 60,
      "total_fats": 8
    }
  ],
  "hydration": {
    "total_intake_liters": 2.5,
    "drinking_times": ["09:00", "12:00", "15:00", "18:00", "21:00"]
  },
  "steps": {
    "total_steps": 8500,
    "peak_hours": [9, 14, 18],
    "sedentary_hours": [2, 3]
  },
  "sleep": {
    "hours": 7.5,
    "quality": "good"
  },
  "mood": {
    "before_workout": 6,
    "after_workout": 8
  },
  "notes": "Felt great today, high energy"
}
```

---

## 4. User Preferences (Optional)

Users can specify dietary preferences which will be used by the meal planner:

```json
{
  "dietary_restrictions": ["gluten-free", "lactose-free"],
  "preferred_foods": ["chicken", "rice", "broccoli"],
  "disliked_foods": ["mushrooms", "olives"],
  "meal_timing": {
    "breakfast": "07:00",
    "lunch": "12:30",
    "dinner": "19:00",
    "snacks": "15:00"
  },
  "cuisine_preferences": ["Italian", "Asian"],
  "cooking_skill_level": "intermediate"
}
```

---

## 5. Output Generated by the System

### Generated Metrics
The system calculates and returns:

#### Body Metrics
- **BMI** (Body Mass Index)
- **BMR** (Basal Metabolic Rate) - calories at rest
- **TDEE** (Total Daily Energy Expenditure) - total daily calorie needs
- **Max Heart Rate** - based on age
- **Heart Rate Zones** - low/high target HR ranges

#### Personalized Plan
- **Fitness Goal**: "Fat Loss", "Muscle Gain", or "Maintenance"
- **Calorie Target**: Daily calorie intake goal
- **Workout Plan**: Exercises, duration, intensity, target heart rate zones
- **Diet Plan**: Daily macro targets (protein, carbs, fats), hydration needs
- **Meal Plan**: Specific breakfast, lunch, dinner, snacks with foods
- **Step Burn Analysis**: Calories burned at different step counts

#### Adaptive Learning Data
- **Behavior Profile**: Tracks user patterns over time
- **Workout Preferences**: Preferred times, durations, types
- **Diet Adherence**: Macro tracking, meal timing consistency
- **Hydration Patterns**: Daily intake, drinking times
- **Step Patterns**: Daily averages, peak activity hours

---


"""
Intelligent Meal Planner with Real Food Recommendations
"""

import pandas as pd
import numpy as np
from datetime import datetime

class MealPlanner:
    """Generate detailed meal plans with specific foods and handle manual calorie entries"""
    
    def __init__(self, food_data_path="D:\\CAPSTONE\\dataset\\Cleaned FoodCalorie_Distribution(1014_entries.csv"):
        """Initialize with food database"""
        try:
            self.food_db = pd.read_csv(food_data_path)
            print(f"[OK] Loaded {len(self.food_db)} food items")
        except Exception as e:
            print(f"[ERROR] Error loading food database: {e}")
            self.food_db = None
    
    def generate_daily_meal_plan(self, diet_plan, user_preferences=None):
        """
        Generate complete daily meal plan with specific foods
        
        Args:
            diet_plan: dict with daily_calories, protein_grams, carb_grams, fat_grams
            user_preferences: dict with dietary preferences (optional)
        
        Returns:
            dict with breakfast, lunch, dinner, snacks
        """
        if self.food_db is None:
            return self._generate_generic_plan(diet_plan)
        
        # Calculate meal distribution (30% breakfast, 35% lunch, 30% dinner, 5% snacks)
        target_cals = {
            'breakfast': int(diet_plan['daily_calories'] * 0.30),
            'lunch': int(diet_plan['daily_calories'] * 0.35),
            'dinner': int(diet_plan['daily_calories'] * 0.30),
            'snacks': int(diet_plan['daily_calories'] * 0.05)
        }
        
        target_protein = {
            'breakfast': int(diet_plan['protein_grams'] * 0.25),
            'lunch': int(diet_plan['protein_grams'] * 0.35),
            'dinner': int(diet_plan['protein_grams'] * 0.35),
            'snacks': int(diet_plan['protein_grams'] * 0.05)
        }
        
        meal_plan = {
            'breakfast': self._plan_meal('breakfast', target_cals['breakfast'], target_protein['breakfast']),
            'lunch': self._plan_meal('lunch', target_cals['lunch'], target_protein['lunch']),
            'dinner': self._plan_meal('dinner', target_cals['dinner'], target_protein['dinner']),
            'snacks': self._plan_meal('snacks', target_cals['snacks'], target_protein['snacks'])
        }
        
        # Calculate totals
        meal_plan['totals'] = self._calculate_totals(meal_plan)
        
        return meal_plan
    
    def _plan_meal(self, meal_type, target_calories, target_protein):
        """Plan a specific meal with food items"""
        meal_foods = []
        current_cals = 0
        current_protein = 0
        
        # Define meal-appropriate food categories
        breakfast_categories = ['Egg', 'Milk', 'Bread', 'Oat', 'Banana', 'Yogurt', 'Honey']
        lunch_dinner_categories = ['Chicken', 'Rice', 'Fish', 'Beef', 'Vegetable', 'Potato', 'Lentil', 'Bean']
        snack_categories = ['Fruit', 'Nut', 'Protein', 'Bar', 'Shake']
        
        # Select appropriate food pool
        if meal_type == 'breakfast':
            food_pool = self.food_db[self.food_db['food_name'].str.contains('|'.join(breakfast_categories), case=False, na=False)]
        elif meal_type in ['lunch', 'dinner']:
            food_pool = self.food_db[self.food_db['food_name'].str.contains('|'.join(lunch_dinner_categories), case=False, na=False)]
        else:  # snacks
            food_pool = self.food_db[self.food_db['food_name'].str.contains('|'.join(snack_categories), case=False, na=False)]
        
        # If pool is empty, use all foods
        if len(food_pool) == 0:
            food_pool = self.food_db
        
        # Select foods to meet targets
        attempts = 0
        max_attempts = 20
        
        while current_cals < target_calories * 0.9 and attempts < max_attempts:
            # Randomly select a food
            if len(food_pool) > 0:
                food = food_pool.sample(1).iloc[0]
                
                # Check if already added
                if food['food_name'] not in [f['name'] for f in meal_foods]:
                    # Calculate serving size (1 unit base)
                    serving_size = 1  # Start with 1 serving unit
                    
                    # Scale nutrients (already per serving in dataset)
                    calories = int(food['unit_serving_energy_kcal'] * serving_size)
                    protein = int(food['unit_serving_protein_g'] * serving_size) if pd.notna(food.get('unit_serving_protein_g')) else 0
                    carbs = int(food['unit_serving_carb_g'] * serving_size) if pd.notna(food.get('unit_serving_carb_g')) else 0
                    fat = int(food['unit_serving_fat_g'] * serving_size) if pd.notna(food.get('unit_serving_fat_g')) else 0
                    serving_unit = food.get('servings_unit', 'serving')
                    
                    meal_foods.append({
                        'name': food['food_name'],
                        'serving_size': f"{serving_size} {serving_unit}",
                        'calories': calories,
                        'protein': protein,
                        'carbs': carbs,
                        'fat': fat
                    })
                    
                    current_cals += calories
                    current_protein += protein
            
            attempts += 1
        
        return {
            'foods': meal_foods,
            'total_calories': current_cals,
            'total_protein': current_protein,
            'target_calories': target_calories,
            'target_protein': target_protein
        }
    
    def _calculate_totals(self, meal_plan):
        """Calculate daily totals"""
        total_cals = sum(meal['total_calories'] for meal in [meal_plan['breakfast'], meal_plan['lunch'], meal_plan['dinner'], meal_plan['snacks']])
        total_protein = sum(meal['total_protein'] for meal in [meal_plan['breakfast'], meal_plan['lunch'], meal_plan['dinner'], meal_plan['snacks']])
        
        return {
            'calories': total_cals,
            'protein': total_protein
        }
    
    def _generate_generic_plan(self, diet_plan):
        """Generate generic meal plan when food database not available"""
        return {
            'breakfast': {
                'description': 'High protein breakfast (eggs, oats, fruit)',
                'target_calories': int(diet_plan['daily_calories'] * 0.30),
                'target_protein': int(diet_plan['protein_grams'] * 0.25)
            },
            'lunch': {
                'description': 'Balanced lunch (lean protein, complex carbs, vegetables)',
                'target_calories': int(diet_plan['daily_calories'] * 0.35),
                'target_protein': int(diet_plan['protein_grams'] * 0.35)
            },
            'dinner': {
                'description': 'Light dinner (protein, vegetables, healthy fats)',
                'target_calories': int(diet_plan['daily_calories'] * 0.30),
                'target_protein': int(diet_plan['protein_grams'] * 0.35)
            },
            'snacks': {
                'description': 'Healthy snacks (nuts, protein shake, fruit)',
                'target_calories': int(diet_plan['daily_calories'] * 0.05),
                'target_protein': int(diet_plan['protein_grams'] * 0.05)
            }
        }
    
    def handle_manual_entry(self, extra_calories, timing, current_plan, workout_plan):
        """
        Handle manual calorie entry and provide recommendations
        
        Args:
            extra_calories: int - calories consumed beyond plan
            timing: str - 'before_workout' or 'after_workout'
            current_plan: dict - current meal plan
            workout_plan: dict - workout details
        
        Returns:
            dict with recommendations
        """
        recommendations = {
            'timing': timing,
            'extra_calories': extra_calories,
            'adjustments': {}
        }
        
        if timing == 'before_workout':
            recommendations['adjustments'] = self._adjust_before_workout(extra_calories, current_plan, workout_plan)
        else:  # after_workout
            recommendations['adjustments'] = self._adjust_after_workout(extra_calories, current_plan, workout_plan)
        
        return recommendations
    
    def _adjust_before_workout(self, extra_calories, current_plan, workout_plan):
        """Adjust plan for extra calories consumed before workout"""
        estimated_workout_burn = workout_plan.get('estimated_calories', 350) if workout_plan else 350
        
        adjustments = {
            'immediate': {},
            'rest_of_day': {},
            'tomorrow': {}
        }
        
        # Calculate net surplus after workout
        net_surplus = extra_calories - estimated_workout_burn
        
        if net_surplus > 0:
            # Still in surplus after workout
            adjustments['immediate']['workout_intensity'] = {
                'action': 'Increase workout intensity',
                'details': [
                    f"Add {int(net_surplus / 100)} extra minutes of cardio",
                    f"Or increase weight by 5-10% to burn extra {net_surplus} kcal",
                    "Consider HIIT intervals to maximize burn"
                ]
            }
            
            adjustments['rest_of_day']['diet'] = {
                'action': 'Reduce remaining meals',
                'details': [
                    f"Cut {int(net_surplus * 0.6)} kcal from dinner",
                    f"Cut {int(net_surplus * 0.4)} kcal from snacks",
                    "Focus on high protein, low carb for remaining meals"
                ]
            }
        else:
            # Workout will burn off the surplus
            adjustments['immediate']['status'] = {
                'action': 'No adjustment needed',
                'details': [
                    f"Your workout will burn off the extra {extra_calories} kcal",
                    "Proceed with planned workout",
                    "Stick to regular meal plan for rest of day"
                ]
            }
        
        return adjustments
    
    def _adjust_after_workout(self, extra_calories, current_plan, workout_plan):
        """Adjust plan for extra calories consumed after workout"""
        adjustments = {
            'rest_of_day': {},
            'tomorrow': {}
        }
        
        # Distribute deficit across remaining meals and tomorrow
        if extra_calories <= 300:
            # Minor surplus - adjust today only
            adjustments['rest_of_day']['diet'] = {
                'action': 'Minor adjustments today',
                'details': [
                    f"Reduce remaining meals by {int(extra_calories * 0.7)} kcal total",
                    "Cut simple carbs, keep protein high",
                    "Increase water intake"
                ]
            }
            
            adjustments['tomorrow']['diet'] = {
                'action': 'Slight deficit tomorrow',
                'details': [
                    f"Reduce tomorrow's intake by {int(extra_calories * 0.3)} kcal",
                    "Spread deficit across all meals"
                ]
            }
        else:
            # Larger surplus - split between today and tomorrow
            adjustments['rest_of_day']['diet'] = {
                'action': 'Significant reduction needed',
                'details': [
                    f"Cut {int(extra_calories * 0.4)} kcal from remaining meals",
                    "Skip snacks if possible",
                    "Light dinner with vegetables and lean protein"
                ]
            }
            
            adjustments['tomorrow']['combined'] = {
                'action': 'Tomorrow\'s compensation',
                'details': [
                    f"Reduce calories by {int(extra_calories * 0.4)} kcal",
                    f"Add {int(extra_calories * 0.2 / 100)} minutes extra cardio",
                    "Focus on high-volume, low-calorie foods (vegetables, lean protein)"
                ]
            }
        
        return adjustments
    
    def print_meal_plan(self, meal_plan, goal):
        """Print formatted meal plan"""
        print("\n" + "="*80)
        print(f"  DETAILED DAILY MEAL PLAN - Goal: {goal}")
        print("="*80)
        
        for meal_type in ['breakfast', 'lunch', 'dinner', 'snacks']:
            meal = meal_plan[meal_type]
            print(f"\n{'' if meal_type == 'breakfast' else '' if meal_type == 'lunch' else '' if meal_type == 'dinner' else ''} {meal_type.upper()}")
            print("-" * 80)
            
            if 'foods' in meal:
                for food in meal['foods']:
                    print(f"   {food['name']} ({food['serving_size']})")
                    print(f"    {food['calories']} kcal | Protein: {food['protein']}g | Carbs: {food['carbs']}g | Fat: {food['fat']}g")
                
                print(f"\n   Meal Totals: {meal['total_calories']} kcal | Protein: {meal['total_protein']}g")
                print(f"   Target: {meal['target_calories']} kcal | Protein: {meal['target_protein']}g")
                
                # Show if on target
                cal_diff = meal['total_calories'] - meal['target_calories']
                if abs(cal_diff) <= 50:
                    print(f"   On target!")
                elif cal_diff > 0:
                    print(f"   {cal_diff} kcal over target")
                else:
                    print(f"   {abs(cal_diff)} kcal under target")
            else:
                print(f"  {meal.get('description', 'No details')}")
                print(f"   Target: {meal.get('target_calories', 0)} kcal | Protein: {meal.get('target_protein', 0)}g")
        
        # Print daily totals
        if 'totals' in meal_plan:
            print("\n" + "="*80)
            print(" DAILY TOTALS")
            print("="*80)
            print(f"  Total Calories: {meal_plan['totals']['calories']} kcal")
            print(f"  Total Protein: {meal_plan['totals']['protein']}g")
    
    def print_adjustment_recommendations(self, recommendations):
        """Print adjustment recommendations for manual entries"""
        print("\n" + "="*80)
        print(f"  CALORIE ADJUSTMENT RECOMMENDATIONS")
        print("="*80)
        
        print(f"\n Timing: {recommendations['timing'].replace('_', ' ').title()}")
        print(f" Extra Calories Consumed: +{recommendations['extra_calories']} kcal")
        
        adjustments = recommendations['adjustments']
        
        for category, actions in adjustments.items():
            print(f"\n{'' if category == 'immediate' else '' if category == 'rest_of_day' else ''} {category.replace('_', ' ').upper()}")
            print("-" * 80)
            
            for action_type, action_details in actions.items():
                print(f"\n   {action_details['action']}")
                for detail in action_details['details']:
                    print(f"      {detail}")

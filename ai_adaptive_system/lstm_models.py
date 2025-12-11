import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from typing import Optional, Dict, List, Any
import json
import os

class WorkoutPatternLSTM:
    """LSTM model to predict optimal workout times based on user behavior patterns"""
    
    def __init__(self, sequence_length: int = 14, n_features: int = 15):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model: Optional[Model] = None
        
    def build_model(self) -> Model:
        """Build the LSTM architecture for workout pattern prediction"""
        inputs = layers.Input(shape=(self.sequence_length, self.n_features))
        
        # First LSTM layer
        x = layers.LSTM(128, return_sequences=True)(inputs)
        x = layers.Dropout(0.2)(x)
        
        # Second LSTM layer
        x = layers.LSTM(64)(x)
        x = layers.Dropout(0.2)(x)
        
        # Dense layers
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dense(16, activation='relu')(x)
        
        # Output layer - probability for each hour of the day
        outputs = layers.Dense(24, activation='softmax', name='hour_prediction')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = 50, batch_size: int = 32) -> Dict:
        """Train the model"""
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ModelCheckpoint('models/workout_lstm_best.h5', save_best_only=True)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict_optimal_time(self, user_sequence: np.ndarray) -> List[Dict[str, Any]]:
        """Predict optimal workout time for given user sequence"""
        if self.model is None:
            raise ValueError("Model not trained. Call build_model() and train() first.")
        
        prediction = self.model.predict(user_sequence)
        
        # Get top 3 time slots with confidence scores
        top_3_indices = np.argsort(prediction[0])[-3:][::-1]
        top_3_probs = prediction[0][top_3_indices]
        
        recommendations = []
        for idx, prob in zip(top_3_indices, top_3_probs):
            recommendations.append({
                'hour': int(idx),
                'time': f"{idx:02d}:00",
                'confidence': float(prob),
                'confidence_percent': f"{prob*100:.1f}%"
            })
        
        return recommendations
    
    def save_model(self, filepath: str) -> None:
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load pre-trained model"""
        self.model = keras.models.load_model(filepath)


class DietAdherenceLSTM:
    """LSTM model to predict optimal meal times and portion adjustments"""
    
    def __init__(self, sequence_length: int = 14, n_features: int = 12):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model: Optional[Model] = None
        
    def build_model(self) -> Model:
        """Build multi-output LSTM for diet predictions"""
        inputs = layers.Input(shape=(self.sequence_length, self.n_features))
        
        # Shared LSTM layers
        x = layers.LSTM(64, return_sequences=True)(inputs)
        x = layers.Dropout(0.2)(x)
        x = layers.LSTM(32)(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(16, activation='relu')(x)
        
        # Output 1: Optimal meal time (24 hours)
        meal_time = layers.Dense(24, activation='softmax', name='meal_time')(x)
        
        # Output 2: Portion size adjustment (-20% to +20%)
        portion_adj = layers.Dense(1, activation='tanh', name='portion_adjustment')(x)
        
        # Output 3: Macro adjustments (protein, carbs, fats)
        macro_adj = layers.Dense(3, activation='tanh', name='macro_adjustment')(x)
        
        self.model = Model(
            inputs=inputs,
            outputs=[meal_time, portion_adj, macro_adj]
        )
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'meal_time': 'categorical_crossentropy',
                'portion_adjustment': 'mse',
                'macro_adjustment': 'mse'
            },
            loss_weights={
                'meal_time': 1.0,
                'portion_adjustment': 0.5,
                'macro_adjustment': 0.5
            },
            metrics={
                'meal_time': 'accuracy',
                'portion_adjustment': 'mae',
                'macro_adjustment': 'mae'
            }
        )
        
        return self.model
    
    def train(self, X_train: np.ndarray, y_train_dict: Dict, X_val: np.ndarray, y_val_dict: Dict, epochs: int = 50, batch_size: int = 32) -> Dict:
        """Train the multi-output model"""
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ModelCheckpoint('models/diet_lstm_best.h5', save_best_only=True)
        ]
        
        history = self.model.fit(
            X_train,
            y_train_dict,
            validation_data=(X_val, y_val_dict),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict_meal_plan(self, user_sequence: np.ndarray) -> Dict[str, Any]:
        """Predict optimal meal timing and adjustments"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        meal_time_pred, portion_pred, macro_pred = self.model.predict(user_sequence)
        
        # Get top 3 meal times
        top_times = np.argsort(meal_time_pred[0])[-3:][::-1]
        
        recommendations = {
            'optimal_meal_times': [
                {
                    'hour': int(h),
                    'time': f"{h:02d}:00",
                    'confidence': float(meal_time_pred[0][h])
                }
                for h in top_times
            ],
            'portion_adjustment_percent': float(portion_pred[0][0] * 20),  # Scale to ±20%
            'macro_adjustments': {
                'protein_adjustment': float(macro_pred[0][0] * 10),  # ±10g
                'carbs_adjustment': float(macro_pred[0][1] * 15),    # ±15g
                'fats_adjustment': float(macro_pred[0][2] * 5)       # ±5g
            }
        }
        
        return recommendations
    
    def save_model(self, filepath: str) -> None:
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load pre-trained model"""
        self.model = keras.models.load_model(filepath)


class ScheduleOptimizerLSTM:
    """Bidirectional LSTM with attention for daily schedule optimization"""
    
    def __init__(self, sequence_length: int = 7, n_features: int = 20):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model: Optional[Model] = None
        
    def build_model(self) -> Model:
        """Build schedule optimizer with attention mechanism"""
        inputs = layers.Input(shape=(self.sequence_length, self.n_features))
        
        # Bidirectional LSTM
        x = layers.Bidirectional(
            layers.LSTM(128, return_sequences=True)
        )(inputs)
        
        # Attention mechanism
        attention = layers.Dense(1, activation='tanh')(x)
        attention = layers.Flatten()(attention)
        attention = layers.Activation('softmax')(attention)
        attention = layers.RepeatVector(256)(attention)
        attention = layers.Permute([2, 1])(attention)
        
        # Apply attention
        x = layers.Multiply()([x, attention])
        x = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(x)
        
        # Dense layers
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(32, activation='relu')(x)
        
        # Multiple outputs for different activities
        workout_time = layers.Dense(24, activation='softmax', name='workout_time')(x)
        meal_times = layers.Dense(24, activation='softmax', name='meal_times')(x)
        rest_periods = layers.Dense(24, activation='sigmoid', name='rest_periods')(x)
        
        self.model = Model(
            inputs=inputs,
            outputs=[workout_time, meal_times, rest_periods]
        )
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0005),
            loss={
                'workout_time': 'categorical_crossentropy',
                'meal_times': 'categorical_crossentropy',
                'rest_periods': 'binary_crossentropy'
            },
            loss_weights={
                'workout_time': 1.5,  # Higher priority
                'meal_times': 1.0,
                'rest_periods': 0.5
            },
            metrics=['accuracy']
        )
        
        return self.model
    
    def predict_optimal_schedule(self, user_sequence: np.ndarray) -> Dict[str, Any]:
        """Generate optimal daily schedule"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        workout_pred, meal_pred, rest_pred = self.model.predict(user_sequence)
        
        # Best workout time
        best_workout_hour = np.argmax(workout_pred[0])
        
        # Best meal times (top 3)
        meal_hours = np.argsort(meal_pred[0])[-3:][::-1]
        
        # Rest periods (hours with >0.5 probability)
        rest_hours = np.where(rest_pred[0] > 0.5)[0]
        
        schedule = {
            'recommended_workout': {
                'hour': int(best_workout_hour),
                'time': f"{best_workout_hour:02d}:00",
                'confidence': float(workout_pred[0][best_workout_hour])
            },
            'recommended_meals': [
                {
                    'hour': int(h),
                    'time': f"{h:02d}:00",
                    'priority': i+1
                }
                for i, h in enumerate(meal_hours)
            ],
            'rest_periods': [
                {
                    'hour': int(h),
                    'time': f"{h:02d}:00"
                }
                for h in rest_hours
            ]
        }
        
        return schedule
    
    def save_model(self, filepath: str) -> None:
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load pre-trained model"""
        self.model = keras.models.load_model(filepath)


class GoalProgressLSTM:
    """LSTM to predict and adjust weekly goals based on progress"""
    
    def __init__(self, sequence_length: int = 12, n_features: int = 10):
        self.sequence_length = sequence_length  # 12 weeks of data
        self.n_features = n_features
        self.model: Optional[Model] = None
        
    def build_model(self):
        """Build goal adjustment predictor"""
        inputs = layers.Input(shape=(self.sequence_length, self.n_features))
        
        x = layers.LSTM(64, return_sequences=True)(inputs)
        x = layers.Dropout(0.2)(x)
        x = layers.LSTM(32)(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(16, activation='relu')(x)
        
        # Outputs: adjusted goals
        calorie_goal = layers.Dense(1, activation='linear', name='calorie_adjustment')(x)
        workout_freq = layers.Dense(1, activation='sigmoid', name='workout_frequency')(x)  # 0-1, scale to 1-7
        intensity = layers.Dense(1, activation='sigmoid', name='intensity_level')(x)  # 0-1
        step_goal = layers.Dense(1, activation='linear', name='step_goal')(x)
        
        self.model = Model(
            inputs=inputs,
            outputs=[calorie_goal, workout_freq, intensity, step_goal]
        )
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return self.model
    
    def predict_adjusted_goals(self, progress_sequence: np.ndarray) -> Dict[str, Any]:
        """Predict adjusted goals for next week"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        cal_adj, freq, intensity, steps = self.model.predict(progress_sequence)
        
        adjustments = {
            'calorie_adjustment': int(cal_adj[0][0]),
            'workout_frequency': int(freq[0][0] * 6) + 1,  # Scale to 1-7
            'intensity_level': float(intensity[0][0]),
            'daily_step_goal': int(steps[0][0])
        }
        
        return adjustments
    
    def save_model(self, filepath: str) -> None:
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load pre-trained model"""
        self.model = keras.models.load_model(filepath)


# Utility function to create all models for a new user
def initialize_user_models(user_id):
    """Initialize all LSTM models for a new user"""
    models = {
        'workout': WorkoutPatternLSTM(),
        'diet': DietAdherenceLSTM(),
        'schedule': ScheduleOptimizerLSTM(),
        'goals': GoalProgressLSTM()
    }
    
    # Build all models
    for model_name, model in models.items():
        model.build_model()
        print(f"✅ Built {model_name} model for user {user_id}")
    
    return models

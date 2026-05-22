import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class ModelManager:
    """
    Handles machine learning models: training, testing, saving, loading,
    evaluating, and extraction of feature importances.
    """
    
    MODEL_FILES = {
        "Linear Regression": "linear_regression.joblib",
        "Random Forest": "random_forest.joblib",
        "Decision Tree": "decision_tree.joblib"
    }

    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        # Ensure the models directory exists
        try:
            os.makedirs(self.model_dir, exist_ok=True)
        except Exception as e:
            raise PermissionError(f"Could not create models directory at {self.model_dir}: {str(e)}")

    def _get_model_path(self, model_type: str) -> str:
        """Returns the absolute path for a saved model file."""
        if model_type not in self.MODEL_FILES:
            raise ValueError(f"Unknown model type: {model_type}")
        return os.path.join(self.model_dir, self.MODEL_FILES[model_type])

    def _get_regressor_instance(self, model_type: str) -> Any:
        """Returns a new un-trained instance of the requested estimator."""
        if model_type == "Linear Regression":
            return LinearRegression()
        elif model_type == "Random Forest":
            return RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_type == "Decision Tree":
            return DecisionTreeRegressor(random_state=42, max_depth=6)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def train_model(
        self, 
        df: pd.DataFrame, 
        model_type: str = "Linear Regression", 
        test_size: float = 0.2, 
        random_state: int = 42
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Splits data into train and test, trains the selected regressor,
        evaluates performance metrics, and saves the trained model.
        """
        if df.empty:
            raise ValueError("The dataset is empty. Cannot train a model.")
            
        required_cols = ["Study_Hours", "Attendance", "Sleep_Hours", "Previous_Marks", "Assignments_Completed"]
        for col in required_cols:
            if col not in df.columns:
                raise KeyError(f"Feature column '{col}' is missing in the dataframe.")
        if "Final_Marks" not in df.columns:
            raise KeyError("Target column 'Final_Marks' is missing in the dataframe.")
            
        X = df[required_cols]
        y = df["Final_Marks"]
        
        # Split into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Initialize and fit the model
        model = self._get_regressor_instance(model_type)
        try:
            model.fit(X_train, y_train)
        except Exception as e:
            raise RuntimeError(f"Error occurred during model fitting: {str(e)}")
            
        # Predict on testing set
        y_pred = model.predict(X_test)
        
        # Clamp predictions between 0 and 100
        y_pred = np.clip(y_pred, 0.0, 100.0)
        
        # Evaluate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            "MAE": round(mae, 3),
            "MSE": round(mse, 3),
            "RMSE": round(rmse, 3),
            "R2_Score": round(r2, 3),
            "Accuracy": round(max(0.0, r2) * 100, 1)  # Represent accuracy as R2 percentage capped at 0
        }
        
        # Save model
        self.save_model(model, model_type)
        
        return model, metrics

    def save_model(self, model: Any, model_type: str) -> None:
        """Saves a model to the models directory using joblib."""
        model_path = self._get_model_path(model_type)
        try:
            joblib.dump(model, model_path)
        except Exception as e:
            raise IOError(f"Failed to save model file to {model_path}: {str(e)}")

    def load_model(self, model_type: str) -> Any:
        """Loads a model from the models directory. Raises FileNotFoundError if it doesn't exist."""
        model_path = self._get_model_path(model_type)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No saved model found for '{model_type}'. Please train the model first.")
        try:
            model = joblib.load(model_path)
            return model
        except Exception as e:
            raise IOError(f"Error loading model from {model_path}: {str(e)}")

    def predict(self, model_type: str, features: pd.DataFrame) -> float:
        """Loads the saved model and predicts final marks for input features."""
        model = self.load_model(model_type)
        try:
            # Predict
            pred = model.predict(features)[0]
            # Clamp between 0 and 100 logically
            return float(np.clip(pred, 0.0, 100.0))
        except Exception as e:
            raise RuntimeError(f"Prediction failed: {str(e)}")

    def get_feature_importances(self, model: Any, model_type: str) -> pd.DataFrame:
        """
        Extracts coefficients or relative importances of features based on the model type.
        Returns a DataFrame sorted by importance.
        """
        features = ["Study Hours", "Attendance", "Sleep Hours", "Previous Marks", "Assignments"]
        
        try:
            if model_type == "Linear Regression":
                # For Linear Regression, use coefficients
                importances = np.abs(model.coef_)
                # Normalize to make it look like relative importance percentages
                if importances.sum() > 0:
                    importances = (importances / importances.sum()) * 100
            elif model_type in ["Random Forest", "Decision Tree"]:
                # For Tree models, use feature_importances_
                importances = model.feature_importances_ * 100
            else:
                importances = np.array([20.0, 20.0, 20.0, 20.0, 20.0]) # Default fallback
                
            df_importance = pd.DataFrame({
                "Feature": features,
                "Importance": np.round(importances, 1)
            })
            return df_importance.sort_values(by="Importance", ascending=False)
            
        except Exception:
            # Safe fallback if feature importance fails to load
            return pd.DataFrame({
                "Feature": features,
                "Importance": [20.0, 20.0, 20.0, 20.0, 20.0]
            }).sort_values(by="Importance", ascending=False)

    def train_and_compare_all(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Trains all three regressors on the dataset and returns metrics for comparison."""
        comparison_results = {}
        for m_type in self.MODEL_FILES.keys():
            try:
                _, metrics = self.train_model(df, model_type=m_type)
                comparison_results[m_type] = metrics
            except Exception as e:
                # Add dummy/error metrics if training failed
                comparison_results[m_type] = {"MAE": 999, "MSE": 999, "RMSE": 999, "R2_Score": -999, "Accuracy": 0.0}
        return comparison_results

from dataclasses import dataclass, field
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, roc_auc_score, mean_absolute_error, r2_score
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from prophet import Prophet
import logging

# Configure logging
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

@dataclass
class TrainedModel:
    model_object: Any
    task_type: str
    target_col: str
    feature_names: list
    test_data: Tuple[pd.DataFrame, pd.Series] = field(default_factory=tuple)  # X_test, y_test
    metrics: Dict[str, float] = field(default_factory=dict)
    metric_explanations: Dict[str, str] = field(default_factory=dict)

    def to_plain_english(self) -> str:
        report = ["**Model Performance Report:**"]
        for metric, value in self.metrics.items():
            expl = self.metric_explanations.get(metric, "")
            report.append(f"- **{metric}:** {value:.2f} ({expl})")
        return "\n".join(report)

class ModelTrainer:
    """
    Executes the training plan.
    Handles data splitting, fitting, and calculating business-friendly metrics.
    """

    def train(self, df: pd.DataFrame, plan: Any) -> TrainedModel:
        target = plan.target_column
        
        # Dispatch based on task
        if plan.task_type == "Classification":
            return self._train_classification(df, plan)
        elif plan.task_type == "Regression":
            return self._train_regression(df, plan)
        elif plan.task_type == "TimeSeries":
            return self._train_timeseries(df, plan)
        else:
            raise ValueError(f"Unknown task type: {plan.task_type}")

    def _preprocess_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Robustly prepares features for interpretable models.
        - Extracts Year/Month/Day from dates (interpretable).
        - Fills missing values.
        - One-hot encodes categoricals.
        """
        df = df.copy()
        
        # 1. Handle Date Columns
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[f'{col}_Year'] = df[col].dt.year
                df[f'{col}_Month'] = df[col].dt.month
                df[f'{col}_DayOfWeek'] = df[col].dt.dayofweek
                df = df.drop(columns=[col])
        
        # 2. Impute Missing Values
        # Numeric -> Median
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(df[col].median())
            
        # Categorical -> "Unknown"
        for col in df.select_dtypes(include=['object', 'category', 'bool']).columns:
            df[col] = df[col].fillna("Unknown")
            
        # 3. Encoding
        df = pd.get_dummies(df, drop_first=True)
        
        return df

    def _train_classification(self, df: pd.DataFrame, plan: Any) -> TrainedModel:
        X_raw = df.drop(columns=[plan.target_column])
        y = df[plan.target_column]

        X = self._preprocess_features(X_raw)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if "Explainable Boosting" in plan.primary_candidate.name:
            model = ExplainableBoostingClassifier()
        else:
            model = LogisticRegression(max_iter=1000)

        model.fit(X_train, y_train)
        
        # Evaluate
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else preds
        
        acc = accuracy_score(y_test, preds)
        try:
            auc = roc_auc_score(y_test, probs)
        except:
            auc = 0.5  # Fallback for multiclass or single-class edge cases

        return TrainedModel(
            model_object=model,
            task_type="Classification",
            target_col=plan.target_column,
            feature_names=list(X.columns),
            test_data=(X_test, y_test),
            metrics={"Correctness (Accuracy)": acc, "Separation Power (AUC)": auc},
            metric_explanations={
                "Correctness (Accuracy)": "Percentage of predictions that were exactly right.",
                "Separation Power (AUC)": "Score from 0.5 (Guessing) to 1.0 (Perfect). Scores above 0.7 are considered good."
            }
        )

    def _train_regression(self, df: pd.DataFrame, plan: Any) -> TrainedModel:
        X_raw = df.drop(columns=[plan.target_column])
        y = df[plan.target_column]

        X = self._preprocess_features(X_raw)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if "Explainable Boosting" in plan.primary_candidate.name:
            model = ExplainableBoostingRegressor()
        else:
            model = LinearRegression()

        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        return TrainedModel(
            model_object=model,
            task_type="Regression",
            target_col=plan.target_column,
            feature_names=list(X.columns),
            test_data=(X_test, y_test),
            metrics={"Average Error (MAE)": mae, "Trend Capture (R²)": r2},
            metric_explanations={
                "Average Error (MAE)": f"On average, predictions are off by this amount in '{plan.target_column}' units.",
                "Trend Capture (R²)": "How well the model captures the variation. 1.0 is perfect, 0.0 is just guessing the average."
            }
        )

    def _train_timeseries(self, df: pd.DataFrame, plan: Any) -> TrainedModel:
        # Prophet requires specific column names: 'ds' (date) and 'y' (target)
        # We assume the time column was identified in the plan (need to pass it or find it)
        # In this MVP scaffold, we'll infer the date column again or assume it's passed.
        # For simplicity, we'll re-scan for the date column if not explicitly passed in 'plan'.
        
        # Finding date col (simplified for MVP)
        date_col = None
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                date_col = col
                break
        
        if not date_col:
            raise ValueError("No date column found for Time Series training.")

        pro_df = df[[date_col, plan.target_column]].rename(columns={date_col: 'ds', plan.target_column: 'y'})
        
        # Prophet handles missing values well, but let's drop NaNs in target
        pro_df = pro_df.dropna()

        # Split: Last 20% for testing
        cut_point = int(len(pro_df) * 0.8)
        train_df = pro_df.iloc[:cut_point]
        test_df = pro_df.iloc[cut_point:]

        model = Prophet()
        model.fit(train_df)
        
        forecast = model.predict(test_df[['ds']])
        preds = forecast['yhat'].values
        actuals = test_df['y'].values
        
        mae = mean_absolute_error(actuals, preds)

        return TrainedModel(
            model_object=model,
            task_type="TimeSeries",
            target_col=plan.target_column,
            feature_names=['ds'],
            test_data=(test_df, test_df['y']), # Prophet specific structure
            metrics={"Forecast Error (MAE)": mae},
            metric_explanations={
                "Forecast Error (MAE)": f"On average, future forecasts are off by this amount."
            }
        )

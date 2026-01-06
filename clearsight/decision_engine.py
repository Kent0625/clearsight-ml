from dataclasses import dataclass, field
from typing import List, Optional, Dict
import pandas as pd
import numpy as np

@dataclass
class ModelCandidate:
    name: str
    type: str  # "Linear", "Tree-based", "Prophet", etc.
    reason_for_choosing: str
    complexity_level: str  # "Simple", "Advanced but Interpretable"

@dataclass
class ModelPlan:
    task_type: str  # "Regression", "Classification", "TimeSeries"
    primary_candidate: ModelCandidate
    alternative_candidate: Optional[ModelCandidate]
    target_column: str
    rejected_reasons: List[str] = field(default_factory=list)

    def to_plain_english(self) -> str:
        report = [f"**Goal:** Perform {self.task_type} on '{self.target_column}'."]
        
        report.append(f"\n**Selected Model:** {self.primary_candidate.name}")
        report.append(f" - Why? {self.primary_candidate.reason_for_choosing}")
        
        if self.alternative_candidate:
            report.append(f"\n**Alternative:** {self.alternative_candidate.name}")
            report.append(f" - Why? {self.alternative_candidate.reason_for_choosing}")
            
        if self.rejected_reasons:
            report.append("\n**Rejected Approaches:**")
            for reason in self.rejected_reasons:
                report.append(f" - {reason}")
                
        return "\n".join(report)

class DecisionEngine:
    """
    The Brain: Decides whether to do Regression, Classification, or Time Series,
    and picks the best Interpretable Model.
    """

    def determine_plan(self, df: pd.DataFrame, target_col: str, time_col: Optional[str] = None) -> ModelPlan:
        
        task_type = self._identify_task(df, target_col, time_col)
        
        if task_type == "TimeSeries":
            return self._plan_time_series(target_col, time_col)
        elif task_type == "Classification":
            return self._plan_classification(df, target_col)
        else:
            return self._plan_regression(df, target_col)

    def _identify_task(self, df: pd.DataFrame, target_col: str, time_col: Optional[str]) -> str:
        # User explicitly requested time series or provided a valid date index
        if time_col and pd.api.types.is_datetime64_any_dtype(df[time_col]):
            return "TimeSeries"
        
        target_dtype = df[target_col].dtype
        unique_vals = df[target_col].nunique()

        # Heuristic: If object/bool, or numeric with very few unique values (<= 20) -> Classification
        if (pd.api.types.is_object_dtype(target_dtype) or 
            pd.api.types.is_bool_dtype(target_dtype) or 
            (pd.api.types.is_numeric_dtype(target_dtype) and unique_vals <= 10)):  # 10 is conservative
            return "Classification"
        
        return "Regression"

    def _plan_classification(self, df: pd.DataFrame, target_col: str) -> ModelPlan:
        # Primary: Explainable Boosting Machine (EBM)
        # Reason: Best-in-class accuracy for tabular data while remaining fully interpretable (additive).
        primary = ModelCandidate(
            name="Explainable Boosting Machine (EBM)",
            type="Additive Model",
            reason_for_choosing="It detects complex patterns like interactions (e.g., Age + Income combined) while allowing you to inspect every decision exactly like a scorecard.",
            complexity_level="Advanced but Interpretable"
        )

        # Alt: Logistic Regression
        # Reason: The gold standard for simple "odds" explanation.
        alt = ModelCandidate(
            name="Logistic Regression",
            type="Linear",
            reason_for_choosing="It's the simplest possible approach. Good for baselines and understanding direct relationships (e.g. 'Increasing X increases odds by Y%').",
            complexity_level="Simple"
        )

        return ModelPlan(
            task_type="Classification",
            primary_candidate=primary,
            alternative_candidate=alt,
            target_column=target_col,
            rejected_reasons=[
                "Deep Learning / Neural Networks: Rejected because they are 'black boxes'—we can't explain exactly why they made a specific decision.",
                "Random Forest / XGBoost: Rejected because while accurate, they are harder to explain individually than EBMs."
            ]
        )

    def _plan_regression(self, df: pd.DataFrame, target_col: str) -> ModelPlan:
        # Primary: EBM Regressor
        primary = ModelCandidate(
            name="Explainable Boosting Machine (EBM)",
            type="Additive Model",
            reason_for_choosing="It handles non-linear trends (e.g., sales go up then down) perfectly while remaining fully transparent.",
            complexity_level="Advanced but Interpretable"
        )

        # Alt: Linear Regression
        alt = ModelCandidate(
            name="Linear Regression",
            type="Linear",
            reason_for_choosing="The standard tool for predicting numbers. It provides a simple formula (y = mx + b).",
            complexity_level="Simple"
        )

        return ModelPlan(
            task_type="Regression",
            primary_candidate=primary,
            alternative_candidate=alt,
            target_column=target_col,
            rejected_reasons=[
                "Neural Networks: Cannot guarantee interpretability for safety-critical business decisions."
            ]
        )

    def _plan_time_series(self, target_col: str, time_col: str) -> ModelPlan:
        # Primary: Prophet
        primary = ModelCandidate(
            name="Prophet",
            type="Additive Time-Series",
            reason_for_choosing="Designed by Facebook for business forecasting. It explicitly models holidays, seasonality (weekly/yearly), and trends in a way you can read.",
            complexity_level="Advanced but Interpretable"
        )

        return ModelPlan(
            task_type="TimeSeries",
            primary_candidate=primary,
            alternative_candidate=None,  # ARIMA is often too technical for this MVP level
            target_column=target_col,
            rejected_reasons=[
                "LSTM / RNNs: Too complex and opaque for basic business forecasting needs."
            ]
        )

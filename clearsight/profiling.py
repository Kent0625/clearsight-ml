from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

@dataclass
class DataRisk:
    severity: str  # "Critical", "Warning", "Info"
    message: str
    column: Optional[str] = None
    action: Optional[str] = None

@dataclass
class DataProfile:
    rows: int
    cols: int
    numeric_cols: List[str]
    categorical_cols: List[str]
    datetime_cols: List[str]
    risks: List[DataRisk] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_plain_english(self) -> List[str]:
        """Returns a list of plain language findings."""
        report = [f"I analyzed {self.rows} rows and {self.cols} columns."]
        
        if not self.risks:
            report.append("Great news! The data looks clean and ready for analysis.")
        else:
            report.append(f"I found {len(self.risks)} potential issues to be aware of:")
            for risk in self.risks:
                prefix = "🔴" if risk.severity == "Critical" else "⚠️" if risk.severity == "Warning" else "ℹ️"
                msg = f"{prefix} {risk.message}"
                if risk.action:
                    msg += f" (Suggestion: {risk.action})"
                report.append(msg)
        return report

class Profiler:
    """
    Analyzes data to detect technical issues and translates them into 
    business-friendly risks.
    """

    def analyze(self, df: pd.DataFrame, target_col: Optional[str] = None) -> DataProfile:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        date_cols = df.select_dtypes(include=['datetime']).columns.tolist()

        profile = DataProfile(
            rows=len(df),
            cols=len(df.columns),
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            datetime_cols=date_cols
        )

        # 1. Check Data Size
        if len(df) < 50:
            profile.risks.append(DataRisk(
                severity="Critical",
                message="The dataset is very small (under 50 rows).",
                action="Model reliability will be low. Try to add more data."
            ))

        # 2. Check Missing Values
        self._check_missing(df, profile)

        # 3. Check ID Columns (High Cardinality)
        self._check_cardinality(df, cat_cols, profile)

        # 4. Check Target (if provided)
        if target_col:
            self._check_target(df, target_col, profile)

        # 5. Check Time Series Readiness (if date exists)
        if date_cols:
            self._check_time_series(df, date_cols[0], profile)

        return profile

    def _check_missing(self, df: pd.DataFrame, profile: DataProfile):
        for col in df.columns:
            missing_pct = df[col].isnull().mean()
            if missing_pct > 0.2:
                profile.risks.append(DataRisk(
                    severity="Warning",
                    message=f"Column '{col}' is missing {missing_pct:.0%} of its data.",
                    column=col,
                    action="We might drop this column or fill gaps automatically."
                ))
            elif missing_pct > 0:
                profile.risks.append(DataRisk(
                    severity="Info",
                    message=f"Column '{col}' has some missing values.",
                    column=col
                ))

    def _check_cardinality(self, df: pd.DataFrame, cat_cols: List[str], profile: DataProfile):
        for col in cat_cols:
            unique_count = df[col].nunique()
            # If unique values are > 90% of row count, it's likely an ID
            if unique_count > len(df) * 0.9 and unique_count > 20:
                profile.risks.append(DataRisk(
                    severity="Warning",
                    message=f"Column '{col}' looks like a unique ID (too many unique values).",
                    column=col,
                    action="It will likely be ignored during training."
                ))

    def _check_target(self, df: pd.DataFrame, target: str, profile: DataProfile):
        if target not in df.columns:
            return

        # Classification Imbalance
        if df[target].dtype == 'object' or df[target].nunique() < 10:
            counts = df[target].value_counts(normalize=True)
            min_class = counts.min()
            if min_class < 0.1:
                profile.risks.append(DataRisk(
                    severity="Warning",
                    message=f"The target '{target}' is imbalanced. The smallest group is only {min_class:.1%} of data.",
                    column=target,
                    action="Results might be biased towards the larger group."
                ))
        
        # Regression Outliers (Simple IQR check)
        elif pd.api.types.is_numeric_dtype(df[target]):
            q1 = df[target].quantile(0.25)
            q3 = df[target].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = df[(df[target] < lower_bound) | (df[target] > upper_bound)]
            if not outliers.empty:
                profile.risks.append(DataRisk(
                    severity="Info",
                    message=f"The target '{target}' has extreme high/low values (outliers).",
                    column=target,
                    action="Ensure these aren't data entry errors."
                ))

    def _check_time_series(self, df: pd.DataFrame, date_col: str, profile: DataProfile):
        # Sort and check gaps
        df_sorted = df.sort_values(by=date_col)
        # Check simple frequency inference
        try:
            inferred_freq = pd.infer_freq(df_sorted[date_col])
            if inferred_freq:
                profile.summary['time_frequency'] = inferred_freq
            else:
                profile.risks.append(DataRisk(
                    severity="Info",
                    message=f"The dates in '{date_col}' don't seem to follow a strict regular pattern (e.g., daily/weekly).",
                    column=date_col,
                    action="Time series forecasting might be less accurate."
                ))
        except:
            pass

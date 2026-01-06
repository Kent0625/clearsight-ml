from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

@dataclass
class Insight:
    feature_name: str
    impact_description: str  # "Increases Sales" or "Decreases Risk"
    strength_description: str  # "Strongly", "Moderately", "Slightly"
    plain_english: str
    actionable_tip: Optional[str] = None

@dataclass
class Explanation:
    model_type: str
    top_drivers: List[Insight]
    summary_text: str

    def to_plain_english(self) -> str:
        report = [f"**{self.summary_text}**\n"]
        report.append("Here are the top factors driving the results:")
        for idx, item in enumerate(self.top_drivers[:5], 1):  # Top 5 only
            report.append(f"{idx}. {item.plain_english}")
            if item.actionable_tip:
                report.append(f"   -> *Tip: {item.actionable_tip}*")
        return "\n".join(report)

class Explainer:
    """
    Translates model internals (coefficients, additive terms) into 
    business language.
    """

    def explain_model(self, trained_model) -> Explanation:
        model = trained_model.model_object
        
        # Dispatch based on model type
        if isinstance(model, (ExplainableBoostingClassifier, ExplainableBoostingRegressor)):
            return self._explain_ebm(trained_model)
        elif isinstance(model, (LogisticRegression, LinearRegression)):
            return self._explain_linear(trained_model)
        else:
            return Explanation("Unknown", [], "Model type not fully supported for detailed explanation yet.")

    def _explain_ebm(self, trained_model) -> Explanation:
        model = trained_model.model_object
        ebm_global = model.explain_global()
        
        feature_names = ebm_global.feature_names
        importances = ebm_global.data()['scores']  # Average absolute impact
        
        # Sort by importance
        sorted_indices = np.argsort(importances)[::-1]
        
        insights = []
        for i in sorted_indices:
            name = feature_names[i]
            score = importances[i]
            
            # Skip irrelevant features
            if score < 0.001:
                continue

            # EBMs are non-linear, so "direction" is complex. 
            # We state importance and general role.
            insights.append(Insight(
                feature_name=name,
                impact_description="influences prediction",
                strength_description="strongly" if i < 2 else "moderately",
                plain_english=f"**{name}** is a key driver. The model relies on this heavily to make decisions.",
                actionable_tip=f"Investigate how changes in {name} correlate with your target."
            ))

        summary = f"I found {len(insights)} important patterns."
        return Explanation("EBM", insights, summary)

    def _explain_linear(self, trained_model) -> Explanation:
        model = trained_model.model_object
        feature_names = trained_model.feature_names
        
        # Get coeffs. For Logistic, it's model.coef_[0], for Linear it's model.coef_
        if hasattr(model, 'coef_'):
            coefs = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
        else:
            return Explanation("Linear", [], "Could not extract coefficients.")

        # Create pairs of (feature, impact)
        features_impact = []
        for name, coef in zip(feature_names, coefs):
            features_impact.append((name, coef, abs(coef)))
        
        # Sort by absolute impact
        features_impact.sort(key=lambda x: x[2], reverse=True)
        
        insights = []
        for name, coef, abs_coef in features_impact:
            if abs_coef < 0.0001: 
                continue

            direction = "increases" if coef > 0 else "decreases"
            target_name = trained_model.target_col
            
            # Scale of strength (heuristic)
            strength = "strongly" if abs_coef > 1.0 else "moderately" if abs_coef > 0.1 else "slightly"
            
            # Generate Text
            text = f"**{name}** {strength} {direction} the {target_name}."
            
            # Action Tip
            if coef > 0:
                tip = f"To increase {target_name}, focus on increasing {name}."
            else:
                tip = f"To increase {target_name}, try to reduce {name}."

            insights.append(Insight(
                feature_name=name,
                impact_description=direction,
                strength_description=strength,
                plain_english=text,
                actionable_tip=tip
            ))

        summary = "This is a linear model, meaning each feature adds or subtracts directly from the result."
        return Explanation("Linear", insights, summary)

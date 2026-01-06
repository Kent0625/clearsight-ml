from typing import Any
import datetime

class ReportGenerator:
    """
    Assembles a full 'Data Science Report' from the various pipeline components.
    Output is strictly Markdown for easy rendering in Streamlit or export.
    """

    def generate_report(self, profile: Any, plan: Any, model: Any, explanation: Any) -> str:
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        
        # --- Header ---
        lines = [
            f"# ClearSight ML Analysis Report",
            f"**Generated:** {timestamp}",
            f"**Target:** {plan.target_column}",
            f"**Goal:** {plan.task_type}",
            "---"
        ]

        # --- Section 1: Data Health ---
        lines.append("## 1. Data Health Check")
        if not profile.risks:
            lines.append("✅ **Status: Excellent.** Your data is clean and ready.")
        else:
            lines.append(f"⚠️ **Status: {len(profile.risks)} issues found.**")
            for risk in profile.risks:
                lines.append(f"- {risk.severity}: {risk.message}")
                if risk.action:
                    lines.append(f"  - *Suggestion: {risk.action}*")
        lines.append("")

        # --- Section 2: Methodology ---
        lines.append("## 2. Methodology")
        lines.append(f"We selected **{plan.primary_candidate.name}** for this analysis.")
        lines.append(f"**Why?** {plan.primary_candidate.reason_for_choosing}")
        lines.append("")

        # --- Section 3: Key Drivers (Interpretation) ---
        lines.append("## 3. Key Drivers (What matters?)")
        lines.append(explanation.to_plain_english())
        lines.append("")

        # --- Section 4: Model Accuracy ---
        lines.append("## 4. Reliability Assessment")
        lines.append(model.to_plain_english())
        lines.append("")
        
        # --- Section 5: Conclusion ---
        lines.append("## 5. Conclusion & Next Steps")
        lines.append("Based on this analysis:")
        lines.append("1. **Review the Data Risks:** Ensure the issues in Section 1 aren't critical.")
        lines.append("2. **Validate the Drivers:** Do the Key Drivers in Section 3 make business sense?")
        lines.append("3. **Test in Real Life:** Use the model to predict new outcomes and see if it holds up.")

        return "\n".join(lines)

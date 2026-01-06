# ClearSight ML Analysis Report
**Generated:** 2026-01-06 19:45
**Target:** money
**Goal:** Regression
---
## 1. Data Health Check
⚠️ **Status: 2 issues found.**
- Info: Column 'card' has some missing values.
- Info: The dates in 'date' don't seem to follow a strict regular pattern (e.g., daily/weekly).
  - *Suggestion: Time series forecasting might be less accurate.*

## 2. Methodology
We selected **Explainable Boosting Machine (EBM)** for this analysis.
**Why?** It handles non-linear trends (e.g., sales go up then down) perfectly while remaining fully transparent.

## 3. Key Drivers (What matters?)
**I found 445 important patterns.**

Here are the top factors driving the results:
1. **coffee_name_Latte** is a key driver. The model relies on this heavily to make decisions.
   -> *Tip: Investigate how changes in coffee_name_Latte correlate with your target.*
2. **coffee_name_Cappuccino** is a key driver. The model relies on this heavily to make decisions.
   -> *Tip: Investigate how changes in coffee_name_Cappuccino correlate with your target.*
3. **coffee_name_Americano with Milk** is a key driver. The model relies on this heavily to make decisions.
   -> *Tip: Investigate how changes in coffee_name_Americano with Milk correlate with your target.*
4. **coffee_name_Hot Chocolate** is a key driver. The model relies on this heavily to make decisions.
   -> *Tip: Investigate how changes in coffee_name_Hot Chocolate correlate with your target.*
5. **coffee_name_Cocoa** is a key driver. The model relies on this heavily to make decisions.
   -> *Tip: Investigate how changes in coffee_name_Cocoa correlate with your target.*

## 4. Reliability Assessment
**Model Performance Report:**
- **Average Error (MAE):** 0.60 (On average, predictions are off by this amount in 'money' units.)
- **Trend Capture (R²):** 0.97 (How well the model captures the variation. 1.0 is perfect, 0.0 is just guessing the average.)

## 5. Conclusion & Next Steps
Based on this analysis:
1. **Review the Data Risks:** Ensure the issues in Section 1 aren't critical.
2. **Validate the Drivers:** Do the Key Drivers in Section 3 make business sense?
3. **Test in Real Life:** Use the model to predict new outcomes and see if it holds up.
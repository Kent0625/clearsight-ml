from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clearsight.profiling import Profiler
from clearsight.decision_engine import DecisionEngine
from clearsight.trainer import ModelTrainer
from clearsight.explainer import Explainer
from clearsight.reporter import ReportGenerator

app = FastAPI(
    title="ClearSight ML API",
    description="Automated, Interpretable Machine Learning API",
    version="0.1.0"
)

# --- Request Models ---
class DataPayload(BaseModel):
    data: List[Dict[str, Any]]
    target_column: str

# --- Response Models ---
class AnalysisResponse(BaseModel):
    task_type: str
    model_used: str
    data_risks: List[str]
    metrics: Dict[str, float]
    top_drivers: List[str]
    full_report_markdown: str

@app.get("/")
def read_root():
    return {"status": "active", "service": "ClearSight ML"}

@app.post("/analyze", response_model=AnalysisResponse)
def analyze_data(payload: DataPayload):
    """
    Full pipeline: Ingest -> Profile -> Train -> Explain -> Report
    """
    try:
        # 1. Convert to DataFrame
        df = pd.DataFrame(payload.data)
        if df.empty:
            raise HTTPException(status_code=400, detail="Data cannot be empty")
        
        if payload.target_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Target column '{payload.target_column}' not found in data.")

        # 2. Profile
        profiler = Profiler()
        profile = profiler.analyze(df, payload.target_column)
        risks_text = [r.message for r in profile.risks]

        # 3. Decision Engine
        engine = DecisionEngine()
        plan = engine.determine_plan(df, payload.target_column)

        # 4. Train
        trainer = ModelTrainer()
        model = trainer.train(df, plan)

        # 5. Explain
        explainer = Explainer()
        explanation = explainer.explain_model(model)
        drivers_text = [d.plain_english for d in explanation.top_drivers[:5]]

        # 6. Report
        reporter = ReportGenerator()
        report_md = reporter.generate_report(profile, plan, model, explanation)

        return AnalysisResponse(
            task_type=plan.task_type,
            model_used=plan.primary_candidate.name,
            data_risks=risks_text,
            metrics=model.metrics,
            top_drivers=drivers_text,
            full_report_markdown=report_md
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

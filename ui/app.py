import streamlit as st
import pandas as pd
import sys
import os

# Add parent directory to path so we can import clearsight
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clearsight.ingestion import DataIngestor, DataIngestionError
from clearsight.profiling import Profiler
from clearsight.decision_engine import DecisionEngine
from clearsight.trainer import ModelTrainer
from clearsight.explainer import Explainer
from clearsight.reporter import ReportGenerator

st.set_page_config(page_title="ClearSight ML", page_icon="🔮", layout="wide")

# --- Custom CSS for clean look ---
st.markdown("""
<style>
    .main { max-width: 1200px; margin: 0 auto; }
    .stAlert { padding: 10px; border-radius: 5px; }
    h1 { color: #2c3e50; }
    h2 { color: #34495e; font-size: 1.5em; margin-top: 30px; }
</style>
""", unsafe_allow_html=True)

st.title("🔮 ClearSight ML")
st.markdown("### Automated, Interpretable Data Science for Everyone")

# --- State Management ---
if 'df' not in st.session_state:
    st.session_state.df = None
if 'profile' not in st.session_state:
    st.session_state.profile = None
if 'trained_model' not in st.session_state:
    st.session_state.trained_model = None

# --- Step 1: Upload ---
st.header("1. Upload Data")
uploaded_file = st.file_uploader("Upload your CSV file (e.g., sales.csv, customers.csv)", type="csv")

if uploaded_file:
    try:
        if st.session_state.df is None:
            ingestor = DataIngestor()
            df = ingestor.load_csv(uploaded_file)
            st.session_state.df = df
            st.success(f"Loaded {len(df)} rows and {len(df.columns)} columns.")
        
        st.dataframe(st.session_state.df.head(3))
        
        # --- Profiling ---
        if st.session_state.profile is None:
            profiler = Profiler()
            st.session_state.profile = profiler.analyze(st.session_state.df)
        
        # Show Risks cleanly
        with st.expander("Data Health Check", expanded=True):
            risks = st.session_state.profile.to_plain_english()
            for line in risks:
                if "🔴" in line: st.error(line)
                elif "⚠️" in line: st.warning(line)
                else: st.info(line)

    except DataIngestionError as e:
        st.error(str(e))

# --- Step 2: Define Goal ---
if st.session_state.df is not None:
    st.header("2. Define Goal")
    columns = st.session_state.df.columns.tolist()
    target_col = st.selectbox("What do you want to predict?", ["Select a column..."] + columns)

    if target_col != "Select a column...":
        # --- Step 3: Analyze ---
        st.header("3. Run Analysis")
        if st.button("Start Analysis"):
            with st.spinner("Analyzing patterns..."):
                try:
                    # 1. Decision Engine
                    engine = DecisionEngine()
                    plan = engine.determine_plan(st.session_state.df, target_col)
                    st.info(f"Detected Task: **{plan.task_type}**. Selected Model: **{plan.primary_candidate.name}**.")

                    # 2. Training
                    trainer = ModelTrainer()
                    model = trainer.train(st.session_state.df, plan)
                    st.session_state.trained_model = model

                    # 3. Explanation
                    explainer = Explainer()
                    explanation = explainer.explain_model(model)

                    # 4. Report
                    reporter = ReportGenerator()
                    report_md = reporter.generate_report(st.session_state.profile, plan, model, explanation)
                    
                    st.session_state.report_md = report_md
                    st.success("Analysis Complete!")

                except Exception as e:
                    st.error(f"An error occurred during analysis: {str(e)}")
                    # st.exception(e) # Uncomment for debug

        # --- Step 4: Results ---
        if 'report_md' in st.session_state:
            st.header("4. Results")
            st.markdown(st.session_state.report_md)
            
            st.download_button(
                label="Download Report",
                data=st.session_state.report_md,
                file_name="clearsight_report.md",
                mime="text/markdown"
            )

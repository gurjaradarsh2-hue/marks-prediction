import streamlit as st
import pandas as pd
import numpy as np
import os
import io

# Import modular components
from src.data_generator import DataGenerator
from src.model import ModelManager
from src.utils import VisualizationHelper, PDFReportGenerator

# ----------------------------------------------------
# 1. Page Configuration & Theme Initialization
# ----------------------------------------------------
st.set_page_config(
    page_title="Student Marks Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design aesthetics (glassmorphism cards, gradients, and custom headers)
st.markdown("""
<style>
    /* Custom main background accent */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(15, 23, 42, 1) 0%, rgba(20, 29, 52, 1) 90%);
    }
    
    /* Card design layout */
    .card-panel {
        background-color: #1E293B;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        border: 1px solid #334155;
        box-shadow: 0 4px 15px 0 rgba(0, 0, 0, 0.25);
    }
    
    .card-title {
        color: #818CF8;
        font-weight: 700;
        font-size: 1.15rem;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Header typography */
    h1 {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        background: linear-gradient(to right, #818CF8, #38BDF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px !important;
    }
    
    h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #F8FAFC !important;
    }
    
    /* Button styles */
    .stButton>button {
        background: linear-gradient(90deg, #4F46E5 0%, #6366F1 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 6px -1px rgba(79, 70, 229, 0.2) !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 15px -3px rgba(79, 70, 229, 0.4) !important;
        background: linear-gradient(90deg, #4338CA 0%, #4F46E5 100%) !important;
    }
    
    /* Input adjustments */
    div[data-baseweb="slider"] {
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 2. File Path Setup
# ----------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(DATA_DIR, "student_marks_dataset.csv")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

model_manager = ModelManager(model_dir=MODEL_DIR)

# ----------------------------------------------------
# 3. Session State Initialization
# ----------------------------------------------------
if "df" not in st.session_state:
    # Auto-generate data if missing
    if not os.path.exists(DATASET_PATH):
        try:
            df_init = DataGenerator.generate_synthetic_data(num_samples=500)
            df_init.to_csv(DATASET_PATH, index=False)
            st.session_state.df = df_init
        except Exception as e:
            st.error(f"Initialization Error: Could not generate dataset. {str(e)}")
            st.session_state.df = pd.DataFrame()
    else:
        try:
            st.session_state.df = DataGenerator.load_and_clean_data(DATASET_PATH)
        except Exception as e:
            st.error(f"Initialization Error: Could not load existing dataset. {str(e)}")
            st.session_state.df = pd.DataFrame()

# Pre-train default model if it does not exist
if "current_model_type" not in st.session_state:
    st.session_state.current_model_type = "Linear Regression"

default_model_path = os.path.join(MODEL_DIR, model_manager.MODEL_FILES[st.session_state.current_model_type])
if not os.path.exists(default_model_path) and not st.session_state.df.empty:
    try:
        model_manager.train_model(st.session_state.df, model_type=st.session_state.current_model_type)
    except Exception as e:
        st.warning(f"Failed to auto-train default model: {str(e)}")

# Initialize default input values in session state
if "student_name" not in st.session_state:
    st.session_state.student_name = "Jane Doe"
if "study_hours" not in st.session_state:
    st.session_state.study_hours = 6.0
if "attendance" not in st.session_state:
    st.session_state.attendance = 85.0
if "sleep_hours" not in st.session_state:
    st.session_state.sleep_hours = 7.0
if "prev_marks" not in st.session_state:
    st.session_state.prev_marks = 70.0
if "assignments" not in st.session_state:
    st.session_state.assignments = 8

# Helper reset callback function
def reset_input_fields():
    st.session_state.student_name = "Jane Doe"
    st.session_state.study_hours = 6.0
    st.session_state.attendance = 85.0
    st.session_state.sleep_hours = 7.0
    st.session_state.prev_marks = 70.0
    st.session_state.assignments = 8
    if "predicted_marks" in st.session_state:
        del st.session_state.predicted_marks
    st.success("Inputs reset to default variables!")

# ----------------------------------------------------
# 4. Sidebar Navigation Panel
# ----------------------------------------------------
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #818CF8;'>Hub Control Panel</h2>", unsafe_allow_html=True)
    st.write("Navigate through system functions:")
    
    page = st.radio(
        "Navigation",
        options=["🔮 Predictions Dashboard", "📊 Diagnostic Charts", "⚙️ Model Engine & Dataset"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Active Model Status Info
    st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='card-title'>Active Model Status</div>", unsafe_allow_html=True)
    
    try:
        model_manager.load_model(st.session_state.current_model_type)
        st.success(f"Loaded: {st.session_state.current_model_type}")
    except FileNotFoundError:
        st.warning(f"No Model Loaded: {st.session_state.current_model_type}")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown(
        "<div style='text-align: center; color: #64748B; font-size: 0.8rem; margin-top: 50px;'>"
        "Student Marks Prediction System v1.0.0<br>Built with Streamlit & Scikit-learn"
        "</div>", 
        unsafe_allow_html=True
    )

# ----------------------------------------------------
# 5. Page: Predictions Dashboard
# ----------------------------------------------------
if page == "🔮 Predictions Dashboard":
    st.title("Student Marks Prediction Dashboard")
    st.write("Provide real-time student indices to estimate final grades instantly based on predictive modeling.")
    
    col_input, col_result = st.columns([1.2, 1.0])
    
    with col_input:
        st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>Academic Indicators Input</div>", unsafe_allow_html=True)
        
        # User input controls linked to Session State
        st.session_state.student_name = st.text_input(
            "Student Name", 
            value=st.session_state.student_name, 
            placeholder="E.g. Jane Doe"
        )
        
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.session_state.study_hours = st.slider(
                "Study Hours / Day", 
                min_value=1.0, 
                max_value=12.0, 
                value=st.session_state.study_hours, 
                step=0.5,
                help="Average amount of time spent studying outside of class daily."
            )
            st.session_state.attendance = st.slider(
                "Attendance Percentage (%)", 
                min_value=50.0, 
                max_value=100.0, 
                value=st.session_state.attendance, 
                step=1.0,
                help="Semester course attendance rate."
            )
            st.session_state.sleep_hours = st.slider(
                "Sleep Hours / Night", 
                min_value=4.0, 
                max_value=10.0, 
                value=st.session_state.sleep_hours, 
                step=0.5,
                help="Average nightly sleep duration."
            )
        with col_s2:
            st.session_state.prev_marks = st.slider(
                "Previous Exam Marks (%)", 
                min_value=40.0, 
                max_value=100.0, 
                value=st.session_state.prev_marks, 
                step=1.0,
                help="Average mark score of previous semester examinations."
            )
            st.session_state.assignments = st.slider(
                "Assignments Completed", 
                min_value=0, 
                max_value=15, 
                value=st.session_state.assignments, 
                step=1,
                help="Total number of successfully finished coursework assignments (max 15)."
            )
            
        st.markdown("<br>", unsafe_allow_html=True)
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            predict_btn = st.button("Predict Exam Marks", use_container_width=True)
        with col_btn2:
            st.button("Reset Inputs", on_click=reset_input_fields, use_container_width=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_result:
        st.markdown("<div class='card-panel' style='height: 100%; min-height: 480px;'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>Estimated Performance Analysis</div>", unsafe_allow_html=True)
        
        if predict_btn or "predicted_marks" in st.session_state:
            # Perform prediction
            if predict_btn:
                # Format inputs into dataframe matching trained features structure
                input_df = pd.DataFrame([{
                    "Study_Hours": st.session_state.study_hours,
                    "Attendance": st.session_state.attendance,
                    "Sleep_Hours": st.session_state.sleep_hours,
                    "Previous_Marks": st.session_state.prev_marks,
                    "Assignments_Completed": st.session_state.assignments
                }])
                
                with st.spinner("Computing regression parameters..."):
                    try:
                        pred_score = model_manager.predict(st.session_state.current_model_type, input_df)
                        st.session_state.predicted_marks = pred_score
                    except FileNotFoundError:
                        st.error(f"No trained model was found for '{st.session_state.current_model_type}'. Please navigate to 'Model Engine & Dataset' to train it first.")
                    except Exception as e:
                        st.error(f"Prediction Error: {str(e)}")
            
            # Show output if prediction exists in state
            if "predicted_marks" in st.session_state:
                pred_val = st.session_state.predicted_marks
                
                # Visual Indicator Color & Standing text
                if pred_val >= 85:
                    accent_col = "#10B981"  # Green
                    status_text = "Excellent Standing (First Class Honours)"
                    advise_text = "Excellent indicators. Keep maintaining this consistency!"
                elif pred_val >= 70:
                    accent_col = "#06B6D4"  # Cyan
                    status_text = "Good Standing (Upper Division)"
                    advise_text = "Solid score. Additional study hours could propel them to Honours."
                elif pred_val >= 50:
                    accent_col = "#F59E0B"  # Yellow
                    status_text = "Satisfactory Standing (Pass)"
                    advise_text = "Passing marks. Increasing attendance rate will yield much better stability."
                else:
                    accent_col = "#EF4444"  # Red
                    status_text = "Academic Intervention Recommended"
                    advise_text = "Critical warnings detected. Immediate support in study hours and tutoring recommended."
                
                # Render predicted score
                st.markdown(f"""
                <div style='text-align: center; margin-top: 10px;'>
                    <span style='font-size: 1.1rem; color: #64748B; font-weight: 600; text-transform: uppercase;'>Predicted Final Score</span>
                    <h1 style='font-size: 4.5rem; margin: 10px 0; background: linear-gradient(to bottom, #FFFFFF, #E2E8F0); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>{pred_val:.1f} %</h1>
                    <div style='background-color: {accent_col}; height: 5px; width: 60%; margin: 10px auto; border-radius: 10px;'></div>
                    <p style='color: {accent_col}; font-weight: bold; font-size: 1.2rem; margin-top: 5px;'>{status_text}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Output stats details
                st.markdown(f"**Assigned Student:** {st.session_state.student_name}")
                st.markdown(f"**Model Engine:** {st.session_state.current_model_type}")
                st.info(f"💡 **Academic Insight:** {advise_text}")
                
                # PDF report download
                try:
                    # Retrieve active model metrics to display on the report
                    _, active_metrics = model_manager.train_model(st.session_state.df, model_type=st.session_state.current_model_type)
                except Exception:
                    active_metrics = {"MAE": 0.0, "MSE": 0.0, "RMSE": 0.0, "R2_Score": 0.0, "Accuracy": 0.0}
                    
                input_params = {
                    "Study_Hours": st.session_state.study_hours,
                    "Attendance": st.session_state.attendance,
                    "Sleep_Hours": st.session_state.sleep_hours,
                    "Previous_Marks": st.session_state.prev_marks,
                    "Assignments_Completed": st.session_state.assignments
                }
                
                # Generate report in memory
                try:
                    report_pdf = PDFReportGenerator.generate_report(
                        student_name=st.session_state.student_name,
                        inputs=input_params,
                        predicted_marks=pred_val,
                        model_type=st.session_state.current_model_type,
                        metrics=active_metrics
                    )
                    
                    st.download_button(
                        label="📥 Download Academic Report PDF",
                        data=report_pdf,
                        file_name=f"Report_{st.session_state.student_name.replace(' ', '_')}_{datetime.datetime.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                except Exception as e:
                    st.warning(f"Could not build download report PDF: {str(e)}")
        else:
            st.markdown("""
            <div style='text-align: center; color: #64748B; margin-top: 100px;'>
                <p style='font-size: 5rem; margin-bottom: 10px;'>📊</p>
                <h3>Pending Inputs</h3>
                <p>Modify parameters on the left and click <b>Predict Exam Marks</b> to run the intelligence inference.</p>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------------------------------
# 6. Page: Diagnostic Charts
# ----------------------------------------------------
elif page == "📊 Diagnostic Charts":
    st.title("Academic Diagnostic Analytics")
    st.write("Explore dataset correlations, scatter plots, feature influences, and model comparisons below.")
    
    if st.session_state.df.empty:
        st.warning("The dataset is empty. Please generate or upload a dataset first in 'Model Engine & Dataset' page.")
    else:
        # Columns layout
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>Study Duration vs. Target Distribution</div>", unsafe_allow_html=True)
            try:
                fig1 = VisualizationHelper.plot_study_hours_vs_marks(st.session_state.df)
                st.pyplot(fig1)
            except Exception as e:
                st.error(f"Could not generate plot: {str(e)}")
            st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>Feature Weights Influence</div>", unsafe_allow_html=True)
            try:
                # Load active model to extract importances
                model_inst = model_manager.load_model(st.session_state.current_model_type)
                df_importance = model_manager.get_feature_importances(model_inst, st.session_state.current_model_type)
                fig3 = VisualizationHelper.plot_feature_importance(df_importance, st.session_state.current_model_type)
                st.pyplot(fig3)
            except FileNotFoundError:
                st.info("Feature importance display requires an active trained model. Run model training in the dashboard.")
            except Exception as e:
                st.error(f"Error drawing feature importance: {str(e)}")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_right:
            st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>Lifestyle & Academic Correlation Map</div>", unsafe_allow_html=True)
            try:
                fig2 = VisualizationHelper.plot_correlation_heatmap(st.session_state.df)
                st.pyplot(fig2)
            except Exception as e:
                st.error(f"Could not generate heatmap: {str(e)}")
            st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>Model Algorithms Performance Benchmarking</div>", unsafe_allow_html=True)
            
            metric_selected = st.selectbox(
                "Evaluation Benchmark Metric",
                options=["R2_Score", "RMSE", "MAE", "MSE"],
                format_func=lambda x: "R² Accuracy Score" if x == "R2_Score" else x
            )
            
            try:
                with st.spinner("Processing benchmark comparisons..."):
                    # Calculate comparison results on current dataset
                    compare_results = model_manager.train_and_compare_all(st.session_state.df)
                    fig4 = VisualizationHelper.plot_model_comparison(compare_results, metric=metric_selected)
                    st.pyplot(fig4)
            except Exception as e:
                st.error(f"Error drawing benchmarking map: {str(e)}")
            st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------------------------------
# 7. Page: Model Engine & Dataset Management
# ----------------------------------------------------
elif page == "⚙️ Model Engine & Dataset":
    st.title("Model Engine & Dataset Management")
    st.write("Tune models, change algorithms, upload custom tabular files, or generate mock variables.")
    
    tab_data, tab_model = st.tabs(["📂 Dataset Administration", "⚙️ Machine Learning Pipeline"])
    
    with tab_data:
        col_d1, col_d2 = st.columns([1.0, 1.0])
        
        with col_d1:
            st.markdown("<div class='card-panel' style='min-height: 380px;'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>Dataset Loading & Custom Upload</div>", unsafe_allow_html=True)
            
            # File Uploader
            uploaded_file = st.file_uploader(
                "Upload Custom CSV File", 
                type=["csv"],
                help="Ensure your columns are labeled closely to: Study Hours, Attendance, Sleep Hours, Previous Marks, Assignments Completed, and Final Marks."
            )
            
            if uploaded_file is not None:
                try:
                    df_custom = DataGenerator.load_and_clean_data(uploaded_file)
                    st.session_state.df = df_custom
                    # Save to local cache path
                    df_custom.to_csv(DATASET_PATH, index=False)
                    st.success("Custom CSV parsed, sanitized, and loaded into application successfully!")
                except Exception as e:
                    st.error(f"Invalid File Format: {str(e)}")
                    
            st.markdown("---")
            
            # Trigger dataset regeneration
            if st.button("Generate Realistic Synthetic Dataset", use_container_width=True):
                with st.spinner("Simulating student variables..."):
                    try:
                        df_synth = DataGenerator.generate_synthetic_data(num_samples=500)
                        df_synth.to_csv(DATASET_PATH, index=False)
                        st.session_state.df = df_synth
                        st.success("New 500-sample synthetic dataset successfully generated and stored!")
                    except Exception as e:
                        st.error(f"Failed to generate dataset: {str(e)}")
                        
            # Download Sample Dataset
            csv_template = DataGenerator.get_sample_csv_template()
            st.download_button(
                label="📥 Download Template CSV",
                data=csv_template,
                file_name="sample_student_marks_template.csv",
                mime="text/csv",
                use_container_width=True
            )
            
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_d2:
            st.markdown("<div class='card-panel' style='min-height: 380px;'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>Dataset Specifications</div>", unsafe_allow_html=True)
            
            if st.session_state.df.empty:
                st.warning("No data loaded. Generate or upload a file.")
            else:
                st.write(f"**Shape of dataset:** {st.session_state.df.shape[0]} rows, {st.session_state.df.shape[1]} columns")
                st.write("**Columns included:** " + ", ".join(st.session_state.df.columns))
                st.dataframe(st.session_state.df.head(6), use_container_width=True)
                
                # Mini statistical metrics table
                st.write("**Feature Averages:**")
                st.dataframe(st.session_state.df.describe().loc[['mean', 'min', 'max']], use_container_width=True)
                
            st.markdown("</div>", unsafe_allow_html=True)
            
    with tab_model:
        st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>Algorithm Training Suite</div>", unsafe_allow_html=True)
        
        col_m1, col_m2 = st.columns([1.0, 1.2])
        
        with col_m1:
            algorithm_selection = st.selectbox(
                "Select Training Algorithm",
                options=["Linear Regression", "Random Forest", "Decision Tree"],
                index=["Linear Regression", "Random Forest", "Decision Tree"].index(st.session_state.current_model_type)
            )
            
            split_ratio = st.slider(
                "Test Split Ratio (%)",
                min_value=10,
                max_value=40,
                value=20,
                step=5,
                help="Percentage of the dataset to withhold for testing evaluation."
            )
            
            train_btn = st.button("Train Selected Model", use_container_width=True)
            
        with col_m2:
            if train_btn:
                if st.session_state.df.empty:
                    st.error("Cannot train model. The active dataset is empty.")
                else:
                    progress_bar = st.progress(0)
                    progress_text = st.empty()
                    
                    try:
                        progress_text.text("Parsing dataset...")
                        progress_bar.progress(20)
                        
                        progress_text.text("Splitting features and labels...")
                        progress_bar.progress(40)
                        
                        progress_text.text(f"Fitting {algorithm_selection} algorithm...")
                        progress_bar.progress(70)
                        
                        # Trigger training
                        model_obj, metrics_dict = model_manager.train_model(
                            st.session_state.df,
                            model_type=algorithm_selection,
                            test_size=split_ratio / 100.0
                        )
                        
                        progress_text.text("Saving model serialization binary...")
                        progress_bar.progress(90)
                        
                        # Update session states
                        st.session_state.current_model_type = algorithm_selection
                        if "predicted_marks" in st.session_state:
                            del st.session_state.predicted_marks  # Clear prediction for new model
                            
                        progress_bar.progress(100)
                        progress_text.text("Model successfully trained!")
                        
                        # Show stats
                        st.markdown("<div style='margin-top: 15px;'>", unsafe_allow_html=True)
                        st.subheader(f"Results: {algorithm_selection}")
                        
                        # Table layout
                        m_df = pd.DataFrame([metrics_dict])
                        st.dataframe(m_df.style.highlight_max(color='#0F172A', axis=0), use_container_width=True)
                        
                        st.success("Model trained, evaluated, and saved for immediate predictions!")
                        st.markdown("</div>", unsafe_allow_html=True)
                        
                    except Exception as e:
                        progress_bar.empty()
                        progress_text.empty()
                        st.error(f"Training Failed: {str(e)}")
            else:
                st.info("Choose settings and click **Train Selected Model** to perform regression updates.")
                
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Comparative Summary Panel
        if not st.session_state.df.empty:
            st.markdown("<div class='card-panel'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>Historical Benchmarks Overview</div>", unsafe_allow_html=True)
            
            with st.spinner("Aggregating multi-model comparative statistics..."):
                try:
                    all_comparison = model_manager.train_and_compare_all(st.session_state.df)
                    comp_rows = []
                    for model_name, metrics in all_comparison.items():
                        comp_rows.append({
                            "Algorithm": model_name,
                            "R² Score": metrics.get("R2_Score", 0.0),
                            "Accuracy (%)": metrics.get("Accuracy", 0.0),
                            "Mean Absolute Error (MAE)": metrics.get("MAE", 0.0),
                            "Root Mean Sq. Error (RMSE)": metrics.get("RMSE", 0.0)
                        })
                    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)
                except Exception as e:
                    st.error(f"Failed to load comparisons: {str(e)}")
            st.markdown("</div>", unsafe_allow_html=True)

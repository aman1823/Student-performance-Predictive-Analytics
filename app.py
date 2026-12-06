import os
import joblib
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "best_model.joblib")
METRICS_PATH = os.path.join(ROOT, "outputs", "evaluation_summary.json")

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Performance Prediction")
st.write("Estimate a student's final exam score using academic and lifestyle indicators.")
st.info("This is an educational decision-support demo. Predictions are estimates, not labels of a student's ability.")

if not os.path.exists(MODEL_PATH):
    st.warning("Model not found. First run: python src_train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Enter student information")
c1, c2 = st.columns(2)
with c1:
    study = st.slider("Study hours per day", 0.5, 12.0, 4.0, 0.5)
    attendance = st.slider("Attendance (%)", 0, 100, 80)
    previous = st.slider("Previous exam score", 0, 100, 65)
    assignments = st.slider("Assignments completed (out of 10)", 0, 10, 7)
with c2:
    sleep = st.slider("Sleep hours per day", 3.0, 12.0, 7.0, 0.5)
    internet = st.selectbox("Internet access", ["Yes", "No"])
    activity = st.selectbox("Extracurricular activity", ["Yes", "No"])
    stress = st.slider("Stress level (1 = low, 5 = high)", 1, 5, 3)

if st.button("Predict performance", type="primary"):
    sample = pd.DataFrame([{
        "study_hours_per_day": study,
        "attendance_percentage": attendance,
        "previous_exam_score": previous,
        "assignments_completed": assignments,
        "sleep_hours": sleep,
        "internet_access": internet,
        "extracurricular_activity": activity,
        "stress_level": stress
    }])
    score = float(model.predict(sample)[0])
    score = max(0, min(100, score))
    st.metric("Predicted final exam score", f"{score:.1f} / 100")
    if score >= 75:
        st.success("Estimated outcome: Strong performance range")
    elif score >= 50:
        st.warning("Estimated outcome: Moderate performance range")
    else:
        st.error("Estimated outcome: Support may be useful")
    st.caption("Use the estimate to guide supportive interventions such as tutoring, attendance support, or study planning.")

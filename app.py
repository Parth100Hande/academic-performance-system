import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------------------------
# Load trained artifacts
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model", "trained_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.pkl"))
label_encoder = joblib.load(os.path.join(BASE_DIR, "model", "label_encoder.pkl"))

# ✅ EXACT feature order used during training
FEATURE_COLUMNS = list(scaler.feature_names_in_)

# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------
st.set_page_config(page_title="Academic Performance Forecasting", layout="centered")

st.title("🎓 Academic Performance Forecasting System")
st.subheader("Early Risk Detection using Machine Learning")

attendance = st.slider("Attendance (%)", 0, 100, 75)
internal_marks = st.slider("Internal Marks", 0, 100, 65)
assignment_score = st.slider("Assignment Score", 0, 100, 70)
prev_cgpa = st.slider("Previous CGPA", 0.0, 10.0, 7.0)
study_hours = st.slider("Study Hours / Week", 0, 40, 8)
backlogs = st.selectbox("Backlogs", [0, 1, 2, 3])
participation = st.selectbox("Participation", ["Low", "Medium", "High"])
stress_level = st.slider("Stress Level (1–5)", 1, 5, 3)

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.button("🔍 Predict Performance"):
    try:
        # -----------------------------
        # Encode participation
        # -----------------------------
        participation_numeric = {"Low": 0, "Medium": 1, "High": 2}[participation]

        # -----------------------------
        # Feature engineering (SAME AS TRAINING)
        # -----------------------------
        engagement_score = attendance * (participation_numeric + 1)

        academic_risk_index = (
            (100 - attendance) * 0.3 +
            backlogs * 10 +
            stress_level * 5 -
            study_hours * 2
        )

        # -----------------------------
        # Input feature dictionary
        # -----------------------------
        input_dict = {
            "Attendance": attendance,
            "InternalMarks": internal_marks,
            "AssignmentScore": assignment_score,
            "PreviousCGPA": prev_cgpa,
            "StudyHours": study_hours,
            "Backlogs": backlogs,
            "StressLevel": stress_level,
            "ParticipationNumeric": participation_numeric,
            "EngagementScore": engagement_score,
            "AcademicRiskIndex": academic_risk_index,
            "Participation_Low": 1 if participation == "Low" else 0,
            "Participation_Medium": 1 if participation == "Medium" else 0,
        }

        input_df = pd.DataFrame([input_dict])

        # ✅ Force correct column order
        input_df = input_df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

        # -----------------------------
        # Predict
        # -----------------------------
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)
        probabilities = model.predict_proba(input_scaled)

        predicted_label = label_encoder.inverse_transform(prediction)[0]
        confidence = probabilities[0].max() * 100

        # -----------------------------
        # Output
        # -----------------------------
        st.success(f"🎯 Predicted Performance: **{predicted_label}**")
        st.info(f"📊 Confidence Level: **{confidence:.2f}%**")

        # =========================
        # 📊 Probability Distribution
        # =========================
        st.subheader("📊 Prediction Probability Distribution")

        proba_df = pd.DataFrame({
            "Performance Category": label_encoder.classes_,
            "Probability (%)": probabilities[0] * 100
        }).sort_values("Probability (%)", ascending=False)

        st.bar_chart(proba_df.set_index("Performance Category"))

        top = proba_df.iloc[0]
        st.success(f"🎯 Highest Confidence: **{top['Performance Category']}** ({top['Probability (%)']:.2f}%)")

        # =========================
        # 📈 Student vs Dataset Average
        # =========================
        st.subheader("📈 Student vs Dataset Average Comparison")

        data_path = os.path.join(BASE_DIR, "data", "student_data.csv")
        full_df = pd.read_csv(data_path)

        # Apply SAME feature engineering to dataset
        full_df["ParticipationNumeric"] = full_df["Participation"].map(
            {"Low": 0, "Medium": 1, "High": 2}
        )

        full_df["EngagementScore"] = (
            full_df["Attendance"] * (full_df["ParticipationNumeric"] + 1)
        )

        full_df["AcademicRiskIndex"] = (
            (100 - full_df["Attendance"]) * 0.3 +
            full_df["Backlogs"] * 10 +
            full_df["StressLevel"] * 5 -
            full_df["StudyHours"] * 2
        )

        comparison_features = [
            "Attendance",
            "InternalMarks",
            "StudyHours",
            "StressLevel",
            "Backlogs"
        ]

        comparison_df = pd.DataFrame({
            "Student": [
                attendance,
                internal_marks,
                study_hours,
                stress_level,
                backlogs
            ],
            "Dataset Average": full_df[comparison_features].mean().values
        }, index=comparison_features)

        st.bar_chart(comparison_df)
        
        # =========================
        # 🚨 Early Warning Alerts
        # =========================

        st.subheader("🚨 Early Warning Alerts")

        alerts = []

        # Rule-based risk checks
        if attendance < 75:
            alerts.append("📉 Low attendance may negatively impact final performance.")

        if backlogs > 0:
            alerts.append("📚 Existing backlogs increase academic risk.")

        if stress_level >= 4:
            alerts.append("😰 High stress levels detected. This may affect consistency.")

        if study_hours < 8:
            alerts.append("⏱️ Low weekly study hours. Increasing study time is recommended.")

        # Overall risk assessment
        if academic_risk_index >= 60:
            risk_level = "High Risk"
            risk_color = "error"
        elif academic_risk_index >= 30:
            risk_level = "Moderate Risk"
            risk_color = "warning"
        else:
            risk_level = "Low Risk"
            risk_color = "success"

        # Display overall risk
        if risk_color == "error":
            st.error(f"🔴 Overall Academic Risk Level: **{risk_level}**")
        elif risk_color == "warning":
            st.warning(f"🟡 Overall Academic Risk Level: **{risk_level}**")
        else:
            st.success(f"🟢 Overall Academic Risk Level: **{risk_level}**")

        # Display alerts
        if alerts:
            st.markdown("### ⚠️ Identified Risk Factors")
            for alert in alerts:
                st.write(f"- {alert}")
        else:
            st.markdown("✅ No major risk factors detected. Keep up the good work!")
        
        # =========================
        # 🧠 Academic Risk Propagation Graph
        # =========================

        st.subheader("🧠 Academic Risk Propagation Graph")

        st.caption(
            "This graph illustrates how academic risk factors propagate and influence final performance."
        )

        # Create causal-style relationship table
        risk_graph_data = {
            "From": [
                "High Stress",
                "Low Attendance",
                "Backlogs",
                "Low Study Hours",
                "CGPA Drop"
            ],
            "To": [
                "Low Attendance",
                "CGPA Drop",
                "CGPA Drop",
                "High Stress",
                "Poor Performance"
            ]
        }

        risk_graph_df = pd.DataFrame(risk_graph_data)

        st.dataframe(risk_graph_df, use_container_width=True)

        st.markdown("""
        **Interpretation:**
        - High stress often reduces attendance and study efficiency  
        - Backlogs and attendance issues reduce CGPA  
        - CGPA strongly influences final academic performance  
        """)        

    except Exception as e:
        st.error("❌ Prediction failed")
        st.exception(e)
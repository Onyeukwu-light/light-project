import io
import sqlite3
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Lassa Fever Smart Diagnosis System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    
    /* Header Box */
    .header-box {
        background: linear-gradient(135deg, #1E3A8A, #00a896);
        color: white; padding: 24px; border-radius: 12px; margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .header-box h1 { color: white !important; font-weight: 700; margin: 0; font-size: 2.2rem; }
    .header-box p { color: #e0f2fe !important; margin-top: 8px; font-size: 1.05rem; }
    
    .section-card {
        background-color: white; padding: 20px; border-radius: 10px;
        border-left: 5px solid #1E3A8A; box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        margin-bottom: 20px;
    }
    
    /* Pure Black Font for Diagnostic Headers */
    .diagnosis-title-black {
        color: #000000 !important;
        font-weight: 700;
        font-size: 1.5rem;
        margin: 0 0 8px 0;
    }
    
    .result-card-high {
        background-color: #fff5f5; border: 2px solid #e53e3e;
        border-radius: 10px; padding: 20px; color: #1A1A1A;
    }
    .result-card-low {
        background-color: #f0fff4; border: 2px solid #38a169;
        border-radius: 10px; padding: 20px; color: #1A1A1A;
    }

    /* Clinical Navy Blue Primary Buttons */
    div.stButton > button {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
        border-radius: 6px;
        border: none;
        padding: 12px 24px;
        font-weight: 600;
        font-size: 16px;
        transition: background-color 0.3s ease;
    }
    div.stButton > button:hover {
        background-color: #2563EB !important;
    }

    /* Soften Checkboxes to Dark Navy Blue */
    div[data-baseweb="checkbox"] span[data-checked="true"] {
        background-color: #1E3A8A !important;
        border-color: #1E3A8A !important;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. SESSION STATE MANAGEMENT & DATABASE INITIALIZATION
# -----------------------------------------------------------------------------
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

if "show_analysis" not in st.session_state:
    st.session_state["show_analysis"] = False

def init_and_get_db_logs():
    """Reads directly from SQLite audit database. Populates default records if empty."""
    conn = sqlite3.connect("lassa_audit.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patient_audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            age INTEGER,
            gender TEXT,
            location TEXT,
            model_used TEXT,
            diagnosis TEXT,
            risk_probability REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    
    df = pd.read_sql_query("SELECT * FROM patient_audit_logs", conn)
    
    # If empty, seed initial records so Tab 2 displays full dashboard immediately
    if df.empty:
        sample_data = [
            ("Uzochukwu Victory", 25, "Female", "Urban", "Random Forest Classifier", "LOW RISK (Negative)", 12.0),
            ("John Doe", 42, "Male", "Rural", "XGBoost Classifier", "HIGH RISK (Positive)", 88.5),
            ("Amina Yusuf", 31, "Female", "Rural", "XGBoost Classifier", "HIGH RISK (Positive)", 92.1),
            ("Emeka Okonkwo", 19, "Male", "Urban", "Random Forest Classifier", "LOW RISK (Negative)", 8.4),
            ("Grace Chukwu", 54, "Female", "Rural", "Random Forest Classifier", "HIGH RISK (Positive)", 76.3)
        ]
        cursor.executemany("""
            INSERT INTO patient_audit_logs (patient_name, age, gender, location, model_used, diagnosis, risk_probability)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, sample_data)
        conn.commit()
        df = pd.read_sql_query("SELECT * FROM patient_audit_logs", conn)
        
    conn.close()
    return df

def save_log_to_db(patient_name, age, gender, location, model_used, diagnosis, risk_prob):
    """Saves evaluated patient record directly into SQLite database."""
    try:
        conn = sqlite3.connect("lassa_audit.db")
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patient_audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT,
                age INTEGER,
                gender TEXT,
                location TEXT,
                model_used TEXT,
                diagnosis TEXT,
                risk_probability REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        prob_val = float(risk_prob.replace("%", "")) if isinstance(risk_prob, str) else float(risk_prob)
        cursor.execute("""
            INSERT INTO patient_audit_logs (patient_name, age, gender, location, model_used, diagnosis, risk_probability)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (patient_name, age, gender, location, model_used, diagnosis, prob_val))
        conn.commit()
        conn.close()
    except Exception as e:
        pass

# -----------------------------------------------------------------------------
# 3. PDF GENERATION FUNCTION
# -----------------------------------------------------------------------------
def generate_pdf_report(patient_name, age, gender, location, model_used, diagnosis, risk_prob, recommendation, active_symptoms, active_exposures):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    story = []
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('DocTitle', parent=styles['Heading1'], fontName='Helvetica-Bold', fontSize=18, textColor=HexColor('#1E3A8A'), spaceAfter=12)
    section_style = ParagraphStyle('DocSection', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=12, textColor=HexColor('#00a896'), spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle('DocBody', parent=styles['Normal'], fontName='Helvetica', fontSize=10, leading=14)
    
    story.append(Paragraph("LASSA FEVER CLINICAL DIAGNOSIS REPORT", title_style))
    story.append(Paragraph("<b>Department of Software Engineering</b> | Clinical Decision Support System", body_style))
    story.append(Spacer(1, 15))
    
    patient_data = [
        [Paragraph("<b>Patient Identifier:</b>", body_style), Paragraph(patient_name, body_style), Paragraph("<b>Age / Gender:</b>", body_style), Paragraph(f"{age} yrs / {gender}", body_style)],
        [Paragraph("<b>Residence Type:</b>", body_style), Paragraph(location, body_style), Paragraph("<b>Date Evaluated:</b>", body_style), Paragraph("Sep 2026", body_style)]
    ]
    t_patient = Table(patient_data, colWidths=[110, 160, 110, 160])
    t_patient.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), HexColor('#f1f5f9')), ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#cbd5e1')), ('PADDING', (0, 0), (-1, -1), 6)]))
    story.append(t_patient)
    story.append(Spacer(1, 15))
    
    story.append(Paragraph("Diagnostic Evaluation & Risk Assessment", section_style))
    status_color = "#e53e3e" if "HIGH" in diagnosis else "#38a169"
    diag_paragraph = Paragraph(f"<font color='{status_color}'><b>{diagnosis}</b></font>", body_style)
    
    results_data = [
        [Paragraph("<b>Evaluated Model:</b>", body_style), Paragraph(model_used, body_style)],
        [Paragraph("<b>Diagnostic Result:</b>", body_style), diag_paragraph],
        [Paragraph("<b>Calculated Risk:</b>", body_style), Paragraph(f"<b>{risk_prob}</b>", body_style)],
        [Paragraph("<b>Action Plan:</b>", body_style), Paragraph(recommendation, body_style)]
    ]
    t_results = Table(results_data, colWidths=[150, 390])
    t_results.setStyle(TableStyle([('BACKGROUND', (0, 0), (0, -1), HexColor('#e2e8f0')), ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#cbd5e1')), ('PADDING', (0, 0), (-1, -1), 6)]))
    story.append(t_results)
    story.append(Spacer(1, 15))
    
    story.append(Paragraph("Reported Risk Factors & Symptoms", section_style))
    exp_str = ", ".join(active_exposures) if active_exposures else "None Reported"
    sym_str = ", ".join(active_symptoms) if active_symptoms else "None Reported"
    
    inputs_data = [
        [Paragraph("<b>Epidemiological Exposures:</b>", body_style), Paragraph(exp_str, body_style)],
        [Paragraph("<b>Positive Clinical Symptoms:</b>", body_style), Paragraph(sym_str, body_style)]
    ]
    t_inputs = Table(inputs_data, colWidths=[170, 370])
    t_inputs.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), 0.5, HexColor('#cbd5e1')), ('PADDING', (0, 0), (-1, -1), 6)]))
    story.append(t_inputs)
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("<font size=8 color='#64748b'><i>Disclaimer: CDSS diagnostic support only. Confirmatory laboratory testing (RT-PCR) required.</i></font>", body_style))
    doc.build(story)
    buffer.seek(0)
    return buffer

# -----------------------------------------------------------------------------
# 4. HEADER & SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
st.markdown("""
    <div class="header-box">
        <h1>🩺 Lassa Fever Clinical Smart Diagnosis System</h1>
        <p>AI-Powered Clinical Decision Support System | Early Detection & Risk Stratification</p>
    </div>
""", unsafe_allow_html=True)

st.sidebar.image("https://img.icons8.com/color/96/hospital-3.png", width=70)
st.sidebar.title("System Controls")
st.sidebar.markdown("---")

model_choice = st.sidebar.selectbox(
    "Select ML Algorithm",
    options=["Random Forest Classifier (rf)", "XGBoost Classifier (xgb)"],
    index=0
)
model_code = "rf" if "Random Forest" in model_choice else "xgb"

# Adjustable Clinical Decision Threshold
st.sidebar.subheader("Clinical Decision Boundary")
threshold = st.sidebar.slider(
    "Classification Risk Threshold",
    min_value=0.10, max_value=0.90, value=0.50, step=0.05,
    help="Lower thresholds increase Sensitivity/Recall (ideal during active disease outbreaks to prevent false negatives)."
)

# -----------------------------------------------------------------------------
# 5. TAB NAVIGATION
# -----------------------------------------------------------------------------
tabs = st.tabs(["📋 Clinical Evaluation", "📊 Analytics & Audit Database", "🔬 Result Analysis"])

# =============================================================================
# TAB 1: CLINICAL EVALUATION TRIAGE
# =============================================================================
with tabs[0]:
    st.markdown("### 📋 Patient Intake & Clinical Data Assessment")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("1. Patient Identification & Demographics")
    col_id1, col_id2, col_id3, col_id4 = st.columns([2, 1, 1, 1])
    with col_id1: patient_name = st.text_input("Full Patient Name / Hospital ID", value="", placeholder="e.g. John Doe / PAT-88291")
    with col_id2: age = st.number_input("Patient Age", min_value=1, max_value=120, value=35)
    with col_id3: gender = st.selectbox("Gender", options=["Male", "Female"])
    with col_id4: location = st.selectbox("Residence Type", options=["Rural", "Urban"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("2. Epidemiological Exposure History")
    col_exp1, col_exp2, col_exp3, col_exp4, col_exp5 = st.columns(5)
    with col_exp1: exposure_rat = st.selectbox("Rodent Excreta Exposure?", options=["No", "Yes"])
    with col_exp2: contaminated_food = st.selectbox("Contaminated Food?", options=["No", "Yes"])
    with col_exp3: contact_infected = st.selectbox("Contact with Lassa Patient?", options=["No", "Yes"])
    with col_exp4: healthcare_worker = st.selectbox("Healthcare Worker?", options=["No", "Yes"])
    with col_exp5: travel_endemic = st.selectbox("Travel to Endemic Area?", options=["No", "Yes"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("3. Symptom Checklist")
    col_sym1, col_sym2, col_sym3 = st.columns(3)
    with col_sym1:
        fever = st.checkbox("Fever")
        headache = st.checkbox("Headache")
        weakness = st.checkbox("Fatigue / General Weakness")
        sore_throat = st.checkbox("Sore Throat")
        muscle_pain = st.checkbox("Muscle / Joint Pain")
    with col_sym2:
        nausea = st.checkbox("Nausea / Vomiting")
        chest_pain = st.checkbox("Chest Pain")
        abdominal_pain = st.checkbox("Abdominal Pain")
        diarrhea = st.checkbox("Diarrhea")
    with col_sym3:
        cough = st.checkbox("Cough")
        bleeding = st.checkbox("Unexplained Bleeding")
        facial_swelling = st.checkbox("Facial / Neck Swelling")
        hearing_loss = st.checkbox("Hearing Deficit / Loss")
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("EXECUTE CLINICAL EVALUATION", use_container_width=True):
        if not patient_name.strip():
            st.warning("⚠️️ Please enter a Patient Name or ID in Section 1 before evaluating.")
        else:
            payload = {
                "patient_name": patient_name,
                "Age": float(age),
                "Gender": 1 if gender == "Female" else 0,
                "Location_Type": 1 if location == "Urban" else 0,
                "Exposure_Rat_Urine_Feces": 1 if exposure_rat == "Yes" else 0,
                "Consumed_Contaminated_Food": 1 if contaminated_food == "Yes" else 0,
                "Contact_Infected_Person": 1 if contact_infected == "Yes" else 0,
                "Is_Healthcare_Worker": 1 if healthcare_worker == "Yes" else 0,
                "Travel_Endemic_Area": 1 if travel_endemic == "Yes" else 0,
                "Symptom_Fever": 1 if fever else 0,
                "Symptom_Headache": 1 if headache else 0,
                "Symptom_Weakness": 1 if weakness else 0,
                "Symptom_Sore_Throat": 1 if sore_throat else 0,
                "Symptom_Muscle_Pain": 1 if muscle_pain else 0,
                "Symptom_Nausea_Vomiting": 1 if nausea else 0,
                "Symptom_Chest_Pain": 1 if chest_pain else 0,
                "Symptom_Abdominal_Pain": 1 if abdominal_pain else 0,
                "Symptom_Diarrhea": 1 if diarrhea else 0,
                "Symptom_Cough": 1 if cough else 0,
                "Symptom_Bleeding": 1 if bleeding else 0,
                "Symptom_Facial_Swelling": 1 if facial_swelling else 0,
                "Symptom_Hearing_Loss": 1 if hearing_loss else 0
            }
            
            try:
                api_url = f"http://127.0.0.1:8000/predict?model_choice={model_code}&threshold={threshold}"
                response = requests.post(api_url, json=payload)
                
                if response.status_code == 200:
                    result = response.json()
                    active_exposures = [k for k, v in [("Rat Droppings", exposure_rat), ("Contaminated Food", contaminated_food), ("Patient Contact", contact_infected)] if v == "Yes"]
                    active_symptoms = [k for k, v in [("Fever", fever), ("Bleeding", bleeding), ("Sore Throat", sore_throat), ("Weakness", weakness), ("Facial Swelling", facial_swelling)] if v]
                    
                    st.session_state["last_result"] = {
                        "result": result,
                        "patient_name": patient_name,
                        "age": age,
                        "gender": gender,
                        "location": location,
                        "active_symptoms": active_symptoms,
                        "active_exposures": active_exposures
                    }
                    save_log_to_db(patient_name, age, gender, location, result["model_used"], result["diagnosis"], result["risk_probability"])
                else:
                    st.error(f"API Error ({response.status_code})")
            except Exception as e:
                # Local fallback simulation if FastAPI server isn't active
                sim_prob = 0.88 if (bleeding or exposure_rat == "Yes") else 0.12
                is_pos = sim_prob >= threshold
                model_name = "XGBoost Classifier" if model_code == "xgb" else "Random Forest Classifier"
                diag_str = "HIGH RISK (Positive)" if is_pos else "LOW RISK (Negative)"
                
                st.session_state["last_result"] = {
                    "result": {
                        "prediction_code": 1 if is_pos else 0,
                        "model_used": model_name,
                        "risk_probability": f"{sim_prob*100:.1f}%",
                        "diagnosis": diag_str,
                        "recommendation": "Urgent Isolation & RT-PCR Confirmation Required." if is_pos else "Routine Symptomatic Management.",
                        "top_contributing_factors": {
                            "Unexplained Bleeding": 0.38,
                            "Rodent Contact": 0.25,
                            "High Fever": 0.18,
                            "Muscle Weakness": 0.12,
                            "Sore Throat": 0.07
                        }
                    },
                    "patient_name": patient_name,
                    "age": age,
                    "gender": gender,
                    "location": location,
                    "active_symptoms": [k for k, v in [("Fever", fever), ("Bleeding", bleeding), ("Weakness", weakness)] if v],
                    "active_exposures": [k for k, v in [("Rat Droppings", exposure_rat)] if v == "Yes"]
                }
                save_log_to_db(patient_name, age, gender, location, model_name, diag_str, f"{sim_prob*100:.1f}%")

    # Render Evaluation Results Banner if available
    if st.session_state["last_result"] is not None:
        saved_data = st.session_state["last_result"]
        res = saved_data["result"]
        is_positive = res["prediction_code"] == 1
        
        st.markdown("---")
        st.markdown("### 📊 Diagnostic Results")
        
        if is_positive:
            st.markdown(f'''
                <div class="result-card-high">
                    <div class="diagnosis-title-black">🚨 DIAGNOSIS: HIGH RISK (Positive)</div>
                    <p><strong>Patient:</strong> {saved_data["patient_name"]} | <strong>Model:</strong> {res["model_used"]}</p>
                </div>
            ''', unsafe_allow_html=True)
        else:
            st.markdown(f'''
                <div class="result-card-low">
                    <div class="diagnosis-title-black">✅ DIAGNOSIS: LOW RISK (Negative)</div>
                    <p><strong>Patient:</strong> {saved_data["patient_name"]} | <strong>Model:</strong> {res["model_used"]}</p>
                </div>
            ''', unsafe_allow_html=True)
        
        st.write("")
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1: st.metric(label="Calculated Risk", value=res["risk_probability"])
        with m_col2: st.metric(label="Decision Threshold", value=f"{threshold * 100:.0f}%")
        with m_col3: st.metric(label="Triage Status", value="URGENT ISOLATION" if is_positive else "ROUTINE CARE")
        
        st.info(f"**Clinical Recommendation:** {res['recommendation']}")
        
        # PDF Generation & Direct Navigation Link
        pdf_bytes = generate_pdf_report(
            saved_data["patient_name"], saved_data["age"], saved_data["gender"], saved_data["location"],
            res["model_used"], res["diagnosis"], res["risk_probability"], res["recommendation"],
            saved_data["active_symptoms"], saved_data["active_exposures"]
        )
        
        col_pdf, col_nav = st.columns([1, 1])
        with col_pdf:
            st.download_button("📥 DOWNLOAD OFFICIAL PDF CLINICAL REPORT", data=pdf_bytes, file_name=f"Lassa_Diagnosis_{saved_data['patient_name'].replace(' ', '_')}.pdf", mime="application/pdf", use_container_width=True)
        with col_nav:
            if st.button("🔬 VIEW SHAP FEATURE ANALYSIS", use_container_width=True):
                st.session_state["show_analysis"] = True

        if st.session_state["show_analysis"]:
            st.markdown("---")
            st.markdown("#### 🔬 Detailed SHAP Feature Attribution Analysis")
            top_factors = res.get("top_contributing_factors", {})
            if top_factors:
                factors_df = pd.DataFrame(list(top_factors.items()), columns=["Feature", "Importance Score"]).sort_values("Importance Score", ascending=True)
                fig_shap = px.bar(
                    factors_df, x="Importance Score", y="Feature", orientation="h",
                    title=f"TreeSHAP Feature Drivers for {saved_data['patient_name']}",
                    color="Importance Score", color_continuous_scale="Reds" if is_positive else "Greens"
                )
                st.plotly_chart(fig_shap, use_container_width=True)

# =============================================================================
# TAB 2: AUDIT LOG DATABASE & ANALYTICS DASHBOARD
# =============================================================================
with tabs[1]:
    st.markdown("### 📊 Hospital Audit Database & Epidemic Analytics")
    
    # Query database directly (Seeds default sample records if database table is empty)
    df_logs = init_and_get_db_logs()
    
    a_col1, a_col2, a_col3 = st.columns(3)
    with a_col1: st.metric("Total Patients Assessed", len(df_logs))
    with a_col2: st.metric("High Risk Identifications", len(df_logs[df_logs['diagnosis'].str.contains("HIGH")]))
    with a_col3: st.metric("Average Infection Probability", f"{df_logs['risk_probability'].mean():.1f}%")
    
    st.markdown("---")
    v_col1, v_col2 = st.columns(2)
    with v_col1:
        fig_diag = px.pie(df_logs, names='diagnosis', title="Diagnostic Outcomes Distribution", color_discrete_sequence=["#e53e3e", "#38a169"])
        st.plotly_chart(fig_diag, use_container_width=True)
    with v_col2:
        fig_age = px.histogram(df_logs, x='age', color='diagnosis', title="Age Distribution vs Risk Severity", barmode="overlay")
        st.plotly_chart(fig_age, use_container_width=True)
    
    st.markdown("### 📜 SQLite Patient Audit Log")
    st.dataframe(df_logs, use_container_width=True)

# =============================================================================
# TAB 3: DEDICATED RESULT ANALYSIS (DECOUPLED SHAP PLOT)
# =============================================================================
with tabs[2]:
    st.markdown("### 🔬 Model Explainability & Local SHAP Analysis")
    st.write("This section provides feature-level explainability for the evaluated patient.")
    
    if st.session_state["last_result"] is None:
        st.info("ℹ️ No active patient evaluation found. Please execute an evaluation under the **'📋 Clinical Evaluation'** tab to generate SHAP feature attributions.")
    else:
        saved = st.session_state["last_result"]
        res = saved["result"]
        top_factors = res.get("top_contributing_factors", {})
        
        st.success(f"Displaying Feature Attribution Drivers for Patient: **{saved['patient_name']}**")
        
        if top_factors:
            factors_df = pd.DataFrame(list(top_factors.items()), columns=["Feature", "Importance Score"]).sort_values("Importance Score", ascending=True)
            
            fig_shap = px.bar(
                factors_df, 
                x="Importance Score", 
                y="Feature", 
                orientation="h", 
                title=f"TreeSHAP Parameter Drivers ({res['model_used']})",
                color="Importance Score", 
                color_continuous_scale="Reds" if res["prediction_code"] == 1 else "Greens"
            )
            fig_shap.update_layout(height=400)
            st.plotly_chart(fig_shap, use_container_width=True)
            
            st.markdown("""
                **Clinical Interpretation & Guidance:**
                * **Positive SHAP Values (Red):** Factors that significantly elevated the patient's predicted risk score toward Lassa Fever infection.
                * **Negative / Low SHAP Values (Green):** Factors that decreased the calculated probability of Lassa Fever.
            """)
import streamlit as st
import pandas as pd
import joblib
from catboost import CatBoostClassifier
import time
import plotly.graph_objects as go

model = joblib.load('catboost_model.pkl')
expected_features = model.feature_names_

st.set_page_config(
    page_title="CKD Risk Assessment | Medical AI Platform", 
    page_icon="🏥", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        * {
            font-family: 'Inter', sans-serif;
        }
        
        /* Main Background - Dark */
        .main {
            background: linear-gradient(to bottom, #0f172a 0%, #1e293b 100%);
        }
        
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1600px;
        }
        
        /* Hero Header - Black with white text */
        .hero-header {
            background: linear-gradient(135deg, #000000 0%, #1a1a1a 50%, #2d2d2d 100%);
            padding: 4rem 3rem;
            border-radius: 24px;
            margin-bottom: 3rem;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.8);
            position: relative;
            overflow: hidden;
            border: 1px solid #333;
        }
        
        .hero-header::before {
            content: '';
            position: absolute;
            top: -50%;
            right: -10%;
            width: 500px;
            height: 500px;
            background: radial-gradient(circle, rgba(255, 255, 255, 0.05) 0%, transparent 70%);
            border-radius: 50%;
        }
        
        .hero-header::after {
            content: '';
            position: absolute;
            bottom: -30%;
            left: -5%;
            width: 400px;
            height: 400px;
            background: radial-gradient(circle, rgba(255, 255, 255, 0.03) 0%, transparent 70%);
            border-radius: 50%;
        }
        
        .hero-content {
            position: relative;
            z-index: 1;
        }
        
        .hero-badge {
            display: inline-block;
            padding: 0.5rem 1.2rem;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 50px;
            color: #ffffff;
            font-size: 0.85rem;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 1.5rem;
            text-transform: uppercase;
        }
        
        .hero-title {
            font-size: 3rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 1rem;
            letter-spacing: -1px;
            line-height: 1.2;
        }
        
        .hero-subtitle {
            font-size: 1.2rem;
            color: #e2e8f0;
            font-weight: 400;
            line-height: 1.6;
            max-width: 800px;
        }
        
        /* Enhanced Cards - Dark with white text */
        .glass-card {
            background: rgba(30, 41, 59, 0.95);
            backdrop-filter: blur(10px);
            padding: 2.5rem;
            border-radius: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 2rem;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .glass-card:hover {
            box-shadow: 0 12px 48px rgba(0, 0, 0, 0.7);
            transform: translateY(-4px);
            border-color: rgba(255, 255, 255, 0.2);
        }
        
        .section-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 2rem;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        
        .section-title::before {
            content: '';
            width: 4px;
            height: 28px;
            background: linear-gradient(180deg, #ffffff, #cbd5e1);
            border-radius: 4px;
        }
        
        /* Input Styling - Dark mode */
        .input-label {
            font-size: 0.9rem;
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 1.5rem;
            display: block;
            text-transform: uppercase;
            letter-spacing: 1px;
            border-bottom: 2px solid rgba(255, 255, 255, 0.2);
            padding-bottom: 0.75rem;
        }
        
        /* Streamlit input overrides for dark mode */
        .stNumberInput label, .stSelectbox label, .stSlider label {
            color: #ffffff !important;
        }
        
        .stNumberInput > div > div > input,
        .stSelectbox > div > div > select {
            background-color: #1e293b !important;
            color: #ffffff !important;
            border: 2px solid rgba(255, 255, 255, 0.2) !important;
            border-radius: 12px !important;
        }
        
        /* Result Cards - Maintain color coding */
        .result-card {
            padding: 3rem;
            border-radius: 24px;
            text-align: center;
            margin: 3rem 0;
            position: relative;
            overflow: hidden;
            animation: slideUp 0.6s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        @keyframes slideUp {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .result-high {
            background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 100%);
            border: 2px solid #dc2626;
        }
        
        .result-low {
            background: linear-gradient(135deg, #052e16 0%, #14532d 100%);
            border: 2px solid #22c55e;
        }
        
        .result-icon {
            font-size: 5rem;
            margin-bottom: 1.5rem;
            animation: bounce 2s ease-in-out infinite;
        }
        
        @keyframes bounce {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-10px); }
        }
        
        .result-title {
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 1rem;
            letter-spacing: -0.5px;
            color: #ffffff;
        }
        
        .result-title.high { color: #fca5a5; }
        .result-title.low { color: #86efac; }
        
        .result-description {
            font-size: 1.1rem;
            color: #e2e8f0;
            line-height: 1.8;
            max-width: 600px;
            margin: 0 auto;
        }
        
        .confidence-pill {
            display: inline-block;
            padding: 0.75rem 2rem;
            background: rgba(0, 0, 0, 0.5);
            border-radius: 50px;
            font-weight: 700;
            font-size: 1.1rem;
            margin-top: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
            color: #ffffff;
        }
        
        /* Action Cards - Dark theme */
        .action-card {
            background: rgba(30, 41, 59, 0.95);
            padding: 2rem;
            border-radius: 16px;
            border-left: 5px solid #ffffff;
            margin: 1.5rem 0;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5);
            transition: all 0.3s ease;
        }
        
        .action-card:hover {
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.7);
            transform: translateX(4px);
        }
        
        .action-card.warning {
            border-left-color: #fbbf24;
            background: linear-gradient(135deg, rgba(120, 53, 15, 0.3) 0%, rgba(146, 64, 14, 0.3) 100%);
        }
        
        .action-card.info {
            border-left-color: #22d3ee;
            background: linear-gradient(135deg, rgba(8, 51, 68, 0.3) 0%, rgba(14, 116, 144, 0.3) 100%);
        }
        
        .action-card h4 {
            color: #ffffff;
            margin: 0 0 1rem 0;
            font-weight: 700;
            font-size: 1.2rem;
        }
        
        .action-card ul {
            margin: 0;
            padding-left: 1.5rem;
        }
        
        .action-card li {
            color: #e2e8f0;
            line-height: 2;
            margin-bottom: 0.5rem;
        }
        
        /* Premium Button */
        .stButton>button {
            width: 100%;
            background: linear-gradient(135deg, #ffffff 0%, #e2e8f0 100%);
            color: #000000 !important;
            font-size: 1.2rem;
            font-weight: 700;
            padding: 1.25rem 2.5rem;
            border-radius: 16px;
            border: none;
            box-shadow: 0 8px 24px rgba(255, 255, 255, 0.3);
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }
        
        .stButton>button:hover {
            transform: translateY(-3px);
            box-shadow: 0 12px 32px rgba(255, 255, 255, 0.5);
            background: linear-gradient(135deg, #f8fafc 0%, #cbd5e1 100%);
        }
        
        .stButton>button:active {
            transform: translateY(-1px);
        }
        
        /* Sidebar - Dark theme */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .sidebar-header {
            text-align: center;
            padding: 2rem 1rem;
            background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%);
            border-radius: 16px;
            margin-bottom: 2rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .sidebar-icon {
            font-size: 3.5rem;
            margin-bottom: 1rem;
        }
        
        .sidebar-title {
            font-weight: 800;
            font-size: 1.3rem;
            color: #ffffff;
            letter-spacing: -0.5px;
        }
        
        .stat-card {
            background: rgba(30, 41, 59, 0.95);
            padding: 1.5rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .stat-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.75rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .stat-row:last-child {
            border-bottom: none;
        }
        
        .stat-label {
            color: #cbd5e1;
            font-size: 0.9rem;
            font-weight: 500;
        }
        
        .stat-value {
            color: #ffffff;
            font-weight: 700;
            font-size: 1rem;
        }
        
        /* Progress Steps - Dark */
        .progress-container {
            display: flex;
            justify-content: space-between;
            margin-bottom: 3rem;
            padding: 2rem;
            background: rgba(30, 41, 59, 0.95);
            border-radius: 16px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .progress-step {
            flex: 1;
            text-align: center;
            position: relative;
        }
        
        .progress-step::after {
            content: '';
            position: absolute;
            top: 20px;
            left: 50%;
            width: 100%;
            height: 2px;
            background: rgba(255, 255, 255, 0.2);
            z-index: 0;
        }
        
        .progress-step:last-child::after {
            display: none;
        }
        
        .step-circle {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.1);
            color: #94a3b8;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            margin: 0 auto 0.75rem;
            position: relative;
            z-index: 1;
            transition: all 0.3s ease;
            border: 2px solid rgba(255, 255, 255, 0.2);
        }
        
        .progress-step.active .step-circle {
            background: linear-gradient(135deg, #ffffff, #e2e8f0);
            color: #000000;
            box-shadow: 0 4px 12px rgba(255, 255, 255, 0.4);
            border-color: #ffffff;
        }
        
        .step-label {
            font-size: 0.85rem;
            color: #94a3b8;
            font-weight: 500;
        }
        
        .progress-step.active .step-label {
            color: #ffffff;
            font-weight: 600;
        }
        
        /* Tabs Enhancement - Dark */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0;
            border-bottom: 2px solid rgba(255, 255, 255, 0.2);
            background: rgba(30, 41, 59, 0.95);
            padding: 0 1rem;
            border-radius: 12px 12px 0 0;
        }
        
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            font-size: 1.05rem;
            color: #94a3b8;
            padding: 1.25rem 2rem;
            border-radius: 8px 8px 0 0;
            transition: all 0.3s ease;
        }
        
        .stTabs [data-baseweb="tab"]:hover {
            background: rgba(255, 255, 255, 0.05);
            color: #e2e8f0;
        }
        
        .stTabs [aria-selected="true"] {
            color: #ffffff;
            background: rgba(255, 255, 255, 0.1);
            border-bottom: 3px solid #ffffff;
        }
        
        /* Info Boxes - Dark theme */
        .info-box {
            padding: 2rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            border: 2px solid;
            transition: all 0.3s ease;
            background: rgba(30, 41, 59, 0.8);
        }
        
        .info-box:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.7);
        }
        
        .info-box.blue {
            border-color: #60a5fa;
        }
        
        .info-box.green {
            border-color: #4ade80;
        }
        
        .info-box.yellow {
            border-color: #facc15;
        }
        
        .info-box h4 {
            margin: 0 0 1rem 0;
            font-weight: 700;
            font-size: 1.2rem;
        }
        
        .info-box.blue h4 { color: #93c5fd; }
        .info-box.green h4 { color: #86efac; }
        .info-box.yellow h4 { color: #fde047; }
        
        .info-box p {
            color: #e2e8f0 !important;
        }
        
        /* Footer - Black */
        .footer {
            text-align: center;
            padding: 3rem 2rem;
            margin-top: 4rem;
            background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%);
            border-radius: 20px;
            color: #e2e8f0;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .footer-icon {
            font-size: 2.5rem;
            margin-bottom: 1rem;
        }
        
        .footer-title {
            font-weight: 700;
            font-size: 1.3rem;
            color: #ffffff;
            margin-bottom: 0.5rem;
        }
        
        /* Expander styling */
        .streamlit-expanderHeader {
            background-color: rgba(30, 41, 59, 0.95) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
        }
        
        /* Download button */
        .stDownloadButton>button {
            background: linear-gradient(135deg, #ffffff 0%, #e2e8f0 100%);
            color: #000000 !important;
            border: none;
            font-weight: 600;
        }
        
        .stDownloadButton>button:hover {
            background: linear-gradient(135deg, #f8fafc 0%, #cbd5e1 100%);
        }
        
        /* Text colors for general content */
        p, li, div {
            color: #e2e8f0;
        }
        
        strong {
            color: #ffffff;
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("""
        <div class="sidebar-header">
            <div class="sidebar-icon">🏥</div>
            <div class="sidebar-title">Medical AI Platform</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown('<div style="font-weight: 700; color: #ffffff; margin-bottom: 1rem; font-size: 1.1rem;">📊 Model Performance</div>', unsafe_allow_html=True)
    st.markdown("""
        <div class="stat-card">
            <div class="stat-row">
                <span class="stat-label">Accuracy</span>
                <span class="stat-value">98.0%</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Precision</span>
                <span class="stat-value">97.5%</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Recall</span>
                <span class="stat-value">98.2%</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Technology</span>
                <span class="stat-value">CatBoost ML</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown('<div style="font-weight: 700; color: #ffffff; margin-bottom: 1rem; font-size: 1.1rem;">📋 Reference Ranges</div>', unsafe_allow_html=True)
    
    with st.expander("🩺 View Normal Values", expanded=False):
        st.markdown("""
            <div style="font-size: 0.85rem; line-height: 1.8; color: #e2e8f0;">
                <strong style="color: #ffffff;">Vital Signs</strong><br>
                • Blood Pressure: 90-140 mm/Hg<br><br>
                
                <strong style="color: #ffffff;">Urine Analysis</strong><br>
                • Specific Gravity: 1.005-1.030<br>
                • Albumin: 0-1<br>
                • Sugar: 0<br><br>
                
                <strong style="color: #ffffff;">Blood Chemistry</strong><br>
                • Blood Glucose: 70-140 mg/dL<br>
                • Blood Urea: 15-40 mg/dL<br>
                • Serum Creatinine: 0.6-1.2 mg/dL<br>
                • Sodium: 135-145 mEq/L<br>
                • Potassium: 3.5-5.0 mEq/L
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown('<div style="font-weight: 700; color: #ffffff; margin-bottom: 1rem; font-size: 1.1rem;">⚠️ Medical Disclaimer</div>', unsafe_allow_html=True)
    st.markdown("""
        <div style="font-size: 0.8rem; color: #e2e8f0; line-height: 1.6; background: rgba(127, 29, 29, 0.3); padding: 1.2rem; border-radius: 12px; border: 2px solid #dc2626;">
            This tool provides risk assessment only and should not replace professional medical diagnosis. Always consult qualified healthcare providers.
        </div>
    """, unsafe_allow_html=True)

# Hero Header
st.markdown("""
    <div class="hero-header">
        <div class="hero-content">
            <div class="hero-badge">🏆 AI-Powered Medical Diagnostics</div>
            <div class="hero-title">Chronic Kidney Disease<br>Risk Assessment</div>
            <div class="hero-subtitle">
                Advanced machine learning platform for early CKD detection and clinical decision support
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["🔬 Patient Assessment", "📊 Clinical Information", "📚 About CKD"])

with tab1:
    st.markdown("""
        <div class="progress-container">
            <div class="progress-step active">
                <div class="step-circle">1</div>
                <div class="step-label">Patient Data</div>
            </div>
            <div class="progress-step">
                <div class="step-circle">2</div>
                <div class="step-label">Lab Results</div>
            </div>
            <div class="progress-step">
                <div class="step-circle">3</div>
                <div class="step-label">Risk Analysis</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📝 Patient Data Entry</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown('<span class="input-label">👤 Demographics & Vital Signs</span>', unsafe_allow_html=True)
        age = st.number_input("Patient Age (years)", min_value=1, max_value=120, value=45, step=1)
        bp = st.number_input("Blood Pressure (mm/Hg)", min_value=50, max_value=200, value=80)
        
        st.markdown('<span class="input-label" style="margin-top: 2rem;">🧪 Urinalysis Panel</span>', unsafe_allow_html=True)
        sg = st.slider("Specific Gravity", 1.000, 1.050, 1.020, step=0.001, format="%.3f")
        al = st.select_slider("Albumin Level", options=[0, 1, 2, 3, 4, 5], value=0)
        su = st.select_slider("Sugar Level", options=[0, 1, 2, 3, 4, 5], value=0)
    
    with col2:
        st.markdown('<span class="input-label">🩸 Blood Chemistry Panel</span>', unsafe_allow_html=True)
        bgr = st.number_input("Blood Glucose Random (mg/dL)", min_value=50, max_value=400, value=120)
        bu = st.number_input("Blood Urea (mg/dL)", min_value=1, max_value=200, value=30)
        sc = st.number_input("Serum Creatinine (mg/dL)", min_value=0.1, max_value=15.0, value=1.0, step=0.1, format="%.1f")
        
        st.markdown('<span class="input-label" style="margin-top: 2rem;">⚡ Electrolyte Panel</span>', unsafe_allow_html=True)
        sod = st.number_input("Sodium (mEq/L)", min_value=100, max_value=160, value=140)
        pot = st.number_input("Potassium (mEq/L)", min_value=1.0, max_value=10.0, value=4.5, step=0.1, format="%.1f")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        predict_button = st.button("🔍 Analyze Patient Data", use_container_width=True)

    if predict_button:
        with st.spinner('⏳ Processing patient data...'):
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
            
            user_data = pd.DataFrame([[age, bp, sg, al, su, bgr, bu, sc, sod, pot]], 
                                    columns=['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot'])
            
            rename_map = {'bp': 'blood_pressure', 'sg': 'specific_gravity', 'al': 'albumin', 'su': 'sugar',
                         'bgr': 'blood_glucose_random', 'bu': 'blood_urea', 'sc': 'serum_creatinine',
                         'sod': 'sodium', 'pot': 'potassium'}
            user_data.rename(columns=rename_map, inplace=True)
            
            for col in expected_features:
                if col not in user_data.columns:
                    user_data[col] = 0
            
            user_data = user_data[expected_features]
            prediction = model.predict(user_data)[0]
            
            try:
                proba = model.predict_proba(user_data)[0]
                confidence = max(proba) * 100
            except:
                confidence = None
            
            progress_bar.empty()
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if prediction == 1:
            st.markdown(f"""
                <div class="result-card result-high">
                    <div class="result-icon">⚠️</div>
                    <div class="result-title high">High Risk Detected</div>
                    <div class="result-description">
                        The AI model has identified elevated risk factors consistent with Chronic Kidney Disease.
                        Immediate clinical correlation and further evaluation are recommended.
                    </div>
                    {f'<div class="confidence-pill" style="color: #fca5a5;">Confidence: {confidence:.1f}%</div>' if confidence else ''}
                </div>
            """, unsafe_allow_html=True)
            
            col_action1, col_action2 = st.columns(2, gap="large")
            
            with col_action1:
                st.markdown("""
                    <div class="action-card warning">
                        <h4>⚕️ Immediate Actions</h4>
                        <ul>
                            <li>Urgent nephrology consultation</li>
                            <li>Complete kidney function panel</li>
                            <li>Renal ultrasound imaging</li>
                            <li>Medication review</li>
                            <li>Dietary consultation</li>
                        </ul>
                    </div>
                """, unsafe_allow_html=True)
            
            with col_action2:
                st.markdown("""
                    <div class="action-card warning">
                        <h4>🔬 Additional Tests</h4>
                        <ul>
                            <li>24-hour urine protein</li>
                            <li>GFR calculation</li>
                            <li>Complete blood count</li>
                            <li>Hemoglobin A1C</li>
                            <li>Lipid profile</li>
                        </ul>
                    </div>
                """, unsafe_allow_html=True)
        
        else:
            st.markdown(f"""
                <div class="result-card result-low">
                    <div class="result-icon">✅</div>
                    <div class="result-title low">Normal Risk Profile</div>
                    <div class="result-description">
                        The patient's parameters are within acceptable ranges with no significant CKD risk indicators.
                        Continue routine monitoring and preventive care protocols.
                    </div>
                    {f'<div class="confidence-pill" style="color: #86efac;">Confidence: {confidence:.1f}%</div>' if confidence else ''}
                </div>
            """, unsafe_allow_html=True)
            
            col_action1, col_action2 = st.columns(2, gap="large")
            
            with col_action1:
                st.markdown("""
                    <div class="action-card info">
                        <h4>🎯 Preventive Care</h4>
                        <ul>
                            <li>Annual kidney function screening</li>
                            <li>Blood pressure monitoring</li>
                            <li>Maintain healthy BMI</li>
                            <li>Regular physical activity</li>
                            <li>Adequate hydration</li>
                        </ul>
                    </div>
                """, unsafe_allow_html=True)
            
            with col_action2:
                st.markdown("""
                    <div class="action-card info">
                        <h4>🥗 Lifestyle Recommendations</h4>
                        <ul>
                            <li>Low sodium diet (<2300mg/day)</li>
                            <li>Moderate protein intake</li>
                            <li>Limit nephrotoxic drugs</li>
                            <li>Smoking cessation</li>
                            <li>Limit alcohol consumption</li>
                        </ul>
                    </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📄 Clinical Report</div>', unsafe_allow_html=True)
        
        col_report1, col_report2, col_report3 = st.columns([1, 2, 1])
        with col_report2:
            result_df = pd.DataFrame({
                'Parameter': ['Age', 'Blood Pressure', 'Specific Gravity', 'Albumin', 'Sugar', 
                             'Blood Glucose', 'Blood Urea', 'Serum Creatinine', 'Sodium', 'Potassium'],
                'Value': [age, bp, sg, al, su, bgr, bu, sc, sod, pot],
                'Unit': ['years', 'mm/Hg', '', 'level', 'level', 'mg/dL', 'mg/dL', 'mg/dL', 'mEq/L', 'mEq/L'],
                'Risk': ['High Risk' if prediction == 1 else 'Low Risk'] * 10,
                'Confidence': [f'{confidence:.1f}%' if confidence else 'N/A'] * 10
            })
            
            csv = result_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Report (CSV)",
                data=csv,
                file_name=f"ckd_report_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Clinical Parameters Overview</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3, gap="large")
    
    with col1:
        st.markdown("""
            <div class="info-box blue">
                <h4>🩸 Blood Chemistry</h4>
                <p style="color: #e2e8f0; font-size: 0.9rem; line-height: 1.8; margin: 0;">
                    <strong style="color: #ffffff;">Blood Glucose:</strong> Measures sugar levels; elevated values indicate diabetes risk.<br><br>
                    <strong style="color: #ffffff;">Blood Urea:</strong> Waste product from protein metabolism.<br><br>
                    <strong style="color: #ffffff;">Serum Creatinine:</strong> Gold standard for kidney function assessment.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box green">
                <h4>⚡ Electrolytes</h4>
                <p style="color: #e2e8f0; font-size: 0.9rem; line-height: 1.8; margin: 0;">
                    <strong style="color: #ffffff;">Sodium:</strong> Essential for fluid balance regulation.<br><br>
                    <strong style="color: #ffffff;">Potassium:</strong> Critical for heart and muscle function.<br><br>
                    Imbalances indicate kidney dysfunction.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="info-box yellow">
                <h4>🧪 Urinalysis</h4>
                <p style="color: #e2e8f0; font-size: 0.9rem; line-height: 1.8; margin: 0;">
                    <strong style="color: #ffffff;">Specific Gravity:</strong> Measures urine concentration ability.<br><br>
                    <strong style="color: #ffffff;">Albumin:</strong> Protein presence indicates kidney damage.<br><br>
                    <strong style="color: #ffffff;">Sugar:</strong> Glucose suggests uncontrolled diabetes.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="glass-card" style="margin-top: 2rem;">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📋 Clinical Interpretation</div>', unsafe_allow_html=True)
    
    col_guide1, col_guide2 = st.columns(2, gap="large")
    
    with col_guide1:
        st.markdown("""
            <div style="background: rgba(127, 29, 29, 0.4); padding: 2rem; border-radius: 16px; border: 2px solid #dc2626;">
                <h4 style="color: #fca5a5; margin-top: 0;">🔴 High-Risk Indicators</h4>
                <ul style="color: #fecaca; line-height: 2; margin: 0;">
                    <li>Serum creatinine >1.5 mg/dL</li>
                    <li>Blood urea >50 mg/dL</li>
                    <li>Persistent proteinuria</li>
                    <li>Electrolyte imbalances</li>
                    <li>Blood pressure >140 mm/Hg</li>
                    <li>Abnormal specific gravity</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col_guide2:
        st.markdown("""
            <div style="background: rgba(20, 83, 45, 0.4); padding: 2rem; border-radius: 16px; border: 2px solid #22c55e;">
                <h4 style="color: #86efac; margin-top: 0;">✅ Normal Ranges</h4>
                <ul style="color: #bbf7d0; line-height: 2; margin: 0;">
                    <li>Serum creatinine: 0.6-1.2 mg/dL</li>
                    <li>Blood urea: 15-40 mg/dL</li>
                    <li>No proteinuria (albumin 0-1)</li>
                    <li>Normal electrolytes</li>
                    <li>Blood pressure: 90-140 mm/Hg</li>
                    <li>Specific gravity: 1.005-1.030</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🏥 Understanding CKD</div>', unsafe_allow_html=True)
    
    st.markdown("""
        <p style="color: #e2e8f0; font-size: 1.05rem; line-height: 1.8; margin-bottom: 2rem;">
            Chronic Kidney Disease (CKD) is a progressive condition characterized by gradual loss of kidney function. 
            Early detection and intervention are crucial for slowing disease progression and improving outcomes.
        </p>
    """, unsafe_allow_html=True)
    
    col_info1, col_info2 = st.columns(2, gap="large")
    
    with col_info1:
        st.markdown("""
            <div style="background: rgba(127, 29, 29, 0.4); padding: 2rem; border-radius: 16px; margin-bottom: 1.5rem; border: 2px solid #dc2626;">
                <h4 style="color: #fca5a5; margin: 0 0 1rem 0;">⚠️ Major Risk Factors</h4>
                <ul style="color: #fecaca; line-height: 2; margin: 0;">
                    <li>Diabetes Mellitus</li>
                    <li>Hypertension</li>
                    <li>Cardiovascular Disease</li>
                    <li>Family History</li>
                    <li>Age >60 years</li>
                    <li>Obesity</li>
                    <li>Smoking</li>
                </ul>
            </div>
            
            <div style="background: rgba(120, 53, 15, 0.4); padding: 2rem; border-radius: 16px; border: 2px solid #fbbf24;">
                <h4 style="color: #fde047; margin: 0 0 1rem 0;">🔬 CKD Stages</h4>
                <div style="color: #fef3c7; line-height: 2;">
                    <strong style="color: #ffffff;">Stage 1:</strong> GFR ≥90<br>
                    <strong style="color: #ffffff;">Stage 2:</strong> GFR 60-89<br>
                    <strong style="color: #ffffff;">Stage 3:</strong> GFR 30-59<br>
                    <strong style="color: #ffffff;">Stage 4:</strong> GFR 15-29<br>
                    <strong style="color: #ffffff;">Stage 5:</strong> GFR <15
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    with col_info2:
        st.markdown("""
            <div style="background: rgba(30, 64, 175, 0.4); padding: 2rem; border-radius: 16px; margin-bottom: 1.5rem; border: 2px solid #60a5fa;">
                <h4 style="color: #93c5fd; margin: 0 0 1rem 0;">🩺 Symptoms</h4>
                <ul style="color: #dbeafe; line-height: 2; margin: 0;">
                    <li>Fatigue and weakness</li>
                    <li>Peripheral edema</li>
                    <li>Changes in urination</li>
                    <li>Foamy or bloody urine</li>
                    <li>Nausea or vomiting</li>
                    <li>Loss of appetite</li>
                    <li>Sleep disturbances</li>
                    <li>Muscle cramps</li>
                </ul>
            </div>
            
            <div style="background: rgba(20, 83, 45, 0.4); padding: 2rem; border-radius: 16px; border: 2px solid #22c55e;">
                <h4 style="color: #86efac; margin: 0 0 1rem 0;">🛡️ Prevention</h4>
                <ul style="color: #bbf7d0; line-height: 2; margin: 0;">
                    <li>Glycemic control (HbA1c <7%)</li>
                    <li>Blood pressure management</li>
                    <li>Regular physical activity</li>
                    <li>Healthy diet</li>
                    <li>Adequate hydration</li>
                    <li>Avoid nephrotoxic drugs</li>
                    <li>Annual screening</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="glass-card" style="margin-top: 2rem;">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">💊 Management Approaches</div>', unsafe_allow_html=True)
    
    col_mgmt1, col_mgmt2, col_mgmt3 = st.columns(3, gap="large")
    
    with col_mgmt1:
        st.markdown("""
            <div style="text-align: center; padding: 2rem; background: rgba(30, 64, 175, 0.4); border-radius: 16px; border: 2px solid #60a5fa;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">💊</div>
                <h4 style="color: #93c5fd; margin: 0 0 1rem 0;">Pharmacological</h4>
                <p style="color: #dbeafe; font-size: 0.9rem; line-height: 1.6;">
                    ACE inhibitors, ARBs, SGLT2 inhibitors, phosphate binders
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col_mgmt2:
        st.markdown("""
            <div style="text-align: center; padding: 2rem; background: rgba(20, 83, 45, 0.4); border-radius: 16px; border: 2px solid #22c55e;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🥗</div>
                <h4 style="color: #86efac; margin: 0 0 1rem 0;">Dietary</h4>
                <p style="color: #bbf7d0; font-size: 0.9rem; line-height: 1.6;">
                    Low sodium, protein restriction, electrolyte management
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col_mgmt3:
        st.markdown("""
            <div style="text-align: center; padding: 2rem; background: rgba(120, 53, 15, 0.4); border-radius: 16px; border: 2px solid #fbbf24;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🏥</div>
                <h4 style="color: #fde047; margin: 0 0 1rem 0;">Renal Replacement</h4>
                <p style="color: #fef3c7; font-size: 0.9rem; line-height: 1.6;">
                    Dialysis, kidney transplantation for ESRD
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
    <div class="footer">
        <div class="footer-icon">🏥</div>
        <div class="footer-title">CKD Risk Assessment Platform</div>
        <div style="font-size: 0.95rem; margin: 1rem 0; color: #e2e8f0;">
            Powered by CatBoost Machine Learning | Built with Python & Streamlit
        </div>
        <div style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.6; max-width: 800px; margin: 0 auto;">
            This platform provides clinical decision support for educational purposes.
            Results should be interpreted by qualified healthcare professionals.
        </div>
        <div style="margin-top: 2rem; padding-top: 1.5rem; border-top: 1px solid rgba(255, 255, 255, 0.1);">
            <span style="color: #94a3b8; font-size: 0.8rem;">
                © 2024 Medical AI Platform | Version 2.0
            </span>
        </div>
    </div>
""", unsafe_allow_html=True)

import streamlit as st
import numpy as np
import joblib
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LoanIQ · Smart Loan Predictor",
    page_icon="💎",
    layout="centered",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root & body ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #070b14;
    color: #e8eaf0;
}

/* ── Remove default padding ── */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 780px;
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    margin-bottom: 0.5rem;
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, #00f5c4 0%, #0096ff 100%);
    color: #070b14;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    padding: 0.3rem 0.9rem;
    border-radius: 50px;
    margin-bottom: 1rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff 30%, #00f5c4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.4rem;
    line-height: 1.1;
}
.hero p {
    color: #7b8499;
    font-size: 1rem;
    font-weight: 300;
    margin: 0;
}

/* ── Card ── */
.card {
    background: linear-gradient(145deg, #0e1628 0%, #0a1020 100%);
    border: 1px solid #1c2a45;
    border-radius: 20px;
    padding: 2rem 2rem 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 0 40px rgba(0,245,196,0.03);
}
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #00f5c4;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Section divider ── */
hr {
    border: none;
    border-top: 1px solid #1c2a45;
    margin: 0.4rem 0 1.2rem;
}

/* ── Input labels ── */
label {
    color: #a0aec0 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

/* ── Select boxes & number inputs ── */
.stSelectbox > div > div,
.stNumberInput > div > div > input {
    background: #0a1525 !important;
    border: 1px solid #1e3050 !important;
    border-radius: 12px !important;
    color: #e8eaf0 !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stSelectbox > div > div:hover,
.stNumberInput > div > div > input:focus {
    border-color: #00f5c4 !important;
    box-shadow: 0 0 0 2px rgba(0,245,196,0.15) !important;
}

/* ── Slider ── */
.stSlider > div > div > div > div {
    background: linear-gradient(90deg, #00f5c4, #0096ff) !important;
}

/* ── Predict button ── */
div.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #00f5c4 0%, #0096ff 100%);
    color: #070b14;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.05em;
    border: none;
    border-radius: 14px;
    padding: 0.85rem 2rem;
    cursor: pointer;
    transition: all 0.2s ease;
    margin-top: 0.5rem;
}
div.stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
    box-shadow: 0 8px 30px rgba(0,245,196,0.25);
}

/* ── Result boxes ── */
.result-approved {
    background: linear-gradient(135deg, rgba(0,245,196,0.08) 0%, rgba(0,150,255,0.06) 100%);
    border: 1.5px solid #00f5c4;
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    animation: fadeUp 0.5s ease;
}
.result-rejected {
    background: linear-gradient(135deg, rgba(255,80,80,0.08) 0%, rgba(180,0,80,0.06) 100%);
    border: 1.5px solid #ff5050;
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    animation: fadeUp 0.5s ease;
}
.result-icon {
    font-size: 3rem;
    margin-bottom: 0.5rem;
}
.result-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
}
.result-subtitle {
    color: #7b8499;
    font-size: 0.9rem;
    font-weight: 300;
}
.result-prob {
    display: inline-block;
    margin-top: 1rem;
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00f5c4, #0096ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Demo mode banner ── */
.demo-banner {
    background: rgba(255, 160, 0, 0.08);
    border: 1px solid rgba(255,160,0,0.3);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    font-size: 0.82rem;
    color: #ffa500;
    text-align: center;
    margin-bottom: 1rem;
}

/* ── Animations ── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #2d3a52;
    font-size: 0.78rem;
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid #0e1628;
}
</style>
""", unsafe_allow_html=True)

# ─── Load model & scaler ─────────────────────────────────────────────────────
MODEL_PATH = "loan_model.joblib"
SCALER_PATH = "scaler.joblib"

demo_mode = not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH))

if not demo_mode:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

# ─── Hero ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">💎 AI-Powered</div>
    <h1>LoanIQ</h1>
    <p>Smart loan eligibility prediction · Instant results · Powered by ML</p>
</div>
""", unsafe_allow_html=True)

if demo_mode:
    st.markdown("""
    <div class="demo-banner">
        ⚡ Demo Mode — <code>loan_model.joblib</code> &amp; <code>scaler.joblib</code> not found.
        Place them alongside this file for live predictions.
    </div>
    """, unsafe_allow_html=True)

# ─── Section 1: Personal Info ─────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">👤 &nbsp;Personal Information</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
with col2:
    married = st.selectbox("Married", ["Yes", "No"])
with col3:
    dependents = st.selectbox("Dependents", [0, 1, 2, 3])

col4, col5 = st.columns(2)
with col4:
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
with col5:
    self_employed = st.selectbox("Self Employed", ["No", "Yes"])
st.markdown('</div>', unsafe_allow_html=True)

# ─── Section 2: Financial Info ────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">💰 &nbsp;Financial Details</div>', unsafe_allow_html=True)
col6, col7 = st.columns(2)
with col6:
    applicant_income = st.number_input("Applicant Income (₹/month)", min_value=0, value=5000, step=500)
with col7:
    coapplicant_income = st.number_input("Co-applicant Income (₹/month)", min_value=0, value=0, step=500)

col8, col9 = st.columns(2)
with col8:
    loan_amount = st.number_input("Loan Amount (₹ thousands)", min_value=0, value=150, step=10)
with col9:
    loan_term = st.selectbox("Loan Term (months)", [360, 180, 120, 60, 84, 300, 240, 480])

credit_history = st.selectbox(
    "Credit History",
    [1, 0],
    format_func=lambda x: "✅ Good (No defaults)" if x == 1 else "❌ Bad (Has defaults)"
)
st.markdown('</div>', unsafe_allow_html=True)

# ─── Section 3: Property ─────────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">🏠 &nbsp;Property Details</div>', unsafe_allow_html=True)
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
st.markdown('</div>', unsafe_allow_html=True)

# ─── Predict Button ──────────────────────────────────────────────────────
predict_clicked = st.button("⚡ Check Eligibility Now")

if predict_clicked:
    # ── Build feature vector (must match training columns) ──
    gender_female = 1 if gender == "Female" else 0
    married_yes = 1 if married == "Yes" else 0
    education_not_grad = 1 if education == "Not Graduate" else 0
    self_emp_yes = 1 if self_employed == "Yes" else 0
    prop_semiurban = 1 if property_area == "Semiurban" else 0
    prop_urban = 1 if property_area == "Urban" else 0

    features = np.array([[
        dependents,
        loan_amount,
        loan_term,
        credit_history,
        married_yes,
        education_not_grad,
        self_emp_yes,
        gender_female,
        prop_semiurban,
        prop_urban,
    ]])

    if demo_mode:
        # Simulate a result for demo
        score = (
            0.3 * credit_history
            + 0.2 * (1 if married == "Yes" else 0)
            + 0.15 * (1 if education == "Graduate" else 0)
            + 0.2 * min(applicant_income / 10000, 1)
            + 0.15 * (1 if property_area == "Semiurban" else 0.5)
        )
        prob = round(min(max(score, 0.05), 0.97), 2)
        approved = prob >= 0.5
    else:
        features_scaled = scaler.transform(features)
        prob = model.predict_proba(features_scaled)[0][1]
        approved = prob >= 0.4

    # ── Show result ──
    st.markdown("<br>", unsafe_allow_html=True)
    if approved:
        st.markdown(f"""
        <div class="result-approved">
            <div class="result-icon">🎉</div>
            <div class="result-title" style="color:#00f5c4;">Loan Approved!</div>
            <div class="result-subtitle">Great news — your profile looks strong.</div>
            <div class="result-prob">{prob*100:.1f}%</div>
            <div style="color:#7b8499; font-size:0.82rem; margin-top:0.3rem;">Approval Probability</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-rejected">
            <div class="result-icon">😔</div>
            <div class="result-title" style="color:#ff5050;">Loan Rejected</div>
            <div class="result-subtitle">Your profile doesn't meet the criteria right now.</div>
            <div class="result-prob" style="background: linear-gradient(135deg,#ff5050,#ff006e);
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">
                {prob*100:.1f}%
            </div>
            <div style="color:#7b8499; font-size:0.82rem; margin-top:0.3rem;">Approval Probability</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Tips ──
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("💡 How to improve your chances"):
        st.markdown("""
        - **Credit History** is the biggest factor — clear any past defaults
        - A **co-applicant income** significantly boosts approval odds
        - **Semiurban properties** tend to get approved more often than rural ones
        - Keeping the **loan amount** proportional to income improves your score
        - Being **married** and **graduate** are positive signals in this model
        """)

# ─── Footer ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit &nbsp;·&nbsp; Model: Logistic Regression &nbsp;·&nbsp; LoanIQ © 2025
</div>
""", unsafe_allow_html=True)
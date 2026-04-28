import streamlit as st
import pickle
import numpy as np
import joblib

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Personality Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #0d0d0d;
        color: #f0f0f0;
    }

    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.8rem;
        font-weight: 700;
        color: #00ffcc;
        text-align: center;
        letter-spacing: -1px;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2.5rem;
        font-weight: 300;
    }

    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #00ffcc;
        letter-spacing: 3px;
        text-transform: uppercase;
        border-bottom: 1px solid #1e1e1e;
        padding-bottom: 8px;
        margin-bottom: 1.2rem;
        margin-top: 1.5rem;
    }

    div[data-testid="stSlider"] > div {
        padding: 4px 0;
    }

    div[data-testid="stSlider"] label {
        color: #cccccc !important;
        font-size: 0.88rem !important;
        font-weight: 400 !important;
    }

    .stSlider [data-baseweb="slider"] div[role="slider"] {
        background-color: #00ffcc !important;
    }

    .stSlider [data-baseweb="slider"] div[data-testid="stThumbValue"] {
        color: #00ffcc !important;
    }

    div[data-testid="stSlider"] .st-emotion-cache-1inwz65 {
        color: #00ffcc;
    }

    .predict-btn > button {
        background: linear-gradient(135deg, #00ffcc, #00bfff) !important;
        color: #0d0d0d !important;
        font-family: 'Space Mono', monospace !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 2rem !important;
        width: 100% !important;
        letter-spacing: 1px !important;
        transition: all 0.3s ease !important;
    }

    .predict-btn > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0, 255, 204, 0.3) !important;
    }

    .result-box {
        background: linear-gradient(135deg, #0a2a1f, #0a1a2a);
        border: 1px solid #00ffcc44;
        border-radius: 16px;
        padding: 2.5rem;
        text-align: center;
        margin-top: 1rem;
    }

    .result-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 4px;
        color: #888;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    .result-type {
        font-family: 'Space Mono', monospace;
        font-size: 3rem;
        font-weight: 700;
        color: #00ffcc;
        margin: 0.5rem 0;
    }

    .result-desc {
        color: #aaa;
        font-size: 0.9rem;
        margin-top: 1rem;
        line-height: 1.6;
    }

    .confidence-bar-bg {
        background: #1a1a1a;
        border-radius: 100px;
        height: 10px;
        margin: 1rem auto;
        max-width: 300px;
    }

    .confidence-bar-fill {
        background: linear-gradient(90deg, #00ffcc, #00bfff);
        border-radius: 100px;
        height: 10px;
        transition: width 1s ease;
    }

    .confidence-pct {
        font-family: 'Space Mono', monospace;
        color: #00ffcc;
        font-size: 1.4rem;
        font-weight: 700;
    }

    .card {
        background: #141414;
        border: 1px solid #1e1e1e;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
    }

    .stDivider {
        border-color: #1e1e1e !important;
    }

    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Load Model & Scaler ───────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    import joblib
    model  = joblib.load('personality_model.pkl')
    scaler = joblib.load('scaler.pkl')
    le     = joblib.load('label_encoder.pkl')
    return model, scaler, le

try:
    model, scaler, le = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

# ─── Personality Descriptions ──────────────────────────────────────────────────
personality_info = {
    "Introvert": {
        "emoji": "🔋",
        "desc": "You recharge in solitude. Deep thinker, selective socializer, and a great listener. Your superpower is focus."
    },
    "Extrovert": {
        "emoji": "⚡",
        "desc": "You thrive on energy from others. Natural leader, social butterfly, and a conversation starter. Your superpower is charisma."
    },
    "Ambivert": {
        "emoji": "⚖️",
        "desc": "Best of both worlds. Adaptable, balanced, and versatile. You read the room and shift accordingly. Your superpower is flexibility."
    }
}

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🧠 Personality Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Answer honestly · Get your personality type · Know yourself better</div>', unsafe_allow_html=True)

if not model_loaded:
    st.error(f"⚠️ Model load failed: `{load_error}` — Make sure `personality_model.pkl` and `scaler.pkl` are in the same folder as `app.py`")
    st.stop()

# ─── Layout: Sliders Left, Result Right ───────────────────────────────────────
col_inputs, col_spacer, col_result = st.columns([3, 0.3, 2])

with col_inputs:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    # ── Social & Energy ──
    st.markdown('<div class="section-header">⚡ Social & Energy</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        social_energy         = st.slider("Social Energy",          1, 10, 5)
        talkativeness         = st.slider("Talkativeness",           1, 10, 5)
        friendliness          = st.slider("Friendliness",            1, 10, 5)
    with c2:
        alone_time_preference = st.slider("Alone Time Preference",  1, 10, 5)
        group_comfort         = st.slider("Group Comfort",           1, 10, 5)
        party_liking          = st.slider("Party Liking",            1, 10, 5)

    # ── Thinking & Emotions ──
    st.markdown('<div class="section-header">💭 Thinking & Emotions</div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        deep_reflection       = st.slider("Deep Reflection",        1, 10, 5)
        listening_skill       = st.slider("Listening Skill",         1, 10, 5)
        empathy               = st.slider("Empathy",                 1, 10, 5)
    with c4:
        creativity            = st.slider("Creativity",              1, 10, 5)
        emotional_stability   = st.slider("Emotional Stability",     1, 10, 5)
        stress_handling       = st.slider("Stress Handling",         1, 10, 5)

    # ── Work & Personality ──
    st.markdown('<div class="section-header">💼 Work & Personality</div>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5:
        organization          = st.slider("Organization",            1, 10, 5)
        leadership            = st.slider("Leadership",              1, 10, 5)
        decision_speed        = st.slider("Decision Speed",          1, 10, 5)
        planning              = st.slider("Planning",                1, 10, 5)
        work_style_collab     = st.slider("Work Style Collaborative",1, 10, 5)
    with c6:
        public_speaking       = st.slider("Public Speaking Comfort", 1, 10, 5)
        spontaneity           = st.slider("Spontaneity",             1, 10, 5)
        routine_preference    = st.slider("Routine Preference",      1, 10, 5)
        risk_taking           = st.slider("Risk Taking",             1, 10, 5)

    # ── Lifestyle & Interests ──
    st.markdown('<div class="section-header">🌍 Lifestyle & Interests</div>', unsafe_allow_html=True)
    c7, c8 = st.columns(2)
    with c7:
        curiosity             = st.slider("Curiosity",               1, 10, 5)
        excitement_seeking    = st.slider("Excitement Seeking",      1, 10, 5)
        adventurousness       = st.slider("Adventurousness",         1, 10, 5)
        travel_desire         = st.slider("Travel Desire",           1, 10, 5)
    with c8:
        reading_habit         = st.slider("Reading Habit",           1, 10, 5)
        sports_interest       = st.slider("Sports Interest",         1, 10, 5)
        online_social_usage   = st.slider("Online Social Usage",     1, 10, 5)
        gadget_usage          = st.slider("Gadget Usage",            1, 10, 5)

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🔍 Predict My Personality", key="predict", use_container_width=True)

# ─── Result Panel ──────────────────────────────────────────────────────────────
with col_result:
    st.markdown("<br><br>", unsafe_allow_html=True)

    if predict_clicked:
        # Build feature array — order must match training columns
        features = np.array([[
            social_energy, alone_time_preference, talkativeness,
            deep_reflection, group_comfort, party_liking,
            listening_skill, empathy, creativity, organization,
            leadership, risk_taking, public_speaking, curiosity,
            routine_preference, excitement_seeking, friendliness,
            emotional_stability, planning, spontaneity, adventurousness,
            reading_habit, sports_interest, online_social_usage,
            travel_desire, gadget_usage, work_style_collab,
            decision_speed, stress_handling
        ]])

        # Scale → Predict
        features_scaled = scaler.transform(features)
        prediction_raw  = model.predict(features_scaled)[0]
        prediction      = le.inverse_transform([prediction_raw])[0]
        proba           = model.predict_proba(features_scaled)[0]
        confidence      = round(max(proba) * 100, 1)

        info = personality_info.get(str(prediction), {
            "emoji": "🧬",
            "desc": "Unique personality detected. You're one of a kind!"
        })

        bar_width = int(confidence)

        st.markdown(f"""
        <div class="result-box">
            <div class="result-label">Your Personality Type</div>
            <div style="font-size:3.5rem;">{info['emoji']}</div>
            <div class="result-type">{prediction}</div>
            <div class="result-desc">{info['desc']}</div>
            <br>
            <div class="result-label">Confidence Score</div>
            <div class="confidence-pct">{confidence}%</div>
            <div class="confidence-bar-bg">
                <div class="confidence-bar-fill" style="width:{bar_width}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Probability breakdown
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">📊 All Class Probabilities</div>', unsafe_allow_html=True)
        classes = le.inverse_transform(model.classes_)
        for cls, prob in sorted(zip(classes, proba), key=lambda x: -x[1]):
            pct = round(prob * 100, 1)
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                <span style="color:#ccc; font-size:0.85rem;">{cls}</span>
                <span style="font-family:'Space Mono',monospace; color:#00ffcc; font-size:0.85rem;">{pct}%</span>
            </div>
            <div style="background:#1a1a1a; border-radius:100px; height:6px; margin-bottom:12px;">
                <div style="background:linear-gradient(90deg,#00ffcc,#00bfff); border-radius:100px; height:6px; width:{int(pct)}%;"></div>
            </div>
            """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="result-box" style="opacity:0.5;">
            <div style="font-size:3rem;">🎯</div>
            <div style="font-family:'Space Mono',monospace; color:#555; margin-top:1rem; font-size:0.9rem;">
                Adjust all sliders on the left<br>then hit Predict!
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── Footer tip ───────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#333; font-size:0.75rem; font-family:'Space Mono',monospace;">
    All sliders → 1 (Low) to 10 (High) &nbsp;|&nbsp; Model: Logistic Regression &nbsp;|&nbsp; Accuracy: 99.75%
</div>
""", unsafe_allow_html=True)
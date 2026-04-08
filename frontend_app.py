import pandas as pd
import streamlit as st

from heart_disease_workflow import run_workflow

DATA_PATH = r"c:\Users\user\OneDrive\Desktop\heart.csv"
FEATURE_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


st.set_page_config(page_title="Heart Disease Risk App", page_icon="❤️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    :root {
        --ink: #112531;
        --muted: #2f4958;
        --accent: #0f8f7a;
        --danger: #be3e34;
        --safe: #1f7f48;
        --panel: rgba(255, 255, 255, 0.88);
        --edge: #d8e3ea;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 12%, rgba(0, 174, 141, 0.17) 0%, rgba(0, 174, 141, 0) 40%),
            radial-gradient(circle at 90% 8%, rgba(255, 177, 66, 0.20) 0%, rgba(255, 177, 66, 0) 35%),
            linear-gradient(140deg, #f5fbff 0%, #eef8f4 100%);
        color: var(--ink);
    }

    html, body, [class*="css"] {
        font-family: "IBM Plex Sans", sans-serif;
        color: var(--ink);
    }

    p, span, label, div {
        color: var(--ink);
    }

    .stMarkdown,
    .stMarkdown p,
    .stCaption,
    .stSubheader,
    .stHeader {
        color: var(--ink) !important;
    }

    .stNumberInput label,
    .stSelectbox label,
    .stTextInput label,
    .stSlider label,
    .stCheckbox label,
    .stRadio label {
        color: var(--ink) !important;
        font-weight: 600;
    }

    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] > div,
    .stTextInput input {
        color: var(--ink) !important;
        background: #ffffff !important;
    }

    .stDataFrame,
    .stDataFrame * {
        color: var(--ink) !important;
    }

    .stMetric,
    .stMetric * {
        color: var(--ink) !important;
    }

    .title-block {
        padding: 24px;
        border-radius: 20px;
        background: linear-gradient(125deg, #0e3d59 0%, #16708f 46%, #149075 100%);
        color: #ffffff;
        margin-bottom: 14px;
        box-shadow: 0 16px 28px rgba(11, 48, 72, 0.23);
        animation: rise-in 450ms ease-out;
    }

    .title-main {
        margin: 0;
        font-family: "Outfit", sans-serif;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: 0.2px;
    }

    .title-sub {
        margin: 8px 0 0 0;
        opacity: 0.95;
        font-size: 1.02rem;
    }

    .glass-panel {
        border-radius: 18px;
        border: 1px solid var(--edge);
        background: var(--panel);
        box-shadow: 0 8px 24px rgba(12, 47, 69, 0.08);
        padding: 10px 14px 4px 14px;
        animation: rise-in 550ms ease-out;
    }

    .metric-card {
        padding: 14px 16px;
        border-radius: 14px;
        border: 1px solid var(--edge);
        background: #ffffff;
        margin-bottom: 10px;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(120px, 1fr));
        gap: 10px;
        margin-bottom: 8px;
    }

    .metric-chip {
        border-radius: 12px;
        border: 1px solid var(--edge);
        background: #ffffff;
        padding: 10px;
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.82rem;
        margin-bottom: 2px;
    }

    .metric-value {
        font-family: "Outfit", sans-serif;
        font-size: 1.4rem;
        font-weight: 700;
        color: var(--ink);
    }

    .ok-chip {
        display: inline-block;
        padding: 8px 12px;
        border-radius: 999px;
        background: #e7f8ee;
        color: var(--safe);
        font-weight: 600;
    }
    .risk-chip {
        display: inline-block;
        padding: 8px 12px;
        border-radius: 999px;
        background: #ffe9e7;
        color: var(--danger);
        font-weight: 600;
    }

    .helper {
        color: var(--muted);
        font-size: 0.9rem;
        margin: 4px 0 12px 0;
    }

    .stForm {
        border: 1px solid var(--edge);
        background: rgba(255, 255, 255, 0.92);
        border-radius: 18px;
        padding: 12px;
    }

    @media (max-width: 980px) {
        .title-main {
            font-size: 1.6rem;
        }
        .metric-grid {
            grid-template-columns: repeat(1, minmax(120px, 1fr));
        }
    }

    @keyframes rise-in {
        from {
            transform: translateY(10px);
            opacity: 0;
        }
        to {
            transform: translateY(0);
            opacity: 1;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle():
    result = run_workflow(DATA_PATH)
    cleaned = result.cleaned_data
    feature_defaults = {feature: float(cleaned[feature].median()) for feature in FEATURE_ORDER}
    return result, feature_defaults


result, feature_defaults = load_model_bundle()

st.markdown(
    """
    <div class="title-block">
        <h1 class="title-main">Heart Disease Risk Frontend</h1>
        <p class="title-sub">Fill patient measurements, run prediction, and instantly view risk score from your trained model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.15, 1.0], gap="large")

with left:
    st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)
    st.subheader("Patient Input")
    st.markdown("<p class='helper'>Use clinical values below, then click Predict Risk.</p>", unsafe_allow_html=True)
    with st.form("risk_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", min_value=20, max_value=100, value=int(feature_defaults["age"]))
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], index=int(feature_defaults["cp"]), help="0=typical angina, 1=atypical angina, 2=non-anginal pain, 3=asymptomatic")
            trestbps = st.number_input("Resting BP", min_value=80, max_value=220, value=int(feature_defaults["trestbps"]))
            chol = st.number_input("Cholesterol", min_value=100, max_value=700, value=int(feature_defaults["chol"]))

        with c2:
            fbs = st.selectbox("Fasting Blood Sugar > 120", options=[0, 1], index=int(feature_defaults["fbs"]))
            restecg = st.selectbox("Resting ECG", options=[0, 1, 2], index=int(feature_defaults["restecg"]))
            thalach = st.number_input("Max Heart Rate", min_value=60, max_value=240, value=int(feature_defaults["thalach"]))
            exang = st.selectbox("Exercise Induced Angina", options=[0, 1], index=int(feature_defaults["exang"]))
            oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=float(feature_defaults["oldpeak"]), step=0.1)

        with c3:
            slope = st.selectbox("ST Slope", options=[0, 1, 2], index=int(feature_defaults["slope"]))
            ca = st.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3, 4], index=int(feature_defaults["ca"]))
            thal = st.selectbox("Thal", options=[0, 1, 2, 3], index=int(feature_defaults["thal"]))

        submitted = st.form_submit_button("Predict Risk", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)
    st.subheader("Model Snapshot")
    st.markdown(f"<div class='metric-card'><strong>Selected model:</strong> {result.best_model_name}</div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-chip">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value">{result.test_metrics['accuracy']:.3f}</div>
            </div>
            <div class="metric-chip">
                <div class="metric-label">F1 Score</div>
                <div class="metric-value">{result.test_metrics['f1']:.3f}</div>
            </div>
            <div class="metric-chip">
                <div class="metric-label">ROC AUC</div>
                <div class="metric-value">{result.test_metrics['roc_auc']:.3f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Cross-Validation Comparison")
    st.dataframe(
        result.comparison.style.format(
            {
                "accuracy": "{:.3f}",
                "precision": "{:.3f}",
                "recall": "{:.3f}",
                "f1": "{:.3f}",
                "roc_auc": "{:.3f}",
            }
        ),
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

if submitted:
    input_row = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": trestbps,
                "chol": chol,
                "fbs": fbs,
                "restecg": restecg,
                "thalach": thalach,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": ca,
                "thal": thal,
            }
        ],
        columns=FEATURE_ORDER,
    )

    prediction = int(result.best_model.predict(input_row)[0])
    risk_probability = float(result.best_model.predict_proba(input_row)[0][1])

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.markdown("<span class='risk-chip'>Higher Risk Detected</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='ok-chip'>Lower Risk Detected</span>", unsafe_allow_html=True)

    st.progress(min(max(risk_probability, 0.0), 1.0), text=f"Estimated probability of heart disease: {risk_probability:.1%}")

    probs_col_1, probs_col_2 = st.columns(2)
    probs_col_1.metric("Disease Probability", f"{risk_probability:.1%}")
    probs_col_2.metric("No Disease Probability", f"{(1 - risk_probability):.1%}")

    st.caption("Model output is for educational use and does not replace clinical diagnosis.")

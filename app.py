"""
╔══════════════════════════════════════════════════════════════╗
║      STUDENT PERFORMANCE PREDICTION — STREAMLIT APP          ║
║      Professional UI with Light Violet Theme                 ║
╚══════════════════════════════════════════════════════════════╝
Run with:  streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_curve, auc)
import warnings
warnings.filterwarnings("ignore")

# ── Page configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — light violet palette ────────────────────────────
st.markdown("""
<style>
/* ---- Google Fonts ---- */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ---- Root palette ---- */
:root {
    --bg-main:      #f3f0fa;
    --bg-card:      #ffffff;
    --bg-sidebar:   #ede8f7;
    --violet-deep:  #6c3fc5;
    --violet-mid:   #9b72e8;
    --violet-light: #c8b4f4;
    --violet-pale:  #ede8f7;
    --accent:       #d84cae;
    --text-dark:    #1e1440;
    --text-mid:     #4a3a72;
    --text-light:   #8070a8;
    --success:      #2ec47a;
    --danger:       #f04f5f;
    --warning:      #f7a440;
    --border:       #ddd6f5;
    --shadow:       0 4px 24px rgba(108,63,197,.10);
}

/* ---- Base ---- */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg-main) !important;
    color: var(--text-dark);
}

/* ---- Main area ---- */
.main .block-container {
    background: var(--bg-main);
    padding: 2rem 2.5rem 3rem;
    max-width: 1280px;
}

/* ---- Header banner ---- */
.hero-banner {
    background: linear-gradient(135deg, #6c3fc5 0%, #9b72e8 55%, #d084d0 100%);
    border-radius: 18px;
    padding: 2.4rem 2.8rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(108,63,197,.28);
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: rgba(255,255,255,.07);
}
.hero-banner h1 {
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    color: #fff;
    margin: 0 0 .4rem;
    text-shadow: 0 2px 12px rgba(0,0,0,.18);
}
.hero-banner p {
    color: rgba(255,255,255,.85);
    font-size: 1.05rem;
    margin: 0;
    font-weight: 300;
}

/* ---- Metric cards ---- */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.6rem; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 160px;
    background: var(--bg-card);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    box-shadow: var(--shadow);
    border-left: 4px solid var(--violet-mid);
    transition: transform .2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-card .label { font-size: .78rem; color: var(--text-light); text-transform: uppercase; letter-spacing: .06em; }
.metric-card .value { font-size: 1.9rem; font-weight: 700; color: var(--violet-deep); line-height: 1.1; }
.metric-card .sub   { font-size: .82rem; color: var(--text-mid); margin-top: .2rem; }

/* ---- Section headings ---- */
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.45rem;
    color: var(--violet-deep);
    border-bottom: 2px solid var(--violet-light);
    padding-bottom: .45rem;
    margin: 1.8rem 0 1.1rem;
}

/* ---- Result box ---- */
.result-pass {
    background: linear-gradient(135deg, #2ec47a, #1a9e60);
    color: #fff; border-radius: 14px; padding: 1.5rem 2rem;
    text-align: center; font-size: 1.5rem; font-weight: 700;
    box-shadow: 0 6px 20px rgba(46,196,122,.30);
}
.result-fail {
    background: linear-gradient(135deg, #f04f5f, #c23a47);
    color: #fff; border-radius: 14px; padding: 1.5rem 2rem;
    text-align: center; font-size: 1.5rem; font-weight: 700;
    box-shadow: 0 6px 20px rgba(240,79,95,.30);
}
.result-meta { font-size: .9rem; font-weight: 400; opacity: .9; margin-top: .4rem; }

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .css-1lcbmhc { padding: 1.2rem 1rem; }

/* ---- Buttons ---- */
.stButton > button {
    background: linear-gradient(135deg, var(--violet-deep), var(--violet-mid)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: .65rem 2rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: all .2s !important;
    box-shadow: 0 4px 14px rgba(108,63,197,.28) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(108,63,197,.38) !important;
}

/* ---- Sliders & inputs ---- */
.stSlider [data-baseweb="slider"] { accent-color: var(--violet-mid); }
.stSelectbox [data-baseweb="select"] { border-color: var(--violet-light) !important; }

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    background: var(--violet-pale);
    border-radius: 12px;
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    font-weight: 500;
    color: var(--text-mid) !important;
}
.stTabs [aria-selected="true"] {
    background: var(--violet-deep) !important;
    color: #fff !important;
}

/* ---- Info boxes ---- */
.stInfo { background: var(--violet-pale) !important; border-left: 4px solid var(--violet-mid) !important; }

/* ---- Plotly charts background ---- */
.js-plotly-plot { border-radius: 14px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ╔══════════════════════════════════════════════════════════════╗
# ║  DATA LOADING & CACHING                                      ║
# ╚══════════════════════════════════════════════════════════════╝

VIOLET_PALETTE = ["#6c3fc5", "#9b72e8", "#c8b4f4", "#d084d0", "#f2c7ef",
                   "#2ec47a", "#f7a440", "#f04f5f", "#4ecdc4", "#45b7d1"]

@st.cache_data(show_spinner=False)
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        # Generate synthetic dataset if no file uploaded
        np.random.seed(42)
        n = 5000
        data = {
            'Student_ID': [f'STU{str(i).zfill(5)}' for i in range(1, n+1)],
            'Study_Hours': np.random.uniform(0, 12, n).round(1),
            'Attendance': np.random.uniform(40, 100, n).round(1),
            'Previous_Marks': np.random.uniform(30, 100, n).round(1),
            'Assignments': np.random.uniform(0, 100, n).round(1),
            'Internal_Marks': np.random.uniform(30, 100, n).round(1),
            'Quiz_Scores': np.random.uniform(40, 100, n).round(1),
            'Midterm_Marks': np.random.uniform(35, 98, n).round(1),
            'Final_Exam_Marks': np.random.uniform(40, 100, n).round(1),
            'Socio_Economic_Score': np.random.choice(range(1, 11), n),
            'Family_Income': np.random.choice(['Low','Middle','High'], n, p=[.3,.5,.2]),
            'Family_Support': np.random.choice(['High','Medium','Low'], n, p=[.3,.5,.2]),
            'Gender': np.random.choice(['Male','Female'], n),
            'Age': np.random.choice([16,17,18,19,20], n),
            'Extra_Curricular': np.random.choice(['Yes','No'], n, p=[.6,.4]),
            'Internet_Access': np.random.choice(['Yes','No'], n, p=[.75,.25]),
            'Study_Environment': np.random.choice(['Excellent','Good','Average','Poor'], n),
            'Motivation_Level': np.random.choice(['High','Medium','Low'], n),
            'Stress_Level': np.random.choice(['Low','Medium','High'], n),
            'Peer_Influence': np.random.choice(['Positive','Neutral','Negative'], n),
        }
        df = pd.DataFrame(data)
        df['Performance_Score'] = (
            df['Study_Hours'] * 0.20 + df['Attendance'] * 0.15 +
            df['Previous_Marks'] * 0.15 + df['Assignments'] * 0.10 +
            df['Internal_Marks'] * 0.10 + df['Quiz_Scores'] * 0.05 +
            df['Midterm_Marks'] * 0.10 + df['Final_Exam_Marks'] * 0.10 +
            df['Socio_Economic_Score'] * 0.03
        ).clip(0, 100).round(1)
        df['Final_Result'] = np.where(df['Performance_Score'] >= 50, 'Pass', 'Fail')
        df['Grade'] = pd.cut(df['Performance_Score'],
                             bins=[0,40,55,70,85,101], labels=['F','D','C','B','A'])
        df['Risk_Level'] = pd.cut(df['Performance_Score'],
                                  bins=[0,40,60,80,101],
                                  labels=['High Risk','Medium Risk','Low Risk','No Risk'])
    return df


@st.cache_resource(show_spinner=False)
def train_models(df):
    le = LabelEncoder()
    df = df.copy()
    df['Final_Result_Enc'] = le.fit_transform(df['Final_Result'])

    cat_maps = {
        'Family_Support': {'High': 2, 'Medium': 1, 'Low': 0},
        'Gender':         {'Male': 1, 'Female': 0},
        'Extra_Curricular': {'Yes': 1, 'No': 0},
    }
    for col, m in cat_maps.items():
        if col in df.columns:
            df[f'{col}_Enc'] = df[col].map(m)

    feature_cols = ['Study_Hours', 'Attendance', 'Previous_Marks', 'Assignments',
                    'Internal_Marks', 'Socio_Economic_Score',
                    'Family_Support_Enc', 'Gender_Enc', 'Extra_Curricular_Enc']
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].fillna(0)
    y = df['Final_Result_Enc']

    scaler = StandardScaler()
    num_cols = ['Study_Hours', 'Attendance', 'Previous_Marks',
                'Assignments', 'Internal_Marks', 'Socio_Economic_Score']
    X = X.copy()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Naive Bayes':         GaussianNB(),
        'SVM':                 SVC(probability=True, random_state=42),
    }

    results = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        y_pred = mdl.predict(X_test)
        results[name] = {
            'model': mdl,
            'accuracy':  accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall':    recall_score(y_test, y_pred, average='weighted'),
            'f1':        f1_score(y_test, y_pred, average='weighted'),
        }

    best_name = max(results, key=lambda k: results[k]['accuracy'])
    return results, scaler, models[best_name], best_name, feature_cols, X_test, y_test


# ╔══════════════════════════════════════════════════════════════╗
# ║  PLOTLY CHART HELPERS                                        ║
# ╚══════════════════════════════════════════════════════════════╝

CHART_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(243,240,250,0.6)',
    font=dict(family='DM Sans', color='#1e1440'),
    margin=dict(t=48, b=40, l=40, r=20),
)

def chart_grade_dist(df):
    counts = df['Grade'].value_counts().sort_index()
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=["#f04f5f","#f7a440","#ffd93d","#2ec47a","#6c3fc5"],
        text=counts.values, textposition='outside',
    ))
    fig.update_layout(title="Grade Distribution", xaxis_title="Grade",
                      yaxis_title="Students", **CHART_LAYOUT)
    return fig

def chart_pass_fail(df):
    counts = df['Final_Result'].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values,
        marker_colors=["#2ec47a","#f04f5f"],
        hole=0.42, textinfo='label+percent',
    ))
    fig.update_layout(title="Pass / Fail Split", **CHART_LAYOUT)
    return fig

def chart_risk(df):
    counts = df['Risk_Level'].value_counts()
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=["#f04f5f","#f7a440","#9b72e8","#2ec47a"],
        text=counts.values, textposition='outside',
    ))
    fig.update_layout(title="Risk Level Distribution",
                      xaxis_title="Risk Level", yaxis_title="Students", **CHART_LAYOUT)
    return fig

def chart_study_vs_perf(df):
    sample = df.sample(min(1000, len(df)), random_state=42)
    fig = px.scatter(
        sample, x='Study_Hours', y='Performance_Score',
        color='Final_Result', color_discrete_map={'Pass':'#2ec47a','Fail':'#f04f5f'},
        opacity=0.65, title="Study Hours vs Performance Score",
        labels={'Study_Hours':'Study Hours','Performance_Score':'Performance Score'},
    )
    fig.add_hline(y=50, line_dash='dash', line_color='#6c3fc5', annotation_text="Pass Threshold")
    fig.update_layout(**CHART_LAYOUT)
    return fig

def chart_attendance_vs_perf(df):
    sample = df.sample(min(1000, len(df)), random_state=1)
    fig = px.scatter(
        sample, x='Attendance', y='Performance_Score',
        color='Final_Result', color_discrete_map={'Pass':'#9b72e8','Fail':'#f04f5f'},
        opacity=0.65, title="Attendance vs Performance Score",
    )
    fig.add_hline(y=50, line_dash='dash', line_color='#6c3fc5')
    fig.update_layout(**CHART_LAYOUT)
    return fig

def chart_perf_hist(df):
    fig = go.Figure(go.Histogram(
        x=df['Performance_Score'], nbinsx=40,
        marker_color='#9b72e8', opacity=0.78,
    ))
    fig.add_vline(x=50, line_dash='dash', line_color='#f04f5f', annotation_text="50 — Pass line")
    fig.update_layout(title="Performance Score Distribution",
                      xaxis_title="Score", yaxis_title="Count", **CHART_LAYOUT)
    return fig

def chart_model_compare(results):
    names  = list(results.keys())
    accs   = [results[n]['accuracy'] * 100 for n in names]
    f1s    = [results[n]['f1'] * 100 for n in names]
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Accuracy %', x=names, y=accs,
                         marker_color='#6c3fc5', text=[f'{v:.1f}%' for v in accs],
                         textposition='outside'))
    fig.add_trace(go.Bar(name='F1 Score %', x=names, y=f1s,
                         marker_color='#c8b4f4', text=[f'{v:.1f}%' for v in f1s],
                         textposition='outside'))
    fig.update_layout(barmode='group', title="Model Performance Comparison",
                      yaxis_title="%", **CHART_LAYOUT)
    return fig

def chart_confusion(best_model, X_test, y_test):
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale='Purples',
                    labels=dict(x='Predicted', y='Actual'),
                    x=['Fail','Pass'], y=['Fail','Pass'],
                    title="Confusion Matrix — Best Model")
    fig.update_layout(**CHART_LAYOUT)
    return fig

def chart_feature_importance(best_model, feature_cols, best_name):
    if hasattr(best_model, 'feature_importances_'):
        imp = best_model.feature_importances_
    elif hasattr(best_model, 'coef_'):
        imp = np.abs(best_model.coef_[0])
    else:
        return None
    idx = np.argsort(imp)[::-1]
    fig = go.Figure(go.Bar(
        x=[feature_cols[i] for i in idx],
        y=[imp[i] for i in idx],
        marker_color='#9b72e8',
    ))
    fig.update_layout(title=f"Feature Importance — {best_name}",
                      xaxis_title="Feature", yaxis_title="Importance", **CHART_LAYOUT)
    return fig

def chart_roc(best_model, X_test, y_test, best_name):
    if hasattr(best_model, 'predict_proba'):
        proba = best_model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'AUC = {roc_auc:.3f}',
                                 line=dict(color='#6c3fc5', width=2.5)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                                 line=dict(color='#aaa', dash='dash'), name='Random'))
        fig.update_layout(title=f"ROC Curve — {best_name}",
                          xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate", **CHART_LAYOUT)
        return fig
    return None

def chart_motivation(df):
    fig = px.histogram(df, x='Motivation_Level', color='Final_Result',
                       barmode='group',
                       color_discrete_map={'Pass':'#2ec47a','Fail':'#f04f5f'},
                       title="Motivation Level vs Pass/Fail",
                       category_orders={'Motivation_Level': ['Low','Medium','High']})
    fig.update_layout(**CHART_LAYOUT)
    return fig

def chart_stress(df):
    fig = px.histogram(df, x='Stress_Level', color='Final_Result',
                       barmode='group',
                       color_discrete_map={'Pass':'#9b72e8','Fail':'#f04f5f'},
                       title="Stress Level vs Pass/Fail",
                       category_orders={'Stress_Level': ['Low','Medium','High']})
    fig.update_layout(**CHART_LAYOUT)
    return fig


# ╔══════════════════════════════════════════════════════════════╗
# ║  PREDICTION HELPER                                           ║
# ╚══════════════════════════════════════════════════════════════╝

def predict_student(study_hours, attendance, prev_marks, assignments,
                    internal_marks, ses, family_support, gender,
                    extra_curricular, scaler, best_model, feature_cols):
    fm  = {'High': 2, 'Medium': 1, 'Low': 0}
    gm  = {'Male': 1, 'Female': 0}
    em  = {'Yes': 1, 'No': 0}

    row = {
        'Study_Hours':           study_hours,
        'Attendance':            attendance,
        'Previous_Marks':        prev_marks,
        'Assignments':           assignments,
        'Internal_Marks':        internal_marks,
        'Socio_Economic_Score':  ses,
        'Family_Support_Enc':    fm[family_support],
        'Gender_Enc':            gm[gender],
        'Extra_Curricular_Enc':  em[extra_curricular],
    }
    X = pd.DataFrame([row])[feature_cols]
    num_cols = ['Study_Hours','Attendance','Previous_Marks',
                'Assignments','Internal_Marks','Socio_Economic_Score']
    X[num_cols] = scaler.transform(X[num_cols])

    pred = best_model.predict(X)[0]
    try:
        proba = best_model.predict_proba(X)[0]
        conf  = proba[pred] * 100
    except Exception:
        conf = 85.0 if pred == 1 else 75.0

    # Estimated score (unscaled inputs)
    score = (study_hours * 0.20 + attendance * 0.15 + prev_marks * 0.15 +
             assignments * 0.10 + internal_marks * 0.15 + ses * 0.05)
    if extra_curricular == 'Yes': score += 3
    if family_support == 'High':  score += 5
    elif family_support == 'Low': score -= 3
    score = max(0, min(100, score))

    grade = ('A (Excellent)' if score >= 85 else
             'B (Very Good)' if score >= 70 else
             'C (Good)'      if score >= 55 else
             'D (Satisfactory)' if score >= 40 else 'F (Needs Improvement)')
    risk  = ('High Risk'   if score < 40 else
             'Medium Risk' if score < 60 else
             'Low Risk'    if score < 80 else 'No Risk')

    result = 'Pass' if pred == 1 else 'Fail'
    return result, round(conf, 1), round(score, 1), grade, risk


# ╔══════════════════════════════════════════════════════════════╗
# ║  SIDEBAR                                                     ║
# ╚══════════════════════════════════════════════════════════════╝

with st.sidebar:
    st.markdown("## 🎓 Student Predictor")
    st.markdown("---")
    uploaded = st.file_uploader("Upload CSV dataset", type=['csv'])
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio("", ["📊 Dashboard", "🤖 Train Models", "🔍 Predict Student", "📈 Deep Analytics"])
    st.markdown("---")
    st.markdown("<small style='color:#8070a8'>Built with Streamlit · sklearn · Plotly</small>",
                unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║  LOAD DATA                                                   ║
# ╚══════════════════════════════════════════════════════════════╝

with st.spinner("Loading dataset…"):
    df = load_data(uploaded)

# ╔══════════════════════════════════════════════════════════════╗
# ║  HERO BANNER                                                 ║
# ╚══════════════════════════════════════════════════════════════╝

st.markdown("""
<div class="hero-banner">
    <h1>🎓 Student Performance Prediction</h1>
    <p>Machine Learning · Exploratory Analytics · Real-time Prediction</p>
</div>
""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE: DASHBOARD                                             ║
# ╚══════════════════════════════════════════════════════════════╝

if page == "📊 Dashboard":
    pass_count = (df['Final_Result'] == 'Pass').sum()
    fail_count = (df['Final_Result'] == 'Fail').sum()
    pass_pct   = pass_count / len(df) * 100
    avg_score  = df['Performance_Score'].mean()

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="label">Total Students</div>
            <div class="value">{len(df):,}</div>
            <div class="sub">in dataset</div>
        </div>
        <div class="metric-card" style="border-left-color:#2ec47a">
            <div class="label">Pass Rate</div>
            <div class="value" style="color:#2ec47a">{pass_pct:.1f}%</div>
            <div class="sub">{pass_count:,} students</div>
        </div>
        <div class="metric-card" style="border-left-color:#f04f5f">
            <div class="label">Fail Rate</div>
            <div class="value" style="color:#f04f5f">{100-pass_pct:.1f}%</div>
            <div class="sub">{fail_count:,} students</div>
        </div>
        <div class="metric-card" style="border-left-color:#f7a440">
            <div class="label">Avg Score</div>
            <div class="value" style="color:#f7a440">{avg_score:.1f}</div>
            <div class="sub">out of 100</div>
        </div>
        <div class="metric-card" style="border-left-color:#d084d0">
            <div class="label">Features</div>
            <div class="value" style="color:#d084d0">{len(df.columns)}</div>
            <div class="sub">columns</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">📊 Overview Charts</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.plotly_chart(chart_perf_hist(df),    use_container_width=True)
    c2.plotly_chart(chart_pass_fail(df),    use_container_width=True)

    c3, c4 = st.columns(2)
    c3.plotly_chart(chart_grade_dist(df),   use_container_width=True)
    c4.plotly_chart(chart_risk(df),         use_container_width=True)

    st.markdown('<div class="section-title">🔗 Feature Relationships</div>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    c5.plotly_chart(chart_study_vs_perf(df),      use_container_width=True)
    c6.plotly_chart(chart_attendance_vs_perf(df), use_container_width=True)

    c7, c8 = st.columns(2)
    c7.plotly_chart(chart_motivation(df), use_container_width=True)
    c8.plotly_chart(chart_stress(df),     use_container_width=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE: TRAIN MODELS                                          ║
# ╚══════════════════════════════════════════════════════════════╝

elif page == "🤖 Train Models":
    st.markdown('<div class="section-title">🤖 Model Training & Evaluation</div>', unsafe_allow_html=True)
    st.info("Training 6 classifiers on 80% of data, evaluating on 20% hold-out set.")

    with st.spinner("Training models… this may take a moment"):
        results, scaler, best_model, best_name, feature_cols, X_test, y_test = train_models(df)

    st.success(f"✅ Best model: **{best_name}** — Accuracy: **{results[best_name]['accuracy']*100:.2f}%**")

    # Metrics table
    rows = []
    for name, r in results.items():
        rows.append({
            "Model": name,
            "Accuracy": f"{r['accuracy']*100:.2f}%",
            "Precision": f"{r['precision']*100:.2f}%",
            "Recall": f"{r['recall']*100:.2f}%",
            "F1 Score": f"{r['f1']*100:.2f}%",
            "Best": "⭐" if name == best_name else "",
        })
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

    st.plotly_chart(chart_model_compare(results), use_container_width=True)

    c1, c2 = st.columns(2)
    c1.plotly_chart(chart_confusion(best_model, X_test, y_test), use_container_width=True)

    fi_fig = chart_feature_importance(best_model, feature_cols, best_name)
    if fi_fig:
        c2.plotly_chart(fi_fig, use_container_width=True)

    roc_fig = chart_roc(best_model, X_test, y_test, best_name)
    if roc_fig:
        st.plotly_chart(roc_fig, use_container_width=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE: PREDICT STUDENT                                       ║
# ╚══════════════════════════════════════════════════════════════╝

elif page == "🔍 Predict Student":
    st.markdown('<div class="section-title">🔍 Predict Student Outcome</div>', unsafe_allow_html=True)

    with st.spinner("Preparing models…"):
        results, scaler, best_model, best_name, feature_cols, X_test, y_test = train_models(df)

    st.info(f"Using best model: **{best_name}** ({results[best_name]['accuracy']*100:.1f}% accuracy)")

    with st.form("prediction_form"):
        st.markdown("#### 📝 Academic Inputs")
        c1, c2, c3 = st.columns(3)
        study_hours   = c1.slider("Study Hours / day", 0.0, 12.0, 6.0, 0.5)
        attendance    = c2.slider("Attendance %", 40.0, 100.0, 75.0, 0.5)
        prev_marks    = c3.slider("Previous Marks", 30.0, 100.0, 65.0, 0.5)

        c4, c5, c6 = st.columns(3)
        assignments   = c4.slider("Assignment Score", 0.0, 100.0, 70.0, 0.5)
        internal      = c5.slider("Internal Marks", 30.0, 100.0, 65.0, 0.5)
        ses           = c6.slider("Socio-Economic Score (1–10)", 1, 10, 5)

        st.markdown("#### 👤 Personal & Behavioural")
        c7, c8, c9 = st.columns(3)
        family_support  = c7.selectbox("Family Support", ["High","Medium","Low"])
        gender          = c8.selectbox("Gender", ["Male","Female"])
        extra_curr      = c9.selectbox("Extra-Curricular", ["Yes","No"])

        submitted = st.form_submit_button("🔮 Predict Performance", use_container_width=True)

    if submitted:
        result, conf, score, grade, risk = predict_student(
            study_hours, attendance, prev_marks, assignments,
            internal, ses, family_support, gender, extra_curr,
            scaler, best_model, feature_cols
        )
        css_class = "result-pass" if result == "Pass" else "result-fail"
        icon      = "✅" if result == "Pass" else "❌"

        st.markdown(f"""
        <div class="{css_class}">
            {icon} Predicted Result: <b>{result}</b>
            <div class="result-meta">
                Confidence: {conf:.1f}% &nbsp;|&nbsp;
                Est. Score: {score:.1f}/100 &nbsp;|&nbsp;
                Grade: {grade} &nbsp;|&nbsp;
                Risk: {risk}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=score,
            title={'text': "Estimated Performance Score", 'font': {'size': 18}},
            delta={'reference': 50},
            gauge={
                'axis':  {'range': [0, 100]},
                'bar':   {'color': '#6c3fc5'},
                'steps': [
                    {'range': [0, 40],  'color': '#fde8e8'},
                    {'range': [40, 60], 'color': '#fef3e2'},
                    {'range': [60, 80], 'color': '#e8f7ef'},
                    {'range': [80, 100],'color': '#ede8f7'},
                ],
                'threshold': {'line': {'color': '#f04f5f', 'width': 3}, 'value': 50},
            }
        ))
        fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                                 font=dict(family='DM Sans'), height=320)
        st.plotly_chart(fig_gauge, use_container_width=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE: DEEP ANALYTICS                                        ║
# ╚══════════════════════════════════════════════════════════════╝

elif page == "📈 Deep Analytics":
    st.markdown('<div class="section-title">📈 Deep Analytics</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Correlations", "Demographic Breakdown", "Raw Data"])

    with tab1:
        num_df = df[['Study_Hours','Attendance','Previous_Marks','Assignments',
                     'Internal_Marks','Quiz_Scores','Midterm_Marks',
                     'Final_Exam_Marks','Socio_Economic_Score','Performance_Score']].copy()
        fig_corr = px.imshow(
            num_df.corr(), text_auto='.2f',
            color_continuous_scale='RdBu_r',
            title="Feature Correlation Heatmap",
        )
        fig_corr.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab2:
        if 'Gender' in df.columns:
            c1, c2 = st.columns(2)
            fig_g = px.histogram(df, x='Gender', color='Final_Result', barmode='group',
                                 color_discrete_map={'Pass':'#2ec47a','Fail':'#f04f5f'},
                                 title="Pass/Fail by Gender")
            fig_g.update_layout(**CHART_LAYOUT)
            c1.plotly_chart(fig_g, use_container_width=True)

        if 'Family_Income' in df.columns:
            fig_fi = px.histogram(df, x='Family_Income', color='Final_Result', barmode='group',
                                  color_discrete_map={'Pass':'#9b72e8','Fail':'#f04f5f'},
                                  category_orders={'Family_Income':['Low','Middle','High']},
                                  title="Pass/Fail by Family Income")
            fig_fi.update_layout(**CHART_LAYOUT)
            c2.plotly_chart(fig_fi, use_container_width=True)

        if 'Study_Environment' in df.columns:
            fig_se = px.box(df, x='Study_Environment', y='Performance_Score',
                            color='Study_Environment',
                            color_discrete_sequence=VIOLET_PALETTE,
                            category_orders={'Study_Environment':['Poor','Average','Good','Excellent']},
                            title="Performance Score by Study Environment")
            fig_se.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig_se, use_container_width=True)

        if 'Parent_Education' in df.columns:
            fig_pe = px.box(df, x='Parent_Education', y='Performance_Score',
                            color='Parent_Education',
                            color_discrete_sequence=VIOLET_PALETTE,
                            title="Score by Parent Education Level")
            fig_pe.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig_pe, use_container_width=True)

    with tab3:
        st.markdown(f"**{len(df):,} rows × {len(df.columns)} columns**")
        st.dataframe(df.head(200), use_container_width=True)
        csv_bytes = df.to_csv(index=False).encode()
        st.download_button("⬇ Download full CSV", csv_bytes,
                           "student_performance.csv", "text/csv")
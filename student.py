# app.py - Student Performance Prediction System
# Streamlit Application with Modern UI

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling (Bootstrap/Tailwind inspired)
st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Gradient header */
    .gradient-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5em;
        font-weight: bold;
        text-align: center;
        margin-bottom: 20px;
    }
    
    /* Card styling */
    .card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 10px 0;
    }
    
    .metric-card.green {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    
    .metric-card.red {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
    }
    
    .metric-card.orange {
        background: linear-gradient(135deg, #f2994a 0%, #f2c94c 100%);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f8f9fa;
        padding: 8px;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Select box styling */
    .stSelectbox > div > div {
        border-radius: 8px;
    }
    
    /* Slider styling */
    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Alert boxes */
    .alert-success {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-left: 4px solid #28a745;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .alert-danger {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 4px solid #dc3545;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .alert-warning {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        border-left: 4px solid #ffc107;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .alert-info {
        background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%);
        border-left: 4px solid #17a2b8;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    /* Tooltip */
    .tooltip {
        position: relative;
        display: inline-block;
    }
    
    /* Loading animation */
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'df_processed' not in st.session_state:
    st.session_state.df_processed = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'model_results' not in st.session_state:
    st.session_state.model_results = {}
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'best_model_name' not in st.session_state:
    st.session_state.best_model_name = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'feature_columns' not in st.session_state:
    st.session_state.feature_columns = None
if 'feature_importance' not in st.session_state:
    st.session_state.feature_importance = None
if 'label_encoders' not in st.session_state:
    st.session_state.label_encoders = {}
if 'X' not in st.session_state:
    st.session_state.X = None
if 'y' not in st.session_state:
    st.session_state.y = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None

# Functions
@st.cache_data
def generate_dataset(n_students=5000):
    """Generate student performance dataset"""
    np.random.seed(42)
    
    data = {
        'Student_ID': [f'STU{str(i).zfill(5)}' for i in range(1, n_students + 1)],
        'Student_Name': [f'Student_{i}' for i in range(1, n_students + 1)],
        'Study_Hours': np.random.uniform(0, 12, n_students).round(1),
        'Attendance': np.random.uniform(40, 100, n_students).round(1),
        'Previous_Marks': np.random.uniform(30, 100, n_students).round(1),
        'Assignments': np.random.uniform(0, 100, n_students).round(1),
        'Internal_Marks': np.random.uniform(30, 100, n_students).round(1),
        'Quiz_Scores': np.random.uniform(40, 100, n_students).round(1),
        'Midterm_Marks': np.random.uniform(35, 98, n_students).round(1),
        'Final_Exam_Marks': np.random.uniform(40, 100, n_students).round(1),
        'Socio_Economic_Score': np.random.choice([1,2,3,4,5,6,7,8,9,10], n_students),
        'Family_Income': np.random.choice(['Low', 'Middle', 'High'], n_students, p=[0.3, 0.5, 0.2]),
        'Family_Support': np.random.choice(['High', 'Medium', 'Low'], n_students, p=[0.3, 0.5, 0.2]),
        'Parent_Education': np.random.choice(['Primary', 'High School', 'Graduate', 'Post Graduate'], n_students),
        'Parent_Occupation': np.random.choice(['Unemployed', 'Labor', 'Business', 'Professional'], n_students),
        'Gender': np.random.choice(['Male', 'Female'], n_students),
        'Age': np.random.choice([16, 17, 18, 19, 20], n_students, p=[0.2, 0.3, 0.3, 0.1, 0.1]),
        'Extra_Curricular': np.random.choice(['Yes', 'No'], n_students, p=[0.6, 0.4]),
        'Internet_Access': np.random.choice(['Yes', 'No'], n_students, p=[0.75, 0.25]),
        'Study_Environment': np.random.choice(['Excellent', 'Good', 'Average', 'Poor'], n_students),
        'Transport_Facility': np.random.choice(['Yes', 'No'], n_students, p=[0.7, 0.3]),
        'Tuition_Classes': np.random.choice(['Yes', 'No'], n_students, p=[0.5, 0.5]),
        'Motivation_Level': np.random.choice(['High', 'Medium', 'Low'], n_students),
        'Stress_Level': np.random.choice(['Low', 'Medium', 'High'], n_students),
        'Peer_Influence': np.random.choice(['Positive', 'Neutral', 'Negative'], n_students),
    }
    
    df = pd.DataFrame(data)
    
    # Calculate Performance Score
    df['Performance_Score'] = (
        df['Study_Hours'] * 0.20 +
        df['Attendance'] * 0.15 +
        df['Previous_Marks'] * 0.15 +
        df['Assignments'] * 0.10 +
        df['Internal_Marks'] * 0.10 +
        df['Quiz_Scores'] * 0.05 +
        df['Midterm_Marks'] * 0.10 +
        df['Final_Exam_Marks'] * 0.10 +
        df['Socio_Economic_Score'] * 0.03 +
        (df['Family_Support'] == 'High').astype(int) * 2
    )
    
    # Add adjustments
    df.loc[df['Extra_Curricular'] == 'Yes', 'Performance_Score'] += 3
    df.loc[df['Internet_Access'] == 'Yes', 'Performance_Score'] += 2
    df.loc[df['Tuition_Classes'] == 'Yes', 'Performance_Score'] += 2
    df.loc[df['Motivation_Level'] == 'High', 'Performance_Score'] += 4
    df.loc[df['Motivation_Level'] == 'Low', 'Performance_Score'] -= 3
    df.loc[df['Stress_Level'] == 'High', 'Performance_Score'] -= 3
    df.loc[df['Study_Environment'] == 'Excellent', 'Performance_Score'] += 3
    df.loc[df['Study_Environment'] == 'Poor', 'Performance_Score'] -= 3
    df.loc[df['Peer_Influence'] == 'Positive', 'Performance_Score'] += 2
    df.loc[df['Peer_Influence'] == 'Negative', 'Performance_Score'] -= 2
    
    df['Performance_Score'] = df['Performance_Score'].clip(0, 100).round(1)
    df['Final_Result'] = np.where(df['Performance_Score'] >= 50, 'Pass', 'Fail')
    df['Grade'] = pd.cut(df['Performance_Score'],
                         bins=[0, 40, 55, 70, 85, 101],
                         labels=['F', 'D', 'C', 'B', 'A'])
    df['Risk_Level'] = pd.cut(df['Performance_Score'],
                              bins=[0, 40, 60, 80, 101],
                              labels=['High Risk', 'Medium Risk', 'Low Risk', 'No Risk'])
    
    return df

def preprocess_data(df):
    """Preprocess the dataset"""
    df_processed = df.copy()
    
    # Create Grade categories
    df_processed['Grade'] = pd.cut(df_processed['Performance_Score'],
                                   bins=[0, 40, 55, 70, 85, 101],
                                   labels=['F', 'D', 'C', 'B', 'A'])
    
    # Create Risk Level
    df_processed['Risk_Level'] = pd.cut(df_processed['Performance_Score'],
                                        bins=[0, 40, 60, 80, 101],
                                        labels=['High Risk', 'Medium Risk', 'Low Risk', 'No Risk'])
    
    # Encode categorical variables
    label_encoders = {}
    categorical_columns = ['Family_Support', 'Gender', 'Extra_Curricular', 'Final_Result', 'Grade', 'Risk_Level']
    
    for col in categorical_columns:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[f'{col}_Encoded'] = le.fit_transform(df_processed[col])
            label_encoders[col] = le
    
    # Select features for modeling
    feature_columns = ['Study_Hours', 'Attendance', 'Previous_Marks', 'Assignments',
                       'Internal_Marks', 'Socio_Economic_Score']
    
    if 'Family_Support_Encoded' in df_processed.columns:
        feature_columns.append('Family_Support_Encoded')
    if 'Gender_Encoded' in df_processed.columns:
        feature_columns.append('Gender_Encoded')
    if 'Extra_Curricular_Encoded' in df_processed.columns:
        feature_columns.append('Extra_Curricular_Encoded')
    
    # Normalize numerical features
    numerical_cols = ['Study_Hours', 'Attendance', 'Previous_Marks', 'Assignments',
                      'Internal_Marks', 'Socio_Economic_Score']
    
    scaler = StandardScaler()
    df_processed[numerical_cols] = scaler.fit_transform(df_processed[numerical_cols])
    
    X = df_processed[feature_columns]
    y = df_processed['Final_Result_Encoded']
    
    return df_processed, X, y, scaler, feature_columns, label_encoders

def train_models(X, y):
    """Train all models"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'SVM': SVC(random_state=42, probability=True),
        'Naive Bayes': GaussianNB(),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
    }
    
    model_results = {}
    best_model = None
    best_accuracy = 0
    best_model_name = None
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred_test = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred_test)
        precision = precision_score(y_test, y_pred_test, average='weighted')
        recall = recall_score(y_test, y_pred_test, average='weighted')
        f1 = f1_score(y_test, y_pred_test, average='weighted')
        
        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
        except:
            cv_mean = test_acc
            cv_std = 0
        
        model_results[name] = {
            'model': model,
            'train_accuracy': accuracy_score(y_train, model.predict(X_train)),
            'test_accuracy': test_acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'predictions': y_pred_test
        }
        
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            best_model = model
            best_model_name = name
    
    # Feature importance from Random Forest
    rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
    rf_model.fit(X_train, y_train)
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    return X_train, X_test, y_train, y_test, models, model_results, best_model, best_model_name, best_accuracy, feature_importance

def predict_student_performance(study_hours, attendance, previous_marks, assignments,
                                internal_marks, socio_economic, family_support,
                                gender, extra_curricular):
    """Predict performance for a single student"""
    
    family_map = {'High': 2, 'Medium': 1, 'Low': 0}
    gender_map = {'Male': 1, 'Female': 0}
    extra_map = {'Yes': 1, 'No': 0}
    
    features = np.array([[
        study_hours, attendance, previous_marks, assignments,
        internal_marks, socio_economic,
        family_map[family_support], gender_map[gender], extra_map[extra_curricular]
    ]])
    
    features[:, :6] = st.session_state.scaler.transform(features[:, :6])
    
    prediction = st.session_state.best_model.predict(features)[0]
    
    try:
        probability = st.session_state.best_model.predict_proba(features)[0]
        confidence = probability[prediction] * 100
    except:
        confidence = 85.0 if prediction == 1 else 75.0
    
    perf_score = (
        study_hours * 0.20 + attendance * 0.15 + previous_marks * 0.15 +
        assignments * 0.15 + internal_marks * 0.15 + socio_economic * 0.05
    )
    
    if extra_curricular == 'Yes':
        perf_score += 3
    if family_support == 'High':
        perf_score += 5
    elif family_support == 'Low':
        perf_score -= 3
    
    perf_score = max(0, min(100, perf_score))
    
    if perf_score >= 85:
        grade = "A (Excellent)"
    elif perf_score >= 70:
        grade = "B (Very Good)"
    elif perf_score >= 55:
        grade = "C (Good)"
    elif perf_score >= 40:
        grade = "D (Satisfactory)"
    else:
        grade = "F (Needs Improvement)"
    
    if perf_score < 40:
        risk = "🔴 HIGH RISK - Immediate intervention needed"
    elif perf_score < 60:
        risk = "🟡 MEDIUM RISK - Monitor closely"
    elif perf_score < 80:
        risk = "🟢 LOW RISK - On track"
    else:
        risk = "✅ NO RISK - Excellent performance"
    
    recommendations = []
    if prediction == 0:
        recommendations.append("🚨 STUDENT AT RISK OF FAILING")
        recommendations.append("")
        recommendations.append("📋 IMMEDIATE ACTION ITEMS:")
        if study_hours < 5:
            recommendations.append(f"  • Increase study hours (Current: {study_hours}h → Target: 6h+)")
        if attendance < 75:
            recommendations.append(f"  • Improve attendance (Current: {attendance}% → Target: 75%+)")
        if previous_marks < 50:
            recommendations.append(f"  • Remedial classes needed (Current: {previous_marks}%)")
        if assignments < 60:
            recommendations.append(f"  • Complete pending assignments (Current: {assignments}%)")
        recommendations.append("")
        recommendations.append("🎯 INTERVENTION STRATEGIES:")
        recommendations.append("  • Schedule immediate parent-teacher meeting")
        recommendations.append("  • Provide one-on-one tutoring support")
        recommendations.append("  • Create personalized learning plan")
        recommendations.append("  • Monitor progress every week")
        recommendations.append("  • Provide additional study materials")
    else:
        recommendations.append("✅ STUDENT LIKELY TO PASS")
        recommendations.append("")
        if perf_score > 85:
            recommendations.append("🌟 EXCELLENT PERFORMANCE!")
            recommendations.append("  • Enroll in honors/advanced courses")
            recommendations.append("  • Participate in academic competitions")
        recommendations.append("")
        recommendations.append("📈 RECOMMENDATIONS:")
        recommendations.append("  • Maintain current study habits")
        recommendations.append("  • Consider peer tutoring opportunities")
        if extra_curricular == 'No':
            recommendations.append("  • Encourage joining extra-curricular activities")
        recommendations.append("  • Prepare for competitive exams")
    
    result_text = "PASS ✅" if prediction == 1 else "FAIL ❌"
    
    return result_text, f"{confidence:.1f}%", f"{perf_score:.1f}", grade, risk, "\n".join(recommendations)

# Sidebar
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 20px 0;">
            <h2 style="color: #667eea;">🎓 SPPS</h2>
            <p style="color: #6c757d;">Student Performance<br>Prediction System</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Navigation
    st.markdown("### 📍 Navigation")
    page = st.radio(
        "Select Page",
        ["🏠 Dashboard", "📝 Predict Student", "📊 Visualizations", "⚠️ At-Risk Students", "📈 System Statistics"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Dataset generation button
    st.markdown("### ⚙️ System Controls")
    
    if st.button("🔄 Generate/Refresh Dataset", use_container_width=True):
        with st.spinner("Generating dataset..."):
            st.session_state.df = generate_dataset(5000)
            st.session_state.df_processed, st.session_state.X, st.session_state.y, \
            st.session_state.scaler, st.session_state.feature_columns, \
            st.session_state.label_encoders = preprocess_data(st.session_state.df)
            
            st.session_state.X_train, st.session_state.X_test, \
            st.session_state.y_train, st.session_state.y_test, _, \
            st.session_state.model_results, st.session_state.best_model, \
            st.session_state.best_model_name, _, \
            st.session_state.feature_importance = train_models(
                st.session_state.X, st.session_state.y
            )
            
            st.success("✅ Dataset generated and models trained!")
            st.rerun()
    
    if st.session_state.df is not None:
        st.markdown(f"""
            <div style="background: #e7f3ff; padding: 10px; border-radius: 8px; margin-top: 10px;">
                <p style="margin: 0; font-size: 0.9em;">📊 <strong>Dataset:</strong> {len(st.session_state.df):,} students</p>
                <p style="margin: 0; font-size: 0.9em;">🏆 <strong>Best Model:</strong> {st.session_state.best_model_name}</p>
                <p style="margin: 0; font-size: 0.9em;">🎯 <strong>Accuracy:</strong> {st.session_state.model_results[st.session_state.best_model_name]['test_accuracy']:.2%}</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; font-size: 0.8em; color: #6c757d;">
            <p>Built with ❤️ using Streamlit</p>
            <p>© 2024 SPPS</p>
        </div>
    """, unsafe_allow_html=True)

# Main content
st.markdown('<h1 class="gradient-header">🎓 Student Performance Prediction System</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #6c757d; margin-bottom: 30px;">AI-Powered Academic Performance Predictor for Educational Institutions</p>', unsafe_allow_html=True)

# Auto-generate dataset on first load
if st.session_state.df is None:
    with st.spinner("Initializing system..."):
        st.session_state.df = generate_dataset(5000)
        st.session_state.df_processed, st.session_state.X, st.session_state.y, \
        st.session_state.scaler, st.session_state.feature_columns, \
        st.session_state.label_encoders = preprocess_data(st.session_state.df)
        
        st.session_state.X_train, st.session_state.X_test, \
        st.session_state.y_train, st.session_state.y_test, _, \
        st.session_state.model_results, st.session_state.best_model, \
        st.session_state.best_model_name, _, \
        st.session_state.feature_importance = train_models(
            st.session_state.X, st.session_state.y
        )

if page == "🏠 Dashboard":
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h3 style="margin: 0;">{}</h3>
                <p style="margin: 5px 0;">Total Students</p>
            </div>
        """.format(f"{len(st.session_state.df):,}"), unsafe_allow_html=True)
    
    with col2:
        pass_count = (st.session_state.df['Final_Result'] == 'Pass').sum()
        st.markdown("""
            <div class="metric-card green">
                <h3 style="margin: 0;">{}</h3>
                <p style="margin: 5px 0;">Students Passing</p>
            </div>
        """.format(f"{pass_count:,}"), unsafe_allow_html=True)
    
    with col3:
        fail_count = (st.session_state.df['Final_Result'] == 'Fail').sum()
        st.markdown("""
            <div class="metric-card red">
                <h3 style="margin: 0;">{}</h3>
                <p style="margin: 5px 0;">Students at Risk</p>
            </div>
        """.format(f"{fail_count:,}"), unsafe_allow_html=True)
    
    with col4:
        accuracy = st.session_state.model_results[st.session_state.best_model_name]['test_accuracy']
        st.markdown("""
            <div class="metric-card orange">
                <h3 style="margin: 0;">{:.1%}</h3>
                <p style="margin: 5px 0;">Model Accuracy</p>
            </div>
        """.format(accuracy), unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Dashboard charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Grade Distribution
        grade_counts = st.session_state.df['Grade'].value_counts().sort_index()
        fig_grade = go.Figure(data=[go.Bar(
            x=grade_counts.index,
            y=grade_counts.values,
            marker_color=['#ff6b6b', '#ffa06b', '#ffd93d', '#6bcf7f', '#4ecdc4'],
            text=grade_counts.values,
            textposition='outside'
        )])
        fig_grade.update_layout(
            title="Grade Distribution",
            xaxis_title="Grade",
            yaxis_title="Number of Students",
            height=400
        )
        st.plotly_chart(fig_grade, use_container_width=True)
    
    with col2:
        # Pass/Fail Pie Chart
        pf_counts = st.session_state.df['Final_Result'].value_counts()
        fig_pie = go.Figure(data=[go.Pie(
            labels=pf_counts.index,
            values=pf_counts.values,
            marker_colors=['#38ef7d', '#f45c43'],
            hole=0.4
        )])
        fig_pie.update_layout(
            title="Pass/Fail Distribution",
            height=400
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Model Performance Comparison
    st.markdown("### 🤖 Model Performance Comparison")
    
    model_names = list(st.session_state.model_results.keys())
    accuracies = [st.session_state.model_results[name]['test_accuracy'] for name in model_names]
    f1_scores = [st.session_state.model_results[name]['f1_score'] for name in model_names]
    
    fig_models = go.Figure()
    fig_models.add_trace(go.Bar(name='Accuracy', x=model_names, y=accuracies, marker_color='#667eea'))
    fig_models.add_trace(go.Bar(name='F1-Score', x=model_names, y=f1_scores, marker_color='#764ba2'))
    fig_models.update_layout(
        title="Model Performance Metrics",
        barmode='group',
        yaxis_range=[0, 1],
        height=400
    )
    st.plotly_chart(fig_models, use_container_width=True)

elif page == "📝 Predict Student":
    st.markdown("## 📝 Predict Student Performance")
    st.markdown("Enter student details below to get a performance prediction.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📚 Academic Information")
        study_hours = st.slider("📖 Study Hours per Day", 0.0, 12.0, 6.0, 0.5)
        attendance = st.slider("📊 Attendance Percentage", 0, 100, 75, 1)
        previous_marks = st.slider("📈 Previous Year Marks", 0, 100, 65, 1)
        assignments = st.slider("📝 Assignment Score", 0, 100, 70, 1)
        internal_marks = st.slider("🏆 Internal Assessment Marks", 0, 100, 68, 1)
    
    with col2:
        st.markdown("### 👤 Personal & Social Information")
        socio_economic = st.slider("💰 Socio-Economic Score", 1, 10, 5, 1)
        family_support = st.selectbox("👨‍👩‍👧 Family Support Level", ['High', 'Medium', 'Low'])
        gender = st.selectbox("👤 Gender", ['Male', 'Female'])
        extra_curricular = st.selectbox("⚽ Extra-Curricular Activities", ['Yes', 'No'])
    
    st.markdown("---")
    
    if st.button("🔮 Predict Performance", use_container_width=True):
        with st.spinner("Analyzing student performance..."):
            result, confidence, perf_score, grade, risk, recommendations = predict_student_performance(
                study_hours, attendance, previous_marks, assignments,
                internal_marks, socio_economic, family_support, gender, extra_curricular
            )
            
            # Display results
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if "PASS" in result:
                    st.markdown(f"""
                        <div class="alert-success" style="text-align: center;">
                            <h3>{result}</h3>
                            <p>Final Result</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="alert-danger" style="text-align: center;">
                            <h3>{result}</h3>
                            <p>Final Result</p>
                        </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                    <div class="alert-info" style="text-align: center;">
                        <h3>{confidence}</h3>
                        <p>Confidence Level</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                    <div class="alert-info" style="text-align: center;">
                        <h3>{perf_score}</h3>
                        <p>Performance Score</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                    <div class="alert-warning" style="text-align: center;">
                        <h3>{grade}</h3>
                        <p>Predicted Grade</p>
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                    <div class="alert-warning" style="text-align: center;">
                        <h4>{risk}</h4>
                    </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Performance gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=float(perf_score),
                    title={'text': "Performance Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#667eea"},
                        'steps': [
                            {'range': [0, 40], 'color': "#ff6b6b"},
                            {'range': [40, 60], 'color': "#ffd93d"},
                            {'range': [60, 80], 'color': "#6bcf7f"},
                            {'range': [80, 100], 'color': "#4ecdc4"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig_gauge.update_layout(height=250)
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            st.markdown("### 💡 Recommendations & Action Plan")
            st.text_area("", recommendations, height=200, disabled=True)

elif page == "📊 Visualizations":
    st.markdown("## 📊 Interactive Data Visualization Dashboard")
    
    viz_option = st.selectbox(
        "Select Visualization",
        ["Performance Distribution", "Correlation Heatmap", "Feature Impact Analysis",
         "Categorical Analysis", "Scatter Plot Matrix", "Risk Analysis Dashboard",
         "Model Comparison", "Confusion Matrix"]
    )
    
    if viz_option == "Performance Distribution":
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Performance Score Distribution', 'Grade Distribution',
                           'Pass/Fail Distribution', 'Risk Level Distribution')
        )
        
        # Performance histogram
        fig.add_trace(
            go.Histogram(x=st.session_state.df['Performance_Score'], nbinsx=30,
                        marker_color='lightblue', opacity=0.7),
            row=1, col=1
        )
        fig.add_vline(x=50, line_dash="dash", line_color="red", row=1, col=1)
        
        # Grade distribution
        grade_counts = st.session_state.df['Grade'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=grade_counts.index, y=grade_counts.values,
                  marker_color=['#ff6b6b', '#ffa06b', '#ffd93d', '#6bcf7f', '#4ecdc4']),
            row=1, col=2
        )
        
        # Pass/Fail pie
        pf_counts = st.session_state.df['Final_Result'].value_counts()
        fig.add_trace(
            go.Pie(labels=pf_counts.index, values=pf_counts.values),
            row=2, col=1
        )
        
        # Risk level
        risk_counts = st.session_state.df['Risk_Level'].value_counts()
        fig.add_trace(
            go.Bar(x=risk_counts.index, y=risk_counts.values,
                  marker_color=['darkred', 'orange', 'yellow', 'green']),
            row=2, col=2
        )
        
        fig.update_layout(height=700, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Correlation Heatmap":
        corr_data = st.session_state.df_processed[st.session_state.feature_columns + ['Performance_Score']].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_data.values,
            x=corr_data.columns,
            y=corr_data.columns,
            colorscale='RdBu',
            zmin=-1, zmax=1,
            text=corr_data.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="Feature Correlation Matrix",
            height=600,
            width=800
        )
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Feature Impact Analysis":
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Top 10 Features', 'Study Hours Impact',
                           'Attendance Impact', 'Previous Marks Impact')
        )
        
        # Feature importance
        top_features = st.session_state.feature_importance.head(10)
        fig.add_trace(
            go.Bar(x=top_features['Importance'], y=top_features['Feature'],
                  orientation='h', marker_color='coral'),
            row=1, col=1
        )
        
        # Study hours impact
        df_temp = st.session_state.df.copy()
        df_temp['Study_Hours_Bin'] = pd.cut(df_temp['Study_Hours'], bins=5)
        study_perf = df_temp.groupby('Study_Hours_Bin')['Performance_Score'].mean()
        fig.add_trace(
            go.Scatter(x=study_perf.index.astype(str), y=study_perf.values,
                      mode='lines+markers', marker_color='blue'),
            row=1, col=2
        )
        
        # Attendance impact
        df_temp['Attendance_Bin'] = pd.cut(df_temp['Attendance'], bins=5)
        att_perf = df_temp.groupby('Attendance_Bin')['Performance_Score'].mean()
        fig.add_trace(
            go.Scatter(x=att_perf.index.astype(str), y=att_perf.values,
                      mode='lines+markers', marker_color='green'),
            row=2, col=1
        )
        
        # Previous marks impact
        df_temp['Prev_Bin'] = pd.cut(df_temp['Previous_Marks'], bins=5)
        prev_perf = df_temp.groupby('Prev_Bin')['Performance_Score'].mean()
        fig.add_trace(
            go.Scatter(x=prev_perf.index.astype(str), y=prev_perf.values,
                      mode='lines+markers', marker_color='purple'),
            row=2, col=2
        )
        
        fig.update_layout(height=700, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Categorical Analysis":
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Family Support Impact', 'Gender Comparison',
                           'Extra-Curricular Impact', 'Risk by Category')
        )
        
        # Family support
        family_perf = st.session_state.df.groupby('Family_Support')['Performance_Score'].mean()
        fig.add_trace(
            go.Bar(x=family_perf.index, y=family_perf.values,
                  marker_color=['#4ecdc4', '#ffd93d', '#ff6b6b']),
            row=1, col=1
        )
        
        # Gender
        gender_perf = st.session_state.df.groupby('Gender')['Performance_Score'].mean()
        fig.add_trace(
            go.Bar(x=gender_perf.index, y=gender_perf.values,
                  marker_color=['lightblue', 'pink']),
            row=1, col=2
        )
        
        # Extra-curricular
        extra_perf = st.session_state.df.groupby('Extra_Curricular')['Performance_Score'].mean()
        fig.add_trace(
            go.Bar(x=extra_perf.index, y=extra_perf.values,
                  marker_color=['lightgreen', 'lightcoral']),
            row=2, col=1
        )
        
        # Risk distribution
        risk_counts = st.session_state.df['Risk_Level'].value_counts()
        fig.add_trace(
            go.Bar(x=risk_counts.index, y=risk_counts.values,
                  marker_color=['darkred', 'orange', 'yellow', 'green']),
            row=2, col=2
        )
        
        fig.update_layout(height=700, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Scatter Plot Matrix":
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Study Hours vs Performance', 'Attendance vs Performance',
                           'Previous Marks vs Performance', 'Assignments vs Performance')
        )
        
        # Study Hours vs Performance
        fig.add_trace(
            go.Scatter(x=st.session_state.df['Study_Hours'],
                      y=st.session_state.df['Performance_Score'],
                      mode='markers',
                      marker=dict(color=st.session_state.df_processed['Final_Result_Encoded'],
                                 colorscale='RdYlGn', showscale=False)),
            row=1, col=1
        )
        fig.add_hline(y=50, line_dash="dash", line_color="red", row=1, col=1)
        
        # Attendance vs Performance
        fig.add_trace(
            go.Scatter(x=st.session_state.df['Attendance'],
                      y=st.session_state.df['Performance_Score'],
                      mode='markers',
                      marker=dict(color=st.session_state.df_processed['Final_Result_Encoded'],
                                 colorscale='RdYlGn', showscale=False)),
            row=1, col=2
        )
        fig.add_hline(y=50, line_dash="dash", line_color="red", row=1, col=2)
        
        # Previous Marks vs Performance
        fig.add_trace(
            go.Scatter(x=st.session_state.df['Previous_Marks'],
                      y=st.session_state.df['Performance_Score'],
                      mode='markers',
                      marker=dict(color=st.session_state.df_processed['Final_Result_Encoded'],
                                 colorscale='RdYlGn', showscale=False)),
            row=2, col=1
        )
        fig.add_hline(y=50, line_dash="dash", line_color="red", row=2, col=1)
        
        # Assignments vs Performance
        fig.add_trace(
            go.Scatter(x=st.session_state.df['Assignments'],
                      y=st.session_state.df['Performance_Score'],
                      mode='markers',
                      marker=dict(color=st.session_state.df_processed['Final_Result_Encoded'],
                                 colorscale='RdYlGn', showscale=True,
                                 colorbar=dict(title="Result"))),
            row=2, col=2
        )
        fig.add_hline(y=50, line_dash="dash", line_color="red", row=2, col=2)
        
        fig.update_layout(height=700, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Risk Analysis Dashboard":
        y_pred = st.session_state.best_model.predict(st.session_state.X)
        df_temp = st.session_state.df.copy()
        df_temp['Prediction'] = y_pred
        at_risk = df_temp[df_temp['Prediction'] == 0]
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Risk Score Distribution', 'At-Risk Students by Gender',
                           'Average Metrics Comparison', 'Warning Indicators')
        )
        
        if len(at_risk) > 0:
            # Risk score distribution
            fig.add_trace(
                go.Histogram(x=at_risk['Performance_Score'], nbinsx=20,
                            marker_color='red', opacity=0.7),
                row=1, col=1
            )
            
            # At-risk by gender
            risk_by_gender = at_risk['Gender'].value_counts()
            fig.add_trace(
                go.Bar(x=risk_by_gender.index, y=risk_by_gender.values,
                      marker_color=['lightblue', 'pink']),
                row=1, col=2
            )
            
            # Average metrics comparison
            metrics = ['Study_Hours', 'Attendance', 'Previous_Marks']
            at_risk_means = [at_risk[m].mean() for m in metrics]
            pass_means = [df_temp[df_temp['Prediction'] == 1][m].mean() for m in metrics]
            
            fig.add_trace(
                go.Bar(x=metrics, y=at_risk_means, name='At-Risk', marker_color='red'),
                row=2, col=1
            )
            fig.add_trace(
                go.Bar(x=metrics, y=pass_means, name='Passing', marker_color='green'),
                row=2, col=1
            )
            
            # Warning indicators
            warnings_data = {
                'Low Study Hours': (at_risk['Study_Hours'] < 5).sum(),
                'Low Attendance': (at_risk['Attendance'] < 75).sum(),
                'Low Previous Marks': (at_risk['Previous_Marks'] < 50).sum()
            }
            
            fig.add_trace(
                go.Bar(x=list(warnings_data.keys()), y=list(warnings_data.values()),
                      marker_color='orange'),
                row=2, col=2
            )
        
        fig.update_layout(height=700, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Model Comparison":
        model_names = list(st.session_state.model_results.keys())
        accuracies = [st.session_state.model_results[name]['test_accuracy'] for name in model_names]
        f1_scores = [st.session_state.model_results[name]['f1_score'] for name in model_names]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Accuracy', x=model_names, y=accuracies, marker_color='skyblue'))
        fig.add_trace(go.Bar(name='F1-Score', x=model_names, y=f1_scores, marker_color='lightcoral'))
        fig.update_layout(
            title="Model Performance Comparison",
            barmode='group',
            yaxis_range=[0, 1],
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Confusion Matrix":
        y_pred = st.session_state.model_results[st.session_state.best_model_name]['predictions']
        cm = confusion_matrix(st.session_state.y_test, y_pred)
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Fail', 'Pass'],
            y=['Fail', 'Pass'],
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 16},
            colorscale='Blues',
            showscale=True
        ))
        
        fig.update_layout(
            title=f"Confusion Matrix - {st.session_state.best_model_name}",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

elif page == "⚠️ At-Risk Students":
    st.markdown("## ⚠️ At-Risk Students - Early Warning System")
    st.markdown("Identify students who need immediate intervention")
    
    if st.button("🚨 Identify At-Risk Students", use_container_width=True):
        y_pred = st.session_state.best_model.predict(st.session_state.X)
        df_temp = st.session_state.df.copy()
        df_temp['Prediction'] = y_pred
        at_risk = df_temp[df_temp['Prediction'] == 0].sort_values('Performance_Score', ascending=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card red">
                    <h3>{len(at_risk)}</h3>
                    <p>At-Risk Students</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_risk_score = at_risk['Performance_Score'].mean()
            st.markdown(f"""
                <div class="metric-card orange">
                    <h3>{avg_risk_score:.1f}</h3>
                    <p>Average Risk Score</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            high_risk = len(at_risk[at_risk['Performance_Score'] < 40])
            st.markdown(f"""
                <div class="metric-card red">
                    <h3>{high_risk}</h3>
                    <p>High Risk Students</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Display at-risk students table
        display_cols = ['Student_ID', 'Study_Hours', 'Attendance', 'Previous_Marks',
                       'Assignments', 'Internal_Marks', 'Performance_Score', 'Risk_Level']
        st.dataframe(
            at_risk[display_cols].head(20).style.background_gradient(subset=['Performance_Score'], cmap='Reds'),
            use_container_width=True,
            height=400
        )
        
        st.markdown("""
        ### 📋 Intervention Strategies for At-Risk Students:
        - 🔴 Schedule immediate parent-teacher meetings
        - 📚 Provide additional tutoring support
        - 📝 Create personalized study plans
        - 📊 Monitor progress weekly
        - 💬 Offer counseling if needed
        """)

elif page == "📈 System Statistics":
    st.markdown("## 📈 System Performance Metrics")
    
    y_pred = st.session_state.best_model.predict(st.session_state.X)
    total = len(st.session_state.df)
    passing = (y_pred == 1).sum()
    failing = (y_pred == 0).sum()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <h3>{total:,}</h3>
                <p>Total Students</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="metric-card green">
                <h3>{passing:,}</h3>
                <p>Predicted Pass</p>
                <small>({passing/total*100:.1f}%)</small>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
            <div class="metric-card red">
                <h3>{failing:,}</h3>
                <p>Predicted Fail</p>
                <small>({failing/total*100:.1f}%)</small>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
            <div class="metric-card orange">
                <h3>{st.session_state.best_model_name}</h3>
                <p>Best Model</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Model performance details
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🤖 Model Performance Details")
        model_stats = st.session_state.model_results[st.session_state.best_model_name]
        
        stats_data = {
            "Metric": ["Test Accuracy", "Precision", "Recall", "F1-Score", "Cross-Validation Score"],
            "Value": [
                f"{model_stats['test_accuracy']:.2%}",
                f"{model_stats['precision']:.3f}",
                f"{model_stats['recall']:.3f}",
                f"{model_stats['f1_score']:.3f}",
                f"{model_stats['cv_mean']:.2%} ±{model_stats['cv_std']:.2%}"
            ]
        }
        st.table(pd.DataFrame(stats_data))
    
    with col2:
        st.markdown("### 📊 Top 5 Important Features")
        top5 = st.session_state.feature_importance.head(5)
        
        fig = go.Figure(data=[go.Bar(
            x=top5['Importance'],
            y=top5['Feature'],
            orientation='h',
            marker_color=['#667eea', '#764ba2', '#f2994a', '#f2c94c', '#11998e'],
            text=top5['Importance'].round(4),
            textposition='outside'
        )])
        fig.update_layout(height=300, xaxis_title="Importance Score")
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance plot
    st.markdown("### 📊 Feature Importance Analysis")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#4ecdc4', '#ffd93d', '#ff6b6b', '#95e77e', '#9b59b6', '#e74c3c', '#3498db', '#e67e22', '#2ecc71', '#f39c12']
    ax.barh(st.session_state.feature_importance['Feature'][:10],
            st.session_state.feature_importance['Importance'][:10],
            color=colors, edgecolor='black')
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Top 10 Feature Importance Analysis', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #6c757d; padding: 20px;">
        <p>Built with ❤️ using Streamlit | Student Performance Prediction System © 2024</p>
    </div>
""", unsafe_allow_html=True)
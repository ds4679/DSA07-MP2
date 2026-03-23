import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# =========================
# 🎨 PAGE CONFIG
# =========================
st.set_page_config(page_title="Loan AI System", layout="wide")

# =========================
# 🎨 CUSTOM CSS
# =========================
st.markdown("""
<style>
body {background-color: #0E1117;}
h1, h2, h3 {color: #00FFAA;}
.stButton>button {
    background-color: #00FFAA;
    color: black;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# CUSTOM Dense
# =========================
class CustomDense(Dense):
    def __init__(self, quantization_config=None, **kwargs):
        super().__init__(**kwargs)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return pd.read_csv('clean_loan_dataset.csv')

df = load_data()

# =========================
# FEATURES
# =========================
categorical_cols = ['Gender', 'Married', 'EmploymentStatus', 'Education', 'HasMortgage', 'LoanPurpose', 'HasCoSigner']
numerical_cols = ['Income', 'LoanAmount', 'CreditScore', 'Age', 'LoanTerm', 'NumCreditLines', 'MonthsEmployed', 'InterestRate', 'DTI']
features = categorical_cols + numerical_cols

# =========================
# LOAD MODELS
# =========================
def load_models():
    # Only PSO model is used for predictions as requested
    model2 = load_model('lstm_pso_loan_model.h5', compile=False, custom_objects={'Dense': CustomDense})
    return model2

model2 = load_models()

# =========================
# ENCODER + SCALER
# =========================
@st.cache_resource
def get_encoders_scaler():
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        le.fit(df[col])
        le_dict[col] = le
    
    scaler = StandardScaler()
    scaler.fit(df[numerical_cols])
    return le_dict, scaler

le_dict, scaler = get_encoders_scaler()

# =========================
# PREPROCESS
# =========================
def preprocess_input(input_dict):
    processed = {}
    for col in categorical_cols:
        processed[col] = le_dict[col].transform([input_dict[col]])[0]
    for col in numerical_cols:
        idx = numerical_cols.index(col)
        processed[col] = (input_dict[col] - scaler.mean_[idx]) / scaler.scale_[idx]
    
    return np.array([list(processed.values())]).reshape(1,1,-1).astype(np.float32)

# =========================
# GAUGE CHART
# =========================
def gauge(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob*100,
        title={'text': "Default Risk %"},
        gauge={'axis': {'range': [0,100]}}
    ))
    return fig

# =========================
# AI EXPLANATION
# =========================
def get_explanation(data, prob):
    risk_level = "LOW" if prob < 0.4 else "MEDIUM" if prob < 0.7 else "HIGH"
    emoji = "🟢" if risk_level == "LOW" else "🟡" if risk_level == "MEDIUM" else "🔴"
    
    explanation = f"{emoji} **{risk_level} RISK** of loan default ({prob:.1%})\n\n"
    explanation += "The AI analysis considers your financial profile:\n\n"
    
    factors = []
    if data['CreditScore'] < 600:
        factors.append(f"- Your credit score of {data['CreditScore']} is below 600, which significantly increases default risk.")
    elif data['CreditScore'] > 700:
        factors.append(f"- Your strong credit score of {data['CreditScore']} helps reduce risk.")
    
    if data['DTI'] > 0.5:
        factors.append(f"- Your debt-to-income ratio of {data['DTI']:.1%} is high, indicating potential financial strain.")
    else:
        factors.append(f"- Your manageable debt-to-income ratio of {data['DTI']:.1%} is positive.")
    
    if data['Income'] < 40000:
        factors.append(f"- Your annual income of ${data['Income']:,} may limit repayment capacity.")
    
    if data['EmploymentStatus'] == 'Unemployed':
        factors.append("- Current unemployment status increases uncertainty.")
    elif data['MonthsEmployed'] > 24:
        factors.append(f"- Your {data['MonthsEmployed']} months of employment provides stability.")
    
    if data['HasCoSigner'] == 'Yes':
        factors.append("- Having a co-signer provides additional security.")
    
    if data['InterestRate'] > 15:
        factors.append(f"- The high interest rate of {data['InterestRate']:.1f}% increases financial burden.")
    
    explanation += "\n".join(factors)
    explanation += f"\n\n**Recommendation:** {'Consider improving credit score or reducing debt.' if risk_level == 'HIGH' else 'Your profile looks solid.' if risk_level == 'LOW' else 'Monitor your finances closely.'}"
    
    return explanation

# =========================
# SIDEBAR
# =========================
st.sidebar.title("🚀 Navigation")
page = st.sidebar.radio("", ["Prediction", "Model Comparison"])

st.title("🏦 Loan Default AI System")

# =========================
# 🔮 PREDICTION PAGE
# =========================
if page == "Prediction":

    st.subheader("Enter Loan Details")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        income = st.number_input("Income", 20000,150000,50000)
        loan_amount = st.number_input("Loan Amount", 5000,50000,15000)
        credit_score = st.slider("Credit Score",300,850,650)
        age = st.slider("Age",18,60,30)

    with col2:
        employment = st.selectbox("Employment", ["Full-time","Part-time","Unemployed"])
        education = st.selectbox("Education", ["Bachelor","Master","PhD"])
        months_emp = st.slider("Months Employed",0,120,24)
        interest = st.slider("Interest Rate",5.0,25.0,10.0)
        dti = st.slider("DTI",0.1,0.8,0.3)
        cosigner = st.selectbox("Co-Signer", ["Yes","No"])

    if st.button("🚀 Predict"):

        input_dict = {
            'Gender': gender,
            'Married': married,
            'EmploymentStatus': employment,
            'Education': education,
            'HasMortgage': "No",
            'LoanPurpose': "Home",
            'HasCoSigner': cosigner,
            'Income': income,
            'LoanAmount': loan_amount,
            'CreditScore': credit_score,
            'Age': age,
            'LoanTerm': 36,
            'NumCreditLines': 2,
            'MonthsEmployed': months_emp,
            'InterestRate': interest,
            'DTI': dti,
        }

        input_arr = preprocess_input(input_dict)

        prob = model2.predict(input_arr)[0][0]

        st.subheader("📊 Results")
        st.write("### LSTM + PSO (PSO-only prediction)")
        st.plotly_chart(gauge(prob))

        st.success(f"Default Probability (PSO): {prob:.2f}")
        st.info(get_explanation(input_dict, prob))

# =========================
# 📊 COMPARISON PAGE
# =========================
# =========================
# 📊 ADVANCED COMPARISON PAGE
# =========================
else:

    st.subheader("📊 Advanced Model Comparison Dashboard")

    st.markdown("### 🖼️ Predicted Model Visual Comparisons")
    st.write("Showcase prediction visuals for each model, with context and evaluation snapshots.")

    comparison_images = [
        ("models/b.png", "General LSTM Predictions", "General LSTM model prediction plot"),
        ("models/c.png", "LSTM + PSO Predictions", "LSTM model tuned with PSO prediction chart"),
        ("models/d.png", "Combined Results Overview", "Comparison snapshot of model outputs"),
    ]

    cols_img = st.columns(3)
    for idx, (img_path, title, caption) in enumerate(comparison_images):
        with cols_img[idx]:
            st.header(title)
            st.image(img_path, caption=caption, width=350)

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
    import plotly.express as px

    # Prepare full dataset
    X = []
    y = []

    for _, row in df.iterrows():
        processed = {}
        for col in categorical_cols:
            processed[col] = le_dict[col].transform([row[col]])[0]
        for col in numerical_cols:
            processed[col] = (row[col] - scaler.mean_[numerical_cols.index(col)]) / scaler.scale_[numerical_cols.index(col)]
        
        X.append(list(processed.values()))
        y.append(row['Default'])

    X = np.array(X).reshape(len(X),1,len(features)).astype(np.float32)
    y = np.array(y)

    # Predictions (PSO-only)
    pred_prob = model2.predict(X)
    pred = (pred_prob > 0.5).astype(int)

    # Metrics
    def get_metrics(y, pred):
        return (
            accuracy_score(y, pred),
            precision_score(y, pred),
            recall_score(y, pred),
            f1_score(y, pred)
        )

    m2 = get_metrics(y, pred)

    # =========================
    # 🎯 METRIC CARD (PSO only)
    # =========================
    # st.markdown("### 🔹 LSTM + PSO Model Metrics (PSO-only)")
    # st.metric("Accuracy", f"{m2[0]:.3f}")
    # st.metric("Precision", f"{m2[1]:.3f}")
    # st.metric("Recall", f"{m2[2]:.3f}")
    # st.metric("F1 Score", f"{m2[3]:.3f}")

    # =========================
    # 📊 BAR CHART COMPARISON
    # =========================
    # st.subheader("📊 Metrics Comparison (PSO-only)")

    # metrics_names = ["Accuracy","Precision","Recall","F1"]
    # fig = go.Figure()

    # fig.add_trace(go.Bar(name='LSTM+PSO', x=metrics_names, y=m2, marker_color='mediumseagreen'))

    # fig.update_layout(barmode='group')

    # st.plotly_chart(fig)

    # =========================
    # 🔥 CONFUSION MATRIX
    # =========================
    # st.subheader("🔥 Confusion Matrix (PSO-only)")

    # cm2 = confusion_matrix(y, pred)
    # st.plotly_chart(px.imshow(cm2, text_auto=True, color_continuous_scale='Blues'))

    # =========================
    # 📈 ROC CURVE
    # =========================
    # st.subheader("📈 ROC Curve (PSO-only)")

    # fpr2, tpr2, _ = roc_curve(y, pred_prob)
    # auc2 = auc(fpr2, tpr2)

    # fig = go.Figure()
    # fig.add_trace(go.Scatter(x=fpr2, y=tpr2, name=f"LSTM+PSO (AUC={auc2:.2f})", line=dict(color='green')))

    # fig.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
    # fig.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR")

    # st.plotly_chart(fig)

    # fig.add_shape(type='line', line=dict(dash='dash'),
    #               x0=0, x1=1, y0=0, y1=1)

    # fig.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR")

    # st.plotly_chart(fig)           
     
      
       
        
         
         
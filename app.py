import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud

# --- Page Configuration ---
st.set_page_config(page_title="SpamShield AI", page_icon="🛡️", layout="wide")

# --- Custom CSS for Styling ---
st.markdown("""
<style>
    .main-title {
        font-size: 3rem;
        font-weight: bold;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 30px;
    }
    .stButton>button {
        background-color: #1E3A8A;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #1D4ED8;
    }
    .metric-card {
        background-color: #F3F4F6;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1E3A8A;
    }
    .metric-label {
        font-size: 1rem;
        color: #6B7280;
    }
    /* Dark mode adjustments */
    @media (prefers-color-scheme: dark) {
        .main-title { color: #60A5FA; }
        .sub-title { color: #9CA3AF; }
        .metric-card { background-color: #1F2937; }
        .metric-value { color: #60A5FA; }
        .metric-label { color: #D1D5DB; }
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown('<div class="main-title">🛡️ SpamShield AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Intelligent Email Spam Detection System</div>', unsafe_allow_html=True)

# --- Load Models ---
@st.cache_resource
def load_models():
    if os.path.exists('best_model.pkl') and os.path.exists('tfidf_vectorizer.pkl'):
        model = joblib.load('best_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    return None, None

model, vectorizer = load_models()

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
menu = ["Dashboard Home", "Dataset Overview", "Data Visualization", "Model Results", "Prediction Testing"]
choice = st.sidebar.radio("Go to", menu)

# --- Helper to Load Data ---
@st.cache_data
def load_data(file=None):
    if file is not None:
        try:
            df = pd.read_csv(file)
            if 'label' not in df.columns or 'message' not in df.columns:
                st.error("Uploaded CSV must have 'label' and 'message' columns.")
                return None
            return df
        except Exception as e:
            st.error(f"Error loading file: {e}")
            return None
    elif os.path.exists('SMSSpamCollection'):
        df = pd.read_csv('SMSSpamCollection', sep='\t', names=['label', 'message'])
        df['length'] = df['message'].apply(len)
        df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
        return df
    return None

df = load_data()

# --- Page: Dashboard Home ---
if choice == "Dashboard Home":
    st.write("### Welcome to SpamShield AI")
    st.write("""
    This project is a complete end-to-end Machine Learning solution designed to classify messages or emails as **Spam** or **Not Spam (Ham)**.
    
    **Features:**
    - 📊 **Dataset Overview:** View and clean the input dataset.
    - 📈 **Data Visualization:** Explore the distribution of spam/ham and analyze word frequencies.
    - ⚙️ **Model Results:** View evaluation metrics (Accuracy, Precision, Recall) of the trained model.
    - 🔍 **Prediction Testing:** Input custom text to instantly classify it using the AI model.
    
    Use the sidebar to navigate through the different sections.
    """)
    if model is None:
        st.warning("⚠️ **Note:** Models are not trained yet! Please run the Jupyter notebook `spamshield_analysis.ipynb` to generate `best_model.pkl` and `tfidf_vectorizer.pkl`.")

# --- Page: Dataset Overview ---
elif choice == "Dataset Overview":
    st.header("Dataset Overview")
    
    st.write("Upload a custom dataset (CSV with 'label' and 'message' columns) or use the default SMS Spam Collection.")
    uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
    
    if uploaded_file is not None:
        df = load_data(uploaded_file)
        
    if df is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Messages", len(df))
        with col2:
            st.metric("Spam Messages", len(df[df['label'] == 'spam']))
            
        st.subheader("Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.subheader("Class Summary")
        summary = df['label'].value_counts().reset_index()
        summary.columns = ['Label', 'Count']
        st.dataframe(summary, use_container_width=True)
    else:
        st.warning("Dataset not found. Please upload a dataset.")

# --- Page: Data Visualization ---
elif choice == "Data Visualization":
    st.header("Data Visualization")
    
    if df is not None:
        st.subheader("1. Spam vs Ham Distribution")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x='label', palette='viridis', ax=ax1)
        ax1.set_title('Distribution of Spam vs Ham')
        st.pyplot(fig1)
        
        st.subheader("2. Message Length Distribution")
        if 'length' not in df.columns:
            df['length'] = df['message'].apply(len)
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        sns.histplot(data=df, x='length', hue='label', bins=50, kde=True, palette='viridis', ax=ax2)
        ax2.set_title('Message Length by Class')
        st.pyplot(fig2)
        
        st.subheader("3. Word Cloud for Spam Messages")
        spam_words = ' '.join(list(df[df['label'] == 'spam']['message']))
        spam_wc = WordCloud(width=600, height=400, background_color='black', max_words=100).generate(spam_words)
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        ax3.imshow(spam_wc, interpolation='bilinear')
        ax3.axis('off')
        st.pyplot(fig3)
        
    else:
        st.warning("No dataset loaded.")

# --- Page: Model Results ---
elif choice == "Model Results":
    st.header("Model Evaluation Results")
    
    if model is not None and df is not None:
        st.write("These metrics are based on the pre-trained Naive Bayes model.")
        
        # We need to compute metrics on the test set. 
        # For demonstration on the dashboard, we'll re-split using the same seed.
        X = df['message']
        y = df['label_num']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        X_test_tfidf = vectorizer.transform(X_test)
        y_pred = model.predict(X_test_tfidf)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        
        # Metric Cards
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value">{acc*100:.2f}%</div>
            </div>
            ''', unsafe_allow_html=True)
        with col2:
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-label">Precision</div>
                <div class="metric-value">{prec*100:.2f}%</div>
            </div>
            ''', unsafe_allow_html=True)
        with col3:
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-label">Recall</div>
                <div class="metric-value">{rec*100:.2f}%</div>
            </div>
            ''', unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        st.pyplot(fig)
        
    else:
        st.warning("Models or data not found. Ensure `best_model.pkl` is generated and dataset is available.")

# --- Page: Prediction Testing ---
elif choice == "Prediction Testing":
    st.header("Test Custom Messages")
    
    st.write("Enter a custom email or SMS message to see if the model flags it as Spam.")
    
    user_input = st.text_area("Message Content:", placeholder="Type your message here...", height=150)
    
    if st.button("Predict 🚀"):
        if model is None or vectorizer is None:
            st.error("Model is not loaded. Train the model first.")
        elif len(user_input.strip()) == 0:
            st.warning("Please enter some text to predict.")
        else:
            with st.spinner('Analyzing...'):
                input_tfidf = vectorizer.transform([user_input])
                prediction = model.predict(input_tfidf)[0]
                
                if prediction == 1:
                    st.error("🚨 **ALERT:** This message is classified as **SPAM**!")
                else:
                    st.success("✅ **SAFE:** This message is classified as **NOT SPAM (Ham)**.")

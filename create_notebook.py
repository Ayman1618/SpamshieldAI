import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title and Description
cells.append(nbf.v4.new_markdown_cell("""# SpamShield AI - Email Spam Detection System
This notebook covers the Data Science pipeline for the SpamShield AI project.
1. **Data Loading and Cleaning**
2. **Exploratory Data Analysis (EDA)**
3. **Feature Extraction (TF-IDF)**
4. **Model Training & Comparison** (Naive Bayes, Logistic Regression, Random Forest)
5. **Evaluation Metrics** (Accuracy, Precision, Recall, Confusion Matrix)
6. **Export Models** for the Streamlit Dashboard
"""))

# Imports
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
"""))

# Data Loading
cells.append(nbf.v4.new_markdown_cell("""## 1. Data Loading and Cleaning
We load the SMS Spam Collection Dataset. It contains text messages labeled as 'spam' or 'ham'."""))

cells.append(nbf.v4.new_code_cell("""# Load the dataset
# The dataset is tab-separated with no headers
df = pd.read_csv('SMSSpamCollection', sep='\\t', names=['label', 'message'])
df.head()
"""))

# Cleaning
cells.append(nbf.v4.new_code_cell("""# Check for missing values
print("Missing values:\\n", df.isnull().sum())

# Basic cleaning
df['message'] = df['message'].str.lower()
df['length'] = df['message'].apply(len)
df.head()
"""))

# EDA
cells.append(nbf.v4.new_markdown_cell("""## 2. Exploratory Data Analysis (EDA)"""))

cells.append(nbf.v4.new_code_cell("""# Distribution of Spam vs Ham
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='label', palette='viridis')
plt.title('Spam vs Ham Distribution')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Length of messages distribution
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='length', hue='label', bins=50, kde=True, palette='viridis')
plt.title('Message Length Distribution by Class')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Convert label to numerical for correlation if needed (0 for ham, 1 for spam)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
plt.figure(figsize=(5, 4))
sns.heatmap(df[['label_num', 'length']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
"""))

# Feature Extraction
cells.append(nbf.v4.new_markdown_cell("""## 3. Feature Extraction (TF-IDF)
We convert text messages into numerical features using Term Frequency-Inverse Document Frequency (TF-IDF)."""))

cells.append(nbf.v4.new_code_cell("""# Split the data
X = df['message']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training set size:", len(X_train))
print("Testing set size:", len(X_test))

# Initialize TF-IDF Vectorizer
# Removing english stop words and limiting max features
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)

# Fit and transform
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
"""))

# Modeling
cells.append(nbf.v4.new_markdown_cell("""## 4. Model Training & Comparison"""))

cells.append(nbf.v4.new_code_cell("""# Initialize Models
models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

# Dictionary to store results
results = {'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': []}

# Train and Evaluate Models
for name, model in models.items():
    # Train
    model.fit(X_train_tfidf, y_train)
    # Predict
    y_pred = model.predict(X_test_tfidf)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    
    results['Model'].append(name)
    results['Accuracy'].append(acc)
    results['Precision'].append(prec)
    results['Recall'].append(rec)
    
    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f}")
    print(confusion_matrix(y_test, y_pred))
    print("\\n")
"""))

cells.append(nbf.v4.new_code_cell("""# Results DataFrame
results_df = pd.DataFrame(results)
print(results_df)

# Visualize Model Comparison
results_melted = results_df.melt(id_vars='Model', var_name='Metric', value_name='Score')

plt.figure(figsize=(10, 6))
sns.barplot(data=results_melted, x='Model', y='Score', hue='Metric', palette='viridis')
plt.title('Model Comparison: Accuracy, Precision, Recall')
plt.ylim(0.8, 1.0)
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Exporting the Best Model
Naive Bayes generally performs very well with TF-IDF for spam classification, often achieving high precision (we don't want legitimate emails classified as spam). Let's save the Naive Bayes model and the TF-IDF vectorizer."""))

cells.append(nbf.v4.new_code_cell("""# Save the vectorizer and the Naive Bayes model
best_model = models['Naive Bayes']

joblib.dump(best_model, 'best_model.pkl')
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')

print("Model and vectorizer saved successfully!")
"""))

nb['cells'] = cells

with open('spamshield_analysis.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook generated successfully.")

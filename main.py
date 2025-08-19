# ===============================
# Fake Job Postings Detection (VS Code Version)
# ===============================

# Step 1: Import Libraries
import os
import re
import pickle
import nltk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

import nltk
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")


# Download tokenizer data (only needed first time)
nltk.download("punkt", quiet=True)

# ===============================
# Step 2: Load Dataset
# ===============================
file_path = r"fake_job_postings.csv"   # update with full path if needed
df = pd.read_csv(file_path, encoding="ISO-8859-1")

print("✅ Dataset loaded successfully. Shape:", df.shape)
print(df.head())

# ===============================
# Step 3: Preprocess Text
# ===============================
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)  # keep only letters
    return text

df["clean_text"] = df["description"].apply(preprocess_text)

# Features & Target
X = df["clean_text"]
y = df["fraudulent"]

# ===============================
# Step 4: Train-Test Split
# ===============================
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in sss.split(X, y):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

# ===============================
# Step 5: TF-IDF Vectorization
# ===============================
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ===============================
# Step 6: Train Models
# ===============================
# Logistic Regression
log_reg = LogisticRegression(max_iter=500, class_weight="balanced")
log_reg.fit(X_train_vec, y_train)
y_pred_lr = log_reg.predict(X_test_vec)
print("\n--- Logistic Regression ---")
print(classification_report(y_test, y_pred_lr))

# SVM
svm = SVC(kernel="linear", C=1, class_weight="balanced", probability=True)
svm.fit(X_train_vec, y_train)
y_pred_svm = svm.predict(X_test_vec)
print("\n--- SVM ---")
print(classification_report(y_test, y_pred_svm))

# XGBoost
xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=(y_train.value_counts()[0] / y_train.value_counts()[1])
)
xgb.fit(X_train_vec, y_train)
y_pred_xgb = xgb.predict(X_test_vec)
print("\n--- XGBoost ---")
print(classification_report(y_test, y_pred_xgb))

# ===============================
# Step 7: Save Best Model & Vectorizer 🔑
# ===============================
# (Pick Logistic Regression here, but you can choose SVM/XGB if better)
best_model = log_reg  

os.makedirs("models", exist_ok=True)

with open("./models/model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("./models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model & Vectorizer saved to ./models/")

# ===============================
# Step 8: Evaluation (Plots)
# ===============================
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

plot_confusion_matrix(y_test, y_pred_lr, "Logistic Regression")
plot_confusion_matrix(y_test, y_pred_svm, "SVM")
plot_confusion_matrix(y_test, y_pred_xgb, "XGBoost")

# ROC Curve
models = {
    "Logistic Regression": log_reg,
    "SVM": svm,
    "XGBoost": xgb
}

plt.figure(figsize=(7, 6))
for name, model in models.items():
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_test_vec)[:, 1]
    else:
        y_scores = model.decision_function(X_test_vec)

    fpr, tpr, _ = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.show()

import os
import random
import pickle
import pandas as pd
from flask import Flask, render_template, request
from lime.lime_text import LimeTextExplainer

# ===============================
# Paths
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "template")   # ✅ fixed folder name
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Initialize Flask with correct template folder
app = Flask(__name__, template_folder=TEMPLATE_DIR)

# ✅ make sure file names match what was saved in training
MODEL_PATH = os.path.join(MODEL_DIR, "fake_job_model.pkl")
VEC_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
XTEST_PATH = os.path.join(MODEL_DIR, "X_test.pkl")
YTEST_PATH = os.path.join(MODEL_DIR, "y_test.pkl")
CSV_PATH = os.path.join(BASE_DIR, "fake_job_postings.csv")

# ===============================
# Validate template
# ===============================
index_path = os.path.join(TEMPLATE_DIR, "index.html")
if not os.path.exists(index_path):
    raise FileNotFoundError(f"❌ index.html not found at: {index_path}")

# ===============================
# Load Model + Data
# ===============================
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(VEC_PATH, "rb") as f:
    vectorizer = pickle.load(f)

with open(XTEST_PATH, "rb") as f:
    X_test = pickle.load(f)
with open(YTEST_PATH, "rb") as f:
    y_test = pickle.load(f)

df = pd.read_csv(CSV_PATH, encoding="ISO-8859-1")

# LIME Explainer
explainer = LimeTextExplainer(class_names=["Real", "Fake"])

# ===============================
# Routes
# ===============================
@app.route("/", methods=["GET", "POST"])
def index():
    prediction, explanation, job_text = None, None, ""

    if request.method == "POST":
        if "job_text" in request.form and request.form["job_text"].strip() != "":
            job_text = request.form["job_text"]

        elif "row_index" in request.form and request.form["row_index"].isdigit():
            try:
                row_idx = int(request.form["row_index"])
                job_text = str(df.iloc[row_idx]["description"])
            except Exception as e:
                job_text = ""
                print("CSV row error:", e)

        if job_text != "":
            vec = vectorizer.transform([job_text])
            pred = model.predict(vec)[0]
            prediction = "🚨 Fake Posting" if pred == 1 else "✅ Real Posting"

            # wrapper for LIME
            def predict_proba_wrapper(texts):
                vecs = vectorizer.transform(texts)
                return model.predict_proba(vecs)

            exp = explainer.explain_instance(
                job_text,
                predict_proba_wrapper,
                num_features=10,
                labels=[1]
            )
            explanation = exp.as_list()

    return render_template(
        "index.html",
        prediction=prediction,
        explanation=explanation,
        job_text=job_text,
        csv_jobs=df["description"].head(20).to_dict()
    )

@app.route("/sample")
def sample():
    random_job = df.sample(1).iloc[0]
    job_text = str(random_job["description"])

    vec = vectorizer.transform([job_text])
    pred = model.predict(vec)[0]
    prediction = "🚨 Fake Posting" if pred == 1 else "✅ Real Posting"

    def predict_proba_wrapper(texts):
        vecs = vectorizer.transform(texts)
        return model.predict_proba(vecs)

    exp = explainer.explain_instance(
        job_text,
        predict_proba_wrapper,
        num_features=10,
        labels=[1]
    )
    explanation = exp.as_list()

    return render_template("index.html",
                           prediction=prediction,
                           explanation=explanation,
                           job_text=job_text,
                           csv_jobs=df["description"].head(20).to_dict())

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

@app.route("/evaluate")
def evaluate():
    # ✅ Use already loaded test data from pickle
    y_pred = model.predict(X_test)

    # Metrics
    metrics = {
        "Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "Precision": round(precision_score(y_test, y_pred), 3),
        "Recall": round(recall_score(y_test, y_pred), 3),
        "F1-score": round(f1_score(y_test, y_pred), 3),
    }

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred).tolist()

    return render_template("evaluate.html", metrics=metrics, cm=cm)


# ===============================
# Run Flask
# ===============================
if __name__ == "__main__":
    print(f"✅ Using template folder: {TEMPLATE_DIR}")
    print(f"✅ index.html path: {index_path}")
    app.run(debug=True)

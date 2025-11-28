# ML-BASED-SENSITIVE-DATA-LEAKAGE-DETECTION-IN-CLOUD-SYSTEMS
📘 Leakage Detection System (RF + LSTM + IsolationForest)

This project is a Streamlit-based interactive application that generates synthetic cloud activity logs, trains three machine learning models, and detects potential data leakage events. All models are trained dynamically on the generated dataset.

The app uses:

Random Forest Classifier

Isolation Forest (unsupervised anomaly detection)

LSTM sequence model (Keras/TensorFlow)

It combines predictions from all three models to identify suspicious or high-risk user behavior.

⚙️ Features
✔ Synthetic Log Generation

Automatically generates:

Users

Actions (READ/WRITE/UPLOAD/DOWNLOAD/etc.)

File types

File sizes

Sensitivity labels

Ground-truth leak labels (rule-based)

✔ Three-Model Training Pipeline

Random Forest using tabular features

Isolation Forest using normal activity patterns

LSTM using 8-step sequences for each user

✔ Event Scoring & Ensemble Detection

Computes RF probability

Computes LSTM probability

Computes Isolation Forest anomaly scores

Marks an event as leakage if any model flags it (OR rule)

✔ Streamlit UI

Adjustable thresholds

Full log viewer

Leak summary

Per-user details

Timeline visualization (Altair)

Simulated notifications

Plain-language summary

🛠 Installation
1. Install Python

(If not installed)

Download: https://www.python.org/downloads

✔ Make sure to check Add Python to PATH

2. Install dependencies
pip install streamlit pandas numpy scikit-learn tensorflow altair


If TensorFlow fails:

pip install tensorflow-cpu

▶️ How to Run the App

Place your app.py file in any folder.
Then run:

streamlit run app.py


The browser will open at:

http://localhost:8501

📂 Project Structure
app.py          # Main Streamlit application
README.md       # (This file)

🔍 How It Works (Short Summary)

generate_logs()
Creates synthetic events with a rule-based leakage label.

prepare_tabular_features()
Extracts numeric features for Random Forest and Isolation Forest.

build_sequences()
Creates padded user-event sequences for LSTM.

train_models()
Trains:

RandomForestClassifier

IsolationForest

LSTM neural network

score_events()
Scores every event and aligns LSTM outputs with log rows.

Streamlit Dashboard
Shows results and visualizations.

📢 Notes

Everything runs locally — no external data required.

All logs and labels are synthetically generated.

Streamlit caching speeds up repeated runs.

You can tune thresholds in the sidebar to adjust sensitivity.

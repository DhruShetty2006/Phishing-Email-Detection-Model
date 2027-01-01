
import streamlit as st
import joblib
import json
import os

import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from feature_extraction import extract_features_batch


# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Email Phishing Detection",
    page_icon="🛡️",
    layout="wide"
)


# ---------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model/phishing_model.pkl")


@st.cache_data
def load_metrics():
    with open("model/metrics.json", "r") as file:
        return json.load(file)


if not os.path.exists("model/phishing_model.pkl"):
    st.error("Model not found. Please run train_model.py first.")
    st.stop()

if not os.path.exists("model/metrics.json"):
    st.error("Metrics file not found.")
    st.stop()

saved_data = load_model()
model = saved_data["model"]
vectorizer = saved_data["vectorizer"]

metrics = load_metrics()


# ---------------------------------------
# SIDEBAR
# ---------------------------------------

st.sidebar.title("🛡️ Phishing Detector")

st.sidebar.write(
    "Machine Learning Based Email Security System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Email Scanner",
        "Model Performance",
        "About Project"
    ]
)


# ---------------------------------------
# EMAIL SCANNER
# ---------------------------------------

if page == "Email Scanner":

    st.title("📧 Email Phishing Detection")

    st.write(
        "Enter an email message below to check "
        "whether it is safe or potentially phishing."
    )

    email_text = st.text_area(
        "Paste your email content here:",
        height=220,
        placeholder="Paste email message here..."
    )

    if st.button("🔍 Analyze Email", type="primary"):

        if not email_text.strip():

            st.warning("Please enter an email first.")

        else:

            # Text vectorization
            text_features = vectorizer.transform(
                [email_text]
            )

            # Custom feature extraction
            extra_features = extract_features_batch(
                [email_text]
            )

            # Combine both feature sets
            final_features = hstack([
                text_features,
                csr_matrix(extra_features)
            ]).tocsr()

            # Prediction
            prediction = model.predict(final_features)[0]

            probabilities = model.predict_proba(
                final_features
            )[0]

            phishing_probability = probabilities[
                list(model.classes_).index(1)
            ]

            safe_probability = probabilities[
                list(model.classes_).index(0)
            ]

            st.divider()

            st.subheader("Analysis Result")

            if prediction == 1:

                st.error(
                    "⚠️ PHISHING EMAIL DETECTED"
                )

                st.write(
                    "The model has classified this email "
                    "as potentially malicious."
                )

            else:

                st.success(
                    "✅ SAFE EMAIL"
                )

                st.write(
                    "The model has classified this email "
                    "as legitimate."
                )

            # Display probabilities
            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Phishing Probability",
                    f"{phishing_probability * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Safe Probability",
                    f"{safe_probability * 100:.2f}%"
                )

            st.caption(
                "These are model probabilities, not a guarantee "
                "that an email is safe or malicious."
            )

            # Feature analysis
            st.subheader("Email Feature Analysis")

            features = extract_features_batch(
                [email_text]
            )[0]

            feature_names = [
                "Email Length",
                "Word Count",
                "URL Count",
                "Suspicious Keywords",
                "Shortened URLs",
                "IP-based URLs",
                "Exclamation Marks",
                "At Symbols",
                "Dollar Symbols",
                "HTTP Links"
            ]

            feature_df = pd.DataFrame({
                "Feature": feature_names,
                "Value": features.astype(int)
            })

            st.dataframe(
                feature_df,
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "Security tip: Never share passwords, "
                "banking details or OTPs through suspicious links."
            )


# ---------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance Dashboard")

    accuracy = metrics["accuracy"] * 100

    st.metric(
        "Model Accuracy",
        f"{accuracy:.2f}%"
    )

    report = metrics["classification_report"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Safe F1-Score",
        f"{report['Safe']['f1-score'] * 100:.2f}%"
    )

    col2.metric(
        "Phishing F1-Score",
        f"{report['Phishing']['f1-score'] * 100:.2f}%"
    )

    col3.metric(
        "Macro F1-Score",
        f"{report['macro avg']['f1-score'] * 100:.2f}%"
    )

    st.divider()

    st.subheader("Confusion Matrix")

    if os.path.exists("model/confusion_matrix.png"):
        st.image(
            "model/confusion_matrix.png",
            use_container_width=True
        )

    st.subheader("Classification Report")

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )


# ---------------------------------------
# ABOUT PROJECT
# ---------------------------------------

elif page == "About Project":

    st.title("About This Project")

    st.write("""
    Email Phishing Detection System is a cybersecurity
    project developed using Python and Machine Learning.

    The system analyses email text and identifies
    potentially phishing emails using a trained
    Multinomial Naive Bayes classifier.

    Key Features:

    - Dataset-based machine learning training
    - TF-IDF text feature extraction
    - Suspicious keyword and URL analysis
    - Phishing and Safe email classification
    - Model accuracy and confusion matrix
    - Interactive web dashboard
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Matplotlib
    - SciPy
    """)

    st.caption(
        "Developed as a Machine Learning and Cybersecurity project."
    )

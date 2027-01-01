
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from feature_extraction import extract_features_batch


# ---------------------------------------
# 1. LOAD DATASET
# ---------------------------------------

print("\nLoading email dataset...")

df = pd.read_csv("dataset/emails.csv")

df = df.rename(columns={"text_combined": "email"})

df = df[["email", "label"]]

df = df.dropna()

df["email"] = df["email"].astype(str).str.strip()

df = df[df["email"] != ""]

df = df.drop_duplicates(subset=["email"])

print("Dataset loaded successfully!")
print("Total emails:", len(df))


# ---------------------------------------
# 2. CHECK LABELS
# ---------------------------------------

print("\nLabel distribution:")
print(df["label"].value_counts())

X = df["email"]
y = df["label"].astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Dataset labels must be 0 or 1.")

# Dataset mapping:
# 0 = Safe
# 1 = Phishing


# ---------------------------------------
# 3. SPLIT DATASET
# ---------------------------------------

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))


# ---------------------------------------
# 4. TF-IDF VECTORIZATION
# ---------------------------------------

print("\nConverting email text into numerical features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=30000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_text = vectorizer.fit_transform(X_train)
X_test_text = vectorizer.transform(X_test)


# ---------------------------------------
# 5. ADD CUSTOM EMAIL FEATURES
# ---------------------------------------

print("\nExtracting additional email features...")

X_train_extra = extract_features_batch(X_train)
X_test_extra = extract_features_batch(X_test)

X_train_final = hstack([
    X_train_text,
    csr_matrix(X_train_extra)
]).tocsr()

X_test_final = hstack([
    X_test_text,
    csr_matrix(X_test_extra)
]).tocsr()


# ---------------------------------------
# 6. TRAIN MACHINE LEARNING MODEL
# ---------------------------------------

print("\nTraining Naive Bayes model...")

model = MultinomialNB()

model.fit(X_train_final, y_train)

print("Model training completed!")


# ---------------------------------------
# 7. MAKE PREDICTIONS
# ---------------------------------------

print("\nTesting model...")

y_pred = model.predict(X_test_final)


# ---------------------------------------
# 8. MODEL EVALUATION
# ---------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Safe", "Phishing"],
    zero_division=0
)

print(report)


# ---------------------------------------
# 9. CONFUSION MATRIX
# ---------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

os.makedirs("model", exist_ok=True)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Safe", "Phishing"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Email Phishing Detection - Confusion Matrix")
plt.tight_layout()

plt.savefig("model/confusion_matrix.png", dpi=300)

plt.close()


# ---------------------------------------
# 10. SAVE TRAINED MODEL
# ---------------------------------------

joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer
    },
    "model/phishing_model.pkl"
)

with open("model/metrics.json", "w") as file:
    json.dump({
        "accuracy": round(float(accuracy), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Safe", "Phishing"],
            output_dict=True,
            zero_division=0
        )
    }, file, indent=4)

print("\n===================================")
print("MODEL SAVED SUCCESSFULLY!")
print("Model: model/phishing_model.pkl")
print("Confusion Matrix: model/confusion_matrix.png")
print("Metrics: model/metrics.json")
print("===================================")

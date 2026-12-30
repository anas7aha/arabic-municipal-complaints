import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

DATA_PATH = "data/processed/municipal_complaints_clean.csv"
MODELS_DIR = "models"

def build_preprocessor():
    """دمج TF-IDF للنص العربي و OneHotEncoder لقناة الإرسال."""
    return ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=3000, ngram_range=(1, 2)), "clean_text"),
            ("channel", OneHotEncoder(handle_unknown="ignore"), ["channel"])
        ]
    )

def evaluate_and_compare(X_train, X_test, y_train, y_test, task_name):
    """تدريب ومقارنة Logistic Regression و Decision Tree."""
    models = {
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(C=5.0, max_iter=2000, random_state=42))
        ]),
        "Decision Tree": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", DecisionTreeClassifier(max_depth=50, random_state=42))
        ])
    }

    print(f"\n{'='*50}")
    print(f"TASK: {task_name}")
    print(f"{'='*50}")

    best_model = None
    best_f1 = -1.0
    best_name = ""

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        train_preds = pipeline.predict(X_train)
        test_preds = pipeline.predict(X_test)

        train_acc = accuracy_score(y_train, train_preds)
        test_acc = accuracy_score(y_test, test_preds)
        test_f1 = f1_score(y_test, test_preds, average="macro")

        print(f"\nModel: {name}")
        print(f"  Train Accuracy : {train_acc:.4f}")
        print(f"  Test Accuracy  : {test_acc:.4f}")
        print(f"  Overfit Gap    : {train_acc - test_acc:.4f}")
        print(f"  Test Macro-F1  : {test_f1:.4f}")

        if test_f1 > best_f1:
            best_f1 = test_f1
            best_model = pipeline
            best_name = name

    print(f"\n--> Best model for {task_name}: {best_name} (Macro-F1: {best_f1:.4f})")
    return best_model

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    X = df[["clean_text", "channel"]]

    # 1. تدريب نموذج توجيه الأقسام (Routing - Multi-class)
    y_dept = df["department"]
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
        X, y_dept, test_size=0.2, stratify=y_dept, random_state=42
    )
    best_routing_model = evaluate_and_compare(
        X_train_d, X_test_d, y_train_d, y_test_d, "Department Routing (Multi-class)"
    )
    routing_path = os.path.join(MODELS_DIR, "routing_model.joblib")
    joblib.dump(best_routing_model, routing_path)
    print(f"Saved routing model to: {routing_path}")

    # 2. تدريب نموذج اكتشاف الاستعجال (Urgency - Binary)
    y_urg = df["urgency"]
    X_train_u, X_test_u, y_train_u, y_test_u = train_test_split(
        X, y_urg, test_size=0.2, stratify=y_urg, random_state=42
    )
    best_urgency_model = evaluate_and_compare(
        X_train_u, X_test_u, y_train_u, y_test_u, "Urgency Detection (Binary)"
    )
    urgency_path = os.path.join(MODELS_DIR, "urgency_model.joblib")
    joblib.dump(best_urgency_model, urgency_path)
    print(f"Saved urgency model to: {urgency_path}")

if __name__ == "__main__":
    main()
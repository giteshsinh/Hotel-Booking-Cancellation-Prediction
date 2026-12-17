"""
train_xgboost.py
----------------
Hotel Booking Cancellation Prediction
Model: XGBoost Classifier Pipeline

Steps:
1. Load cleaned dataset (dataset/cleaned_hotel_bookings.csv)
2. Separate features (X) and target (y: is_canceled)
3. Remove leakage columns (reservation_status, reservation_status_date) if present
4. Identify numerical and categorical features
5. Build preprocessing pipeline (StandardScaler for numerical, OneHotEncoder for categorical)
6. Split data into train (80%) and test (20%) sets with stratification
7. Train XGBClassifier model from xgboost
8. Evaluate performance (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, Classification Report)
9. Save the complete trained pipeline to models/xgboost_pipeline.joblib
"""

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def main():
    print("=" * 65)
    print("          HOTEL BOOKING PREDICTION - XGBOOST TRAINING")
    print("=" * 65)

    # Resolve project root and file paths dynamically
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "dataset", "cleaned_hotel_bookings.csv")
    model_dir = os.path.join(base_dir, "models")
    model_path = os.path.join(model_dir, "xgboost_pipeline.joblib")

    # 1. Load the cleaned dataset
    print(f"\n[1] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"    Dataset loaded successfully: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # 2. Separate features (X) and target (y: is_canceled)
    target_col = "is_canceled"
    print(f"\n[2] Setting target column: '{target_col}'")
    y = df[target_col]
    X = df.drop(columns=[target_col])

    # 3. Remove reservation_status and reservation_status_date if present (target leakage)
    leakage_cols = ["reservation_status", "reservation_status_date"]
    for col in leakage_cols:
        if col in X.columns:
            X = X.drop(columns=[col])
            print(f"    Removed leakage column: '{col}'")

    # 4. Identify numerical and categorical features
    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()

    print(f"\n[3] Identified feature types:")
    print(f"    - Numerical features ({len(numerical_cols)}): {numerical_cols}")
    print(f"    - Categorical features ({len(categorical_cols)}): {categorical_cols}")

    # 5. Build preprocessing pipeline
    # Numerical: StandardScaler
    # Categorical: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    print("\n[4] Building preprocessor...")
    print("    - StandardScaler for numerical features")
    print("    - OneHotEncoder(handle_unknown='ignore', sparse_output=False) for categorical features")
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )

    # 6. Train-test split (80% train, 20% test, random_state=42, stratify=y)
    print("\n[5] Splitting dataset into train (80%) and test (20%) sets (random_state=42, stratify=y)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    print(f"    Training samples: {len(X_train):,}")
    print(f"    Testing samples:  {len(X_test):,}")

    # 7. Train ONLY XGBClassifier with a simple, reasonable configuration for TY CSE
    print("\n[6] Training XGBoost Classifier...")
    xgb_classifier = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", xgb_classifier)
        ]
    )

    pipeline.fit(X_train, y_train)
    print("    Model training completed successfully.")

    # 8. Evaluate on test set
    print("\n[7] Evaluating model on test data...")
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    cm = confusion_matrix(y_test, y_pred)

    # 9. Print evaluation results
    print("\n" + "=" * 65)
    print("                     XGBOOST EVALUATION RESULTS")
    print("=" * 65)
    print(f"Accuracy:         {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision:        {prec:.4f} ({prec * 100:.2f}%)")
    print(f"Recall:           {rec:.4f} ({rec * 100:.2f}%)")
    print(f"F1-Score:         {f1:.4f} ({f1 * 100:.2f}%)")
    print(f"ROC-AUC:          {roc_auc:.4f} ({roc_auc * 100:.2f}%)")

    print("\nConfusion Matrix:")
    print(f"                  Predicted Not Canceled (0)    Predicted Canceled (1)")
    print(f"Actual Not Canceled (0)         {cm[0][0]:<15}               {cm[0][1]}")
    print(f"Actual Canceled (1)             {cm[1][0]:<15}               {cm[1][1]}")

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Canceled (0)", "Canceled (1)"]))

    # 10. Save the complete pipeline
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print("=" * 65)
    print(f"[SUCCESS] Trained pipeline saved to: {model_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()

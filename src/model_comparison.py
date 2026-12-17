"""
model_comparison.py
-------------------
Hotel Booking Cancellation Prediction
Model Evaluation and Comparison for Avishkar Project Poster

Evaluates the three pre-trained pipelines:
1. Logistic Regression (models/logistic_regression_pipeline.joblib)
2. Random Forest       (models/random_forest_pipeline.joblib)
3. XGBoost             (models/xgboost_pipeline.joblib)

Generates:
- Terminal comparison table (Accuracy, Precision, Recall, F1-Score, ROC-AUC)
- 5 Comparison bar charts saved in plots/:
    - plots/model_vs_accuracy.png
    - plots/model_vs_precision.png
    - plots/model_vs_recall.png
    - plots/model_vs_f1_score.png
    - plots/model_vs_roc_auc.png
- 3 Confusion matrix heatmaps saved in plots/:
    - plots/confusion_matrix_logistic_regression.png
    - plots/confusion_matrix_random_forest.png
    - plots/confusion_matrix_xgboost.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def plot_metric_bar(models, values, metric_name, filename, plots_dir):
    """Generates and saves a clean comparison bar plot for a given evaluation metric."""
    plt.figure(figsize=(7, 5))
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    bars = plt.bar(models, values, color=colors, width=0.52, edgecolor="black", linewidth=0.8)

    plt.title(f"Model Comparison: {metric_name}", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Model", fontsize=12, fontweight="bold", labelpad=10)
    plt.ylabel(metric_name, fontsize=12, fontweight="bold", labelpad=10)
    plt.ylim(0, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # Annotate bar values on top
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.015,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )

    plt.tight_layout()
    save_path = os.path.join(plots_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"    [+] Saved bar plot: {save_path}")


def plot_confusion_matrix(cm, model_name, filename, plots_dir):
    """Generates and saves a confusion matrix heatmap for a given model."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        xticklabels=["Not Cancelled (0)", "Cancelled (1)"],
        yticklabels=["Not Cancelled (0)", "Cancelled (1)"]
    )

    plt.title(f"Confusion Matrix - {model_name}", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=11, fontweight="bold", labelpad=8)
    plt.ylabel("Actual Label", fontsize=11, fontweight="bold", labelpad=8)

    plt.tight_layout()
    save_path = os.path.join(plots_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"    [+] Saved confusion matrix: {save_path}")


def main():
    print("=" * 78)
    print("      HOTEL BOOKING PREDICTION - MODEL EVALUATION & COMPARISON")
    print("=" * 78)

    # Resolve project root and directory paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "dataset", "cleaned_hotel_bookings.csv")
    models_dir = os.path.join(base_dir, "models")
    plots_dir = os.path.join(base_dir, "plots")

    os.makedirs(plots_dir, exist_ok=True)

    # 1. Load dataset
    print(f"\n[1] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"    Dataset loaded successfully: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # 2. Prepare features and target
    target_col = "is_canceled"
    y = df[target_col]
    X = df.drop(columns=[target_col])

    # Remove leakage columns if present
    leakage_cols = ["reservation_status", "reservation_status_date"]
    for col in leakage_cols:
        if col in X.columns:
            X = X.drop(columns=[col])

    # 3. Create identical test split used during training (test_size=0.20, random_state=42, stratify=y)
    print("\n[2] Splitting test data (test_size=0.20, random_state=42, stratify=y)...")
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    print(f"    Test set samples: {len(X_test):,}")

    # 4. Define models to evaluate
    model_configs = [
        {
            "name": "Logistic Regression",
            "file": "logistic_regression_pipeline.joblib",
            "cm_filename": "confusion_matrix_logistic_regression.png"
        },
        {
            "name": "Random Forest",
            "file": "random_forest_pipeline.joblib",
            "cm_filename": "confusion_matrix_random_forest.png"
        },
        {
            "name": "XGBoost",
            "file": "xgboost_pipeline.joblib",
            "cm_filename": "confusion_matrix_xgboost.png"
        }
    ]

    results = []

    # 5. Load and evaluate each model on the same test dataset
    print("\n[3] Loading pipelines and generating predictions on test set...")
    for config in model_configs:
        model_name = config["name"]
        model_file = config["file"]
        model_path = os.path.join(models_dir, model_file)

        print(f"\n    Loading '{model_name}' from: {model_file}...")
        pipeline = joblib.load(model_path)

        # Predictions
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "name": model_name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "cm": cm,
            "cm_filename": config["cm_filename"]
        })

    # 6. Print comparison table
    print("\n" + "=" * 78)
    print("                       MODEL COMPARISON TABLE")
    print("=" * 78)
    print(f"{'Model':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'ROC-AUC':<10}")
    print("-" * 78)
    for res in results:
        print(
            f"{res['name']:<22} | "
            f"{res['accuracy']:<10.4f} | "
            f"{res['precision']:<10.4f} | "
            f"{res['recall']:<10.4f} | "
            f"{res['f1_score']:<10.4f} | "
            f"{res['roc_auc']:<10.4f}"
        )
    print("=" * 78)

    # 7. Generate 5 Comparison Bar Graphs
    print("\n[4] Generating 5 comparison bar plots in plots/...")
    model_names = [res["name"] for res in results]

    metric_plots = [
        ("Accuracy", [res["accuracy"] for res in results], "model_vs_accuracy.png"),
        ("Precision", [res["precision"] for res in results], "model_vs_precision.png"),
        ("Recall", [res["recall"] for res in results], "model_vs_recall.png"),
        ("F1-Score", [res["f1_score"] for res in results], "model_vs_f1_score.png"),
        ("ROC-AUC", [res["roc_auc"] for res in results], "model_vs_roc_auc.png"),
    ]

    for metric_name, values, filename in metric_plots:
        plot_metric_bar(model_names, values, metric_name, filename, plots_dir)

    # 8. Generate 3 Confusion Matrix Heatmaps
    print("\n[5] Generating 3 confusion matrix heatmaps in plots/...")
    for res in results:
        plot_confusion_matrix(res["cm"], res["name"], res["cm_filename"], plots_dir)

    # 9. Verify generated plot files
    expected_plots = [
        "model_vs_accuracy.png",
        "model_vs_precision.png",
        "model_vs_recall.png",
        "model_vs_f1_score.png",
        "model_vs_roc_auc.png",
        "confusion_matrix_logistic_regression.png",
        "confusion_matrix_random_forest.png",
        "confusion_matrix_xgboost.png"
    ]

    print("\n[6] Verifying created graph files:")
    all_success = True
    for plot_file in expected_plots:
        full_path = os.path.join(plots_dir, plot_file)
        if os.path.exists(full_path):
            file_size_kb = os.path.getsize(full_path) / 1024
            print(f"    [OK] {plot_file} ({file_size_kb:.1f} KB)")
        else:
            print(f"    [FAIL] {plot_file} NOT found!")
            all_success = False

    print("\n" + "=" * 78)
    if all_success:
        print("[SUCCESS] All 8 comparison graphs were successfully generated and saved!")
    else:
        print("[WARNING] Some graph files could not be confirmed.")
    print("=" * 78)


if __name__ == "__main__":
    main()

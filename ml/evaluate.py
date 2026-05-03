# ============================================================
# ml/evaluate.py — Model Evaluation Metrics
# Run standalone to evaluate any saved model
#
# Usage (RF):
#   python ml/evaluate.py --model rf
# Usage (CNN):
#   python ml/evaluate.py --model cnn
# ============================================================

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import logger, setup_logger

setup_logger()


def evaluate_rf(model=None, X_test=None, y_test=None):
    """
    Compute classification metrics for the Random Forest model.
    If no data passed, generates synthetic test data.
    """
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, classification_report
    )
    from config import settings
    from ml.weather_model import FEATURE_NAMES, STRESS_LABELS
    from ml.train_weather_model import generate_synthetic_data

    label_names = [STRESS_LABELS[i] for i in sorted(STRESS_LABELS.keys())]

    if model is None:
        if not os.path.exists(settings.weather_model_path):
            logger.error("RF model not found. Run ml/train_weather_model.py first.")
            return
        model = joblib.load(settings.weather_model_path)

    if X_test is None or y_test is None:
        df = generate_synthetic_data(500)
        X_test = df[FEATURE_NAMES].values
        y_test = df["stress_label"].values

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1":        f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    logger.info(f"\n===== Random Forest Evaluation =====")
    for k, v in metrics.items():
        logger.info(f"  {k:10s}: {v:.4f}")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=label_names)}")

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_title("RF Model — Confusion Matrix")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    out_path = "data/eval_confusion_matrix_rf.png"
    plt.savefig(out_path, dpi=120)
    logger.info(f"Confusion matrix saved: {out_path}")
    plt.close()

    return metrics


def evaluate_cnn(model=None, val_ds=None):
    """
    Evaluate the CNN model on a validation dataset.
    """
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from config import settings, PLANT_DISEASE_CLASSES

    if model is None:
        if not os.path.exists(settings.cnn_model_path):
            logger.error("CNN model not found. Run ml/train_cnn.py first.")
            return
        model = tf.keras.models.load_model(settings.cnn_model_path)

    if val_ds is None:
        logger.warning("No validation dataset provided, skipping CNN evaluation.")
        return

    y_true, y_pred_all = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_pred_all.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    metrics = {
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred_all))),
    }

    logger.info(f"\n===== CNN Evaluation =====")
    logger.info(f"  accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"\n{classification_report(y_true, y_pred_all, target_names=PLANT_DISEASE_CLASSES)}")

    cm = confusion_matrix(y_true, y_pred_all)
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=PLANT_DISEASE_CLASSES, yticklabels=PLANT_DISEASE_CLASSES)
    ax.set_title("CNN Model — Confusion Matrix (PlantVillage)")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    out_path = "data/eval_confusion_matrix_cnn.png"
    plt.savefig(out_path, dpi=80)
    logger.info(f"CNN confusion matrix saved: {out_path}")
    plt.close()

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ML models")
    parser.add_argument("--model", choices=["rf", "cnn"], default="rf")
    args = parser.parse_args()

    if args.model == "rf":
        evaluate_rf()
    elif args.model == "cnn":
        evaluate_cnn()

# ============================================================
# ml/train_weather_model.py — Random Forest Training Script
# Trains on weather_samples.csv to predict plant stress level
#
# Usage:
#   python ml/train_weather_model.py
# ============================================================

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)
from config import settings
from utils.logger import logger, setup_logger
from ml.weather_model import FEATURE_NAMES, STRESS_LABELS

setup_logger()

DATA_PATH = "data/weather_samples.csv"
RANDOM_SEED = 42


def generate_synthetic_data(n_samples: int = 2000) -> pd.DataFrame:
    """
    Generate synthetic weather training data with realistic distributions.
    Used when real labeled data is not available.
    """
    np.random.seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)

    n_low = n_samples // 3
    n_medium = n_samples // 3
    n_high = n_samples - n_low - n_medium

    # Low stress: comfortable conditions
    low = pd.DataFrame({
        "temp_avg":        rng.uniform(18, 28, n_low),
        "temp_max":        rng.uniform(22, 32, n_low),
        "humidity_avg":    rng.uniform(50,  75, n_low),
        "rainfall_sum":    rng.uniform(10,  40, n_low),
        "wind_speed_avg":  rng.uniform(1,    5, n_low),
        "stress_label":    0,   # Low
    })

    # Medium stress: borderline conditions
    medium = pd.DataFrame({
        "temp_avg":        rng.uniform(28, 35, n_medium),
        "temp_max":        rng.uniform(32, 39, n_medium),
        "humidity_avg":    rng.uniform(30,  55, n_medium),
        "rainfall_sum":    rng.uniform(40,  75, n_medium),
        "wind_speed_avg":  rng.uniform(5,   10, n_medium),
        "stress_label":    1,   # Medium
    })

    # High stress: extreme conditions
    high = pd.DataFrame({
        "temp_avg":        rng.uniform(35, 45, n_high),
        "temp_max":        rng.uniform(38, 48, n_high),
        "humidity_avg":    rng.uniform(10,  35, n_high),
        "rainfall_sum":    rng.uniform(0,   10, n_high),
        "wind_speed_avg":  rng.uniform(10,  20, n_high),
        "stress_label":    2,   # High
    })

    df = pd.concat([low, medium, high], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def evaluate_model(model, X_test, y_test, label_names):
    """Print and return comprehensive evaluation metrics."""
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    logger.info(f"\n{'='*50}")
    logger.info(f"Accuracy:  {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall:    {rec:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=label_names)}")

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(7, 5))
    import seaborn as sns
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names, ax=ax
    )
    ax.set_title("Confusion Matrix — Weather Stress Predictor")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = "data/confusion_matrix_rf.png"
    plt.savefig(cm_path, dpi=120)
    logger.info(f"Confusion matrix saved to {cm_path}")
    plt.close()

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def train():
    """Full training pipeline for the Random Forest stress predictor."""
    # Load or generate dataset
    if os.path.exists(DATA_PATH):
        logger.info(f"Loading dataset from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
    else:
        logger.warning(f"Dataset not found at {DATA_PATH}. Generating synthetic data...")
        df = generate_synthetic_data(n_samples=2000)
        os.makedirs("data", exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        logger.info(f"Synthetic dataset saved to {DATA_PATH}")

    X = df[FEATURE_NAMES].values
    y = df["stress_label"].values
    label_names = [STRESS_LABELS[i] for i in sorted(STRESS_LABELS.keys())]

    logger.info(f"Dataset: {len(df)} samples, class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # Hyperparameter grid search
    logger.info("Running GridSearchCV for best hyperparameters...")
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    }
    rf = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1)
    gs = GridSearchCV(rf, param_grid, cv=5, scoring="f1_weighted", n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)

    best_model = gs.best_estimator_
    logger.info(f"Best params: {gs.best_params_}")

    # Cross-validation score
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="accuracy")
    logger.info(f"Cross-val accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Evaluate on test set
    metrics = evaluate_model(best_model, X_test, y_test, label_names)

    # Feature importance
    importances = best_model.feature_importances_
    for fname, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1]):
        logger.info(f"  Feature importance: {fname:20s} = {imp:.4f}")

    # Save model
    os.makedirs(settings.model_dir, exist_ok=True)
    save_path = settings.weather_model_path
    joblib.dump(best_model, save_path)
    logger.info(f"Model saved to {save_path}")

    return best_model, metrics


if __name__ == "__main__":
    train()

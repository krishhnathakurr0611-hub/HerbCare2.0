# ============================================================
# ml/cnn_model.py — CNN Plant Disease Classifier
# Architecture: MobileNetV2 (ImageNet pretrained) + custom head
# Dataset: PlantVillage (38 disease classes)
# Falls back gracefully to mock predictions if TensorFlow is
# not installed — no crashes, just realistic demo results.
# ============================================================

import os
import io
import random
import numpy as np
from PIL import Image
from typing import Tuple, Dict, Any, Optional

from utils.logger import logger
from config import settings, PLANT_DISEASE_CLASSES, parse_disease_class

# ------------- TensorFlow availability check -----------------
try:
    import tensorflow as tf
    _TF_AVAILABLE = True
    
    # Enable memory growth to prevent OOM API crashes
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info("TensorFlow GPU memory growth enabled.")
        except RuntimeError as e:
            logger.warning(f"TF Memory growth error: {e}")

    logger.info("TensorFlow detected. CNN classification enabled.")
except ImportError:
    tf = None
    _TF_AVAILABLE = False
    logger.warning(
        "TensorFlow is NOT installed. CNN will use demo/mock predictions. "
        "Install with: pip install tensorflow"
    )

_model = None   # Cached loaded model


# ============================================================
# Model loading
# ============================================================

def load_model(model_path: Optional[str] = None) -> Any:
    """
    Load the saved CNN model from disk.
    Falls back to an untrained MobileNetV2 architecture if no saved
    model exists, or to a pure mock object if TensorFlow is missing.
    """
    global _model
    if _model is not None:
        return _model

    if not _TF_AVAILABLE:
        logger.warning("TensorFlow unavailable — using MockCNNModel for demo.")
        _model = MockCNNModel()
        return _model

    path = model_path or settings.cnn_model_path

    if os.path.exists(path):
        logger.info(f"Loading CNN model from {path}")
        _model = tf.keras.models.load_model(path, compile=False)
        logger.info("CNN model loaded successfully.")
    else:
        logger.warning(
            f"CNN model not found at {path}. "
            "Building untrained MobileNetV2 architecture. "
            "Run ml/train_cnn.py to train and save the real model."
        )
        _model = _build_model(num_classes=len(PLANT_DISEASE_CLASSES))

    return _model


# ============================================================
# Mock model — works without TensorFlow
# ============================================================

class MockCNNModel:
    """
    Lightweight mock that mimics the Keras model interface.
    Returns deterministic-but-realistic predictions based on
    image pixel statistics. Useful for demo without TensorFlow.
    """

    def predict(self, img_array: np.ndarray, verbose=0) -> np.ndarray:
        """
        Derive a pseudo-prediction from image colour statistics.
        Uses mean/std of pixel channels to deterministically pick a class.
        This makes different images give different results (not random every call).
        """
        flat = img_array[0].ravel()
        seed = int(flat.mean() * 1000 + flat.std() * 100)
        rng = random.Random(seed)

        n = len(PLANT_DISEASE_CLASSES)
        # Generate soft probability-like values
        raw = [rng.expovariate(1.0) for _ in range(n)]
        total = sum(raw)
        probs = [v / total for v in raw]

        # Boost one class to simulate confident prediction (between 0.45–0.90)
        winner = rng.randint(0, n - 1)
        boost = rng.uniform(0.45, 0.90)
        remaining = 1.0 - boost
        probs = [remaining * p / (total - raw[winner]) if i != winner else boost
                 for i, p in enumerate(probs)]

        return np.array([probs], dtype=np.float32)


# ============================================================
# Real Keras model builder
# ============================================================

def _build_model(num_classes: int = 38):
    """Construct MobileNetV2-based transfer learning classifier."""
    # MobileNetV2 pretrained on ImageNet
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="PlantDiseaseClassifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    logger.info(f"CNN model built: {model.count_params():,} parameters.")
    return model


# ============================================================
# Image preprocessing
# ============================================================

def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Prepare a PIL image for MobileNetV2 inference.
    Returns shape (1, 224, 224, 3) float32 array.
    """
    image = image.convert("RGB")
    image = image.resize((224, 224), Image.LANCZOS)
    arr = np.array(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


# ============================================================
# Prediction
# ============================================================

def predict(image: Image.Image, model=None) -> Dict[str, Any]:
    """
    Run disease classification on a plant image.

    Returns:
        {
            plant_type, disease_name, is_healthy,
            confidence, confidence_pct,
            predicted_class, top3
        }
    """
    m = model or load_model()
    img_array = preprocess_image(image)

    # Run inference (works with real Keras model or MockCNNModel)
    probabilities = m.predict(img_array, verbose=0)[0]  # Shape: (38,)

    # Top prediction
    top_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[top_idx])
    predicted_class = PLANT_DISEASE_CLASSES[top_idx]

    # Parse class label → plant_type, disease_name, is_healthy
    parsed = parse_disease_class(predicted_class)

    # Top-3 predictions
    top3_idx = np.argsort(probabilities)[::-1][:3]
    top3 = [
        {
            "class": PLANT_DISEASE_CLASSES[i],
            "confidence": round(float(probabilities[i]) * 100, 2),
        }
        for i in top3_idx
    ]

    is_mock = isinstance(m, MockCNNModel)
    logger.info(
        f"{'[MOCK] ' if is_mock else ''}Prediction: {predicted_class} "
        f"| confidence={confidence:.4f} | healthy={parsed['is_healthy']}"
    )

    return {
        "plant_type": parsed["plant_type"],
        "disease_name": parsed["disease_name"],
        "is_healthy": parsed["is_healthy"],
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100, 2),
        "predicted_class": predicted_class,
        "top3": top3,
        "is_demo_mode": is_mock,  # Let frontend show a banner if demo
    }

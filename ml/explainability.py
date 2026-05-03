# ============================================================
# ml/explainability.py — Explainable AI Module
# Grad-CAM for CNN images + SHAP for Random Forest features
# ============================================================

import io
import base64
import numpy as np
from PIL import Image
from typing import Dict, Any, Optional

from utils.logger import logger


def compute_gradcam(
    model,
    preprocessed_image: np.ndarray,
    predicted_class_idx: int,
    last_conv_layer_name: str = "Conv_1",  # Last conv layer in MobileNetV2
) -> Optional[str]:
    """
    Generate a Grad-CAM heatmap for a CNN prediction.
    Overlays the heatmap on the original image.

    Grad-CAM highlights which regions of the image the network
    focused on when making its prediction.

    Args:
        model: Trained Keras CNN model
        preprocessed_image: Image array, shape (1, 224, 224, 3)
        predicted_class_idx: Index of the predicted class
        last_conv_layer_name: Name of the last convolutional layer

    Returns:
        Base64-encoded PNG data URI of the Grad-CAM overlay image,
        or None if computation fails.
    """
    try:
        import tensorflow as tf
        import matplotlib
        matplotlib.use("Agg")   # Non-interactive backend for server use
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        # Build a model that outputs both conv feature maps and final predictions
        grad_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[
                model.get_layer(last_conv_layer_name).output,
                model.output,
            ],
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(preprocessed_image)
            # Loss = activation at target class
            loss = predictions[:, predicted_class_idx]

        # Gradients of the class score w.r.t. the conv feature maps
        grads = tape.gradient(loss, conv_outputs)

        # Pool gradients spatially → importance weights per feature map
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight the feature maps by their importance
        conv_outputs = conv_outputs[0]  # Remove batch dim
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Normalize to [0, 1]
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        # Resize heatmap to image size
        heatmap_resized = np.array(
            Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
                (224, 224), Image.LANCZOS
            )
        )

        # Create colorized heatmap overlay
        colormap = cm.get_cmap("jet")
        colored = colormap(heatmap_resized / 255.0)[:, :, :3]
        colored = (colored * 255).astype(np.uint8)

        # Blend with original image
        orig_img = (preprocessed_image[0]).astype(np.uint8)
        overlay = (orig_img * 0.6 + colored * 0.4).astype(np.uint8)

        # Encode to base64
        pil_overlay = Image.fromarray(overlay)
        buffer = io.BytesIO()
        pil_overlay.save(buffer, format="PNG")
        b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    except Exception as e:
        logger.error(f"Grad-CAM computation failed: {e}")
        return None


def compute_shap_explanation(
    rf_model,
    feature_vector: np.ndarray,
    feature_names: list,
) -> Dict[str, Any]:
    """
    Compute SHAP values for a Random Forest prediction.
    Explains which weather features drove the stress prediction.

    Args:
        rf_model: Trained scikit-learn RandomForestClassifier
        feature_vector: Shape (1, n_features) numpy array
        feature_names: List of feature name strings

    Returns:
        {
            shap_values: list of (feature, shap_value) tuples,
            base_value: float (expected prediction),
            explanation_text: str (human-readable summary)
        }
    """
    try:
        import shap

        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(feature_vector)

        # shap_values shape: (n_classes, n_samples, n_features)
        # Use values for the predicted class
        pred_class = int(np.argmax(rf_model.predict_proba(feature_vector)[0]))
        class_shap = shap_values[pred_class][0]  # Shape: (n_features,)

        # Zip feature names with SHAP values, sorted by magnitude
        feature_impacts = sorted(
            zip(feature_names, class_shap.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        # Generate explanation text
        most_impactful = feature_impacts[0]
        if most_impactful[1] > 0:
            explanation_text = (
                f"The primary driver of this prediction was "
                f"'{most_impactful[0]}' (SHAP contribution: +{most_impactful[1]:.3f}), "
                f"which increased the predicted stress level."
            )
        else:
            explanation_text = (
                f"The primary driver of this prediction was "
                f"'{most_impactful[0]}' (SHAP contribution: {most_impactful[1]:.3f}), "
                f"which reduced the predicted stress level."
            )

        return {
            "shap_values": [{"feature": f, "impact": round(v, 4)} for f, v in feature_impacts],
            "base_value": float(explainer.expected_value[pred_class]),
            "explanation_text": explanation_text,
            "predicted_class_index": pred_class,
        }

    except Exception as e:
        logger.error(f"SHAP explanation failed: {e}")
        return {
            "shap_values": [],
            "base_value": 0.0,
            "explanation_text": "Explainability computation not available.",
            "error": str(e),
        }

# ============================================================
# ml/train_cnn.py — CNN Training Script
# Trains MobileNetV2 on PlantVillage dataset
#
# Usage:
#   python ml/train_cnn.py
#
# Downloads PlantVillage dataset from Kaggle or place images in:
#   data/plant_diseases/<class_name>/<image>.jpg
# ============================================================

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
import numpy as np
from config import settings, PLANT_DISEASE_CLASSES
from ml.cnn_model import _build_model
from utils.logger import logger, setup_logger

setup_logger()

# ============================================================
# Configuration
# ============================================================
DATA_DIR = "data/plant_diseases"
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
EPOCHS_INITIAL = 1      # Train over the entire dataset 1 time fully
EPOCHS_FINETUNE = 1     # Fine tune over the entire dataset 1 time fully
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42


def create_data_generators():
    """
    Create training and validation datasets with augmentation.
    Uses tf.keras.preprocessing.image_dataset_from_directory.
    """
    logger.info(f"Loading images from {DATA_DIR}")
    if not os.path.exists(DATA_DIR):
        logger.error(f"Dataset directory not found: {DATA_DIR}")
        logger.info("Please download PlantVillage dataset and extract to data/plant_diseases/")
        sys.exit(1)

    # Data augmentation for training
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomBrightness(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augmentation")

    # Training dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=RANDOM_SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    # Validation dataset (no augmentation)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=RANDOM_SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    num_classes = len(train_ds.class_names)
    logger.info(f"Found {num_classes} classes: {train_ds.class_names[:5]}...")

    # Apply augmentation to training set + prefetch for performance
    train_ds = train_ds.map(
        lambda x, y: (augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, num_classes


def train():
    """Run the two-phase training pipeline."""
    train_ds, val_ds, num_classes = create_data_generators()

    # Build model
    model = _build_model(num_classes=num_classes)

    # Callbacks
    os.makedirs(settings.model_dir, exist_ok=True)
    save_path = settings.cnn_model_path
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            save_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
        ),
        tf.keras.callbacks.TensorBoard(log_dir="logs/tensorboard"),
    ]

    # Phase 1: Train only the top custom head
    logger.info("=== Phase 1: Training top layers ===")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_INITIAL,
        callbacks=callbacks,
    )

    # Phase 2: Fine-tune — unfreeze top 30 layers of MobileNetV2
    logger.info("=== Phase 2: Fine-tuning top MobileNetV2 layers ===")
    base_model = model.get_layer("mobilenetv2_1.00_224")
    base_model.trainable = True
    # Freeze all but top 30 layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    # Lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINETUNE,
        callbacks=callbacks,
    )

    # Evaluate on validation set
    logger.info("=== Final Evaluation ===")
    val_loss, val_acc = model.evaluate(val_ds)
    logger.info(f"Validation Accuracy: {val_acc:.4f} | Validation Loss: {val_loss:.4f}")
    logger.info(f"Model saved to: {save_path}")

    return model


if __name__ == "__main__":
    train()

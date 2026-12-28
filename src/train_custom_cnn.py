"""
Custom CNN Training Script for MultiCropDD (Phase 6).

This script trains the Custom CNN model using:
- Stratified Train and Validation datasets from Phase 4
- Balanced class weights from the training split
- EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau callbacks
- Saving training history and plotting Accuracy/Loss curves
"""

import argparse
import json
import os
import matplotlib.pyplot as plt
import tensorflow as tf

from src.custom_cnn import build_custom_cnn, compile_custom_cnn
from src.data_preprocessing import SEED, build_datasets, set_reproducible_seeds


def load_class_weights(weights_path="models/class_weights.json"):
    """Load class weights JSON and convert string keys back to integers."""
    if not os.path.exists(weights_path):
        print("Warning: class_weights.json not found. Training without class weights.")
        return None

    with open(weights_path, "r", encoding="utf-8") as f:
        raw_weights = json.load(f)

    return {int(k): float(v) for k, v in raw_weights.items()}


def plot_training_history(history_dict, save_path="outputs/custom_cnn_training_curves.png"):
    """
    Plot Training vs. Validation Accuracy and Loss graphs and save to disk.

    Args:
        history_dict: Dictionary containing 'accuracy', 'val_accuracy', 'loss', 'val_loss'.
        save_path: Output image file path.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs_range = range(1, len(history_dict["accuracy"]) + 1)

    plt.figure(figsize=(14, 5))

    # Left subplot: Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history_dict["accuracy"], label="Training Accuracy", marker="o")
    plt.plot(epochs_range, history_dict["val_accuracy"], label="Validation Accuracy", marker="s")
    plt.title("Custom CNN: Training vs. Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)

    # Right subplot: Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history_dict["loss"], label="Training Loss", marker="o")
    plt.plot(epochs_range, history_dict["val_loss"], label="Validation Loss", marker="s")
    plt.title("Custom CNN: Training vs. Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved training curves to : {save_path}")


def train_custom_cnn(
    processed_dir="data/processed",
    models_dir="models",
    outputs_dir="outputs",
    epochs=25,
    batch_size=32,
    learning_rate=1e-3,
):
    """
    Execute the complete Custom CNN training pipeline.

    Args:
        processed_dir: Directory containing train/val/test folders.
        models_dir: Directory to save trained models and checkpoints.
        outputs_dir: Directory to save training history and plots.
        epochs: Maximum number of training epochs.
        batch_size: Mini-batch size.
        learning_rate: Initial Adam learning rate.
    """
    set_reproducible_seeds(SEED)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    # 1. Load datasets (normalised to [0, 1], augmentation on train_ds only)
    train_ds, val_ds, _, class_names = build_datasets(
        processed_dir=processed_dir,
        batch_size=batch_size,
        normalise=True,
        augment_train=True,
        seed=SEED,
    )
    num_classes = len(class_names)

    # 2. Build and compile Custom CNN
    model = build_custom_cnn(num_classes=num_classes)
    model = compile_custom_cnn(model, learning_rate=learning_rate)

    # 3. Load balanced class weights computed from training data
    class_weights = load_class_weights(os.path.join(models_dir, "class_weights.json"))

    # 4. Configure training callbacks
    best_model_path = os.path.join(models_dir, "custom_cnn_best.keras")
    callbacks = [
        # Stop training if validation loss stops improving for 5 epochs
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        # Save the model weights whenever validation accuracy reaches a new high
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        # Halve the learning rate when validation loss plateaus for 2 epochs
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("=" * 70)
    print(f"Starting Custom CNN Training ({num_classes} classes, up to {epochs} epochs)")
    print("=" * 70)

    # 5. Train the model while monitoring validation performance
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # 6. Save final model (with best weights restored by EarlyStopping)
    final_model_path = os.path.join(models_dir, "custom_cnn.keras")
    model.save(final_model_path)
    print(f"Saved final model to     : {final_model_path}")
    print(f"Best checkpoint saved at : {best_model_path}")

    # 7. Save training history JSON for later reporting
    history_dict = {
        key: [float(val) for val in values]
        for key, values in history.history.items()
    }
    history_path = os.path.join(outputs_dir, "custom_cnn_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)
    print(f"Saved history JSON to    : {history_path}")

    # 8. Plot Training vs. Validation Accuracy and Loss curves
    plot_training_history(
        history_dict,
        save_path=os.path.join(outputs_dir, "custom_cnn_training_curves.png"),
    )
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Custom CNN model.")
    parser.add_argument("--processed-dir", type=str, default=os.path.join("data", "processed"))
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    train_custom_cnn(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

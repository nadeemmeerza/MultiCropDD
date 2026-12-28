"""
MobileNetV2 Training Script for MultiCropDD (Phase 8).

Implements two-stage transfer learning:
- Stage 1: Feature Extraction (base MobileNetV2 frozen, train classification head)
- Stage 2: Fine-Tuning (top MobileNetV2 layers unfrozen, low learning rate)
Uses MobileNetV2's preprocess_input ([-1, 1] scaling) consistently.
"""

import argparse
import json
import os
import matplotlib.pyplot as plt
import tensorflow as tf

from src.data_preprocessing import SEED, build_datasets, set_reproducible_seeds
from src.mobilenet_model import build_mobilenetv2, compile_mobilenetv2, unfreeze_for_fine_tuning
from src.train_custom_cnn import load_class_weights


def plot_mobilenet_history(history_dict, stage1_epochs, save_path="outputs/mobilenetv2_training_curves.png"):
    """Plot Stage 1 + Stage 2 accuracy and loss curves with a vertical marker at fine-tuning start."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs_range = range(1, len(history_dict["accuracy"]) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history_dict["accuracy"], label="Training Accuracy", marker="o")
    plt.plot(epochs_range, history_dict["val_accuracy"], label="Validation Accuracy", marker="s")
    if stage1_epochs < len(history_dict["accuracy"]):
        plt.axvline(x=stage1_epochs, color="gray", linestyle="--", label="Start Fine-Tuning")
    plt.title("MobileNetV2: Training vs. Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history_dict["loss"], label="Training Loss", marker="o")
    plt.plot(epochs_range, history_dict["val_loss"], label="Validation Loss", marker="s")
    if stage1_epochs < len(history_dict["loss"]):
        plt.axvline(x=stage1_epochs, color="gray", linestyle="--", label="Start Fine-Tuning")
    plt.title("MobileNetV2: Training vs. Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved MobileNetV2 curves to : {save_path}")


def train_mobilenetv2(
    processed_dir="data/processed",
    models_dir="models",
    outputs_dir="outputs",
    stage1_epochs=10,
    stage2_epochs=10,
    batch_size=32,
):
    """Run Stage 1 (feature extraction) and Stage 2 (fine-tuning) for MobileNetV2."""
    set_reproducible_seeds(SEED)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    # Load datasets with normalise=False because MobileNetV2 uses [-1, 1] scaling
    train_ds, val_ds, _, class_names = build_datasets(
        processed_dir=processed_dir,
        batch_size=batch_size,
        normalise=False,
        augment_train=True,
        seed=SEED,
    )

    # Apply MobileNetV2 preprocessing: [0, 255] -> [-1, 1]
    preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
    train_ds = train_ds.map(lambda x, y: (preprocess_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (preprocess_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    class_weights = load_class_weights(os.path.join(models_dir, "class_weights.json"))
    best_model_path = os.path.join(models_dir, "mobilenetv2_best.keras")

    # --- STAGE 1: Feature Extraction (Base Frozen) ---
    model, base_model = build_mobilenetv2(num_classes=len(class_names), freeze_base=True)
    model = compile_mobilenetv2(model, learning_rate=1e-3)

    callbacks_stage1 = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(best_model_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ]

    print("=" * 70)
    print(f"Stage 1: Feature Extraction ({len(class_names)} classes, up to {stage1_epochs} epochs)")
    print("=" * 70)
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        class_weight=class_weights,
        callbacks=callbacks_stage1,
    )

    # --- STAGE 2: Fine-Tuning (Unfreeze Top Layers, Low LR) ---
    unfreeze_for_fine_tuning(base_model, fine_tune_at=100)
    model = compile_mobilenetv2(model, learning_rate=1e-5)

    callbacks_stage2 = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(best_model_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
    ]

    actual_stage1_epochs = len(history1.history["accuracy"])
    total_epochs = actual_stage1_epochs + stage2_epochs

    print("=" * 70)
    print(f"Stage 2: Fine-Tuning (from layer 100, lr=1e-5, up to {stage2_epochs} epochs)")
    print("=" * 70)
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=actual_stage1_epochs,
        epochs=total_epochs,
        class_weight=class_weights,
        callbacks=callbacks_stage2,
    )

    # Save final model
    final_path = os.path.join(models_dir, "mobilenetv2.keras")
    model.save(final_path)
    print(f"Saved final MobileNetV2 to   : {final_path}")
    print(f"Best MobileNetV2 checkpoint  : {best_model_path}")

    # Combine Stage 1 + Stage 2 history
    combined_history = {
        key: [float(v) for v in history1.history[key]] + [float(v) for v in history2.history[key]]
        for key in history1.history
    }
    history_path = os.path.join(outputs_dir, "mobilenetv2_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=2)

    plot_mobilenet_history(
        combined_history,
        stage1_epochs=actual_stage1_epochs,
        save_path=os.path.join(outputs_dir, "mobilenetv2_training_curves.png"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNetV2 with transfer learning.")
    parser.add_argument("--processed-dir", type=str, default=os.path.join("data", "processed"))
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    train_mobilenetv2(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
    )

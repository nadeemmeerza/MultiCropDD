"""
MobileNetV2 Transfer Learning Architecture for MultiCropDD (Phase 8).

Uses MobileNetV2 pretrained on ImageNet as a feature extractor, followed by
a custom classification head for crop disease classification.
Supports both Stage 1 (frozen feature extraction) and Stage 2 (fine-tuning).
"""

import argparse
import os
import tensorflow as tf

from src.custom_cnn import resolve_num_classes


def build_mobilenetv2(num_classes, input_shape=(224, 224, 3), freeze_base=True):
    """
    Build a MobileNetV2-based transfer learning model.

    Args:
        num_classes: Number of target crop/disease classes.
        input_shape: Expected image shape (224, 224, 3).
        freeze_base: If True, freezes all MobileNetV2 layers for feature extraction.

    Returns:
        Tuple of (full_model, base_model).
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    # Load MobileNetV2 pretrained on ImageNet without its original 1000-class top layer
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )

    # Freeze pretrained weights so they are not destroyed during initial training
    base_model.trainable = not freeze_base

    # Build the full model using Keras Functional API
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Keep BatchNormalization in inference mode when base_model is frozen
    x = base_model(inputs, training=False)

    # GlobalAveragePooling2D converts 7x7x1280 feature maps into a 1280-dim vector
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="output_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="MultiCropDD_MobileNetV2")
    return model, base_model


def compile_mobilenetv2(model, learning_rate=1e-3):
    """Compile the MobileNetV2 model with Adam and SparseCategoricalCrossentropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def unfreeze_for_fine_tuning(base_model, fine_tune_at=100):
    """
    Unfreeze top layers of MobileNetV2 for fine-tuning while keeping early layers
    and BatchNormalization layers frozen for training stability.

    Args:
        base_model: The MobileNetV2 base model.
        fine_tune_at: Layer index from which to unfreeze onward.
    """
    base_model.trainable = True

    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Keep BatchNormalization layers frozen during fine-tuning
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and display MobileNetV2 summary.")
    parser.add_argument("--class-names", type=str, default=os.path.join("models", "class_names.json"))
    parser.add_argument("--num-classes", type=int, default=None)
    args = parser.parse_args()

    n_classes = resolve_num_classes(args.class_names, args.num_classes)
    model, _ = build_mobilenetv2(num_classes=n_classes, freeze_base=True)
    model = compile_mobilenetv2(model)
    model.summary()

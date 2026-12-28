"""
Custom Convolutional Neural Network (CNN) Architecture for MultiCropDD (Phase 5).

This module builds a CNN from scratch using TensorFlow/Keras to classify
healthy and diseased crop leaf images.
"""

import argparse
import json
import os
import tensorflow as tf


def build_custom_cnn(num_classes, input_shape=(224, 224, 3)):
    """
    Build a Custom CNN model from scratch for multi-class leaf disease classification.

    Args:
        num_classes: Total number of target disease/healthy classes.
        input_shape: Shape of each input RGB image (height, width, channels).

    Returns:
        An uncompiled tf.keras.Model instance.
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2 for classification.")

    model = tf.keras.Sequential(
        [
            # Explicit Input layer defining the expected image dimensions (224x224 RGB)
            tf.keras.Input(shape=input_shape, name="input_image"),

            # --- Feature Extraction Block 1: Low-level edges and colors ---
            tf.keras.layers.Conv2D(
                filters=32,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv_block1",
            ),
            tf.keras.layers.BatchNormalization(name="bn_block1"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_block1"),

            # --- Feature Extraction Block 2: Leaf textures and spots ---
            tf.keras.layers.Conv2D(
                filters=64,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv_block2",
            ),
            tf.keras.layers.BatchNormalization(name="bn_block2"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_block2"),

            # --- Feature Extraction Block 3: Disease lesions and patterns ---
            tf.keras.layers.Conv2D(
                filters=128,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv_block3",
            ),
            tf.keras.layers.BatchNormalization(name="bn_block3"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_block3"),

            # --- Feature Extraction Block 4: Higher-level semantic leaf features ---
            tf.keras.layers.Conv2D(
                filters=256,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv_block4",
            ),
            tf.keras.layers.BatchNormalization(name="bn_block4"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_block4"),

            # --- Feature Extraction Block 5: Compact spatial representation (7x7x256) ---
            tf.keras.layers.Conv2D(
                filters=256,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv_block5",
            ),
            tf.keras.layers.BatchNormalization(name="bn_block5"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_block5"),

            # --- Classification Head ---
            # Flatten converts the 3D feature maps (7x7x256) into a 1D vector
            tf.keras.layers.Flatten(name="flatten"),

            # Fully connected (Dense) layer combines all extracted features
            tf.keras.layers.Dense(256, activation="relu", name="dense_hidden"),

            # Dropout randomly disables 50% of neurons during training to reduce overfitting
            tf.keras.layers.Dropout(0.5, name="dropout"),

            # Output layer with Softmax produces probability scores summing to 1.0
            tf.keras.layers.Dense(num_classes, activation="softmax", name="output_probabilities"),
        ],
        name="MultiCropDD_CustomCNN",
    )

    return model


def compile_custom_cnn(model, learning_rate=1e-3):
    """
    Compile the Custom CNN with Adam optimiser and Sparse Categorical Cross-Entropy loss.

    Args:
        model: Uncompiled Keras model.
        learning_rate: Initial step size for the Adam optimiser.

    Returns:
        Compiled tf.keras.Model instance.
    """
    # Adam adapts the learning rate for each parameter automatically
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    # SparseCategoricalCrossentropy is used because labels are integer class IDs (0, 1, 2, ...)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model


def resolve_num_classes(class_names_path="models/class_names.json", cli_num_classes=None):
    """Determine number of classes from CLI argument or saved class_names.json."""
    if cli_num_classes is not None:
        return cli_num_classes

    if os.path.exists(class_names_path):
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        return len(class_names)

    raise FileNotFoundError(
        f"'{class_names_path}' not found and --num-classes was not provided. "
        "Run Phase 4 (src/data_preprocessing.py) first or pass --num-classes."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and display Custom CNN summary.")
    parser.add_argument(
        "--class-names",
        type=str,
        default=os.path.join("models", "class_names.json"),
        help="Path to class_names.json generated in Phase 4.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="Optional override for number of classes (useful for architecture testing).",
    )
    args = parser.parse_args()

    num_classes = resolve_num_classes(args.class_names, args.num_classes)
    cnn_model = build_custom_cnn(num_classes=num_classes)
    cnn_model = compile_custom_cnn(cnn_model)

    print("=" * 70)
    print(f"Custom CNN built for {num_classes} classes")
    print("=" * 70)
    cnn_model.summary()

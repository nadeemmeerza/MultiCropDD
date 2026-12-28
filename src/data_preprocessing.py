"""
Data Preprocessing & Splitting Module for MultiCropDD (Phase 4).

This script:
1. Splits the raw dataset into stratified Train (70%), Validation (15%), and Test (15%) sets
   BEFORE any augmentation to strictly prevent data leakage.
2. Saves the discovered class names to 'models/class_names.json'.
3. Computes balanced class weights from the training split only.
4. Provides reusable TensorFlow dataset builders that apply:
   - Image resizing to (224, 224)
   - Pixel normalisation (0 to 1)
   - Data augmentation ONLY on the training dataset
"""

import argparse
import json
import os
import random
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

# Fixed random seed for reproducibility across Python, NumPy, and TensorFlow
SEED = 42

# Standard image dimensions expected by both our Custom CNN and MobileNetV2
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def set_reproducible_seeds(seed=SEED):
    """Set random seeds across Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def find_dataset_root(base_dir):
    """Locate the directory that directly contains the class folders."""
    if not os.path.exists(base_dir):
        raise FileNotFoundError(
            f"Raw dataset directory not found: '{base_dir}'. "
            "Please complete Phase 3 and extract the PlantVillage dataset first."
        )

    color_dir = os.path.join(base_dir, "color")
    if os.path.isdir(color_dir):
        return color_dir

    return base_dir


def create_stratified_splits(
    raw_dir,
    processed_dir="data/processed",
    models_dir="models",
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=SEED,
):
    """
    Split raw images into train, val, and test folders with stratification.

    Splitting happens at the file level before any augmentation so that
    no augmented version of a training image ever leaks into val or test.

    Args:
        raw_dir: Path to raw dataset directory.
        processed_dir: Output directory where train/val/test subfolders are created.
        models_dir: Directory to save class_names.json and class_weights.json.
        train_ratio: Proportion of images for training (default 0.70).
        val_ratio: Proportion of images for validation (default 0.15).
        test_ratio: Proportion of images for testing (default 0.15).
        seed: Random seed for reproducible splitting.
    """
    set_reproducible_seeds(seed)

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    dataset_root = find_dataset_root(raw_dir)
    os.makedirs(models_dir, exist_ok=True)

    # Discover all class folders dynamically and sort alphabetically
    class_names = sorted(
        entry for entry in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, entry))
    )

    if not class_names:
        raise ValueError(f"No class folders found in '{dataset_root}'.")

    # Collect all image paths and their corresponding integer class indices
    file_paths = []
    labels = []
    for class_idx, class_name in enumerate(class_names):
        class_folder = os.path.join(dataset_root, class_name)
        for file_name in sorted(os.listdir(class_folder)):
            if file_name.lower().endswith(SUPPORTED_EXTENSIONS):
                file_paths.append(os.path.join(class_folder, file_name))
                labels.append(class_idx)

    if not file_paths:
        raise ValueError(f"No supported image files found in '{dataset_root}'.")

    print("=" * 70)
    print("MultiCropDD - Stratified Dataset Splitting")
    print("=" * 70)
    print(f"Total Classes Discovered : {len(class_names)}")
    print(f"Total Images Found       : {len(file_paths)}")

    # First split: separate Train from (Val + Test) using stratification
    temp_ratio = val_ratio + test_ratio
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths,
        labels,
        test_size=temp_ratio,
        stratify=labels,
        random_state=seed,
    )

    # Second split: divide (Val + Test) into Validation and Test
    relative_test_ratio = test_ratio / temp_ratio
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=relative_test_ratio,
        stratify=temp_labels,
        random_state=seed,
    )

    print(f"Train Images             : {len(train_paths)} ({train_ratio * 100:.0f}%)")
    print(f"Validation Images        : {len(val_paths)} ({val_ratio * 100:.0f}%)")
    print(f"Test Images              : {len(test_paths)} ({test_ratio * 100:.0f}%)")

    # Copy files into data/processed/{train,val,test}/{class_name}/
    splits = {
        "train": (train_paths, train_labels),
        "val": (val_paths, val_labels),
        "test": (test_paths, test_labels),
    }

    for split_name, (paths, split_labels) in splits.items():
        split_dir = os.path.join(processed_dir, split_name)
        if os.path.exists(split_dir):
            shutil.rmtree(split_dir)

        for class_name in class_names:
            os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)

        for src_path, label_idx in zip(paths, split_labels):
            class_name = class_names[label_idx]
            dst_path = os.path.join(split_dir, class_name, os.path.basename(src_path))
            shutil.copy2(src_path, dst_path)

    # Save class_names.json so training and prediction use the exact same label order
    class_names_path = os.path.join(models_dir, "class_names.json")
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved class names to     : {class_names_path}")

    # Compute balanced class weights ONLY from train_labels (never from val or test)
    unique_classes = np.unique(train_labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=np.array(train_labels),
    )
    class_weight_dict = {int(idx): float(round(w, 4)) for idx, w in zip(unique_classes, weights)}

    weights_path = os.path.join(models_dir, "class_weights.json")
    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump(class_weight_dict, f, indent=2)
    print(f"Saved class weights to   : {weights_path}")
    print("=" * 70)


def get_data_augmentation_layer(seed=SEED):
    """
    Create a Keras Sequential layer for training-only data augmentation.

    Augmentation artificially increases diversity (flips, slight rotations,
    zoom, and contrast) to help the model generalise better.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
            tf.keras.layers.RandomRotation(0.15, seed=seed),
            tf.keras.layers.RandomZoom(0.15, seed=seed),
            tf.keras.layers.RandomContrast(0.10, seed=seed),
        ],
        name="data_augmentation",
    )


def build_datasets(
    processed_dir="data/processed",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    normalise=True,
    augment_train=True,
    seed=SEED,
):
    """
    Load Train, Validation, and Test tf.data.Dataset objects from split folders.

    Args:
        processed_dir: Directory containing 'train', 'val', and 'test' subfolders.
        image_size: Target (height, width) to resize all images.
        batch_size: Number of images per batch.
        normalise: If True, rescales pixel values from [0, 255] to [0, 1].
                   Set False when using MobileNetV2's built-in preprocess_input.
        augment_train: If True, applies data augmentation ONLY to train_ds.
        seed: Random seed for shuffling.

    Returns:
        Tuple of (train_ds, val_ds, test_ds, class_names).
    """
    set_reproducible_seeds(seed)

    train_dir = os.path.join(processed_dir, "train")
    val_dir = os.path.join(processed_dir, "val")
    test_dir = os.path.join(processed_dir, "test")

    for folder in (train_dir, val_dir, test_dir):
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Split directory missing: '{folder}'. Run create_stratified_splits() first."
            )

    # Load images from directories and resize every image to (224, 224)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=seed,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names

    # Apply data augmentation ONLY to the training dataset (never to val or test)
    if augment_train:
        augmentation = get_data_augmentation_layer(seed=seed)
        train_ds = train_ds.map(
            lambda images, labels: (augmentation(images, training=True), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    # Normalise pixel values from [0, 255] to [0.0, 1.0] if requested
    if normalise:
        rescaling = tf.keras.layers.Rescaling(1.0 / 255.0)
        train_ds = train_ds.map(
            lambda images, labels: (rescaling(images), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        val_ds = val_ds.map(
            lambda images, labels: (rescaling(images), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        test_ds = test_ds.map(
            lambda images, labels: (rescaling(images), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    # Prefetch batches in background for smoother training performance
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create stratified train/val/test splits.")
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=os.path.join("data", "raw", "PlantVillage"),
        help="Path to raw PlantVillage dataset.",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=os.path.join("data", "processed"),
        help="Path to output train/val/test folders.",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Path to save class_names.json and class_weights.json.",
    )
    args = parser.parse_args()

    create_stratified_splits(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
    )

    # Quick smoke test to confirm datasets load and shapes are correct
    train_ds, val_ds, test_ds, classes = build_datasets(processed_dir=args.processed_dir)
    for sample_images, sample_labels in train_ds.take(1):
        print(f"Sample batch shape       : {sample_images.shape}")
        print(f"Sample pixel value range : [{sample_images.numpy().min():.3f}, {sample_images.numpy().max():.3f}]")
        print(f"Sample labels shape      : {sample_labels.shape}")
        print(f"Number of classes loaded : {len(classes)}")

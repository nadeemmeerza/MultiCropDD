"""
Dataset Exploration Script for MultiCropDD (Phase 3).

This script inspects the extracted PlantVillage dataset directory to:
1. Dynamically discover all class names (no hardcoded class assumptions).
2. Count valid and corrupted images per class.
3. Detect corrupted or unreadable image files.
4. Check image dimensions (width, height, and color channels).
5. Analyse class distribution (including healthy vs. diseased breakdown).
6. Visualise sample images and the class distribution chart.
"""

import argparse
import os
from collections import Counter
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError

# Supported image file extensions (case-insensitive)
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def find_dataset_root(base_dir):
    """
    Locate the directory that directly contains the class folders.

    Args:
        base_dir: Path provided by the user (e.g., 'data/raw/PlantVillage').

    Returns:
        Path to the directory containing class subdirectories.
    """
    if not os.path.exists(base_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: '{base_dir}'. "
            "Please download and extract the PlantVillage dataset first."
        )

    # Check if base_dir has a 'color' subfolder (common in PlantVillage archives)
    color_dir = os.path.join(base_dir, "color")
    if os.path.isdir(color_dir):
        return color_dir

    return base_dir


def is_image_valid(image_path):
    """
    Verify that an image file can be opened and decoded without corruption.

    Args:
        image_path: Full path to the image file.

    Returns:
        Tuple of (is_valid: bool, width: int or None, height: int or None, mode: str or None, error_msg: str or None).
    """
    try:
        # Step 1: Verify file integrity using Pillow without loading full pixel data
        with Image.open(image_path) as img:
            img.verify()

        # Step 2: Re-open with Pillow to read dimensions and color mode safely
        with Image.open(image_path) as img:
            width, height = img.size
            mode = img.mode

        # Step 3: Confirm OpenCV can also decode the image into a pixel array
        cv_img = cv2.imread(image_path)
        if cv_img is None or cv_img.size == 0:
            return False, None, None, None, "OpenCV returned empty image"

        return True, width, height, mode, None

    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        return False, None, None, None, str(error)


def parse_class_label(class_name):
    """
    Split a PlantVillage folder name into crop name and disease/healthy status.

    PlantVillage folders typically use the format 'Crop___Condition'.

    Args:
        class_name: Subdirectory name representing a class.

    Returns:
        Tuple of (crop_name, condition, is_healthy).
    """
    if "___" in class_name:
        crop, condition = class_name.split("___", 1)
    else:
        crop, condition = class_name, "Unknown"

    is_healthy = "healthy" in condition.lower()
    return crop.replace("_", " "), condition.replace("_", " "), is_healthy


def explore_dataset(data_dir, output_dir="outputs"):
    """
    Run full exploration on the dataset and save visualisations.

    Args:
        data_dir: Path to the dataset root directory.
        output_dir: Directory where generated plots will be saved.
    """
    dataset_root = find_dataset_root(data_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Discover all subdirectories and sort them alphabetically for consistency
    class_names = sorted(
        entry for entry in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, entry))
    )

    if not class_names:
        raise ValueError(
            f"No class subdirectories found inside '{dataset_root}'. "
            "Ensure each crop/disease class has its own folder."
        )

    print("=" * 70)
    print("MultiCropDD - PlantVillage Dataset Exploration")
    print("=" * 70)
    print(f"Dataset Path       : {os.path.abspath(dataset_root)}")
    print(f"Discovered Classes : {len(class_names)}")
    print("-" * 70)

    class_records = []
    dimension_counter = Counter()
    mode_counter = Counter()
    corrupted_files = []
    sample_images_per_class = []

    for class_name in class_names:
        class_path = os.path.join(dataset_root, class_name)
        valid_count = 0
        corrupted_count = 0
        first_valid_path = None

        # Iterate over all files in the current class directory
        for file_name in sorted(os.listdir(class_path)):
            if not file_name.lower().endswith(SUPPORTED_EXTENSIONS):
                continue

            file_path = os.path.join(class_path, file_name)
            valid, width, height, mode, err = is_image_valid(file_path)

            if valid:
                valid_count += 1
                dimension_counter[(width, height)] += 1
                mode_counter[mode] += 1
                if first_valid_path is None:
                    first_valid_path = file_path
            else:
                corrupted_count += 1
                corrupted_files.append((file_path, err))

        crop_name, condition, is_healthy = parse_class_label(class_name)
        class_records.append({
            "Class Folder": class_name,
            "Crop": crop_name,
            "Condition": condition,
            "Category": "Healthy" if is_healthy else "Diseased",
            "Valid Images": valid_count,
            "Corrupted Images": corrupted_count,
        })

        if first_valid_path is not None:
            sample_images_per_class.append((class_name, first_valid_path))

    # Build a Pandas DataFrame for clean tabular analysis
    df = pd.DataFrame(class_records)
    total_valid = int(df["Valid Images"].sum())
    total_corrupted = int(df["Corrupted Images"].sum())

    if total_valid == 0:
        raise ValueError("No valid images found in any class directory.")

    df["Percentage (%)"] = (df["Valid Images"] / total_valid * 100).round(2)

    # Print class-by-class summary
    print("\n1. CLASS DISTRIBUTION SUMMARY:")
    print(df[["Class Folder", "Category", "Valid Images", "Percentage (%)"]].to_string(index=False))

    # Print overall statistics
    healthy_classes = int((df["Category"] == "Healthy").sum())
    diseased_classes = int((df["Category"] == "Diseased").sum())
    healthy_images = int(df.loc[df["Category"] == "Healthy", "Valid Images"].sum())
    diseased_images = int(df.loc[df["Category"] == "Diseased", "Valid Images"].sum())

    min_count = int(df["Valid Images"].min())
    max_count = int(df["Valid Images"].max())
    imbalance_ratio = round(max_count / min_count, 2) if min_count > 0 else float("inf")

    print("\n2. DATASET TOTALS & BALANCE:")
    print(f"   Total Classes         : {len(class_names)}")
    print(f"   Healthy Classes       : {healthy_classes} ({healthy_images} images)")
    print(f"   Diseased Classes      : {diseased_classes} ({diseased_images} images)")
    print(f"   Total Valid Images    : {total_valid}")
    print(f"   Total Corrupted Images: {total_corrupted}")
    print(f"   Smallest Class Count  : {min_count}")
    print(f"   Largest Class Count   : {max_count}")
    print(f"   Imbalance Ratio       : {imbalance_ratio}x (max / min)")

    # Print image dimensions & color modes
    print("\n3. IMAGE DIMENSIONS & COLOR MODES (Top 10):")
    for (w, h), count in dimension_counter.most_common(10):
        print(f"   {w} x {h} pixels : {count} images")
    print(f"   Color Modes Found: {dict(mode_counter)}")

    # Print corrupted file report
    print("\n4. CORRUPTED IMAGE REPORT:")
    if corrupted_files:
        for path, reason in corrupted_files:
            print(f"   [CORRUPTED] {path} -> {reason}")
    else:
        print("   No corrupted images detected.")

    # Save class distribution bar chart
    plot_class_distribution(df, os.path.join(output_dir, "class_distribution.png"))

    # Save a grid of sample images (up to 12 classes for readability)
    plot_sample_images(sample_images_per_class[:12], os.path.join(output_dir, "sample_images.png"))

    # Save CSV report for documentation
    csv_path = os.path.join(output_dir, "dataset_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary CSV to        : {csv_path}")
    print("=" * 70)


def plot_class_distribution(df, save_path):
    """Plot and save a horizontal bar chart of image counts per class."""
    df_sorted = df.sort_values("Valid Images", ascending=True)
    plt.figure(figsize=(12, max(6, len(df_sorted) * 0.32)))

    # Color healthy classes green and diseased classes orange-red
    colors = [
        "#2ecc71" if cat == "Healthy" else "#e67e22"
        for cat in df_sorted["Category"]
    ]

    plt.barh(df_sorted["Class Folder"], df_sorted["Valid Images"], color=colors)
    plt.xlabel("Number of Images")
    plt.title("PlantVillage Class Distribution (Green = Healthy, Orange = Diseased)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved distribution chart to : {save_path}")


def plot_sample_images(sample_list, save_path):
    """Plot and save a grid of sample leaf images from discovered classes."""
    if not sample_list:
        return

    cols = 4
    rows = (len(sample_list) + cols - 1) // cols
    plt.figure(figsize=(14, rows * 3.5))

    for idx, (class_name, img_path) in enumerate(sample_list, start=1):
        img = Image.open(img_path).convert("RGB")
        plt.subplot(rows, cols, idx)
        plt.imshow(img)
        plt.title(class_name.replace("___", "\n"), fontsize=9)
        plt.axis("off")

    plt.suptitle("Sample Leaf Images from PlantVillage Dataset", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved sample images grid to : {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Explore the PlantVillage dataset.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.path.join("data", "raw", "PlantVillage"),
        help="Path to the extracted PlantVillage dataset folder.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save generated charts and summary CSV.",
    )
    args = parser.parse_args()
    explore_dataset(args.data_dir, args.output_dir)

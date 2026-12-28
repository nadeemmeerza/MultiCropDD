"""
Model Evaluation Script for MultiCropDD (Phase 7).

Evaluates a trained Keras model on the held-out test dataset and produces:
1. Overall Accuracy, Precision, Recall, and F1-score (macro & weighted)
2. Full per-class Classification Report (saved as .txt and .csv)
3. Confusion Matrix heatmap (.png)
4. Misclassified sample analysis (top confused pairs + sample error grid .png)
5. Summary metrics JSON for model comparison in Phase 8
"""

import argparse
import json
import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import tensorflow as tf

from src.data_preprocessing import BATCH_SIZE, IMAGE_SIZE


def load_test_dataset(processed_dir, preprocess_mode="rescale", batch_size=BATCH_SIZE):
    """
    Load the held-out test dataset without shuffling so file paths match predictions.

    Args:
        processed_dir: Directory containing 'test' subfolder.
        preprocess_mode: 'rescale' ([0, 1] for Custom CNN) or 'mobilenetv2' ([-1, 1]).
        batch_size: Number of images per batch.

    Returns:
        Tuple of (test_ds, class_names, file_paths).
    """
    test_dir = os.path.join(processed_dir, "test")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Test directory not found: '{test_dir}'.")

    raw_test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = raw_test_ds.class_names
    file_paths = raw_test_ds.file_paths

    if preprocess_mode == "rescale":
        rescaling = tf.keras.layers.Rescaling(1.0 / 255.0)
        test_ds = raw_test_ds.map(
            lambda x, y: (rescaling(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    elif preprocess_mode == "mobilenetv2":
        preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
        test_ds = raw_test_ds.map(
            lambda x, y: (preprocess_fn(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        raise ValueError(f"Unsupported preprocess_mode: '{preprocess_mode}'")

    test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return test_ds, class_names, file_paths


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save a confusion matrix heatmap."""
    num_classes = len(class_names)
    fig_size = max(10, int(num_classes * 0.45))
    plt.figure(figsize=(fig_size, fig_size * 0.85))

    # Show numbers inside cells when class count is manageable
    show_annot = num_classes <= 20
    sns.heatmap(
        cm,
        annot=show_annot,
        fmt="d" if show_annot else "",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix on Held-Out Test Set", fontsize=14)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to   : {save_path}")


def plot_misclassified_samples(misclassified, class_names, save_path, max_samples=12):
    """Plot a grid of sample misclassified leaf images with true vs. predicted labels."""
    if not misclassified:
        print("No misclassified samples to plot.")
        return

    samples = misclassified[:max_samples]
    cols = 4
    rows = (len(samples) + cols - 1) // cols
    plt.figure(figsize=(15, rows * 3.8))

    for idx, item in enumerate(samples, start=1):
        img = Image.open(item["file_path"]).convert("RGB")
        true_name = class_names[item["true_idx"]].replace("___", "\n")
        pred_name = class_names[item["pred_idx"]].replace("___", "\n")
        conf_pct = item["confidence"] * 100.0

        plt.subplot(rows, cols, idx)
        plt.imshow(img)
        plt.title(
            f"True: {true_name}\nPred: {pred_name} ({conf_pct:.1f}%)",
            fontsize=8,
            color="#c0392b",
        )
        plt.axis("off")

    plt.suptitle("Sample Incorrect Predictions (Test Set)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved error samples grid to : {save_path}")


def evaluate_model(
    model_path="models/custom_cnn_best.keras",
    processed_dir="data/processed",
    outputs_dir="outputs",
    prefix="custom_cnn",
    preprocess_mode="rescale",
    batch_size=BATCH_SIZE,
):
    """Run full evaluation on the held-out test dataset and save all reports."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found: '{model_path}'.")

    os.makedirs(outputs_dir, exist_ok=True)

    print("=" * 70)
    print(f"MultiCropDD - Model Evaluation ({prefix})")
    print("=" * 70)
    print(f"Model Path         : {model_path}")
    print(f"Preprocess Mode    : {preprocess_mode}")

    # 1. Load model and test dataset
    model = tf.keras.models.load_model(model_path)
    test_ds, class_names, file_paths = load_test_dataset(
        processed_dir=processed_dir,
        preprocess_mode=preprocess_mode,
        batch_size=batch_size,
    )

    # 2. Extract true integer labels
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds], axis=0)

    # 3. Generate predicted probabilities and predicted class indices
    y_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_probs, axis=1)
    confidences = np.max(y_probs, axis=1)

    # 4. Calculate overall metrics
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print("\n1. OVERALL TEST METRICS:")
    print(f"   Total Test Images  : {len(y_true)}")
    print(f"   Accuracy           : {accuracy * 100:.2f}%")
    print(f"   Macro Precision    : {macro_p * 100:.2f}%")
    print(f"   Macro Recall       : {macro_r * 100:.2f}%")
    print(f"   Macro F1-Score     : {macro_f1 * 100:.2f}%")
    print(f"   Weighted Precision : {weighted_p * 100:.2f}%")
    print(f"   Weighted Recall    : {weighted_r * 100:.2f}%")
    print(f"   Weighted F1-Score  : {weighted_f1 * 100:.2f}%")

    # 5. Per-class classification report
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    print("\n2. PER-CLASS CLASSIFICATION REPORT:")
    print(report_text)

    report_txt_path = os.path.join(outputs_dir, f"{prefix}_classification_report.txt")
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_path = os.path.join(outputs_dir, f"{prefix}_classification_report.csv")
    report_df.to_csv(report_csv_path)
    print(f"Saved classification report : {report_txt_path}")

    # 6. Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(outputs_dir, f"{prefix}_confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)

    # 7. Analyse incorrect predictions
    misclassified = []
    confused_pairs = Counter()
    for idx, (t, p, conf) in enumerate(zip(y_true, y_pred, confidences)):
        if t != p:
            misclassified.append({
                "file_path": file_paths[idx],
                "true_idx": int(t),
                "pred_idx": int(p),
                "confidence": float(conf),
            })
            confused_pairs[(class_names[t], class_names[p])] += 1

    print("\n3. INCORRECT PREDICTIONS ANALYSIS:")
    print(f"   Total Misclassified: {len(misclassified)} / {len(y_true)}")
    if confused_pairs:
        print("   Top Confused Class Pairs (True -> Predicted : Count):")
        for (true_cls, pred_cls), count in confused_pairs.most_common(10):
            print(f"     {true_cls} -> {pred_cls} : {count}")
    else:
        print("   Zero misclassifications on the test set.")

    err_grid_path = os.path.join(outputs_dir, f"{prefix}_misclassified.png")
    plot_misclassified_samples(misclassified, class_names, err_grid_path)

    # 8. Save summary metrics JSON for Phase 8 comparison
    metrics_summary = {
        "model_path": model_path,
        "preprocess_mode": preprocess_mode,
        "total_test_images": int(len(y_true)),
        "total_misclassified": int(len(misclassified)),
        "accuracy": round(accuracy, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1": round(float(weighted_f1), 6),
    }
    metrics_path = os.path.join(outputs_dir, f"{prefix}_eval_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Saved metrics summary to    : {metrics_path}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test set.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.path.join("models", "custom_cnn_best.keras"),
        help="Path to the saved .keras model file.",
    )
    parser.add_argument("--processed-dir", type=str, default=os.path.join("data", "processed"))
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--prefix", type=str, default="custom_cnn")
    parser.add_argument(
        "--preprocess-mode",
        type=str,
        choices=["rescale", "mobilenetv2"],
        default="rescale",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        processed_dir=args.processed_dir,
        outputs_dir=args.outputs_dir,
        prefix=args.prefix,
        preprocess_mode=args.preprocess_mode,
        batch_size=args.batch_size,
    )

"""
Model Comparison Script for MultiCropDD (Phase 8).

Compares Custom CNN and MobileNetV2 using their evaluation JSON files
on the exact same held-out test set, plots a side-by-side chart,
and records the winning model configuration in 'models/best_model_info.json'.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np


def compare_models(
    cnn_metrics_path="outputs/custom_cnn_eval_metrics.json",
    mobilenet_metrics_path="outputs/mobilenetv2_eval_metrics.json",
    outputs_dir="outputs",
    models_dir="models",
):
    """Compare Custom CNN and MobileNetV2 test metrics and select the better model."""
    for path in (cnn_metrics_path, mobilenet_metrics_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Metrics file not found: '{path}'. Run src/evaluate.py for both models first."
            )

    with open(cnn_metrics_path, "r", encoding="utf-8") as f:
        cnn = json.load(f)
    with open(mobilenet_metrics_path, "r", encoding="utf-8") as f:
        mobilenet = json.load(f)

    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1-Score"),
        ("weighted_f1", "Weighted F1-Score"),
    ]

    print("=" * 70)
    print("MultiCropDD - Fair Test-Set Comparison (Custom CNN vs. MobileNetV2)")
    print("=" * 70)
    print(f"{'Metric':<22} {'Custom CNN':>15} {'MobileNetV2':>15}")
    print("-" * 70)
    for key, label in metrics:
        print(f"{label:<22} {cnn[key]*100:>14.2f}% {mobilenet[key]*100:>14.2f}%")
    print("-" * 70)

    # Select winner based on Macro F1-Score (tie-breaker: Accuracy)
    if (mobilenet["macro_f1"], mobilenet["accuracy"]) >= (cnn["macro_f1"], cnn["accuracy"]):
        winner = mobilenet
        winner_name = "MobileNetV2"
    else:
        winner = cnn
        winner_name = "Custom CNN"

    print(f"Selected Best Model : {winner_name} ({winner['model_path']})")

    best_info = {
        "selected_model_name": winner_name,
        "model_path": winner["model_path"],
        "preprocess_mode": winner["preprocess_mode"],
        "accuracy": winner["accuracy"],
        "macro_f1": winner["macro_f1"],
    }
    best_info_path = os.path.join(models_dir, "best_model_info.json")
    with open(best_info_path, "w", encoding="utf-8") as f:
        json.dump(best_info, f, indent=2)
    print(f"Saved selection to  : {best_info_path}")

    # Plot comparison bar chart
    labels = [label for _, label in metrics]
    cnn_vals = [cnn[key] * 100 for key, _ in metrics]
    mob_vals = [mobilenet[key] * 100 for key, _ in metrics]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, cnn_vals, width, label="Custom CNN", color="#3498db")
    plt.bar(x + width / 2, mob_vals, width, label="MobileNetV2", color="#2ecc71")
    plt.ylabel("Score (%)")
    plt.title("Custom CNN vs. MobileNetV2 on Held-Out Test Set")
    plt.xticks(x, labels, rotation=15)
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    chart_path = os.path.join(outputs_dir, "model_comparison.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved comparison chart : {chart_path}")
    print("=" * 70)


if __name__ == "__main__":
    compare_models()

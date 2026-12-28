"""
Disease Prediction Module for MultiCropDD (Phase 9).

Loads the selected best trained model (from models/best_model_info.json)
and class labels (models/class_names.json), validates uploaded leaf images,
applies the exact preprocessing used during training, and returns top predictions
with confidence scores.
"""

import argparse
import io
import json
import os
import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

from src.data_exploration import parse_class_label
from src.data_preprocessing import IMAGE_SIZE

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB limit
MIN_IMAGE_DIM = 32  # Minimum width/height in pixels
LOW_CONFIDENCE_THRESHOLD = 60.0  # Percentage below which we warn the user


def load_predictor_config(
    best_info_path="models/best_model_info.json",
    class_names_path="models/class_names.json",
):
    """Load the selected model metadata and ordered class names."""
    if not os.path.exists(class_names_path):
        raise FileNotFoundError(
            f"Class names file not found: '{class_names_path}'. Run Phase 4 first."
        )

    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if os.path.exists(best_info_path):
        with open(best_info_path, "r", encoding="utf-8") as f:
            best_info = json.load(f)
        model_path = best_info["model_path"]
        preprocess_mode = best_info["preprocess_mode"]
        model_name = best_info.get("selected_model_name", "Selected Model")
    else:
        # Fallback if best_model_info.json has not been generated yet
        model_path = os.path.join("models", "mobilenetv2_best.keras")
        preprocess_mode = "mobilenetv2"
        model_name = "MobileNetV2"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model file not found: '{model_path}'.")

    return model_path, preprocess_mode, model_name, class_names


class DiseasePredictor:
    """Reusable predictor that loads the trained Keras model once and serves predictions."""

    def __init__(
        self,
        best_info_path="models/best_model_info.json",
        class_names_path="models/class_names.json",
    ):
        (
            self.model_path,
            self.preprocess_mode,
            self.model_name,
            self.class_names,
        ) = load_predictor_config(best_info_path, class_names_path)

        # Load the trained Keras model once into memory (compile=False speeds up inference loading)
        self.model = tf.keras.models.load_model(self.model_path, compile=False)

    def validate_and_load_image(self, image_source, filename=None):
        """
        Safely validate an image from a file path or byte stream and return an RGB PIL Image.

        Args:
            image_source: File path (str/Path) or file-like object (e.g., BytesIO / UploadedFile).
            filename: Optional original filename for extension checking.

        Returns:
            PIL.Image.Image in RGB mode.
        """
        # 1. Extension check if a path or filename is available
        name_to_check = filename or (image_source if isinstance(image_source, str) else None)
        if name_to_check:
            _, ext = os.path.splitext(str(name_to_check).lower())
            if ext and ext not in ALLOWED_EXTENSIONS:
                raise ValueError(
                    f"Unsupported file format '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                )

        # 2. Read raw bytes safely and check file size
        if isinstance(image_source, str):
            if not os.path.exists(image_source):
                raise FileNotFoundError(f"Image file not found: '{image_source}'")
            file_size = os.path.getsize(image_source)
            if file_size == 0 or file_size > MAX_IMAGE_BYTES:
                raise ValueError("Image file is empty or exceeds the 15 MB size limit.")
            with open(image_source, "rb") as f:
                raw_bytes = f.read()
        else:
            raw_bytes = image_source.read()
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
                raise ValueError("Uploaded image is empty or exceeds the 15 MB size limit.")

        # 3. Verify image integrity and convert to RGB
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img_check:
                img_check.verify()

            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb_img = img.convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

        # 4. Reject tiny/unusable images
        width, height = rgb_img.size
        if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
            raise ValueError(
                f"Image resolution ({width}x{height}) is too small. Minimum required is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}."
            )

        return rgb_img

    def preprocess_image(self, rgb_img):
        """
        Resize and normalise the PIL RGB image using the exact training preprocessing.

        Args:
            rgb_img: Validated PIL.Image.Image in RGB mode.

        Returns:
            Preprocessed NumPy batch array of shape (1, 224, 224, 3).
        """
        resized = rgb_img.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        img_array = np.asarray(resized, dtype=np.float32)

        # Add batch dimension -> (1, 224, 224, 3)
        batch = np.expand_dims(img_array, axis=0)

        if self.preprocess_mode == "mobilenetv2":
            # Scales [0, 255] -> [-1.0, 1.0], matching MobileNetV2 training
            batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
        elif self.preprocess_mode == "rescale":
            # Scales [0, 255] -> [0.0, 1.0], matching Custom CNN training
            batch = batch / 255.0
        else:
            raise ValueError(f"Unsupported preprocess_mode: '{self.preprocess_mode}'")

        return batch

    def predict(self, image_source, filename=None, top_k=3):
        """
        Validate, preprocess, and predict the crop disease for an uploaded image.

        Returns:
            Dictionary with predicted class, crop, condition, health status,
            confidence (%), top_k predictions, and low_confidence_warning flag.
        """
        rgb_img = self.validate_and_load_image(image_source, filename=filename)
        input_batch = self.preprocess_image(rgb_img)

        # Direct forward pass is faster than model.predict() for single-image inference
        probabilities = self.model(input_batch, training=False).numpy()[0]

        # Sort indices from highest probability to lowest
        top_indices = np.argsort(probabilities)[::-1][:top_k]

        top_predictions = []
        for idx in top_indices:
            raw_label = self.class_names[int(idx)]
            crop, condition, is_healthy = parse_class_label(raw_label)
            top_predictions.append({
                "class_name": raw_label,
                "crop": crop,
                "condition": condition,
                "is_healthy": is_healthy,
                "confidence": round(float(probabilities[int(idx)]) * 100.0, 2),
            })

        best = top_predictions[0]
        return {
            "model_name": self.model_name,
            "class_name": best["class_name"],
            "crop": best["crop"],
            "condition": best["condition"],
            "is_healthy": best["is_healthy"],
            "confidence": best["confidence"],
            "low_confidence_warning": best["confidence"] < LOW_CONFIDENCE_THRESHOLD,
            "top_predictions": top_predictions,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict crop leaf disease from an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to a crop leaf image.")
    args = parser.parse_args()

    predictor = DiseasePredictor()
    result = predictor.predict(args.image)

    print("=" * 65)
    print(f"Model Used       : {result['model_name']}")
    print(f"Predicted Crop   : {result['crop']}")
    print(f"Condition        : {result['condition']}")
    print(f"Health Status    : {'Healthy' if result['is_healthy'] else 'Diseased'}")
    print(f"Confidence       : {result['confidence']:.2f}%")
    if result["low_confidence_warning"]:
        print("Warning          : Low confidence! Image may be unclear or outside supported crops.")
    print("-" * 65)
    print("Top-3 Predictions:")
    for rank, item in enumerate(result["top_predictions"], start=1):
        print(f"  {rank}. {item['crop']} - {item['condition']} ({item['confidence']:.2f}%)")
    print("=" * 65)

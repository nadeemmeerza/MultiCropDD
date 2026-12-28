"""
Automated Test Suite for MultiCropDD (Phase 13).

Covers:
1. Unit Testing (label parsing, password hashing, translations, disease info)
2. Database & Authentication Testing (registration, login, SQL injection safety, history)
3. Invalid Input & Image Validation Testing (bad extension, corrupted bytes, tiny image)
4. Model Prediction & Integration Testing (real test-set image -> prediction -> DB save)
"""

import io
import os
import tempfile
import unittest
from PIL import Image

from src import database as db
from src.data_exploration import parse_class_label
from src.disease_info import get_disease_info
from src.predict import DiseasePredictor
from src.translations import get_text


class TestUnitHelpers(unittest.TestCase):
    """Unit tests for helper functions."""

    def test_parse_class_label_diseased(self):
        crop, condition, is_healthy = parse_class_label("Tomato___Early_blight")
        self.assertEqual(crop, "Tomato")
        self.assertEqual(condition, "Early blight")
        self.assertFalse(is_healthy)

    def test_parse_class_label_healthy(self):
        crop, condition, is_healthy = parse_class_label("Potato___healthy")
        self.assertEqual(crop, "Potato")
        self.assertEqual(condition, "healthy")
        self.assertTrue(is_healthy)

    def test_password_hashing_salted(self):
        h1 = db.hash_password("MyPass123")
        h2 = db.hash_password("MyPass123")
        self.assertNotEqual(h1, h2)
        self.assertTrue(db.verify_password("MyPass123", h1))
        self.assertFalse(db.verify_password("WrongPass", h1))

    def test_disease_info_and_translations(self):
        info_en = get_disease_info("Tomato___Late_blight", lang="en")
        info_hi = get_disease_info("Tomato___Late_blight", lang="hi")
        self.assertIn("Late blight", info_en["condition"])
        self.assertTrue(len(info_hi["description"]) > 10)
        self.assertEqual(get_text("en", "nav_home"), "Home")
        self.assertIn("होम", get_text("hi", "nav_home"))


class TestDatabaseAndAuth(unittest.TestCase):
    """Database and authentication tests using an isolated temporary SQLite file."""

    def setUp(self):
        fd, self.temp_db = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        db.init_db(self.temp_db)

    def tearDown(self):
        if os.path.exists(self.temp_db):
            os.remove(self.temp_db)

    def test_register_and_duplicate_rejection(self):
        ok, _ = db.register_user("alice", "alice@example.com", "pass123", db_path=self.temp_db)
        self.assertTrue(ok)
        ok_dup, _ = db.register_user("alice", "alice@example.com", "pass123", db_path=self.temp_db)
        self.assertFalse(ok_dup)

    def test_invalid_registration_inputs(self):
        ok_short, _ = db.register_user("ab", "a@b.com", "pass123", db_path=self.temp_db)
        ok_email, _ = db.register_user("bob", "invalid_email", "pass123", db_path=self.temp_db)
        ok_pw, _ = db.register_user("bob", "bob@example.com", "123", db_path=self.temp_db)
        self.assertFalse(ok_short)
        self.assertFalse(ok_email)
        self.assertFalse(ok_pw)

    def test_authentication_and_sql_injection_safety(self):
        db.register_user("charlie", "charlie@example.com", "secret99", db_path=self.temp_db)
        ok, user, _ = db.authenticate_user("charlie", "secret99", db_path=self.temp_db)
        self.assertTrue(ok)
        self.assertEqual(user["username"], "charlie")

        ok_bad, _, _ = db.authenticate_user("charlie", "wrong", db_path=self.temp_db)
        self.assertFalse(ok_bad)

        ok_sqli, _, _ = db.authenticate_user("' OR '1'='1", "anything", db_path=self.temp_db)
        self.assertFalse(ok_sqli)

    def test_save_and_fetch_prediction(self):
        db.register_user("dave", "dave@example.com", "secret99", db_path=self.temp_db)
        _, user, _ = db.authenticate_user("dave", "secret99", db_path=self.temp_db)
        db.save_prediction(
            user["user_id"], "uploads/sample.jpg", "Apple", "Apple scab", 95.4, db_path=self.temp_db
        )
        rows = db.get_user_predictions(user["user_id"], db_path=self.temp_db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["crop_name"], "Apple")


class TestPredictorAndIntegration(unittest.TestCase):
    """Image validation, model inference, and DB integration tests."""

    @classmethod
    def setUpClass(cls):
        cls.predictor = DiseasePredictor()

    def test_invalid_extension_rejected(self):
        buf = io.BytesIO(b"not an image")
        with self.assertRaises(ValueError):
            self.predictor.validate_and_load_image(buf, filename="notes.txt")

    def test_corrupted_image_rejected(self):
        buf = io.BytesIO(b"corrupted_binary_data_12345")
        with self.assertRaises(ValueError):
            self.predictor.validate_and_load_image(buf, filename="bad.jpg")

    def test_tiny_image_rejected(self):
        tiny = Image.new("RGB", (16, 16), color=(0, 128, 0))
        buf = io.BytesIO()
        tiny.save(buf, format="JPEG")
        buf.seek(0)
        with self.assertRaises(ValueError):
            self.predictor.validate_and_load_image(buf, filename="tiny.jpg")

    def test_end_to_end_prediction_and_db_save(self):
        # Find one real test image from data/processed/test if present
        test_img_path = None
        test_root = os.path.join("data", "processed", "test")
        if os.path.isdir(test_root):
            for cls_dir in sorted(os.listdir(test_root)):
                full_dir = os.path.join(test_root, cls_dir)
                if os.path.isdir(full_dir):
                    files = [f for f in os.listdir(full_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
                    if files:
                        test_img_path = os.path.join(full_dir, files[0])
                        break

        if test_img_path is None:
            self.skipTest("No test image found in data/processed/test.")

        result = self.predictor.predict(test_img_path)
        self.assertIn("class_name", result)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 100.0)
        self.assertEqual(len(result["top_predictions"]), 3)

        # Integration: store result in temporary SQLite database
        fd, temp_db = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            db.init_db(temp_db)
            db.register_user("integ_user", "integ@example.com", "pass123", db_path=temp_db)
            _, user, _ = db.authenticate_user("integ_user", "pass123", db_path=temp_db)
            db.save_prediction(
                user["user_id"],
                test_img_path,
                result["crop"],
                result["condition"],
                result["confidence"],
                db_path=temp_db,
            )
            history = db.get_user_predictions(user["user_id"], db_path=temp_db)
            self.assertEqual(len(history), 1)
        finally:
            if os.path.exists(temp_db):
                os.remove(temp_db)


if __name__ == "__main__":
    unittest.main(verbosity=2)

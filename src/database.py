"""
SQLite Database & Authentication Module for MultiCropDD (Phase 11).

Manages:
1. Database schema creation ('users' and 'predictions' tables)
2. Secure password hashing (PBKDF2-HMAC-SHA256 with random salt)
3. User registration & login authentication
4. Saving and retrieving prediction history using parameterised SQL queries
"""

import hashlib
import hmac
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DEFAULT_DB_PATH = os.path.join("data", "multicropdd.db")


@contextmanager
def get_connection(db_path=DEFAULT_DB_PATH):
    """Create and yield an SQLite connection with foreign keys enabled, closing it on exit."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path=DEFAULT_DB_PATH):
    """Create the 'users' and 'predictions' tables if they do not already exist."""
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    image_ref TEXT NOT NULL,
                    crop_name TEXT NOT NULL,
                    predicted_disease TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    prediction_timestamp TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_predictions_user_id
                ON predictions(user_id);
                """
            )
            conn.commit()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to initialise database: {exc}") from exc


def hash_password(password):
    """
    Hash a plain-text password using PBKDF2-HMAC-SHA256 with a random 16-byte salt.

    Returns:
        String formatted as '<salt_hex>$<hash_hex>'.
    """
    salt = os.urandom(16)
    derived_key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return f"{salt.hex()}${derived_key.hex()}"


def verify_password(password, stored_hash):
    """Verify a plain-text password against a stored '<salt_hex>$<hash_hex>' string."""
    try:
        salt_hex, expected_hex = stored_hash.split("$", 1)
        salt = bytes.fromhex(salt_hex)
        derived_key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
        return hmac.compare_digest(derived_key.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def register_user(username, email, password, db_path=DEFAULT_DB_PATH):
    """
    Register a new user with validated inputs and hashed password.

    Returns:
        Tuple of (success: bool, message: str).
    """
    username = username.strip()
    email = email.strip().lower()

    if len(username) < 3:
        return False, "Username must be at least 3 characters long."
    if "@" not in email or "." not in email:
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    password_hash = hash_password(password)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO users (username, email, password_hash, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (username, email, password_hash, created_at),
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_predictions_user_id
                ON predictions(user_id);
                """
            )
            conn.commit()
        return True, "Account created successfully."
    except sqlite3.IntegrityError:
        return False, "Username or email is already registered."
    except sqlite3.Error as exc:
        return False, f"Database error during registration: {exc}"


def authenticate_user(identifier, password, db_path=DEFAULT_DB_PATH):
    """
    Authenticate a user by username or email and password.

    Returns:
        Tuple of (success: bool, user_dict_or_none, message: str).
    """
    identifier = identifier.strip()
    if not identifier or not password:
        return False, None, "Please enter both username/email and password."

    try:
        with get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT user_id, username, email, password_hash
                FROM users
                WHERE username = ? OR email = ?;
                """,
                (identifier, identifier.lower()),
            ).fetchone()

        if row is None or not verify_password(password, row["password_hash"]):
            return False, None, "Invalid username/email or password."

        return (
            True,
            {
                "user_id": row["user_id"],
                "username": row["username"],
                "email": row["email"],
            },
            "Login successful.",
        )
    except sqlite3.Error as exc:
        return False, None, f"Database error during login: {exc}"


def save_prediction(
    user_id,
    image_ref,
    crop_name,
    predicted_disease,
    confidence_score,
    db_path=DEFAULT_DB_PATH,
):
    """Save a prediction record for the logged-in user."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    user_id, image_ref, crop_name, predicted_disease,
                    confidence_score, prediction_timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (user_id, image_ref, crop_name, predicted_disease, float(confidence_score), timestamp),
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_predictions_user_id
                ON predictions(user_id);
                """
            )
            conn.commit()
        return True
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to save prediction: {exc}") from exc


def get_user_predictions(user_id, limit=100, db_path=DEFAULT_DB_PATH):
    """Retrieve prediction history for a specific user, newest first."""
    try:
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT prediction_id, image_ref, crop_name, predicted_disease,
                       confidence_score, prediction_timestamp
                FROM predictions
                WHERE user_id = ?
                ORDER BY prediction_id DESC
                LIMIT ?;
                """,
                (user_id, int(limit)),
            ).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to fetch prediction history: {exc}") from exc

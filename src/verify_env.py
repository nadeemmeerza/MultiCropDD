"""
Environment Verification Script for MultiCropDD.

This script imports all required libraries for the project,
prints their installed versions, and checks TensorFlow availability.
"""

# Import sys to display the active Python version
import sys

def verify_environment():
    """Verify that all required project dependencies are installed and importable."""
    print("=" * 60)
    print("MultiCropDD - Environment Verification")
    print("=" * 60)
    print(f"Python Version: {sys.version}")
    print("-" * 60)

    # List of (package_import_name, display_name) tuples to test
    packages = [
        ("tensorflow", "TensorFlow"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
        ("sklearn", "Scikit-learn"),
        ("streamlit", "Streamlit"),
        ("sqlite3", "SQLite3 (Built-in)"),
    ]

    all_ok = True

    for module_name, display_name in packages:
        try:
            # Dynamically import each module to confirm it is installed
            module = __import__(module_name)

            # Retrieve the version attribute if available
            version = getattr(module, "__version__", None)
            if version is None and module_name == "sqlite3":
                version = module.sqlite_version

            print(f"[OK] {display_name:<22} Version: {version}")
        except ImportError as error:
            # Report any missing or broken package without crashing
            print(f"[FAIL] {display_name:<20} Error: {error}")
            all_ok = False

    print("-" * 60)

    # Perform a quick TensorFlow tensor operation to confirm it runs properly
    if all_ok:
        import tensorflow as tf

        # Check whether any GPUs are visible (expected: 0 on local Windows CPU, 1 on Colab GPU)
        gpus = tf.config.list_physical_devices("GPU")
        print(f"TensorFlow GPUs detected: {len(gpus)}")

        # Run a simple tensor addition to verify TensorFlow execution
        sample_tensor = tf.constant([1, 2, 3]) + tf.constant([4, 5, 6])
        print(f"TensorFlow test computation: {sample_tensor.numpy()}")
        print("=" * 60)
        print("SUCCESS: All dependencies are installed and working!")
    else:
        print("=" * 60)
        print("ERROR: Some packages failed to import. Please install requirements.txt.")

    print("=" * 60)


if __name__ == "__main__":
    verify_environment()

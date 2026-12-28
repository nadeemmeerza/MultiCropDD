"""
Lightweight shared utility helpers for MultiCropDD.
"""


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

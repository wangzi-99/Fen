"""Runtime fixes for the packaged spectrometer application."""
import os
import sys


def _prepend_path(path):
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)


if hasattr(sys, "_MEIPASS"):
    _prepend_path(sys._MEIPASS)
    os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.path.expanduser("~"), "Documents", "分光计图像识别系统"))
    os.environ.setdefault("ULTRALYTICS_SETTINGS", os.path.join(os.path.expanduser("~"), "Documents", "分光计图像识别系统", "ultralytics_settings.json"))

try:
    import einops
    import functorch

    if not hasattr(functorch, "einops"):
        sys.modules["functorch.einops"] = einops
except Exception:
    pass

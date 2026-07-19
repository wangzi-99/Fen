import cv2
import numpy as np
import base64
import io
from PIL import Image
from PIL import ImageOps
import json
import math
import os
import sys
import threading
import time


MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(MODULE_DIR)
DOCUMENTS_PATH = os.path.join(os.path.expanduser("~"), "Documents", "分光计图像识别系统")
LOG_PATH = os.path.join(DOCUMENTS_PATH, "recognition.log")
LAST_MODEL_ERROR = ""


def log_message(message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{timestamp} {message}"
    print(message)
    try:
        os.makedirs(DOCUMENTS_PATH, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")
    except Exception:
        pass


# 修复 functorch.einops 导入问题
try:
    import functorch
    import einops
    # 如果 functorech.einops 不存在，创建别名
    if not hasattr(functorch, 'einops'):
        sys.modules['functorch.einops'] = einops
        log_message("[修复] 已创建 functorch.einops 别名")
except ImportError as e:
    log_message(f"[修复] 警告: {str(e)}")

# ====================== 配置参数 ======================
MAIN_SCALE_ROI = (0, 760, 1920, 320)
VERNIER_SCALE_ROI = (420, 360, 1160, 320)
VERNIER_TOTAL_GRIDS = 30
VERNIER_PRECISION = 1
MAIN_SCALE_DIVISION_DEGREE = 0.5
FULL_CIRCLE_MINUTES = 360 * 60
CONF_THRESHOLD = 0.5
VERNIER_ZERO_CONF_THRESHOLD = 0.5
DIGIT_MERGE_THRESHOLD = 80
Y_LINE_THRESHOLD = 30
DEFAULT_PX_PER_DEGREE = 40.0
MAIN_BASE_BOUNDARY_EPSILON_DEGREE = 2.0 / 60.0
MIN_IMAGE_WIDTH = 640
MIN_IMAGE_HEIGHT = 480
REFERENCE_IMAGE_WIDTH = 1920
REFERENCE_IMAGE_HEIGHT = 1080
PREDICT_IMAGE_SIZE = 960
MAIN_DIGIT_PREDICT_IMAGE_SIZE = 1280
MAIN_DIGIT_CONF_THRESHOLD = 0.18
ALLOW_SINGLE_ANCHOR_MAIN_READING = True
MAIN_UNIT_BOUNDARY_EPSILON_DEGREE = 1.0 / 60.0
DEFAULT_MAX_IMAGE_BYTES = 12 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 12_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "BMP"}

DEFAULT_CAMERA_PROFILES = {
    "default": {
        "name": "默认表盘",
        "reference_size": [REFERENCE_IMAGE_WIDTH, REFERENCE_IMAGE_HEIGHT],
        "main_roi": list(MAIN_SCALE_ROI),
        "vernier_roi": list(VERNIER_SCALE_ROI),
        "vernier_direction": 0,
        "main_direction": 1,
    },
    "camera_1": {
        "name": "右视场表盘",
        "reference_size": [REFERENCE_IMAGE_WIDTH, REFERENCE_IMAGE_HEIGHT],
        "main_roi": list(MAIN_SCALE_ROI),
        "vernier_roi": list(VERNIER_SCALE_ROI),
        "vernier_direction": 0,
        "main_direction": 1,
    },
    "camera_2": {
        "name": "左视场表盘",
        "reference_size": [REFERENCE_IMAGE_WIDTH, REFERENCE_IMAGE_HEIGHT],
        "main_roi": list(MAIN_SCALE_ROI),
        "vernier_roi": list(VERNIER_SCALE_ROI),
        "vernier_direction": 0,
        "main_direction": 1,
    },
    "upload": {
        "name": "导入图片",
        "reference_size": [REFERENCE_IMAGE_WIDTH, REFERENCE_IMAGE_HEIGHT],
        "main_roi": list(MAIN_SCALE_ROI),
        "vernier_roi": list(VERNIER_SCALE_ROI),
        "vernier_direction": 0,
        "main_direction": 1,
    },
}


def get_recognition_config_path():
    configured = os.environ.get("SPECTROMETER_DIAL_RECOGNITION_CONFIG")
    if configured:
        return configured
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(DOCUMENTS_PATH, "数据存储", "系统配置", "dial_recognition_config.json")
    return os.path.join(PROJECT_ROOT, "数据存储", "系统配置", "dial_recognition_config.json")


def default_recognition_config():
    return {
        "version": 1,
        "max_image_bytes": DEFAULT_MAX_IMAGE_BYTES,
        "max_image_pixels": DEFAULT_MAX_IMAGE_PIXELS,
        "profiles": DEFAULT_CAMERA_PROFILES,
    }


def load_recognition_config():
    config_path = get_recognition_config_path()
    default_config = default_recognition_config()
    try:
        if not os.path.exists(config_path):
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(default_config, config_file, ensure_ascii=False, indent=2)
            log_message(f"[配置] 已创建表盘识别配置: {config_path}")
            return default_config

        with open(config_path, "r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
        if not isinstance(loaded, dict):
            raise ValueError("配置文件不是 JSON 对象")

        merged = dict(default_config)
        for key in ("version", "max_image_bytes", "max_image_pixels"):
            if key in loaded:
                merged[key] = loaded[key]

        loaded_profiles = loaded.get("profiles", {})
        if isinstance(loaded_profiles, dict):
            profiles = {}
            for profile_key, defaults in DEFAULT_CAMERA_PROFILES.items():
                override = loaded_profiles.get(profile_key, {})
                profiles[profile_key] = {
                    **defaults,
                    **(override if isinstance(override, dict) else {}),
                }
            for profile_key, override in loaded_profiles.items():
                if profile_key not in profiles and isinstance(override, dict):
                    profiles[profile_key] = override
            merged["profiles"] = profiles

        return merged
    except Exception as e:
        log_message(f"[配置] 表盘识别配置加载失败，使用默认值: {str(e)}")
        return default_config


def parse_roi(value, fallback):
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            roi = tuple(float(item) for item in value)
            if roi[2] > 0 and roi[3] > 0:
                return roi
        except (TypeError, ValueError):
            pass
    return tuple(float(item) for item in fallback)


def parse_reference_size(value, fallback=(REFERENCE_IMAGE_WIDTH, REFERENCE_IMAGE_HEIGHT)):
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            width, height = int(value[0]), int(value[1])
            if width > 0 and height > 0:
                return [width, height]
        except (TypeError, ValueError):
            pass
    return [int(fallback[0]), int(fallback[1])]


def build_camera_profiles(config):
    profiles = {}
    raw_profiles = config.get("profiles", {}) if isinstance(config, dict) else {}
    for profile_key, defaults in DEFAULT_CAMERA_PROFILES.items():
        raw = raw_profiles.get(profile_key, {}) if isinstance(raw_profiles, dict) else {}
        if not isinstance(raw, dict):
            raw = {}
        profile = {**defaults, **raw}
        profile["main_roi"] = parse_roi(profile.get("main_roi"), defaults["main_roi"])
        profile["vernier_roi"] = parse_roi(profile.get("vernier_roi"), defaults["vernier_roi"])
        profile["reference_size"] = parse_reference_size(
            profile.get("reference_size"),
            defaults.get("reference_size", [REFERENCE_IMAGE_WIDTH, REFERENCE_IMAGE_HEIGHT]),
        )
        profile["main_direction"] = int(profile.get("main_direction", defaults["main_direction"]))
        profile["vernier_direction"] = int(profile.get("vernier_direction", defaults["vernier_direction"]))
        profiles[profile_key] = profile
    return profiles


DIAL_RECOGNITION_CONFIG = load_recognition_config()
MAX_IMAGE_BYTES = max(1024 * 1024, int(DIAL_RECOGNITION_CONFIG.get("max_image_bytes", DEFAULT_MAX_IMAGE_BYTES)))
MAX_IMAGE_PIXELS = max(
    MIN_IMAGE_WIDTH * MIN_IMAGE_HEIGHT,
    int(DIAL_RECOGNITION_CONFIG.get("max_image_pixels", DEFAULT_MAX_IMAGE_PIXELS)),
)
CAMERA_PROFILES = build_camera_profiles(DIAL_RECOGNITION_CONFIG)
RECOGNITION_LOCK = threading.Lock()


def get_resource_path(relative_path):
    if hasattr(sys, "_MEIPASS"):
        bundle_path = os.path.join(sys._MEIPASS, os.path.basename(MODULE_DIR), relative_path)
        if os.path.exists(bundle_path):
            return bundle_path
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(MODULE_DIR, relative_path)


def choose_yolo_model_path():
    for filename in ("best_dial_digits.pt", "best.pt", "yolov8n.pt"):
        candidate = get_resource_path(filename)
        if os.path.exists(candidate):
            return candidate
    return get_resource_path("best.pt")


YOLO_MODEL_PATH = choose_yolo_model_path()
log_message(f"[模型] YOLO模型路径: {YOLO_MODEL_PATH}")
model = None


def load_model():
    global model, LAST_MODEL_ERROR
    if model is not None:
        return model
    
    try:
        LAST_MODEL_ERROR = ""
        # 尝试修复导入路径问题
        try:
            import torch
            log_message(f"[模型] PyTorch版本: {torch.__version__}")
        except Exception as e:
            log_message(f"[模型] PyTorch警告: {str(e)}")
        
        try:
            import einops
            log_message("[模型] einops已加载")
        except Exception as e:
            log_message(f"[模型] einops警告: {str(e)}")
        
        try:
            import functorch
            log_message("[模型] functorch已加载")
        except Exception as e:
            log_message(f"[模型] functorch警告: {str(e)}")
        
        if not os.path.exists(YOLO_MODEL_PATH):
            raise FileNotFoundError(f"模型文件不存在: {YOLO_MODEL_PATH}")

        from ultralytics import YOLO
        model = YOLO(YOLO_MODEL_PATH)
        log_message("[模型] YOLO模型加载成功")
        return model
    except Exception as e:
        import traceback
        LAST_MODEL_ERROR = str(e)
        log_message(f"[模型] YOLO模型加载失败: {str(e)}")
        log_message(f"[模型] 当前模型路径: {YOLO_MODEL_PATH}")
        log_message(f"[模型] 模型文件存在: {os.path.exists(YOLO_MODEL_PATH)}")
        log_message(f"[模型] 详细错误: {traceback.format_exc()}")
        return None


def normalize_recognition_type(recognition_type):
    value = str(recognition_type or "default").strip().lower()
    aliases = {
        "1": "camera_1",
        "right": "camera_1",
        "camera1": "camera_1",
        "camera_1": "camera_1",
        "表盘右": "camera_1",
        "2": "camera_2",
        "left": "camera_2",
        "camera2": "camera_2",
        "camera_2": "camera_2",
        "表盘左": "camera_2",
        "import": "upload",
        "upload": "upload",
        "导入": "upload",
    }
    return aliases.get(value, value if value in CAMERA_PROFILES else "default")


def clamp_roi(roi, width, height):
    x, y, w, h = roi
    x = int(max(0, min(width - 1, round(x))))
    y = int(max(0, min(height - 1, round(y))))
    right = int(max(x + 1, min(width, round(x + w))))
    bottom = int(max(y + 1, min(height, round(y + h))))
    return (x, y, right - x, bottom - y)


def scale_roi_to_image(roi, width, height, reference_width=REFERENCE_IMAGE_WIDTH, reference_height=REFERENCE_IMAGE_HEIGHT):
    sx = float(width) / float(reference_width)
    sy = float(height) / float(reference_height)
    x, y, w, h = roi
    return clamp_roi((x * sx, y * sy, w * sx, h * sy), width, height)


def get_meter_rois(width, height, recognition_type="default"):
    profile_key = recognition_type if recognition_type in CAMERA_PROFILES else normalize_recognition_type(recognition_type)
    profile = CAMERA_PROFILES.get(profile_key, CAMERA_PROFILES["default"])
    reference_width, reference_height = parse_reference_size(profile.get("reference_size"))
    main_roi = scale_roi_to_image(profile.get("main_roi", MAIN_SCALE_ROI), width, height, reference_width, reference_height)
    vernier_roi = scale_roi_to_image(profile.get("vernier_roi", VERNIER_SCALE_ROI), width, height, reference_width, reference_height)
    if height > width * 1.25:
        vx, vy, vw, vh = vernier_roi
        vernier_roi = clamp_roi((0, vy, width, vh), width, height)
    return main_roi, vernier_roi


def decode_image_to_bgr(image_data):
    image_format = "unknown"
    if isinstance(image_data, str):
        payload = image_data.split(",", 1)[1] if image_data.startswith("data:image") and "," in image_data else image_data
        max_base64_chars = int((MAX_IMAGE_BYTES + 2) / 3) * 4 + 256
        if len(payload) > max_base64_chars:
            raise ValueError(f"图片数据过大，请上传不超过 {MAX_IMAGE_BYTES // (1024 * 1024)}MB 的图片")
        try:
            image_bytes = base64.b64decode(payload, validate=True)
        except Exception:
            raise ValueError("图片数据不是有效的 base64 编码")
    elif isinstance(image_data, bytes):
        image_bytes = image_data
    elif isinstance(image_data, Image.Image):
        image = ImageOps.exif_transpose(image_data)
        image_format = image.format or "unknown"
        width, height = image.size
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError(f"图片像素过大，请使用不超过 {MAX_IMAGE_PIXELS // 1_000_000}MP 的图片")
        rgb_image = image.convert("RGB")
        return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR), image_format
    else:
        raise ValueError("不支持的图片格式")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"图片文件过大，请上传不超过 {MAX_IMAGE_BYTES // (1024 * 1024)}MB 的图片")

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image_format = (image.format or "unknown").upper()
        if image_format != "unknown" and image_format not in ALLOWED_IMAGE_FORMATS:
            raise ValueError(f"不支持的图片格式: {image_format}")
        image = ImageOps.exif_transpose(image)
        width, height = image.size
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError(f"图片像素过大，请使用不超过 {MAX_IMAGE_PIXELS // 1_000_000}MP 的图片")
        rgb_image = image.convert("RGB")
        return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR), image_format
    except ValueError:
        raise
    except Exception:
        raise ValueError("不支持的图片格式")


def filter_digits_by_roi(digits, roi):
    rx, ry, rw, rh = roi
    return [
        d for d in digits
        if rx <= float(d[0]) <= rx + rw and ry <= float(d[1]) <= ry + rh
    ]


def group_positions(positions, tolerance=8):
    if not positions:
        return []

    sorted_positions = sorted(float(x) for x in positions)
    groups = [[sorted_positions[0]]]
    for pos in sorted_positions[1:]:
        if pos - groups[-1][-1] <= tolerance:
            groups[-1].append(pos)
        else:
            groups.append([pos])

    return [float(sum(group) / len(group)) for group in groups]


def median_positive_gap(values, min_gap=2.0, max_gap=120.0):
    values = sorted(float(v) for v in values)
    gaps = [
        values[i + 1] - values[i]
        for i in range(len(values) - 1)
        if min_gap <= values[i + 1] - values[i] <= max_gap
    ]
    if not gaps:
        return None
    return float(np.median(gaps))


def dedupe_digits(digits, x_tolerance=8, y_tolerance=12):
    if not digits:
        return []

    remaining = sorted(digits, key=lambda d: float(d[3]), reverse=True)
    kept = []
    for digit in remaining:
        if any(
            abs(float(digit[0]) - float(k[0])) <= x_tolerance
            and abs(float(digit[1]) - float(k[1])) <= y_tolerance
            and int(digit[2]) == int(k[2])
            for k in kept
        ):
            continue
        kept.append(digit)
    return sorted(kept, key=lambda d: float(d[0]))


def detect_digits(model, img, conf_threshold=CONF_THRESHOLD, roi=None, image_size=None):
    predict_size = int(image_size or PREDICT_IMAGE_SIZE)
    results = model.predict(img, conf=conf_threshold, imgsz=predict_size, verbose=False)
    digits = []
    for res in results:
        boxes = res.boxes
        if boxes is None:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clses = boxes.cls.cpu().int().numpy()

        for idx in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[idx]
            c_x = float((x1 + x2) / 2)
            c_y = float((y1 + y2) / 2)
            cls_num = int(clses[idx])
            conf = float(confs[idx])

            if roi is not None:
                rx, ry, rw, rh = roi
                if not (rx <= c_x <= rx + rw and ry <= c_y <= ry + rh):
                    continue

            digits.append([c_x, c_y, cls_num, conf, float(x1), float(y1), float(x2), float(y2)])
    return digits


def _profile_bool(profile, key, default=False):
    value = (profile or {}).get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "启用", "是"}
    return bool(value)


def _gamma_adjust(img, gamma):
    try:
        gamma = max(0.25, min(3.0, float(gamma)))
    except (TypeError, ValueError):
        gamma = 1.0
    table = np.array([
        ((idx / 255.0) ** (1.0 / gamma)) * 255.0
        for idx in range(256)
    ], dtype=np.uint8)
    return cv2.LUT(img, table)


def build_digit_detection_variants(img, variant_names):
    variants = []
    names = [str(name).strip().lower() for name in (variant_names or [])]
    for name in names:
        try:
            if name == "clahe":
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l_channel, a_channel, b_channel = cv2.split(lab)
                l_channel = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 6)).apply(l_channel)
                variants.append((name, cv2.cvtColor(cv2.merge([l_channel, a_channel, b_channel]), cv2.COLOR_LAB2BGR)))
            elif name == "shadow":
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                sigma = max(18.0, min(img.shape[:2]) * 0.045)
                background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
                normalized = cv2.divide(gray, background, scale=190)
                normalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6)).apply(normalized)
                variants.append((name, cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)))
            elif name == "gamma_light":
                variants.append((name, _gamma_adjust(img, 1.35)))
            elif name == "gamma_dark":
                variants.append((name, _gamma_adjust(img, 0.75)))
        except Exception:
            continue
    return variants


def digit_box_iou(left, right):
    lx1, ly1, lx2, ly2 = [float(value) for value in left[4:8]]
    rx1, ry1, rx2, ry2 = [float(value) for value in right[4:8]]
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    intersection = (ix2 - ix1) * (iy2 - iy1)
    left_area = max(1e-6, (lx2 - lx1) * (ly2 - ly1))
    right_area = max(1e-6, (rx2 - rx1) * (ry2 - ry1))
    return float(intersection / max(1e-6, left_area + right_area - intersection))


def dedupe_digit_observations(digits, iou_threshold=0.48, center_tolerance=10.0):
    if not digits:
        return []
    kept = []
    for digit in sorted(digits, key=lambda item: float(item[3]), reverse=True):
        duplicate = False
        for existing in kept:
            width = max(1.0, float(existing[5]) - float(existing[4]))
            height = max(1.0, float(existing[7]) - float(existing[6]))
            same_center = (
                abs(float(digit[0]) - float(existing[0])) <= max(float(center_tolerance), width * 0.35)
                and abs(float(digit[1]) - float(existing[1])) <= max(float(center_tolerance), height * 0.35)
            )
            if digit_box_iou(digit, existing) >= float(iou_threshold) or same_center:
                duplicate = True
                break
        if not duplicate:
            kept.append(digit)
    return sorted(kept, key=lambda item: float(item[0]))


def detect_digits_robust(model, img, conf_threshold=CONF_THRESHOLD, roi=None, image_size=None, profile=None):
    detections = detect_digits(model, img, conf_threshold=conf_threshold, roi=roi, image_size=image_size)
    if not _profile_bool(profile, "robust_digit_detection", False):
        return dedupe_digits(detections)

    variants = (profile or {}).get("digit_lighting_variants", ["clahe"])
    try:
        variant_bias = float((profile or {}).get("digit_variant_conf_bias", 0.06))
    except (TypeError, ValueError):
        variant_bias = 0.06
    variant_threshold = min(0.92, max(float(conf_threshold), float(conf_threshold) + variant_bias))
    for _, variant_img in build_digit_detection_variants(img, variants):
        detections.extend(
            detect_digits(model, variant_img, conf_threshold=variant_threshold, roi=roi, image_size=image_size)
        )

    try:
        max_count = int((profile or {}).get("max_digit_detections", 90))
    except (TypeError, ValueError):
        max_count = 90
    merged = dedupe_digit_observations(detections)
    if len(merged) > max_count:
        merged = sorted(merged, key=lambda item: float(item[3]), reverse=True)[:max_count]
    return sorted(merged, key=lambda item: float(item[0]))


def detect_digits_in_roi_crop(model, img, roi, conf_threshold=CONF_THRESHOLD, image_size=None, profile=None):
    rx, ry, rw, rh = [int(round(value)) for value in roi]
    rx = max(0, min(img.shape[1] - 1, rx))
    ry = max(0, min(img.shape[0] - 1, ry))
    rw = max(1, min(img.shape[1] - rx, rw))
    rh = max(1, min(img.shape[0] - ry, rh))
    crop = img[ry:ry + rh, rx:rx + rw]
    if crop.size == 0:
        return []
    crop_digits = detect_digits_robust(
        model,
        crop,
        conf_threshold=conf_threshold,
        roi=None,
        image_size=image_size,
        profile=profile,
    )
    adjusted = []
    for digit in crop_digits:
        adjusted.append([
            float(digit[0]) + rx,
            float(digit[1]) + ry,
            int(digit[2]),
            float(digit[3]),
            float(digit[4]) + rx,
            float(digit[5]) + ry,
            float(digit[6]) + rx,
            float(digit[7]) + ry,
        ])
    return adjusted


def detect_vernier_zero(model, img, vernier_roi):
    vx, vy, vw, vh = vernier_roi
    all_digits = detect_digits(model, img, conf_threshold=VERNIER_ZERO_CONF_THRESHOLD, roi=vernier_roi)
    
    zero_digits = [d for d in all_digits if int(d[2]) == 0]
    
    if not zero_digits:
        raise ValueError("游标尺上未检测到0刻度，请调整ROI或降低置信度阈值")

    zero_digits.sort(key=lambda x: float(x[0]))
    best_zero = zero_digits[0]
    zero_x_global = float(best_zero[0])
    zero_y_global = float(best_zero[1])
    
    zero_x_global = zero_x_global - 15

    return zero_x_global, zero_y_global


def merge_digits_to_tens(digits):
    if not digits:
        return []

    digits.sort(key=lambda x: float(x[0]))
    cleaned_digits = []
    i = 0
    while i < len(digits):
        current = digits[i]
        duplicates = [current]
        j = i + 1
        while j < len(digits) and float(digits[j][0]) - float(current[0]) < 10:
            duplicates.append(digits[j])
            j += 1
        best = max(duplicates, key=lambda x: float(x[3]))
        cleaned_digits.append(best)
        i = j

    cleaned_digits.sort(key=lambda x: (float(x[1]), float(x[0])))
    lines = []

    for digit in cleaned_digits:
        x = float(digit[0])
        y = float(digit[1])
        cls = int(digit[2])
        conf = float(digit[3])
        x1 = float(digit[4])
        y1 = float(digit[5])
        x2 = float(digit[6])
        y2 = float(digit[7])
        
        added = False
        for line in lines:
            if abs(y - float(line['y_avg'])) < Y_LINE_THRESHOLD:
                line['digits'].append((x, cls, conf, x1, y1, x2, y2))
                line['y_avg'] = (float(line['y_avg']) * (len(line['digits']) - 1) + y) / len(line['digits'])
                added = True
                break
        if not added:
            lines.append({'y_avg': y, 'digits': [(x, cls, conf, x1, y1, x2, y2)]})

    merged_results = []
    for line in lines:
        line_digits = sorted(line['digits'], key=lambda x: float(x[0]))
        merged = []
        i = 0
        while i < len(line_digits):
            if i + 2 < len(line_digits):
                gap1 = float(line_digits[i + 1][0]) - float(line_digits[i][0])
                gap2 = float(line_digits[i + 2][0]) - float(line_digits[i + 1][0])
                if 20 <= gap1 < DIGIT_MERGE_THRESHOLD and 20 <= gap2 < DIGIT_MERGE_THRESHOLD:
                    value = int(line_digits[i][1]) * 100 + int(line_digits[i + 1][1]) * 10 + int(line_digits[i + 2][1])
                    avg_x = (float(line_digits[i][0]) + float(line_digits[i + 1][0]) + float(line_digits[i + 2][0])) / 3
                    avg_conf = (float(line_digits[i][2]) + float(line_digits[i + 1][2]) + float(line_digits[i + 2][2])) / 3
                    xs1 = [float(line_digits[i][3]), float(line_digits[i + 1][3]), float(line_digits[i + 2][3])]
                    ys1 = [float(line_digits[i][4]), float(line_digits[i + 1][4]), float(line_digits[i + 2][4])]
                    xs2 = [float(line_digits[i][5]), float(line_digits[i + 1][5]), float(line_digits[i + 2][5])]
                    ys2 = [float(line_digits[i][6]), float(line_digits[i + 1][6]), float(line_digits[i + 2][6])]
                    minx1, miny1 = min(xs1), min(ys1)
                    maxx2, maxy2 = max(xs2), max(ys2)
                    merged.append((avg_x, value, avg_conf, minx1, miny1, maxx2, maxy2))
                    i += 3
                    continue
            if i + 1 < len(line_digits):
                gap = float(line_digits[i + 1][0]) - float(line_digits[i][0])
                if 20 <= gap < DIGIT_MERGE_THRESHOLD:
                    value = int(line_digits[i][1]) * 10 + int(line_digits[i + 1][1])
                    avg_x = (float(line_digits[i][0]) + float(line_digits[i + 1][0])) / 2
                    avg_conf = (float(line_digits[i][2]) + float(line_digits[i + 1][2])) / 2
                    minx1 = min(float(line_digits[i][3]), float(line_digits[i + 1][3]))
                    miny1 = min(float(line_digits[i][4]), float(line_digits[i + 1][4]))
                    maxx2 = max(float(line_digits[i][5]), float(line_digits[i + 1][5]))
                    maxy2 = max(float(line_digits[i][6]), float(line_digits[i + 1][6]))
                    merged.append((avg_x, value, avg_conf, minx1, miny1, maxx2, maxy2))
                    i += 2
                    continue
            cx, cls, conf, x1, y1, x2, y2 = line_digits[i]
            merged.append((float(cx), int(cls), float(conf), float(x1), float(y1), float(x2), float(y2)))
            i += 1

        valid = [d for d in merged if 0 <= int(d[1]) <= 360 and int(d[1]) % 10 == 0]
        if valid:
            valid.sort(key=lambda x: float(x[0]))
            merged_results.extend(valid)

    if merged_results:
        merged_results.sort(key=lambda x: float(x[0]))

    return merged_results


def merge_digits_to_scale_numbers(digits):
    if not digits:
        return []

    cleaned = dedupe_digits(digits, x_tolerance=8, y_tolerance=12)
    cleaned.sort(key=lambda d: float(d[0]))
    clusters = []

    for digit in cleaned:
        x, y, cls, conf, x1, y1, x2, y2 = digit
        width = max(1.0, float(x2) - float(x1))
        height = max(1.0, float(y2) - float(y1))

        if not clusters:
            clusters.append([digit])
            continue

        previous = clusters[-1][-1]
        px, py, _, _, px1, py1, px2, py2 = previous
        previous_width = max(1.0, float(px2) - float(px1))
        previous_height = max(1.0, float(py2) - float(py1))
        gap = float(x) - float(px)
        max_gap = max(26.0, min(72.0, (width + previous_width) * 1.65))
        max_y_gap = max(34.0, min(92.0, (height + previous_height) * 0.85))

        if 0 < gap <= max_gap and abs(float(y) - float(py)) <= max_y_gap and len(clusters[-1]) < 3:
            clusters[-1].append(digit)
        else:
            clusters.append([digit])

    merged = []
    for cluster in clusters:
        if len(cluster) > 3:
            cluster = cluster[-3:]

        value = 0
        for digit in cluster:
            value = value * 10 + int(digit[2])

        if not (0 <= value <= 360 and value % 10 == 0):
            continue

        xs = [float(d[0]) for d in cluster]
        confs = [float(d[3]) for d in cluster]
        x1s = [float(d[4]) for d in cluster]
        y1s = [float(d[5]) for d in cluster]
        x2s = [float(d[6]) for d in cluster]
        y2s = [float(d[7]) for d in cluster]

        merged.append((
            float(sum(xs) / len(xs)),
            int(value),
            float(sum(confs) / len(confs)),
            float(min(x1s)),
            float(min(y1s)),
            float(max(x2s)),
            float(max(y2s)),
        ))

    merged = infer_missing_main_tens_from_partial_digits(cleaned, merged)
    return sorted(merged, key=lambda item: float(item[0]))


def infer_missing_main_tens_from_partial_digits(digits, merged_numbers):
    inferred = list(merged_numbers)
    existing_values = {int(item[1]) for item in inferred}
    existing_x_by_value = {int(item[1]): float(item[0]) for item in inferred}
    sorted_digits = sorted(digits, key=lambda item: float(item[0]))

    for left_digit in sorted_digits:
        left_cls = int(left_digit[2])
        if left_cls not in (1, 2, 3):
            continue

        lx, ly, _, lconf, lx1, ly1, lx2, ly2 = left_digit
        left_width = max(1.0, float(lx2) - float(lx1))
        left_height = max(1.0, float(ly2) - float(ly1))

        for zero_digit in sorted_digits:
            zx, zy, zcls, zconf, zx1, zy1, zx2, zy2 = zero_digit
            if int(zcls) != 0 or float(zx) <= float(lx):
                continue
            if abs(float(zy) - float(ly)) > max(38.0, left_height * 0.85):
                continue

            gap = float(zx) - float(lx)
            if not (left_width * 1.7 <= gap <= left_width * 4.2):
                continue

            candidate_value = left_cls * 100 + 40
            if candidate_value in existing_values or candidate_value > 360:
                continue

            next_value = (candidate_value + 10) % 360
            if next_value not in existing_x_by_value:
                continue

            candidate_x = float(zx)
            next_x = existing_x_by_value[next_value]
            if not (0 < next_x - candidate_x <= max(280.0, left_width * 16.0)):
                continue

            inferred.append((
                float(candidate_x),
                int(candidate_value),
                float((float(lconf) + float(zconf)) / 2.0) * 0.82,
                float(min(lx1, zx1)),
                float(min(ly1, zy1)),
                float(max(lx2, zx2)),
                float(max(ly2, zy2)),
            ))
            existing_values.add(candidate_value)
            existing_x_by_value[candidate_value] = float(candidate_x)

    return inferred


def detect_scale_lines(img, min_length=20, roi=None, filter_duplicates=True,
                       canny_low=25, canny_high=85, hough_threshold=15):
    if roi is not None:
        rx, ry, rw, rh = roi
        roi_img = img[int(ry):int(ry + rh), int(rx):int(rx + rw)]
    else:
        roi_img = img

    if roi_img.size == 0:
        return []

    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_x = np.absolute(sobel_x)
    max_sobel = float(np.max(sobel_x))
    if max_sobel <= 0:
        return []
    sobel_x = np.uint8(255 * sobel_x / max_sobel)

    _, binary = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel_height = max(5, int(round(roi_img.shape[0] * 0.025)))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_height))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, vertical_kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, (2, 2), iterations=1)
    edges = opened

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=hough_threshold,
                            minLineLength=min_length,
                            maxLineGap=6)
    if lines is None:
        lines = []

    vertical_x = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
        if abs(angle - 90) < 12:
            line_x = float((x1 + x2) / 2)
            if roi is not None:
                line_x += float(rx)
            vertical_x.append(line_x)

    projection = np.sum(edges > 0, axis=0).astype(np.float32)
    if projection.size > 0 and float(np.max(projection)) > 0:
        window = max(3, int(round(roi_img.shape[1] * 0.004)))
        if window % 2 == 0:
            window += 1
        kernel = np.ones(window, dtype=np.float32) / float(window)
        smooth_projection = np.convolve(projection, kernel, mode="same")
        threshold = max(
            float(np.percentile(smooth_projection, 88)),
            float(np.max(smooth_projection) * 0.34),
            float(roi_img.shape[0] * 0.055),
        )

        active = smooth_projection >= threshold
        idx = 0
        while idx < len(active):
            if not active[idx]:
                idx += 1
                continue
            start = idx
            while idx < len(active) and active[idx]:
                idx += 1
            end = idx
            if end - start > max(2, int(round(roi_img.shape[1] * 0.025))):
                continue
            segment = smooth_projection[start:end]
            xs = np.arange(start, end, dtype=np.float32)
            weight_sum = float(np.sum(segment))
            if weight_sum <= 0:
                continue
            line_x = float(np.sum(xs * segment) / weight_sum)
            if roi is not None:
                line_x += float(rx)
            vertical_x.append(line_x)

    vertical_x = sorted(vertical_x)

    if filter_duplicates:
        return group_positions(vertical_x, tolerance=8)
    else:
        return vertical_x


def detect_vernier_zero_from_digits(vernier_digits, vernier_lines=None):
    zero_digits = [d for d in vernier_digits if int(d[2]) == 0]
    if not zero_digits:
        raise ValueError("游标尺上未检测到0刻度，请调整拍摄位置或降低置信度阈值")

    vernier_lines = sorted(float(x) for x in (vernier_lines or []))
    leftmost_zero_x = min(float(d[0]) for d in zero_digits)
    best = None
    for digit in zero_digits:
        cx, cy, _, conf, x1, y1, x2, y2 = digit
        digit_width = max(1.0, float(x2) - float(x1))
        digit_height = max(1.0, float(y2) - float(y1))

        left_neighbors = [
            d for d in vernier_digits
            if d is not digit
            and 0 < float(cx) - float(d[0]) < digit_width * 2.4
            and abs(float(cy) - float(d[1])) < max(Y_LINE_THRESHOLD, digit_height)
        ]
        right_neighbors = [
            d for d in vernier_digits
            if d is not digit
            and 0 < float(d[0]) - float(cx) < digit_width * 2.0
            and abs(float(cy) - float(d[1])) < max(Y_LINE_THRESHOLD, digit_height)
        ]

        expected_zero_x = float(x1)
        nearby_lines = [
            x for x in vernier_lines
            if abs(float(x) - expected_zero_x) <= max(18.0, digit_width * 1.25)
        ]
        if nearby_lines:
            zero_x = min(nearby_lines, key=lambda x: abs(float(x) - expected_zero_x))
            line_bonus = 0.35
        else:
            zero_x = expected_zero_x
            line_bonus = 0.0

        isolated_bonus = 0.45 if not left_neighbors else -0.65
        if right_neighbors and not left_neighbors:
            isolated_bonus += 0.10
        leftmost_bonus = max(0.0, 0.55 - max(0.0, float(cx) - leftmost_zero_x) / max(1.0, digit_width * 8.0))

        score = float(conf) + line_bonus + isolated_bonus + leftmost_bonus
        candidate = (score, zero_x, float(cy), digit)
        if best is None or candidate[0] > best[0]:
            best = candidate

    return float(best[1]), float(best[2]), best[3]


def select_ordered_vernier_lines(vernier_lines_all, zero_x, expected_count=VERNIER_TOTAL_GRIDS,
                                 preferred_direction=0):
    lines = group_positions([float(x) for x in vernier_lines_all], tolerance=8)
    if not lines:
        return [], 0

    nearest_to_zero = min(lines, key=lambda x: abs(float(x) - float(zero_x)))
    zero_tolerance = max(10.0, (median_positive_gap(lines) or 16.0) * 0.65)
    if abs(float(nearest_to_zero) - float(zero_x)) <= zero_tolerance:
        zero_x = float(nearest_to_zero)

    def collect(direction):
        if direction >= 0:
            ordered = [x for x in lines if float(x) >= float(zero_x) - zero_tolerance]
            ordered = sorted(ordered)
        else:
            ordered = [x for x in lines if float(x) <= float(zero_x) + zero_tolerance]
            ordered = sorted(ordered, reverse=True)

        if not ordered or abs(float(ordered[0]) - float(zero_x)) > zero_tolerance:
            ordered.insert(0, float(zero_x))
        else:
            ordered[0] = float(zero_x)
        return ordered[:expected_count]

    candidates = []
    for direction in (1, -1):
        if preferred_direction in (-1, 1) and direction != preferred_direction:
            continue
        ordered = collect(direction)
        pitch = median_positive_gap(sorted(ordered))
        count_score = min(len(ordered), expected_count)
        pitch_score = 0.0
        if pitch is not None:
            pitch_score = -abs(pitch - (median_positive_gap(lines) or pitch)) * 0.01
        candidates.append((count_score + pitch_score, direction, ordered))

    if not candidates:
        return collect(1), 1

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][2], candidates[0][1]


def snap_digit_anchors_to_lines(main_digits, main_lines, image_width=None):
    if not main_digits:
        return []

    lines = sorted(float(x) for x in main_lines)
    line_pitch = median_positive_gap(lines, min_gap=3.0, max_gap=80.0) or DEFAULT_PX_PER_DEGREE * MAIN_SCALE_DIVISION_DEGREE
    snap_tolerance = max(12.0, min(48.0, line_pitch * 2.2))

    anchors = []
    for digit in main_digits:
        cx, value, conf, x1, y1, x2, y2 = digit
        anchor_x = float(cx)
        if lines:
            nearest = min(lines, key=lambda x: abs(float(x) - float(cx)))
            if abs(float(nearest) - float(cx)) <= snap_tolerance:
                anchor_x = float(nearest)
        anchors.append({
            "x": anchor_x,
            "digit_x": float(cx),
            "value": int(value) % 360,
            "confidence": float(conf),
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "compound_number": (float(x2) - float(x1)) >= 0.75 * max(1.0, float(y2) - float(y1)),
            "edge_partial": (
                image_width is not None
                and (
                    float(x1) <= max(24.0, float(image_width) * 0.015)
                    or float(x2) >= float(image_width) - max(24.0, float(image_width) * 0.015)
                )
            ),
        })
    return sorted(anchors, key=lambda item: item["x"])


def unwrap_anchor_values(anchors, direction):
    if not anchors:
        return []

    unwrapped = [float(anchors[0]["value"])]
    for anchor in anchors[1:]:
        value = float(anchor["value"])
        previous = float(unwrapped[-1])
        if direction >= 0:
            while value <= previous - 1e-6:
                value += 360.0
        else:
            while value >= previous + 1e-6:
                value -= 360.0
        unwrapped.append(value)
    return unwrapped


def estimate_px_per_degree_from_lines(main_lines):
    line_pitch = median_positive_gap(main_lines, min_gap=3.0, max_gap=90.0)
    if line_pitch is None:
        return None, None
    return float(line_pitch / MAIN_SCALE_DIVISION_DEGREE), float(line_pitch)


def fit_main_scale_axis(anchors, expected_px_per_degree=None, preferred_direction=1):
    if len(anchors) < 2:
        raise ValueError(f"主尺整十刻度检测不足（仅检测到{len(anchors)}个）")

    x_values = np.array([float(a["x"]) for a in anchors], dtype=np.float64)
    best = None
    directions = (preferred_direction,) if preferred_direction in (-1, 1) else (1, -1)
    for direction in directions:
        y_values = np.array(unwrap_anchor_values(anchors, direction), dtype=np.float64)
        if len(y_values) != len(x_values):
            continue

        slope, intercept = np.polyfit(x_values, y_values, 1)
        if abs(float(slope)) < 1e-6:
            continue
        px_per_degree = abs(1.0 / float(slope))
        predicted = slope * x_values + intercept
        residual = float(np.mean(np.abs(predicted - y_values)))

        plausible_penalty = 0.0
        if px_per_degree < 3.0 or px_per_degree > 120.0:
            plausible_penalty += 100.0
        if np.sign(slope) != direction:
            plausible_penalty += 20.0
        if expected_px_per_degree is not None and expected_px_per_degree > 0:
            ratio = px_per_degree / float(expected_px_per_degree)
            if ratio < 0.55 or ratio > 1.65:
                plausible_penalty += 80.0 + abs(math.log(max(ratio, 1e-6))) * 20.0
            else:
                plausible_penalty += abs(math.log(ratio)) * 4.0

        score = residual + plausible_penalty
        if best is None or score < best["score"]:
            best = {
                "slope": float(slope),
                "intercept": float(intercept),
                "residual": residual,
                "px_per_degree": float(px_per_degree),
                "expected_px_per_degree": None if expected_px_per_degree is None else float(expected_px_per_degree),
                "direction": direction,
                "score": float(score),
            }

    if best is None or best["score"] >= 50.0:
        raise ValueError("主尺数字坐标拟合失败，请保证主尺数字清晰且至少包含两个整十刻度")

    if expected_px_per_degree is not None and expected_px_per_degree > 0:
        ratio = best["px_per_degree"] / float(expected_px_per_degree)
        if ratio < 0.55 or ratio > 1.65:
            raise ValueError(
                "主尺数字拟合与刻线间距不一致，当前图像主尺数字检测不可靠"
            )

    if len(anchors) >= 3:
        x_values = np.array([float(a["x"]) for a in anchors], dtype=np.float64)
        y_values = np.array(unwrap_anchor_values(anchors, best["direction"]), dtype=np.float64)
        predicted = best["slope"] * x_values + best["intercept"]
        errors = np.abs(predicted - y_values)
        worst_idx = int(np.argmax(errors))
        if float(errors[worst_idx]) > 2.5:
            refined_anchors = [a for idx, a in enumerate(anchors) if idx != worst_idx]
            if len(refined_anchors) >= 2:
                refined = fit_main_scale_axis(
                    refined_anchors,
                    expected_px_per_degree=expected_px_per_degree,
                    preferred_direction=preferred_direction,
                )
                refined["removed_outlier"] = anchors[worst_idx]
                return refined

    return best


def degree_to_parts(main_half_degree):
    normalized = main_half_degree % 360.0
    degrees = int(math.floor(normalized + 1e-6))
    half_minutes = 30 if abs(normalized - degrees - 0.5) < 1e-4 else 0
    return degrees, half_minutes, normalized


def quantize_left_main_tick(raw_degree, direction=1):
    unit = MAIN_SCALE_DIVISION_DEGREE
    if direction >= 0:
        main_half_degree = math.floor(raw_degree / unit + 1e-6) * unit
    else:
        main_half_degree = math.ceil(raw_degree / unit - 1e-6) * unit
    degrees, half_minutes, normalized = degree_to_parts(main_half_degree)
    return degrees, half_minutes, normalized, main_half_degree


def quantize_main_tick_in_ten_degree_span(raw_degree, reference_value, side, direction=1):
    unit = MAIN_SCALE_DIVISION_DEGREE
    reference_value = float(reference_value)
    raw_degree = float(raw_degree)
    if side == "right":
        span_start = reference_value - 10.0 if direction >= 0 else reference_value
    else:
        span_start = reference_value if direction >= 0 else reference_value - 10.0
    span_end = span_start + 10.0

    if raw_degree < span_start:
        raw_degree += 360.0 * math.ceil((span_start - raw_degree) / 360.0)
    elif raw_degree >= span_end:
        raw_degree -= 360.0 * math.ceil((raw_degree - span_end) / 360.0)

    clamped = min(max(raw_degree, span_start), span_end - MAIN_UNIT_BOUNDARY_EPSILON_DEGREE)
    if direction >= 0:
        main_half_degree = math.floor(clamped / unit + 1e-6) * unit
    else:
        main_half_degree = math.ceil(clamped / unit - 1e-6) * unit
        main_half_degree = min(main_half_degree, span_end - unit)

    degrees, half_minutes, normalized = degree_to_parts(main_half_degree)
    return degrees, half_minutes, normalized, main_half_degree, float(clamped % 360.0), float(span_start % 360.0), float(span_end % 360.0)


def signed_degree_delta(a, b):
    return (float(a) - float(b) + 180.0) % 360.0 - 180.0


def refine_main_scale_with_vernier(main_degrees, main_half_minutes, main_details,
                                   vernier_minutes, direction=1):
    raw_degree = main_details.get("raw_main_degree")
    if raw_degree is None:
        return main_degrees, main_half_minutes, main_details

    current_half_degree = main_details.get("main_half_degree")
    if current_half_degree is None:
        current_half_degree = (int(main_degrees) + int(main_half_minutes) / 60.0) % 360.0

    vernier_degrees = float(vernier_minutes) / 60.0
    if vernier_degrees <= 0:
        return main_degrees, main_half_minutes, main_details

    if direction >= 0:
        base_seed = float(raw_degree) - vernier_degrees + MAIN_BASE_BOUNDARY_EPSILON_DEGREE
    else:
        base_seed = float(raw_degree) + vernier_degrees - MAIN_BASE_BOUNDARY_EPSILON_DEGREE

    refined_degrees, refined_half_minutes, refined_normalized, _ = quantize_left_main_tick(
        base_seed,
        direction=direction,
    )
    delta = signed_degree_delta(refined_normalized, current_half_degree)
    if abs(delta) > MAIN_SCALE_DIVISION_DEGREE + 1e-6:
        return main_degrees, main_half_minutes, main_details

    refined_details = dict(main_details)
    refined_details["raw_main_degree_before_vernier_refine"] = float(raw_degree)
    refined_details["main_half_degree_before_vernier_refine"] = float(current_half_degree)
    refined_details["vernier_base_seed_degree"] = float(base_seed % 360.0)
    refined_details["vernier_minutes_for_base_refine"] = int(vernier_minutes)
    refined_details["vernier_base_refined"] = bool(abs(delta) > 1e-6)
    refined_details["main_half_degree"] = float(refined_normalized)
    if refined_details.get("method"):
        refined_details["method"] = f"{refined_details['method']}+vernier_base_refine"

    return refined_degrees, refined_half_minutes, refined_details


def calculate_main_scale_from_single_anchor(vernier_zero_x, anchors, expected_px_per_degree,
                                            preferred_direction=1):
    if not ALLOW_SINGLE_ANCHOR_MAIN_READING:
        raise ValueError("主尺完整整十刻度不足，无法可靠确定零刻度左侧主尺读数")

    if expected_px_per_degree is None or expected_px_per_degree <= 0:
        raise ValueError("主尺刻线间距不足，无法使用单数字锚点读数")

    direction = 1 if preferred_direction not in (-1, 1) else int(preferred_direction)
    candidates = [
        anchor for anchor in anchors
        if anchor.get("compound_number", False)
        and not anchor.get("edge_partial", False)
        and float(anchor.get("confidence", 0.0)) >= 0.45
        and int(anchor["value"]) % 10 == 0
    ]
    if not candidates:
        raise ValueError("主尺有效整十数字锚点不足，当前主尺数字检测不可靠")

    if direction >= 0:
        left_candidates = [anchor for anchor in candidates if float(anchor["x"]) <= float(vernier_zero_x)]
        right_candidates = [anchor for anchor in candidates if float(anchor["x"]) > float(vernier_zero_x)]
    else:
        left_candidates = [anchor for anchor in candidates if float(anchor["x"]) >= float(vernier_zero_x)]
        right_candidates = [anchor for anchor in candidates if float(anchor["x"]) < float(vernier_zero_x)]

    if left_candidates:
        anchor_side = "left"
        anchor = min(
            left_candidates,
            key=lambda item: (
                abs(float(item["x"]) - float(vernier_zero_x)),
                -float(item.get("confidence", 0.0)),
            ),
        )
    elif right_candidates:
        anchor_side = "right"
        anchor = min(
            right_candidates,
            key=lambda item: (
                abs(float(item["x"]) - float(vernier_zero_x)),
                -float(item.get("confidence", 0.0)),
            ),
        )
    else:
        anchor_side = "nearest"
        anchor = min(
            candidates,
            key=lambda item: (
                abs(float(item["x"]) - float(vernier_zero_x)),
                -float(item.get("confidence", 0.0)),
            ),
        )

    raw_degree = float(anchor["value"]) + direction * (
        float(vernier_zero_x) - float(anchor["x"])
    ) / float(expected_px_per_degree)

    if anchor_side in ("left", "right"):
        (
            degrees,
            half_minutes,
            normalized,
            unwrapped_main_half,
            clamped_raw_degree,
            span_start,
            span_end,
        ) = quantize_main_tick_in_ten_degree_span(
            raw_degree,
            anchor["value"],
            anchor_side,
            direction=direction,
        )
    else:
        degrees, half_minutes, normalized, unwrapped_main_half = quantize_left_main_tick(raw_degree, direction=direction)
        clamped_raw_degree = float(raw_degree % 360.0)
        span_start = None
        span_end = None

    tick_x = float(anchor["x"]) + (float(unwrapped_main_half) - float(anchor["value"])) / direction * float(expected_px_per_degree)

    details = {
        "method": "left_tick_single_anchor",
        "raw_main_degree": float(raw_degree % 360.0),
        "clamped_raw_main_degree": float(clamped_raw_degree),
        "main_half_degree": float(normalized),
        "left_tick_x": float(tick_x),
        "expected_px_per_degree": float(expected_px_per_degree),
        "preferred_direction": int(direction),
        "anchor_side": anchor_side,
        "ten_degree_span_start": None if span_start is None else float(span_start),
        "ten_degree_span_end": None if span_end is None else float(span_end),
        "anchor": anchor,
        "anchors": anchors,
        "fit_anchors": [anchor],
    }
    return degrees, half_minutes, details


def find_bracketing_main_anchor(vernier_zero_x, anchors, direction=1):
    valid = [
        anchor for anchor in anchors
        if anchor.get("compound_number", False)
        and not anchor.get("edge_partial", False)
        and int(anchor["value"]) % 10 == 0
    ]
    if not valid:
        return None, None

    if direction >= 0:
        left = [
            anchor for anchor in valid
            if float(anchor["x"]) <= float(vernier_zero_x)
        ]
        right = [
            anchor for anchor in valid
            if float(anchor["x"]) > float(vernier_zero_x)
        ]
    else:
        left = [
            anchor for anchor in valid
            if float(anchor["x"]) >= float(vernier_zero_x)
        ]
        right = [
            anchor for anchor in valid
            if float(anchor["x"]) < float(vernier_zero_x)
        ]

    if left:
        return min(left, key=lambda item: abs(float(item["x"]) - float(vernier_zero_x))), "left"
    if right:
        return min(right, key=lambda item: abs(float(item["x"]) - float(vernier_zero_x))), "right"
    return None, None


def calculate_main_scale_reading_precise(vernier_zero_x, main_digits, main_lines,
                                         preferred_direction=1, image_width=None):
    anchors = snap_digit_anchors_to_lines(main_digits, main_lines, image_width=image_width)
    fit_anchors = [
        anchor for anchor in anchors
        if not anchor.get("edge_partial", False)
        and not (int(anchor["value"]) == 0 and not anchor.get("compound_number", False))
    ]
    if len(fit_anchors) >= 2:
        anchors_for_fit = fit_anchors
    else:
        anchors_for_fit = anchors

    if len(anchors_for_fit) >= 2:
        single_zero_count = sum(
            1 for anchor in anchors_for_fit
            if int(anchor["value"]) == 0 and not anchor.get("compound_number", False)
        )
        if single_zero_count and len(fit_anchors) < 2:
            expected_px_per_degree, _ = estimate_px_per_degree_from_lines(main_lines)
            return calculate_main_scale_from_single_anchor(
                vernier_zero_x,
                anchors,
                expected_px_per_degree,
                preferred_direction=preferred_direction,
            )

    expected_px_per_degree, main_line_pitch = estimate_px_per_degree_from_lines(main_lines)
    try:
        fit = fit_main_scale_axis(
            anchors_for_fit,
            expected_px_per_degree=expected_px_per_degree,
            preferred_direction=preferred_direction,
        )
    except ValueError:
        return calculate_main_scale_from_single_anchor(
            vernier_zero_x,
            anchors,
            expected_px_per_degree,
            preferred_direction=preferred_direction,
        )
    raw_degree = fit["slope"] * float(vernier_zero_x) + fit["intercept"]
    direction = int(fit.get("direction", preferred_direction))
    span_anchor, span_anchor_side = find_bracketing_main_anchor(vernier_zero_x, anchors_for_fit, direction=direction)
    if span_anchor is None:
        span_anchor, span_anchor_side = find_bracketing_main_anchor(vernier_zero_x, anchors, direction=direction)

    if span_anchor is not None:
        (
            degrees,
            half_minutes,
            normalized,
            unwrapped_main_half,
            clamped_raw_degree,
            span_start,
            span_end,
        ) = quantize_main_tick_in_ten_degree_span(
            raw_degree,
            span_anchor["value"],
            span_anchor_side,
            direction=direction,
        )
    else:
        degrees, half_minutes, normalized, unwrapped_main_half = quantize_left_main_tick(raw_degree, direction=direction)
        clamped_raw_degree = float(raw_degree % 360.0)
        span_start = None
        span_end = None
    tick_x = (float(unwrapped_main_half) - fit["intercept"]) / fit["slope"]

    details = {
        "method": "left_tick_axis_fit",
        "raw_main_degree": float(raw_degree % 360.0),
        "clamped_raw_main_degree": float(clamped_raw_degree),
        "main_half_degree": float(normalized),
        "left_tick_x": float(tick_x),
        "main_line_pitch_px": main_line_pitch,
        "expected_px_per_degree": expected_px_per_degree,
        "span_anchor_side": span_anchor_side,
        "span_anchor": span_anchor,
        "ten_degree_span_start": None if span_start is None else float(span_start),
        "ten_degree_span_end": None if span_end is None else float(span_end),
        "anchors": anchors,
        "fit_anchors": anchors_for_fit,
        "fit": fit,
    }
    return degrees, half_minutes, details


def calculate_vernier_reading_precise(main_lines, vernier_lines):
    if not main_lines or not vernier_lines:
        raise ValueError("刻度线检测失败")

    main_lines = sorted(float(x) for x in main_lines)
    vernier_lines = [float(x) for x in vernier_lines[:VERNIER_TOTAL_GRIDS]]
    main_pitch = median_positive_gap(main_lines, min_gap=3.0, max_gap=80.0) or 1.0

    min_diff = float("inf")
    best_grid = 0
    for i, vx in enumerate(vernier_lines):
        current_min = min(abs(float(mx) - float(vx)) for mx in main_lines)
        if current_min < min_diff:
            min_diff = current_min
            best_grid = i

    vernier_minutes = int(best_grid * VERNIER_PRECISION)
    alignment_confidence = max(0.0, min(1.0, 1.0 - min_diff / max(1.0, main_pitch * 0.55)))
    details = {
        "method": "nearest_line_alignment",
        "best_grid": int(best_grid),
        "min_alignment_px": float(min_diff),
        "main_pitch_px": float(main_pitch),
        "alignment_confidence": float(alignment_confidence),
        "vernier_line_count": int(len(vernier_lines)),
    }
    return vernier_minutes, best_grid, details


def calculate_main_scale_reading(vernier_zero_x, main_digits):
    if len(main_digits) < 2:
        raise ValueError(f"主尺整十刻度检测不足（仅检测到{len(main_digits)}个）")

    main_digits.sort(key=lambda x: float(x[0]))
    x_coords = np.array([float(d[0]) for d in main_digits])
    values = np.array([int(d[1]) for d in main_digits])

    insert_idx = int(np.searchsorted(x_coords, float(vernier_zero_x)))
    left_idx = max(0, insert_idx - 1)
    if left_idx >= len(x_coords) - 1:
        left_idx = len(x_coords) - 2

    base_x, base_val = float(x_coords[left_idx]), int(values[left_idx])
    if left_idx + 1 < len(x_coords):
        next_x, next_val = float(x_coords[left_idx + 1]), int(values[left_idx + 1])
    else:
        next_x, next_val = float(base_x + 400), int(base_val + 10)

    val_diff = next_val - base_val
    if val_diff <= 0:
        if base_val == 350 and next_val == 0:
            val_diff = 10
        elif base_val >= 350:
            val_diff = 10
        else:
            val_diff = 10

    px_per_degree = float((next_x - base_x) / val_diff)
    if px_per_degree <= 0 or px_per_degree > 100:
        px_per_degree = float(abs(next_x - base_x) / val_diff)
        if px_per_degree <= 0 or px_per_degree > 100:
            px_per_degree = DEFAULT_PX_PER_DEGREE

    delta_x = float(vernier_zero_x - base_x)
    degree_offset = float(delta_x / px_per_degree)
    fraction_in_degree = float(degree_offset - int(degree_offset - 0.08))

    half_degree_flag = 30 if fraction_in_degree >= 0.5 else 0
    degrees = int(base_val + int(degree_offset - 0.08))
    
    if degrees >= 360:
        degrees -= 360

    return degrees, half_degree_flag


def calculate_vernier_reading(main_lines, vernier_lines):
    if not main_lines or not vernier_lines:
        raise ValueError("刻度线检测失败")

    min_diff = float('inf')
    best_grid = 0
    for i, vx in enumerate(vernier_lines):
        current_min = min([abs(float(mx) - float(vx)) for mx in main_lines])
        if current_min < min_diff:
            min_diff = current_min
            best_grid = i

    vernier_minutes = int(best_grid * VERNIER_PRECISION)
    return vernier_minutes, best_grid


def _debug_point(value):
    return int(round(float(value)))


def _draw_debug_roi(canvas, roi, color, label):
    if not roi:
        return
    x, y, w, h = [_debug_point(value) for value in roi]
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        canvas,
        label,
        (x + 8, max(22, y + 24)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        color,
        2,
        cv2.LINE_AA,
    )


def _draw_debug_lines(canvas, lines, y1, y2, color, limit=None):
    if not lines:
        return
    for idx, line_x in enumerate(lines):
        if limit is not None and idx >= limit:
            break
        x = _debug_point(line_x)
        cv2.line(canvas, (x, _debug_point(y1)), (x, _debug_point(y2)), color, 1, cv2.LINE_AA)


def _draw_debug_digits(canvas, digits, color, prefix=""):
    for digit in digits or []:
        x1, y1, x2, y2 = [_debug_point(digit[index]) for index in (4, 5, 6, 7)]
        cls_num = int(digit[2])
        conf = float(digit[3])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"{prefix}{cls_num} {conf:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )


def _draw_debug_scale_numbers(canvas, scale_numbers, color):
    for number in scale_numbers or []:
        x, value, conf, x1, y1, x2, y2 = number
        cv2.rectangle(
            canvas,
            (_debug_point(x1), _debug_point(y1)),
            (_debug_point(x2), _debug_point(y2)),
            color,
            2,
        )
        cv2.putText(
            canvas,
            f"{int(value)} {float(conf):.2f}",
            (_debug_point(x1), max(18, _debug_point(y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )


def _encode_debug_image(canvas, max_width=1400, quality=82):
    height, width = canvas.shape[:2]
    if width > max_width:
        scale = float(max_width) / float(width)
        canvas = cv2.resize(
            canvas,
            (max_width, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")


def build_debug_annotation_image(img, debug_state):
    canvas = img.copy()
    height, width = canvas.shape[:2]
    main_roi = debug_state.get("main_roi")
    vernier_roi = debug_state.get("vernier_roi")

    _draw_debug_roi(canvas, main_roi, (22, 185, 246), "MAIN ROI")
    _draw_debug_roi(canvas, vernier_roi, (0, 190, 120), "VERNIER ROI")

    if main_roi:
        _, main_y, _, main_h = main_roi
        _draw_debug_lines(
            canvas,
            debug_state.get("main_lines"),
            main_y,
            main_y + main_h,
            (0, 210, 255),
            limit=180,
        )
    if vernier_roi:
        _, vernier_y, _, vernier_h = vernier_roi
        _draw_debug_lines(
            canvas,
            debug_state.get("vernier_lines_all"),
            vernier_y,
            vernier_y + vernier_h,
            (70, 210, 120),
            limit=180,
        )
        _draw_debug_lines(
            canvas,
            debug_state.get("vernier_lines"),
            vernier_y,
            vernier_y + vernier_h,
            (45, 115, 255),
            limit=VERNIER_TOTAL_GRIDS,
        )

    _draw_debug_digits(canvas, debug_state.get("all_digits"), (255, 210, 70))
    _draw_debug_scale_numbers(canvas, debug_state.get("main_digits"), (255, 120, 255))

    zero_x = debug_state.get("vernier_zero_x")
    if zero_x is not None:
        x = _debug_point(zero_x)
        cv2.line(canvas, (x, 0), (x, height), (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "VERNIER 0",
            (min(width - 170, max(8, x + 8)), 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.74,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    left_tick_x = debug_state.get("left_tick_x")
    if left_tick_x is not None:
        x = _debug_point(left_tick_x)
        cv2.line(canvas, (x, 0), (x, height), (255, 80, 80), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "MAIN TICK",
            (min(width - 155, max(8, x + 8)), 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 80, 80),
            2,
            cv2.LINE_AA,
        )

    summary = debug_state.get("summary") or []
    if summary:
        overlay = canvas.copy()
        cv2.rectangle(overlay, (12, 12), (min(width - 12, 520), 30 + 28 * len(summary)), (8, 20, 31), -1)
        canvas = cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0)
        for idx, line in enumerate(summary):
            cv2.putText(
                canvas,
                str(line),
                (26, 39 + idx * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.64,
                (245, 250, 255),
                2,
                cv2.LINE_AA,
            )

    return _encode_debug_image(canvas)


def attach_debug_annotation(result, img, debug_state):
    try:
        debug_image = build_debug_annotation_image(img, debug_state)
        if debug_image:
            result["debug_annotation_image"] = debug_image
            result["debug_annotation_legend"] = [
                "黄色框：YOLO识别到的数字",
                "青色/绿色框：主尺和游标ROI",
                "黄绿/绿色竖线：检测到的刻度线",
                "红线：游标0刻度",
                "蓝线：主尺读数参考刻度",
            ]
    except Exception as e:
            result["debug_annotation_error"] = f"调试标注图生成失败: {str(e)}"
    return result


def _profile_float(profile, key, default):
    try:
        return float(profile.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _profile_band(profile, key, default):
    value = profile.get(key, default)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            start = max(0.0, min(1.0, float(value[0])))
            end = max(0.0, min(1.0, float(value[1])))
            if end > start:
                return start, end
        except (TypeError, ValueError):
            pass
    return float(default[0]), float(default[1])


def _wrapped_value_delta(value_a, value_b):
    return abs((float(value_a) - float(value_b) + 180.0) % 360.0 - 180.0)


def infer_main_scale_axis_from_digits(main_digits, zero_x, image_width=None,
                                      label_pitch_px=500.0, preferred_direction=1,
                                      label_pitch_tolerance_px=90.0,
                                      axis_fit_mode="adaptive"):
    merged_numbers = merge_digits_to_scale_numbers(list(main_digits or []))
    width = float(image_width or REFERENCE_IMAGE_WIDTH)
    candidates = []
    for item in merged_numbers:
        x, value, confidence, x1, y1, x2, y2 = item
        if not (80.0 <= float(x) <= width - 80.0):
            continue
        candidates.append({
            "x": float(x),
            "value": int(value) % 360,
            "confidence": float(confidence),
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "compound_number": bool(int(value) >= 10),
        })

    reliable = [
        item for item in candidates
        if int(item["value"]) % 10 == 0 and 0 <= int(item["value"]) <= 350
    ]
    if not reliable:
        raise ValueError("几何流程未检测到足够的主尺整十标签")

    pitch_tolerance = max(2.0, float(label_pitch_tolerance_px))
    pitch_min = max(420.0, float(label_pitch_px) - pitch_tolerance)
    pitch_max = min(590.0, float(label_pitch_px) + pitch_tolerance)
    best = None
    for pitch in np.arange(pitch_min, pitch_max + 0.1, 2.0):
        for base_value in range(0, 360, 10):
            score = 0.0
            compound_exact_count = 0
            compound_near_count = 0
            for item in reliable:
                position_index = int(round(float(item["x"]) / float(pitch)))
                expected_value = (base_value + 10 * position_index) % 360
                difference = _wrapped_value_delta(int(item["value"]), expected_value)
                weight = float(item["confidence"]) * (1.0 if item["compound_number"] else 0.28)
                if difference <= 1.0:
                    score += 4.0 * weight
                    if item["compound_number"]:
                        compound_exact_count += 1
                elif difference <= 10.0:
                    score += 0.7 * weight
                    if item["compound_number"]:
                        compound_near_count += 1
                elif difference <= 20.0:
                    score -= 1.2 * weight
                else:
                    score -= 3.0 * weight
            score -= abs(float(pitch) - float(label_pitch_px)) * 0.002
            rank = (compound_exact_count, compound_near_count, score)
            if best is None or rank > best["rank"]:
                best = {
                    "rank": rank,
                    "pitch_px": float(pitch),
                    "base_value": int(base_value),
                }
    if best is None:
        raise ValueError("几何流程无法拟合主尺标签间距")

    pitch = float(best["pitch_px"])
    base_value = int(best["base_value"])
    grouped_points = {}
    for item in candidates:
        x = float(item["x"])
        observed_value = int(item["value"])
        position_index = int(round(x / pitch))
        axis_value = float(base_value + 10 * position_index)
        observation_error = _wrapped_value_delta(observed_value, axis_value)
        if observation_error > 1.0:
            continue
        point = {
            "x": x,
            "value": float(axis_value % 360.0),
            "unwrapped_value": axis_value,
            "observed_value": observed_value,
            "confidence": float(item["confidence"]),
            "bbox": list(item["bbox"]),
            "position_index": int(position_index),
            "observation_error": float(observation_error),
            "compound_number": bool(item["compound_number"]),
        }
        weight = float(item["confidence"]) * (1.0 if item["compound_number"] else 0.45)
        grouped_points.setdefault(position_index, []).append((weight, point))

    axis_points = []
    for position_index, group in grouped_points.items():
        weight_sum = sum(max(1e-6, float(weight)) for weight, _ in group)
        if weight_sum <= 0:
            continue
        x = sum(float(point["x"]) * max(1e-6, float(weight)) for weight, point in group) / weight_sum
        representative = max(group, key=lambda entry: entry[0])[1]
        axis_points.append({
            "x": float(x),
            "value": float(representative["value"]),
            "unwrapped_value": float(representative["unwrapped_value"]),
            "observed_value": int(representative["observed_value"]),
            "confidence": max(float(point["confidence"]) for _, point in group),
            "bbox": list(representative["bbox"]),
            "position_index": int(position_index),
            "observation_error": float(representative["observation_error"]),
            "compound_number": bool(representative["compound_number"]),
            "merged_count": int(len(group)),
        })
    if not axis_points:
        raise ValueError("几何流程主尺标签与空间刻度序列不一致")

    axis_points.sort(key=lambda item: item["x"])
    x_values = np.array([item["x"] for item in axis_points], dtype=np.float64)
    y_values = np.array([item["unwrapped_value"] for item in axis_points], dtype=np.float64)
    if len(axis_points) >= 2:
        fit_mode = str(axis_fit_mode or "adaptive").strip().lower()
        if fit_mode in {"fixed_pitch", "fixed_slope_median"}:
            fixed_slope = 10.0 / max(1.0, pitch)
            intercepts = y_values - fixed_slope * x_values
            coefficients = np.array([fixed_slope, float(np.median(intercepts))], dtype=np.float64)
        else:
            fit_degree = 2 if len(axis_points) >= 4 else 1
            coefficients = np.polyfit(x_values, y_values, fit_degree)
        predicted = np.polyval(coefficients, x_values)
        residual = float(np.mean(np.abs(predicted - y_values)))
        raw_value = float(np.polyval(coefficients, float(zero_x)))
    else:
        anchor = axis_points[0]
        coefficients = np.array([
            10.0 / max(1.0, pitch),
            float(anchor["unwrapped_value"]) - 10.0 * float(anchor["x"]) / max(1.0, pitch),
        ], dtype=np.float64)
        residual = 0.0
        raw_value = float(np.polyval(coefficients, float(zero_x)))

    return {
        "method": "geometry_v4_spatial_label_axis",
        "raw_reading": float(raw_value % 360.0),
        "raw_reading_unwrapped": float(raw_value),
        "fit_residual": float(residual),
        "label_pitch_px": float(pitch),
        "axis_base_value": int(base_value),
        "axis_coefficients": [float(value) for value in coefficients],
        "axis_fit_mode": str(axis_fit_mode or "adaptive"),
        "axis_points": axis_points,
        "merged_numbers": [
            {
                "x": float(item[0]),
                "value": int(item[1]),
                "confidence": float(item[2]),
                "bbox": [float(item[3]), float(item[4]), float(item[5]), float(item[6])],
            }
            for item in merged_numbers
        ],
        "preferred_direction": int(preferred_direction),
    }


def get_axis_calibration_details(raw_reading, profile):
    calibration = profile.get("axis_calibration", {})
    raw_value = float(raw_reading) % 360.0
    table = calibration.get("lookup_table")
    if isinstance(table, list) and len(table) >= 2:
        points = []
        for row in table:
            if not isinstance(row, dict):
                continue
            try:
                points.append((float(row["raw"]) % 360.0, float(row["corrected"]) % 360.0))
            except (KeyError, TypeError, ValueError):
                continue
        points.sort(key=lambda item: item[0])
        if len(points) >= 2:
            raw_values = [item[0] for item in points]
            lookup_span = float(raw_values[-1] - raw_values[0])
            try:
                wrap_min_span = float(calibration.get("wrap_min_span_degrees", 300.0))
            except (TypeError, ValueError):
                wrap_min_span = 300.0
            wrap_lookup = calibration.get("wrap_lookup")
            if isinstance(wrap_lookup, bool):
                allow_wrap = wrap_lookup
            else:
                allow_wrap = lookup_span >= wrap_min_span

            if not allow_wrap:
                correction_deltas = [
                    signed_degree_delta(corrected, raw)
                    for raw, corrected in points
                ]
                insert_at = int(np.searchsorted(raw_values, raw_value))
                if insert_at <= 0:
                    corrected = (raw_value + correction_deltas[0]) % 360.0
                    return {
                        "corrected": float(corrected),
                        "mode": "lookup_table_clamped_delta_low",
                        "lookup_span": float(lookup_span),
                        "delta_degrees": float(correction_deltas[0]),
                    }
                if insert_at >= len(points):
                    corrected = (raw_value + correction_deltas[-1]) % 360.0
                    return {
                        "corrected": float(corrected),
                        "mode": "lookup_table_clamped_delta_high",
                        "lookup_span": float(lookup_span),
                        "delta_degrees": float(correction_deltas[-1]),
                    }

                left_raw = raw_values[insert_at - 1]
                right_raw = raw_values[insert_at]
                left_delta = correction_deltas[insert_at - 1]
                right_delta = correction_deltas[insert_at]
                span = max(1e-6, right_raw - left_raw)
                ratio = min(1.0, max(0.0, (raw_value - left_raw) / span))
                delta = left_delta + (right_delta - left_delta) * ratio
                corrected = (raw_value + delta) % 360.0
                return {
                    "corrected": float(corrected),
                    "mode": "lookup_table_local_delta",
                    "lookup_span": float(lookup_span),
                    "delta_degrees": float(delta),
                }

            insert_at = int(np.searchsorted(raw_values, raw_value))
            seam_interval = False
            if insert_at <= 0:
                left_raw, left_corrected = points[-1]
                right_raw, right_corrected = points[0]
                right_raw += 360.0
                raw_for_interp = raw_value + 360.0 if raw_value < left_raw else raw_value
                seam_interval = True
            elif insert_at >= len(points):
                left_raw, left_corrected = points[-1]
                right_raw, right_corrected = points[0]
                right_raw += 360.0
                raw_for_interp = raw_value
                seam_interval = True
            else:
                left_raw, left_corrected = points[insert_at - 1]
                right_raw, right_corrected = points[insert_at]
                raw_for_interp = raw_value
            span = max(1e-6, right_raw - left_raw)
            max_gap = _profile_float(calibration, "max_interpolation_gap_degrees", 120.0)
            if not seam_interval and max_gap > 0.0 and span > max_gap:
                left_delta = signed_degree_delta(left_corrected, left_raw % 360.0)
                right_delta = signed_degree_delta(right_corrected, right_raw % 360.0)
                left_distance = abs(raw_for_interp - left_raw)
                right_distance = abs(right_raw - raw_for_interp)
                if left_distance <= right_distance:
                    delta = left_delta
                    nearest_raw = left_raw
                    nearest_corrected = left_corrected
                else:
                    delta = right_delta
                    nearest_raw = right_raw
                    nearest_corrected = right_corrected
                corrected = (raw_value + delta) % 360.0
                return {
                    "corrected": float(corrected),
                    "mode": "lookup_table_large_gap_delta",
                    "lookup_span": float(lookup_span),
                    "gap_degrees": float(span),
                    "max_interpolation_gap_degrees": float(max_gap),
                    "nearest_raw": float(nearest_raw % 360.0),
                    "nearest_corrected": float(nearest_corrected % 360.0),
                    "delta_degrees": float(delta),
                }
            while right_corrected - left_corrected > 180.0:
                right_corrected -= 360.0
            while right_corrected - left_corrected < -180.0:
                right_corrected += 360.0
            ratio = min(1.0, max(0.0, (raw_for_interp - left_raw) / span))
            corrected = (left_corrected + (right_corrected - left_corrected) * ratio) % 360.0
            return {
                "corrected": float(corrected),
                "mode": "lookup_table_wrapped",
                "lookup_span": float(lookup_span),
                "delta_degrees": float(signed_degree_delta(corrected, raw_value)),
            }

    coefficients = calibration.get("coefficients")
    if isinstance(coefficients, (list, tuple)) and coefficients:
        try:
            center = float(calibration.get("input_center", 180.0))
            scale = max(1.0, abs(float(calibration.get("input_scale", 180.0))))
            x = (raw_value - center) / scale
            corrected = float(np.polyval([float(value) for value in coefficients], x)) % 360.0
            return {
                "corrected": float(corrected),
                "mode": "polynomial",
                "delta_degrees": float(signed_degree_delta(corrected, raw_value)),
            }
        except (TypeError, ValueError):
            pass

    offset = _profile_float(calibration, "offset_degrees", 0.0)
    return {
        "corrected": float((raw_value + offset) % 360.0),
        "mode": "offset",
        "delta_degrees": float(offset),
    }


def apply_axis_calibration(raw_reading, profile):
    return float(get_axis_calibration_details(raw_reading, profile)["corrected"])


def detect_rectified_tick_positions(img, roi, band_range, reference_y,
                                    min_length=10, hough_threshold=8,
                                    group_tolerance=6.0, max_angle_degrees=18.0):
    rx, ry, rw, rh = [int(round(value)) for value in roi]
    band_start, band_end = band_range
    y0 = ry + int(round(rh * float(band_start)))
    y1 = ry + int(round(rh * float(band_end)))
    crop = img[max(0, y0):min(img.shape[0], y1), rx:rx + rw]
    if crop.size == 0:
        return {
            "tick_positions": [],
            "segments": [],
            "band_roi": [rx, y0, rw, max(0, y1 - y0)],
            "reference_y": float(reference_y),
        }

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    inverted = cv2.GaussianBlur(cv2.bitwise_not(gray), (3, 3), 0)
    edges = cv2.Canny(inverted, 35, 110)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, vertical_kernel, iterations=1)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=int(hough_threshold),
        minLineLength=int(min_length),
        maxLineGap=5,
    )

    candidates = []
    if lines is not None:
        for line in lines:
            x1, local_y1, x2, local_y2 = [float(value) for value in line[0]]
            global_x1 = x1 + rx
            global_x2 = x2 + rx
            global_y1 = local_y1 + y0
            global_y2 = local_y2 + y0
            delta_y = global_y2 - global_y1
            delta_x = global_x2 - global_x1
            if abs(delta_y) < float(min_length):
                continue
            angle = abs(abs(math.degrees(math.atan2(delta_y, delta_x))) - 90.0)
            if angle > float(max_angle_degrees):
                continue
            if abs(delta_y) <= 1e-6:
                projected_x = (global_x1 + global_x2) / 2.0
            else:
                projected_x = global_x1 + (float(reference_y) - global_y1) * delta_x / delta_y
            if not (rx - 80.0 <= projected_x <= rx + rw + 80.0):
                continue
            length = float(math.hypot(delta_x, delta_y))
            candidates.append({
                "x": float(projected_x),
                "length": length,
                "segment": [float(global_x1), float(global_y1), float(global_x2), float(global_y2)],
            })

    candidates.sort(key=lambda item: item["x"])
    groups = []
    for candidate in candidates:
        if not groups:
            groups.append([candidate])
            continue
        center = sum(item["x"] for item in groups[-1]) / len(groups[-1])
        if candidate["x"] - center > float(group_tolerance):
            groups.append([candidate])
        else:
            groups[-1].append(candidate)

    positions = []
    grouped_segments = []
    for group in groups:
        weight_sum = sum(max(1e-6, item["length"]) for item in group)
        x = sum(item["x"] * max(1e-6, item["length"]) for item in group) / weight_sum
        positions.append(float(x))
        strongest = max(group, key=lambda item: item["length"])
        grouped_segments.append({
            "x": float(x),
            "length": float(strongest["length"]),
            "count": int(len(group)),
            "segment": list(strongest["segment"]),
        })
    return {
        "tick_positions": positions,
        "segments": grouped_segments,
        "band_roi": [rx, y0, rw, max(0, y1 - y0)],
        "reference_y": float(reference_y),
    }


def evaluate_axis_at_x(axis_details, x):
    coefficients = axis_details.get("axis_coefficients")
    if not isinstance(coefficients, (list, tuple)) or not coefficients:
        raise ValueError("几何流程 V4 主尺空间轴缺少拟合系数")
    return float(np.polyval([float(value) for value in coefficients], float(x)))


def build_main_tick_lattice_from_axis(axis_details, image_width, margin_px=120.0):
    coefficients = axis_details.get("axis_coefficients")
    if not isinstance(coefficients, (list, tuple)) or len(coefficients) != 2:
        return []
    slope = float(coefficients[0])
    intercept = float(coefficients[1])
    if abs(slope) <= 1e-9:
        return []
    lattice = []
    for half_index in range(-720, 1440):
        unwrapped_value = float(half_index) * MAIN_SCALE_DIVISION_DEGREE
        tick_x = (unwrapped_value - intercept) / slope
        if -float(margin_px) <= tick_x <= float(image_width) + float(margin_px):
            lattice.append({
                "x": float(tick_x),
                "value": float(unwrapped_value % 360.0),
                "unwrapped_value": float(unwrapped_value),
            })
    return sorted(lattice, key=lambda item: item["x"])


def order_vernier_ticks_from_zero(tick_positions, zero_x, expected_count=VERNIER_TOTAL_GRIDS):
    ticks = sorted(float(value) for value in (tick_positions or []))
    if not ticks:
        return [], {"pitch_px": None, "zero_tick_x": float(zero_x), "input_count": 0}
    gaps = [
        ticks[index + 1] - ticks[index]
        for index in range(len(ticks) - 1)
        if 12.0 <= ticks[index + 1] - ticks[index] <= 42.0
    ]
    pitch = float(np.median(gaps)) if gaps else 22.0
    zero_tolerance = max(12.0, pitch * 0.7)
    nearest_zero = min(ticks, key=lambda value: abs(value - float(zero_x)))
    zero_tick_x = float(nearest_zero) if abs(nearest_zero - float(zero_x)) <= zero_tolerance else float(zero_x)
    ordered = []
    synthetic_count = 0
    for index in range(int(expected_count)):
        expected_x = zero_tick_x + index * pitch
        nearest = min(ticks, key=lambda value: abs(value - expected_x))
        if abs(nearest - expected_x) <= max(8.0, pitch * 0.45):
            ordered.append(float(nearest))
        else:
            ordered.append(float(expected_x))
            synthetic_count += 1
    return ordered, {
        "pitch_px": float(pitch),
        "zero_tick_x": float(zero_tick_x),
        "input_count": int(len(ticks)),
        "synthetic_count": int(synthetic_count),
    }


def calculate_spatial_vernier_alignment(main_lattice, vernier_tick_positions,
                                        expected_count=VERNIER_TOTAL_GRIDS):
    main_ticks = sorted(main_lattice or [], key=lambda item: float(item.get("x", 0.0)))
    vernier_ticks = [float(value) for value in (vernier_tick_positions or [])[:expected_count]]
    if not main_ticks or not vernier_ticks:
        raise ValueError("几何流程 V4 刻线对齐失败：主尺或游标空间格为空")
    differences = []
    nearest_main_ticks = []
    for vx in vernier_ticks:
        nearest = min(main_ticks, key=lambda item: abs(float(item["x"]) - vx))
        differences.append(float(abs(float(nearest["x"]) - vx)))
        nearest_main_ticks.append(nearest)
    best_grid = int(np.argmin(np.array(differences, dtype=np.float64)))
    best_main = nearest_main_ticks[best_grid]
    main_pitch = median_positive_gap([float(item["x"]) for item in main_ticks], min_gap=8.0, max_gap=80.0)
    return {
        "method": "spatial_main_lattice_vernier_alignment",
        "best_grid": best_grid,
        "min_alignment_px": float(differences[best_grid]),
        "differences_px": differences,
        "main_tick_count": int(len(main_ticks)),
        "vernier_tick_count": int(len(vernier_ticks)),
        "main_pitch_px": None if main_pitch is None else float(main_pitch),
        "aligned_main_tick": {
            "x": float(best_main["x"]),
            "value": float(best_main["value"]),
            "unwrapped_value": float(best_main["unwrapped_value"]),
        },
    }


def digit_results_payload(all_digits):
    return [
        {
            "x1": float(d[4]),
            "y1": float(d[5]),
            "x2": float(d[6]),
            "y2": float(d[7]),
            "confidence": float(d[3]),
            "class": int(d[2]),
        }
        for d in all_digits
    ]


def recognize_geometry_v4(img, image_format, recognition_type, profile, loaded_model,
                          main_scale_roi, vernier_scale_roi, all_digits,
                          vernier_zero_x_global, vernier_zero_y_global,
                          zero_digit, debug_state):
    digit_conf_threshold = _profile_float(profile, "main_digit_conf_threshold", MAIN_DIGIT_CONF_THRESHOLD)
    try:
        digit_image_size = int(profile.get("main_digit_image_size", MAIN_DIGIT_PREDICT_IMAGE_SIZE))
    except (TypeError, ValueError):
        digit_image_size = MAIN_DIGIT_PREDICT_IMAGE_SIZE
    reference_width, reference_height = parse_reference_size(profile.get("reference_size"))
    x_scale = float(img.shape[1]) / max(1.0, float(reference_width))
    y_scale = float(img.shape[0]) / max(1.0, float(reference_height))
    label_pitch_px = _profile_float(profile, "main_label_pitch_px", 500.0) * x_scale
    label_pitch_tolerance_px = _profile_float(profile, "main_label_pitch_tolerance_px", 90.0)
    reference_y = _profile_float(profile, "rectified_reference_y_px", main_scale_roi[1] - 25.0) * y_scale
    main_band = _profile_band(profile, "main_rectified_band", [0.04, 0.36])
    vernier_band = _profile_band(profile, "vernier_rectified_band", [0.35, 0.90])
    main_group_tolerance = _profile_float(profile, "main_tick_group_tolerance_px", 6.0) * x_scale
    vernier_group_tolerance = _profile_float(profile, "vernier_tick_group_tolerance_px", 14.0) * x_scale

    main_rectified = detect_rectified_tick_positions(
        img, main_scale_roi, main_band, reference_y,
        min_length=max(8, int(round(14 * y_scale))), hough_threshold=8, group_tolerance=main_group_tolerance,
    )
    vernier_rectified = detect_rectified_tick_positions(
        img, vernier_scale_roi, vernier_band, reference_y,
        min_length=max(6, int(round(10 * y_scale))), hough_threshold=8, group_tolerance=vernier_group_tolerance,
    )
    low_conf_digits = dedupe_digits(
        detect_digits(
            loaded_model,
            img,
            conf_threshold=digit_conf_threshold,
            image_size=digit_image_size,
        )
    )
    low_conf_main_digits = filter_digits_by_roi(low_conf_digits, main_scale_roi)
    used_robust_main_digits = False
    try:
        axis_details = infer_main_scale_axis_from_digits(
            low_conf_main_digits,
            vernier_zero_x_global,
            image_width=img.shape[1],
            label_pitch_px=label_pitch_px,
            preferred_direction=int(profile.get("main_direction", 1)),
            label_pitch_tolerance_px=label_pitch_tolerance_px,
            axis_fit_mode=profile.get("axis_fit_mode", "adaptive"),
        )
    except ValueError as initial_axis_error:
        if not _profile_bool(profile, "robust_digit_detection", False):
            raise
        robust_main_digits = list(low_conf_main_digits)
        robust_main_digits.extend(
            detect_digits_robust(
                loaded_model,
                img,
                conf_threshold=digit_conf_threshold,
                roi=main_scale_roi,
                image_size=digit_image_size,
                profile=profile,
            )
        )
        if _profile_bool(profile, "main_digit_roi_crop_detection", True):
            robust_main_digits.extend(
                detect_digits_in_roi_crop(
                    loaded_model,
                    img,
                    main_scale_roi,
                    conf_threshold=digit_conf_threshold,
                    image_size=digit_image_size,
                    profile=profile,
                )
            )
        low_conf_main_digits = dedupe_digit_observations(filter_digits_by_roi(robust_main_digits, main_scale_roi))
        axis_details = infer_main_scale_axis_from_digits(
            low_conf_main_digits,
            vernier_zero_x_global,
            image_width=img.shape[1],
            label_pitch_px=label_pitch_px,
            preferred_direction=int(profile.get("main_direction", 1)),
            label_pitch_tolerance_px=label_pitch_tolerance_px,
            axis_fit_mode=profile.get("axis_fit_mode", "adaptive"),
        )
        axis_details["robust_retry_reason"] = str(initial_axis_error)
        used_robust_main_digits = True
    raw_zero_reading = evaluate_axis_at_x(axis_details, vernier_zero_x_global) % 360.0
    calibration_details = get_axis_calibration_details(raw_zero_reading, profile)
    calibrated_reading = float(calibration_details["corrected"])
    total_minutes = int(round(float(calibrated_reading) * 60.0)) % FULL_CIRCLE_MINUTES

    main_lattice = build_main_tick_lattice_from_axis(axis_details, image_width=img.shape[1])
    ordered_vernier_ticks, vernier_order_details = order_vernier_ticks_from_zero(
        vernier_rectified.get("tick_positions", []),
        vernier_zero_x_global,
        expected_count=VERNIER_TOTAL_GRIDS,
    )
    alignment_details = calculate_spatial_vernier_alignment(
        main_lattice,
        ordered_vernier_ticks,
        expected_count=VERNIER_TOTAL_GRIDS,
    )

    main_degrees = total_minutes // 60
    total_minute_remainder = total_minutes % 60
    main_tick_minutes = (total_minutes // 30) * 30
    main_half_minutes = int(main_tick_minutes % 60)
    vernier_minutes = int(total_minutes - main_tick_minutes)
    final_result = f"{main_degrees}°{total_minute_remainder:02d}′"

    label_count = len(axis_details.get("axis_points", []))
    if label_count >= 3:
        label_coverage = 1.0
    elif label_count == 2:
        label_coverage = 0.88
    elif label_count == 1:
        label_coverage = 0.74
    else:
        label_coverage = 0.0
    fit_residual = float(axis_details.get("fit_residual", 5.0))
    axis_confidence = max(0.0, min(1.0, 1.0 - fit_residual / 8.0))
    alignment_pitch = float(alignment_details.get("main_pitch_px") or 24.0)
    alignment_score = max(
        0.0,
        min(1.0, 1.0 - float(alignment_details["min_alignment_px"]) / max(1.0, alignment_pitch * 0.5)),
    )
    zero_digit_confidence = float(zero_digit[3]) if zero_digit else 0.0
    zero_confidence = max(0.55, zero_digit_confidence) if zero_digit else 0.0
    calibration_mode = str(calibration_details.get("mode", ""))
    calibration_confidence = 0.94
    if calibration_mode.startswith("lookup_table_clamped"):
        calibration_confidence = 0.78
    elif calibration_mode == "lookup_table_large_gap_delta":
        calibration_confidence = 0.58
    elif calibration_mode in {"offset", ""}:
        calibration_confidence = 0.72
    confidence = float(
        max(
            0.0,
            min(
                1.0,
                0.32 * axis_confidence
                + 0.25 * alignment_score
                + 0.18 * label_coverage
                + 0.15 * zero_confidence
                + 0.10 * calibration_confidence,
            ),
        )
    )
    if calibration_mode == "lookup_table_large_gap_delta":
        confidence = min(confidence, 0.72)

    debug_state["main_digits"] = [
        (
            float(item["x"]),
            int(round(item["value"] % 360.0)),
            float(item["confidence"]),
            float(item["bbox"][0]),
            float(item["bbox"][1]),
            float(item["bbox"][2]),
            float(item["bbox"][3]),
        )
        for item in axis_details.get("axis_points", [])
    ]
    debug_state.update({
        "main_lines": [float(item["x"]) for item in main_lattice],
        "vernier_lines_all": vernier_rectified.get("tick_positions", []),
        "vernier_lines": ordered_vernier_ticks,
        "left_tick_x": None,
        "summary": [
            "Flow: geometry_v4",
            f"Reading: {final_result}",
            f"Raw/cal: {raw_zero_reading:.2f}°/{calibrated_reading:.2f}°",
            f"Align grid: {alignment_details['best_grid']}, px {alignment_details['min_alignment_px']:.2f}",
        ],
    })

    return attach_debug_annotation({
        "success": True,
        "results": [
            {"label": "最终读数", "value": final_result, "confidence": confidence},
            {"label": "主尺度数", "value": f"{main_degrees}°", "confidence": axis_confidence},
            {"label": "主尺半度", "value": f"{main_half_minutes}′", "confidence": axis_confidence},
            {"label": "游标读数", "value": f"{vernier_minutes}′", "confidence": alignment_score},
        ],
        "message": "分光计读数完成（几何流程 V4）",
        "confidence": confidence,
        "digits": digit_results_payload(all_digits),
        "image_info": {
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "format": image_format,
        },
        "final_reading": final_result,
        "recognition_type": recognition_type,
        "calculation_details": {
            "flow": "geometry_v4",
            "reading_source": "spatial_zero_axis_calibrated",
            "main_degrees": int(main_degrees),
            "main_half_minutes": int(main_half_minutes),
            "vernier_minutes": int(vernier_minutes),
            "total_degrees": int(main_degrees),
            "total_minutes": int(total_minute_remainder),
            "vernier_zero_x": float(vernier_zero_x_global),
            "vernier_zero_y": float(vernier_zero_y_global),
            "zero_digit": {
                "x1": float(zero_digit[4]),
                "y1": float(zero_digit[5]),
                "x2": float(zero_digit[6]),
                "y2": float(zero_digit[7]),
                "confidence": float(zero_digit[3]),
            },
            "main_roi": main_scale_roi,
            "vernier_roi": vernier_scale_roi,
            "main_line_count": int(len(main_lattice)),
            "vernier_line_count": int(len(ordered_vernier_ticks)),
            "axis": axis_details,
            "raw_zero_reading": float(raw_zero_reading),
            "calibrated_reading": float(calibrated_reading),
            "calibration": calibration_details,
            "used_robust_main_digits": bool(used_robust_main_digits),
            "confidence_breakdown": {
                "label_coverage": float(label_coverage),
                "axis": float(axis_confidence),
                "alignment": float(alignment_score),
                "zero_digit": float(zero_digit_confidence),
                "zero": float(zero_confidence),
                "calibration": float(calibration_confidence),
            },
            "image_scale": {
                "reference_width": int(reference_width),
                "reference_height": int(reference_height),
                "x_scale": float(x_scale),
                "y_scale": float(y_scale),
                "scaled_label_pitch_px": float(label_pitch_px),
            },
            "continuous_total_minutes": int(total_minutes),
            "rectified_reference_y": float(reference_y),
            "main_rectified": main_rectified,
            "vernier_rectified": vernier_rectified,
            "main_lattice": {
                "tick_count": int(len(main_lattice)),
                "ticks": main_lattice,
            },
            "vernier_order": vernier_order_details,
            "vernier_alignment": alignment_details,
        },
    }, img, debug_state)


def recognize_image_internal(image_data, recognition_type="default"):
    try:
        try:
            img, image_format = decode_image_to_bgr(image_data)
        except ValueError as e:
            return {
                "success": False,
                "results": [],
                "message": str(e),
                "confidence": 0.0
            }

        h, w = img.shape[:2]
        print(f"[识别] 图片分辨率：{w}×{h}")
        recognition_type = normalize_recognition_type(recognition_type)
        profile = CAMERA_PROFILES.get(recognition_type, CAMERA_PROFILES["default"])

        if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
            return {
                "success": False,
                "results": [],
                "message": f"图片分辨率不足，请使用至少{MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}分辨率",
                "confidence": 0.0
            }

        loaded_model = load_model()
        if loaded_model is None:
            detail = LAST_MODEL_ERROR or "未知错误"
            return {
                "success": False,
                "results": [],
                "message": f"YOLO模型加载失败: {detail}",
                "debug_log": LOG_PATH,
                "model_path": YOLO_MODEL_PATH,
                "confidence": 0.0
            }

        main_scale_roi, vernier_scale_roi = get_meter_rois(w, h, recognition_type)
        debug_state = {
            "main_roi": main_scale_roi,
            "vernier_roi": vernier_scale_roi,
            "recognition_type": recognition_type,
        }
        print(f"[识别] 识别模式：{recognition_type} / {profile['name']}")
        print(f"[识别] 主尺ROI：{main_scale_roi}，游标ROI：{vernier_scale_roi}")

        print("[识别] 检测全图数字...")
        all_digits = dedupe_digits(
            detect_digits(
                loaded_model,
                img,
                conf_threshold=CONF_THRESHOLD,
                image_size=profile.get("digit_image_size", PREDICT_IMAGE_SIZE),
            )
        )
        raw_digits = filter_digits_by_roi(all_digits, main_scale_roi)
        vernier_digits = filter_digits_by_roi(all_digits, vernier_scale_roi)
        debug_state.update({
            "all_digits": all_digits,
            "summary": [
                f"Type: {recognition_type}",
                f"Digits: all {len(all_digits)}, main {len(raw_digits)}, vernier {len(vernier_digits)}",
            ],
        })
        print(f"[识别] 全图数字 {len(all_digits)} 个，主尺 {len(raw_digits)} 个，游标 {len(vernier_digits)} 个")

        print("[识别] 检测刻度线...")
        main_lines = detect_scale_lines(img,
                                        min_length=12,
                                        roi=main_scale_roi,
                                        filter_duplicates=True,
                                        hough_threshold=6)
        print(f"[识别] 主尺刻度线: {len(main_lines)} 条")

        vernier_lines_all = detect_scale_lines(img,
                                               min_length=12,
                                               roi=vernier_scale_roi,
                                               filter_duplicates=True,
                                               canny_low=20, canny_high=80,
                                               hough_threshold=8)
        debug_state.update({
            "main_lines": main_lines,
            "vernier_lines_all": vernier_lines_all,
            "summary": [
                f"Type: {recognition_type}",
                f"Digits: all {len(all_digits)}, main {len(raw_digits)}, vernier {len(vernier_digits)}",
                f"Lines: main {len(main_lines)}, vernier {len(vernier_lines_all)}",
            ],
        })

        if not main_lines:
            return attach_debug_annotation({
                "success": False,
                "results": [],
                "message": "主尺刻度线检测失败",
                "confidence": 0.0
            }, img, debug_state)

        if not vernier_lines_all:
            return attach_debug_annotation({
                "success": False,
                "results": [],
                "message": "游标尺刻度线检测失败",
                "confidence": 0.0
            }, img, debug_state)

        print("[识别] 检测游标0刻度...")
        try:
            vernier_zero_x_global, vernier_zero_y_global, zero_digit = detect_vernier_zero_from_digits(
                vernier_digits, vernier_lines_all
            )
        except ValueError as e:
            if not _profile_bool(profile, "robust_digit_detection", False):
                debug_state["summary"] = debug_state.get("summary", []) + [f"Error: {str(e)}"]
                return attach_debug_annotation({
                    "success": False,
                    "results": [],
                    "message": str(e),
                    "confidence": 0.0
                }, img, debug_state)
            print("[识别] 基础检测未找到游标0，启用光照增强重检...")
            robust_vernier_digits = []
            robust_vernier_digits.extend(
                detect_digits_robust(
                    loaded_model,
                    img,
                    conf_threshold=VERNIER_ZERO_CONF_THRESHOLD,
                    roi=vernier_scale_roi,
                    image_size=profile.get("digit_image_size", PREDICT_IMAGE_SIZE),
                    profile=profile,
                )
            )
            robust_vernier_digits.extend(
                detect_digits_in_roi_crop(
                    loaded_model,
                    img,
                    vernier_scale_roi,
                    conf_threshold=VERNIER_ZERO_CONF_THRESHOLD,
                    image_size=profile.get("digit_image_size", PREDICT_IMAGE_SIZE),
                    profile=profile,
                )
            )
            vernier_digits = dedupe_digit_observations(
                filter_digits_by_roi(vernier_digits + robust_vernier_digits, vernier_scale_roi)
            )
            debug_state["all_digits"] = dedupe_digit_observations(all_digits + vernier_digits)
            try:
                vernier_zero_x_global, vernier_zero_y_global, zero_digit = detect_vernier_zero_from_digits(
                    vernier_digits, vernier_lines_all
                )
            except ValueError:
                debug_state["summary"] = debug_state.get("summary", []) + [f"Error: {str(e)}"]
                return attach_debug_annotation({
                    "success": False,
                    "results": [],
                    "message": str(e),
                    "confidence": 0.0
                }, img, debug_state)

        zero_x_mode = str(profile.get("vernier_zero_x_mode", "detected_line")).strip().lower()
        if zero_x_mode == "digit_left_edge" and zero_digit is not None:
            vernier_zero_x_global = float(zero_digit[4])
        try:
            reference_width = float(profile.get("reference_size", [REFERENCE_IMAGE_WIDTH])[0])
            zero_x_offset_px = float(profile.get("vernier_zero_x_offset_px", 0.0))
        except (TypeError, ValueError, IndexError):
            reference_width = float(REFERENCE_IMAGE_WIDTH)
            zero_x_offset_px = 0.0
        if reference_width > 0:
            vernier_zero_x_global += zero_x_offset_px * float(w) / reference_width

        vernier_lines, vernier_direction = select_ordered_vernier_lines(
            vernier_lines_all,
            vernier_zero_x_global,
            expected_count=VERNIER_TOTAL_GRIDS,
            preferred_direction=int(profile.get("vernier_direction", 0)),
        )
        debug_state.update({
            "vernier_zero_x": vernier_zero_x_global,
            "vernier_zero_y": vernier_zero_y_global,
            "vernier_lines": vernier_lines,
            "summary": [
                f"Type: {recognition_type}",
                f"Digits: all {len(all_digits)}, main {len(raw_digits)}, vernier {len(vernier_digits)}",
                f"Lines: main {len(main_lines)}, vernier {len(vernier_lines)} / {len(vernier_lines_all)}",
                f"Vernier 0 x: {vernier_zero_x_global:.1f}",
            ],
        })
        print(f"[识别] 游标0线X={vernier_zero_x_global:.2f}，游标方向={vernier_direction}，游标尺刻度线: {len(vernier_lines)} 条")

        reading_flow = str(profile.get("reading_flow", "legacy")).lower()
        if reading_flow == "geometry_v4":
            print("[识别] 使用几何流程 V4...")
            try:
                return recognize_geometry_v4(
                    img,
                    image_format,
                    recognition_type,
                    profile,
                    loaded_model,
                    main_scale_roi,
                    vernier_scale_roi,
                    all_digits,
                    vernier_zero_x_global,
                    vernier_zero_y_global,
                    zero_digit,
                    debug_state,
                )
            except ValueError as e:
                debug_state["summary"] = debug_state.get("summary", []) + [f"Error: {str(e)}"]
                return attach_debug_annotation({
                    "success": False,
                    "results": [],
                    "message": str(e),
                    "confidence": 0.0,
                    "calculation_details": {
                        "flow": "geometry_v4",
                        "main_roi": main_scale_roi,
                        "vernier_roi": vernier_scale_roi,
                    },
                }, img, debug_state)

        print("[识别] 检测主尺数字...")
        main_digits = merge_digits_to_scale_numbers(raw_digits)
        debug_state["main_digits"] = main_digits
        print(f"[识别] 合并后 {len(main_digits)} 个整十刻度")

        if not main_digits:
            debug_state["summary"] = debug_state.get("summary", []) + ["Error: no main scale numbers"]
            return attach_debug_annotation({
                "success": False,
                "results": [],
                "message": "主尺未检测到任何有效整十刻度",
                "confidence": 0.0
            }, img, debug_state)

        if len(vernier_lines) < max(8, VERNIER_TOTAL_GRIDS // 2):
            debug_state["summary"] = debug_state.get("summary", []) + [f"Error: only {len(vernier_lines)} vernier lines"]
            return attach_debug_annotation({
                "success": False,
                "results": [],
                "message": f"游标尺刻度线不足（仅检测到{len(vernier_lines)}条），请调整光照或拍摄角度",
                "confidence": 0.0
            }, img, debug_state)

        print("[识别] 计算主尺读数...")
        try:
            main_degrees, main_half_minutes, main_details = calculate_main_scale_reading_precise(
                vernier_zero_x_global,
                main_digits,
                main_lines,
                preferred_direction=int(profile.get("main_direction", 1)),
                image_width=w,
            )
        except ValueError as e:
            debug_state["summary"] = debug_state.get("summary", []) + [f"Error: {str(e)}"]
            return attach_debug_annotation({
                "success": False,
                "results": [],
                "message": str(e),
                "confidence": 0.0,
                "calculation_details": {
                    "main_roi": main_scale_roi,
                    "vernier_roi": vernier_scale_roi,
                    "main_line_count": int(len(main_lines)),
                    "vernier_line_count": int(len(vernier_lines)),
                    "main_digits": [
                        {"x": float(d[0]), "value": int(d[1]), "confidence": float(d[2])}
                        for d in main_digits
                    ],
                }
            }, img, debug_state)

        print("[识别] 计算游标读数...")
        try:
            vernier_minutes, best_grid, vernier_details = calculate_vernier_reading_precise(main_lines, vernier_lines)
        except ValueError as e:
            debug_state["summary"] = debug_state.get("summary", []) + [f"Error: {str(e)}"]
            return attach_debug_annotation({
                "success": False,
                "results": [],
                "message": str(e),
                "confidence": 0.0
            }, img, debug_state)

        main_direction = int(
            main_details.get("fit", {}).get(
                "direction",
                main_details.get("preferred_direction", profile.get("main_direction", 1)),
            )
        )
        main_degrees, main_half_minutes, main_details = refine_main_scale_with_vernier(
            main_degrees,
            main_half_minutes,
            main_details,
            vernier_minutes,
            direction=main_direction,
        )

        total_degrees = int(main_degrees)
        total_minutes = int(main_half_minutes) + int(vernier_minutes)

        if total_minutes >= 60:
            total_degrees += 1
            total_minutes -= 60
        if total_degrees >= 360:
            total_degrees -= 360

        final_result = f"{total_degrees}°{total_minutes:02d}′"
        debug_state.update({
            "left_tick_x": main_details.get("left_tick_x"),
            "summary": [
                f"Reading: {final_result}",
                f"Main: {main_degrees} deg + {main_half_minutes} min",
                f"Vernier: {vernier_minutes} min, grid {best_grid}",
                f"Lines: main {len(main_lines)}, vernier {len(vernier_lines)}",
            ],
        })

        digit_conf = float(np.mean([float(d[3]) for d in all_digits])) if all_digits else 0.0
        line_coverage = min(1.0, len(vernier_lines) / float(VERNIER_TOTAL_GRIDS))
        fit_residual = float(main_details.get("fit", {}).get("residual", 2.0))
        main_conf = max(0.0, min(1.0, 1.0 - fit_residual / 4.0))
        vernier_conf = float(vernier_details.get("alignment_confidence", 0.7))
        confidence = float(np.mean([digit_conf, line_coverage, main_conf, vernier_conf]))

        results = []
        results.append({"label": "最终读数", "value": final_result, "confidence": confidence})
        results.append({"label": "主尺度数", "value": f"{main_degrees}°", "confidence": main_conf})
        results.append({"label": "主尺半度", "value": f"{main_half_minutes}′", "confidence": main_conf})
        results.append({"label": "游标读数", "value": f"{vernier_minutes}′", "confidence": vernier_conf})

        digits_result = []
        for d in all_digits:
            digits_result.append({
                "x1": float(d[4]),
                "y1": float(d[5]),
                "x2": float(d[6]),
                "y2": float(d[7]),
                "confidence": float(d[3]),
                "class": int(d[2])
            })

        return attach_debug_annotation({
            "success": True,
            "results": results,
            "message": "分光计读数完成",
            "confidence": float(confidence),
            "digits": digits_result,
            "image_info": {"width": w, "height": h, "format": image_format},
            "final_reading": final_result,
            "recognition_type": recognition_type,
            "calculation_details": {
                "main_degrees": int(main_degrees),
                "main_half_minutes": int(main_half_minutes),
                "vernier_minutes": int(vernier_minutes),
                "total_degrees": int(total_degrees),
                "total_minutes": int(total_minutes),
                "vernier_zero_x": float(vernier_zero_x_global),
                "vernier_zero_y": float(vernier_zero_y_global),
                "zero_digit": {
                    "x1": float(zero_digit[4]),
                    "y1": float(zero_digit[5]),
                    "x2": float(zero_digit[6]),
                    "y2": float(zero_digit[7]),
                    "confidence": float(zero_digit[3]),
                },
                "main_roi": main_scale_roi,
                "vernier_roi": vernier_scale_roi,
                "main_line_count": int(len(main_lines)),
                "vernier_line_count": int(len(vernier_lines)),
                "vernier_direction": int(vernier_direction),
                "main": main_details,
                "vernier": vernier_details,
            }
        }, img, debug_state)

    except Exception as e:
        import traceback
        print(f"[识别错误] {str(e)}")
        print(traceback.format_exc())
        return {
            "success": False,
            "results": [],
            "message": f"识别失败: {str(e)}",
            "confidence": 0.0
        }


def recognize_image_with_timeout(image_data, recognition_type='default', timeout=30):
    result = {"success": False, "message": "识别未执行", "results": [], "confidence": 0.0}
    exception = [None]

    if not RECOGNITION_LOCK.acquire(blocking=False):
        return {
            "success": False,
            "message": "已有表盘识别任务正在执行，请稍后再试",
            "results": [],
            "confidence": 0.0,
            "busy": True,
        }
    
    def recognize():
        try:
            res = recognize_image_internal(image_data, recognition_type)
            result.update(res)
        except Exception as e:
            exception[0] = e
            result["success"] = False
            result["message"] = f"线程内识别异常: {str(e)}"
            result["results"] = []
            result["confidence"] = 0.0
        finally:
            RECOGNITION_LOCK.release()

    thread = threading.Thread(target=recognize, daemon=True)
    thread.start()
    thread.join(timeout)
    
    if thread.is_alive():
        return {"success": False, "message": "识别超时", "results": [], "confidence": 0.0}
    
    if exception[0]:
        return {"success": False, "message": f"识别异常: {str(exception[0])}", "results": [], "confidence": 0.0}
    
    return result

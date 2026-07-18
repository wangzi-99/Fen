import cv2
import numpy as np
import base64
import io
from PIL import Image
import os
import sys
import threading

def get_resource_path(relative_path):
    module_dir = os.path.dirname(os.path.abspath(__file__))
    if hasattr(sys, "_MEIPASS"):
        bundle_path = os.path.join(sys._MEIPASS, os.path.basename(module_dir), relative_path)
        if os.path.exists(bundle_path):
            return bundle_path
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(module_dir, relative_path)

CROSS_MODEL_PATH = get_resource_path("best.pt")
print(f"[自动对焦] YOLO模型路径: {CROSS_MODEL_PATH}")
CONF_THRESHOLD = 0.5
MODEL_IMAGE_SIZE = 960
FOCUS_DETECT_CONF_THRESHOLD = 0.05
BLACK_FOCUS_DETECT_CONF_THRESHOLD = 0.02
BLACK_HORIZONTAL_CONF_THRESHOLD = 0.16
BLACK_VERTICAL_CONF_THRESHOLD = 0.16
BLACK_HORIZONTAL_SHARPNESS_THRESHOLD = 50.0
BLACK_VERTICAL_SHARPNESS_THRESHOLD = 70.0
BLACK_GEOMETRY_THRESHOLD = 0.42
BLACK_COMBINED_CLEAR_THRESHOLD = 0.62
BLACK_RETICLE_WEAK_AXIS_THRESHOLD = 1.35
BLACK_RETICLE_STRONG_AXIS_THRESHOLD = 2.6
BLACK_RETICLE_MIN_VERTICAL_EDGE = 3.4
BLACK_RETICLE_MIN_HORIZONTAL_EDGE = 4.2
BLACK_RETICLE_MIN_WEAK_LAPLACIAN = 12.0
GREEN_CROSS_CLEAR_THRESHOLD = 26.0
GREEN_CROSS_MODEL_CONF_THRESHOLD = 0.45
GREEN_CROSS_HORIZONTAL_SHARPNESS_THRESHOLD = 150.0
GREEN_CROSS_VERTICAL_SHARPNESS_THRESHOLD = 140.0
GREEN_CROSS_HORIZONTAL_CONTRAST_THRESHOLD = 11.0
GREEN_CROSS_VERTICAL_CONTRAST_THRESHOLD = 10.0
GREEN_CROSS_MODEL_GEOMETRY_THRESHOLD = 0.62
GREEN_CROSS_MIN_LINE_LENGTH = 10
GREEN_CROSS_MAX_FILL_RATIO = 0.25
GREEN_CROSS_MAX_STROKE_RATIO = 0.16

cross_model = None

def load_cross_model():
    global cross_model
    if cross_model is None:
        from ultralytics import YOLO
        if not os.path.exists(CROSS_MODEL_PATH):
            raise FileNotFoundError(f"自动对焦模型文件不存在: {CROSS_MODEL_PATH}")
        cross_model = YOLO(CROSS_MODEL_PATH)
    return cross_model

def decode_image_data(image_data):
    if isinstance(image_data, str):
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        img_data = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(img_data)).convert('RGB')
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return image_data

def detect_cross_from_image(image_data):
    img = decode_image_data(image_data)

    return _predict_focus_lines(img, conf=CONF_THRESHOLD)

def detect_cross_from_image_with_timeout(image_data, timeout=20):
    result = {}
    exception = [None]
    
    def detect():
        try:
            crosses = detect_cross_from_image(image_data)
            result['success'] = True
            result['crosses'] = crosses
            result['message'] = '检测成功'
        except Exception as e:
            exception[0] = e
            result['success'] = False
            result['message'] = str(e)
    
    thread = threading.Thread(target=detect)
    thread.start()
    thread.join(timeout)
    
    if thread.is_alive():
        return {'success': False, 'message': '检测超时'}
    if exception[0]:
        return {'success': False, 'message': str(exception[0])}
    return result

def _inner_field_mask(height, width, y_min_ratio=0.12, y_max_ratio=0.82):
    yy, xx = np.ogrid[:height, :width]
    cx = width / 2.0
    cy = height / 2.0
    rx = width * 0.38
    ry = height * 0.42
    ellipse = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2 <= 1.0
    vertical_band = (yy >= height * y_min_ratio) & (yy <= height * y_max_ratio)
    return ellipse & vertical_band

def _bright_field_mask(gray):
    height, width = gray.shape
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _inner_field_mask(height, width)

    image_center_x = width / 2.0
    image_center_y = height / 2.0

    def contour_score(contour):
        area = cv2.contourArea(contour)
        moments = cv2.moments(contour)
        if moments['m00'] == 0:
            return -1
        center_x = moments['m10'] / moments['m00']
        center_y = moments['m01'] / moments['m00']
        normalized_distance = ((center_x - image_center_x) / width) ** 2 + ((center_y - image_center_y) / height) ** 2
        return area - normalized_distance * area * 1.8

    field_contour = max(contours, key=contour_score)
    field = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(field, [field_contour], -1, 1, thickness=-1)
    field = cv2.erode(field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    return field.astype(bool)

def _edge_focus_score(channel, mask):
    if mask is None or np.count_nonzero(mask) < 20:
        return 0.0

    laplacian = cv2.Laplacian(channel, cv2.CV_32F, ksize=3)
    values = np.abs(laplacian[mask])
    if values.size < 20:
        return 0.0

    return float(np.percentile(values, 90) + np.mean(values) * 0.25)

def _masked_edge_score(edge_values, mask):
    values = np.abs(edge_values[mask])
    if values.size < 20:
        return 0.0
    return float(np.percentile(values, 75) * 0.75 + np.mean(values) * 0.25)

def _clear_score(raw_score, threshold):
    if threshold <= 0:
        return 0.0
    return round(float(min(100.0, raw_score / threshold * 100.0)), 1)

def _model_names():
    model = load_cross_model()
    names = getattr(model, "names", {})
    return names if isinstance(names, dict) else {idx: name for idx, name in enumerate(names)}

def _predict_focus_lines(img, conf=FOCUS_DETECT_CONF_THRESHOLD):
    model = load_cross_model()
    names = _model_names()
    results = model.predict(img, conf=conf, imgsz=MODEL_IMAGE_SIZE, verbose=False)

    detections = []
    for res in results:
        for box in res.boxes:
            x1, y1, x2, y2 = [int(round(float(value))) for value in box.xyxy[0]]
            class_id = int(box.cls[0]) if getattr(box, "cls", None) is not None else -1
            detections.append({
                'x1': x1,
                'y1': y1,
                'x2': x2,
                'y2': y2,
                'class_id': class_id,
                'class_name': names.get(class_id, str(class_id)),
                'confidence': float(box.conf[0])
            })

    detections.sort(key=lambda item: item.get('confidence', 0), reverse=True)
    return detections

def _box_center(box):
    return ((box['x1'] + box['x2']) / 2.0, (box['y1'] + box['y2']) / 2.0)

def _box_size(box):
    return (max(1, box['x2'] - box['x1']), max(1, box['y2'] - box['y1']))

def _green_environment_roi(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    height, width = img.shape[:2]
    b, g, r = cv2.split(img)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]

    yy = np.arange(height).reshape(-1, 1)
    top_region = yy < height * 0.50
    green_mask = (
        top_region
        & (g > 55)
        & (saturation > 35)
        & (hue >= 34)
        & (hue <= 96)
        & (g.astype(np.int16) > r.astype(np.int16) + 14)
        & (g.astype(np.int16) >= b.astype(np.int16) - 4)
    )
    green_mask = cv2.morphologyEx(green_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(green_mask, 8)

    best = None
    best_score = 0.0
    for component_id in range(1, component_count):
        x, y, w, h, area = stats[component_id]
        if area < 180 or w < width * 0.025 or h < height * 0.015:
            continue
        if y > height * 0.48 or y + h > height * 0.55:
            continue

        crop_green = g[y:y + h, x:x + w]
        brightness = float(np.percentile(crop_green, 75)) if crop_green.size else 0.0
        rectangularity = area / max(float(w * h), 1.0)
        center_x = x + w / 2.0
        centered_score = 1.0 - min(1.0, abs(center_x - width / 2.0) / (width * 0.35))
        score = area * (0.55 + rectangularity) * (0.5 + centered_score) * max(brightness, 1.0)
        if score > best_score:
            pad_x = max(10, int(w * 0.14))
            pad_y = max(8, int(h * 0.20))
            best = {
                'x1': max(0, int(x - pad_x)),
                'y1': max(0, int(y - pad_y)),
                'x2': min(width, int(x + w + pad_x)),
                'y2': min(height, int(y + h + pad_y)),
                'component_area': int(area)
            }
            best_score = score

    return best

def _box_center_inside(box, roi, margin_ratio=0.08):
    if roi is None:
        return False
    cx, cy = _box_center(box)
    roi_w = max(1, roi['x2'] - roi['x1'])
    roi_h = max(1, roi['y2'] - roi['y1'])
    margin_x = roi_w * margin_ratio
    margin_y = roi_h * margin_ratio
    return (
        roi['x1'] - margin_x <= cx <= roi['x2'] + margin_x
        and roi['y1'] - margin_y <= cy <= roi['y2'] + margin_y
    )

def _select_line_detection(detections, class_id, roi=None, max_center_y=None):
    candidates = [item for item in detections if item.get('class_id') == class_id]
    if roi is not None:
        roi_candidates = [item for item in candidates if _box_center_inside(item, roi)]
        if roi_candidates:
            candidates = roi_candidates
    if max_center_y is not None:
        top_candidates = [item for item in candidates if _box_center(item)[1] <= max_center_y]
        if top_candidates:
            candidates = top_candidates
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.get('confidence', 0))

def _bbox_laplacian_score(img, box, channel='gray', padding=4):
    height, width = img.shape[:2]
    x1 = max(0, int(box['x1']) - padding)
    y1 = max(0, int(box['y1']) - padding)
    x2 = min(width, int(box['x2']) + padding)
    y2 = min(height, int(box['y2']) + padding)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    crop = img[y1:y2, x1:x2]
    if channel == 'green':
        focus_channel = crop[:, :, 1]
    else:
        focus_channel = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if focus_channel.size < 20:
        return 0.0

    laplacian = np.abs(cv2.Laplacian(focus_channel, cv2.CV_32F, ksize=3))
    return float(np.percentile(laplacian, 90) + np.mean(laplacian) * 0.2)

def _oriented_green_line_quality(img, box, orientation):
    height, width = img.shape[:2]
    x1, y1, x2, y2 = [int(box[key]) for key in ('x1', 'y1', 'x2', 'y2')]
    line_width = max(1, x2 - x1)
    line_height = max(1, y2 - y1)

    if orientation == 'horizontal':
        pad_x = max(4, int(line_width * 0.04))
        pad_y = max(18, int(line_height * 1.7))
    else:
        pad_x = max(18, int(line_width * 1.7))
        pad_y = max(4, int(line_height * 0.04))

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return {'contrast': 0.0, 'edge': 0.0, 'width_ratio': 1.0, 'raw_contrast': 0.0}

    crop = img[y1:y2, x1:x2].astype(np.float32)
    b, g, r = cv2.split(crop)
    green_score = g - 0.35 * r - 0.65 * b
    green_score = cv2.GaussianBlur(green_score, (3, 3), 0)

    axis = 1 if orientation == 'horizontal' else 0
    profile = green_score.mean(axis=axis)
    raw_profile = g.mean(axis=axis)
    if profile.size < 5:
        return {'contrast': 0.0, 'edge': 0.0, 'width_ratio': 1.0, 'raw_contrast': 0.0}

    background = float(np.percentile(profile, 25))
    peak = float(np.percentile(profile, 96))
    contrast = peak - background
    half_peak = background + contrast * 0.5
    width_ratio = float(np.mean(profile >= half_peak)) if contrast > 0 else 1.0
    gradient = np.abs(np.diff(profile))
    edge = float(np.percentile(gradient, 95)) if gradient.size else 0.0
    raw_contrast = float(np.percentile(raw_profile, 96) - np.percentile(raw_profile, 25))

    return {
        'contrast': round(float(contrast), 2),
        'edge': round(float(edge), 2),
        'width_ratio': round(width_ratio, 3),
        'raw_contrast': round(raw_contrast, 2)
    }

def _line_pair_geometry_score(horizontal, vertical):
    if not horizontal or not vertical:
        return 0.0

    h_w, h_h = _box_size(horizontal)
    v_w, v_h = _box_size(vertical)
    h_cx, h_cy = _box_center(horizontal)
    v_cx, v_cy = _box_center(vertical)

    horizontal_aspect = h_w / max(float(h_h), 1.0)
    vertical_aspect = v_h / max(float(v_w), 1.0)
    horizontal_score = min(1.0, horizontal_aspect / 3.0)
    vertical_score = min(1.0, vertical_aspect / 3.0)

    center_x_score = 1.0 - min(1.0, abs(h_cx - v_cx) / max(h_w * 0.42, 12.0))
    center_y_score = 1.0 - min(1.0, abs(h_cy - v_cy) / max(v_h * 0.42, 12.0))
    crosses_horizontal = horizontal['x1'] - h_w * 0.12 <= v_cx <= horizontal['x2'] + h_w * 0.12
    crosses_vertical = vertical['y1'] - v_h * 0.12 <= h_cy <= vertical['y2'] + v_h * 0.12
    intersection_score = 1.0 if crosses_horizontal and crosses_vertical else 0.62

    return float(min(horizontal_score, vertical_score, center_x_score, center_y_score, intersection_score))

def _serialize_detection(box):
    if not box:
        return None
    return {
        'x1': int(box['x1']),
        'y1': int(box['y1']),
        'x2': int(box['x2']),
        'y2': int(box['y2']),
        'confidence': round(float(box.get('confidence', 0)), 3),
        'class_id': int(box.get('class_id', -1)),
        'class_name': box.get('class_name', '')
    }

def _analyze_black_reticle(img):
    height, width = img.shape[:2]
    detections = _predict_focus_lines(img, conf=BLACK_FOCUS_DETECT_CONF_THRESHOLD)
    green_roi = _green_environment_roi(img)

    horizontal = _select_line_detection(detections, 0, roi=green_roi, max_center_y=height * 0.52)
    vertical = _select_line_detection(detections, 1, roi=green_roi, max_center_y=height * 0.52)
    if horizontal is None or vertical is None:
        present_count = int(horizontal is not None) + int(vertical is not None)
        return {
            'success': True,
            'target': 'black_reticle',
            'is_clear': False,
            'score': round(float(present_count * 18), 1),
            'raw_score': 0,
            'threshold': 100,
            'green_roi': green_roi,
            'horizontal_detection': _serialize_detection(horizontal),
            'vertical_detection': _serialize_detection(vertical),
            'message': '绿色框内未检测到完整黑色准线'
        }

    horizontal_sharpness = _bbox_laplacian_score(img, horizontal, channel='gray')
    vertical_sharpness = _bbox_laplacian_score(img, vertical, channel='gray')
    geometry_score = _line_pair_geometry_score(horizontal, vertical)
    horizontal_confidence = float(horizontal.get('confidence', 0))
    vertical_confidence = float(vertical.get('confidence', 0))

    horizontal_conf_score = horizontal_confidence / BLACK_HORIZONTAL_CONF_THRESHOLD
    vertical_conf_score = vertical_confidence / BLACK_VERTICAL_CONF_THRESHOLD
    horizontal_sharp_score = horizontal_sharpness / BLACK_HORIZONTAL_SHARPNESS_THRESHOLD
    vertical_sharp_score = vertical_sharpness / BLACK_VERTICAL_SHARPNESS_THRESHOLD
    geometry_clear_score = geometry_score / BLACK_GEOMETRY_THRESHOLD
    normalized_parts = (
        horizontal_conf_score,
        vertical_conf_score,
        horizontal_sharp_score,
        vertical_sharp_score,
        geometry_clear_score
    )
    limiting_score = min(normalized_parts)
    combined_score = (
        min(horizontal_conf_score, 1.2) * 0.16
        + min(vertical_conf_score, 1.2) * 0.16
        + min(horizontal_sharp_score, 1.2) * 0.23
        + min(vertical_sharp_score, 1.2) * 0.23
        + min(geometry_clear_score, 1.2) * 0.22
    )
    display_score = round(float(min(100.0, max(limiting_score, combined_score) * 100.0)), 1)
    has_basic_detection = horizontal_conf_score >= 0.45 and vertical_conf_score >= 0.45
    has_basic_sharpness = horizontal_sharp_score >= 0.35 and vertical_sharp_score >= 0.35
    has_basic_geometry = geometry_clear_score >= 0.50
    is_clear = (
        display_score >= 100.0
        or limiting_score >= 1.0
        or (
            combined_score >= BLACK_COMBINED_CLEAR_THRESHOLD
            and has_basic_detection
            and has_basic_sharpness
            and has_basic_geometry
        )
    )

    message = '绿色框内黑色准线清晰' if is_clear else '绿色框内黑色准线仍需调焦'
    if green_roi is None:
        message = f"{message}（未稳定定位绿色框，已用模型框回退）"

    return {
        'success': True,
        'target': 'black_reticle',
        'is_clear': bool(is_clear),
        'score': display_score,
        'raw_score': round(float(min(horizontal_sharpness, vertical_sharpness)), 2),
        'threshold': 100,
        'green_roi': green_roi,
        'horizontal_detection': _serialize_detection(horizontal),
        'vertical_detection': _serialize_detection(vertical),
        'horizontal_confidence': round(horizontal_confidence, 3),
        'vertical_confidence': round(vertical_confidence, 3),
        'horizontal_sharpness': round(float(horizontal_sharpness), 2),
        'vertical_sharpness': round(float(vertical_sharpness), 2),
        'geometry_score': round(float(geometry_score), 3),
        'limiting_score': round(float(limiting_score), 3),
        'combined_score': round(float(combined_score), 3),
        'candidate_detections': len(detections),
        'message': message
    }

def _analyze_black_reticle_legacy(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    height, width = gray.shape

    field_mask = _bright_field_mask(gray) | _inner_field_mask(height, width, 0.08, 0.88)
    if np.count_nonzero(field_mask) < 100:
        return {
            'success': False,
            'target': 'black_reticle',
            'is_clear': False,
            'score': 0,
            'raw_score': 0,
            'threshold': BLACK_RETICLE_WEAK_AXIS_THRESHOLD,
            'message': '未找到有效目镜视场'
        }

    saturation = hsv[:, :, 1]
    yy, xx = np.ogrid[:height, :width]
    green_mask = (
        (img[:, :, 1].astype(np.int16) > img[:, :, 2].astype(np.int16) + 18)
        & (img[:, :, 1].astype(np.int16) > img[:, :, 0].astype(np.int16) + 12)
        & (img[:, :, 1] > 65)
    )
    bottom_block_guard = (yy > height * 0.55) & (np.abs(xx - width / 2.0) < width * 0.25)
    usable_mask = field_mask & ~green_mask & ~bottom_block_guard & (saturation < 210)

    usable_values = gray[usable_mask]
    if usable_values.size < 1000:
        return {
            'success': False,
            'target': 'black_reticle',
            'is_clear': False,
            'score': 0,
            'raw_score': 0,
            'threshold': BLACK_RETICLE_WEAK_AXIS_THRESHOLD,
            'message': '有效准线区域不足'
        }

    blur_size = max(31, (min(height, width) // 8) | 1)
    local_background = cv2.GaussianBlur(gray, (blur_size, blur_size), 0).astype(np.float32)
    global_background = float(np.percentile(usable_values, 72))
    local_darkness = np.maximum(0, local_background - gray.astype(np.float32))
    global_darkness = np.maximum(0, global_background - gray.astype(np.float32)) * 0.25
    darkness = np.maximum(local_darkness, global_darkness)
    darkness[~usable_mask] = 0

    col_counts = usable_mask.sum(axis=0).astype(np.float32)
    row_counts = usable_mask.sum(axis=1).astype(np.float32)
    col_profile = darkness.sum(axis=0) / np.maximum(col_counts, 1)
    row_profile = darkness.sum(axis=1) / np.maximum(row_counts, 1)
    col_profile[col_counts < height * 0.18] = 0
    row_profile[row_counts < width * 0.18] = 0
    col_profile = cv2.GaussianBlur(col_profile.reshape(1, -1), (11, 1), 0).ravel()
    row_profile = cv2.GaussianBlur(row_profile.reshape(-1, 1), (1, 11), 0).ravel()

    vertical_peak_x = int(np.argmax(col_profile))
    horizontal_peak_y = int(np.argmax(row_profile))
    nonzero_cols = col_profile[col_profile > 0]
    nonzero_rows = row_profile[row_profile > 0]
    vertical_prominence = float(col_profile[vertical_peak_x] - np.median(nonzero_cols)) if nonzero_cols.size else 0.0
    horizontal_prominence = float(row_profile[horizontal_peak_y] - np.median(nonzero_rows)) if nonzero_rows.size else 0.0

    contrast_gray = np.clip(darkness * 8.0, 0, 255).astype(np.uint8)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    contrast_laplacian = cv2.Laplacian(contrast_gray, cv2.CV_32F, ksize=3)
    vertical_band = usable_mask[:, max(0, vertical_peak_x - 3):min(width, vertical_peak_x + 4)]
    horizontal_band = usable_mask[max(0, horizontal_peak_y - 3):min(height, horizontal_peak_y + 4), :]
    vertical_slice = slice(max(0, vertical_peak_x - 3), min(width, vertical_peak_x + 4))
    horizontal_slice = slice(max(0, horizontal_peak_y - 3), min(height, horizontal_peak_y + 4))
    vertical_edge = (
        _masked_edge_score(grad_x[:, vertical_slice], vertical_band)
        if np.any(vertical_band) else 0.0
    )
    horizontal_edge = (
        _masked_edge_score(grad_y[horizontal_slice, :], horizontal_band)
        if np.any(horizontal_band) else 0.0
    )
    vertical_laplacian = (
        float(np.percentile(np.abs(laplacian[:, vertical_slice])[vertical_band], 90))
        if np.any(vertical_band) else 0.0
    )
    horizontal_laplacian = (
        float(np.percentile(np.abs(laplacian[horizontal_slice, :])[horizontal_band], 90))
        if np.any(horizontal_band) else 0.0
    )
    vertical_contrast_laplacian = (
        float(np.percentile(np.abs(contrast_laplacian[:, vertical_slice])[vertical_band], 90))
        if np.any(vertical_band) else 0.0
    )
    horizontal_contrast_laplacian = (
        float(np.percentile(np.abs(contrast_laplacian[horizontal_slice, :])[horizontal_band], 90))
        if np.any(horizontal_band) else 0.0
    )
    vertical_sharpness = max(vertical_laplacian, vertical_contrast_laplacian * 0.45)
    horizontal_sharpness = max(horizontal_laplacian, horizontal_contrast_laplacian * 0.45)

    vertical_score = vertical_prominence * 0.7 + vertical_edge * 0.12
    horizontal_score = horizontal_prominence * 0.7 + horizontal_edge * 0.12
    weak_axis_score = min(vertical_score, horizontal_score)
    strong_axis_score = max(vertical_score, horizontal_score)
    peak_in_field = (
        width * 0.06 <= vertical_peak_x <= width * 0.96
        and height * 0.08 <= horizontal_peak_y <= height * 0.92
    )
    sharp_enough = (
        vertical_edge >= BLACK_RETICLE_MIN_VERTICAL_EDGE
        and horizontal_edge >= BLACK_RETICLE_MIN_HORIZONTAL_EDGE
        and min(vertical_sharpness, horizontal_sharpness) >= BLACK_RETICLE_MIN_WEAK_LAPLACIAN
    )
    is_clear = (
        weak_axis_score >= BLACK_RETICLE_WEAK_AXIS_THRESHOLD
        and strong_axis_score >= BLACK_RETICLE_STRONG_AXIS_THRESHOLD
        and peak_in_field
        and sharp_enough
    )
    normalized_score = min(
        weak_axis_score / BLACK_RETICLE_WEAK_AXIS_THRESHOLD,
        strong_axis_score / BLACK_RETICLE_STRONG_AXIS_THRESHOLD,
        vertical_edge / BLACK_RETICLE_MIN_VERTICAL_EDGE,
        horizontal_edge / BLACK_RETICLE_MIN_HORIZONTAL_EDGE,
        min(vertical_sharpness, horizontal_sharpness) / BLACK_RETICLE_MIN_WEAK_LAPLACIAN
    )
    display_score = round(float(min(100.0, normalized_score * 100.0)), 1)

    return {
        'success': True,
        'target': 'black_reticle',
        'is_clear': bool(is_clear),
        'score': display_score,
        'raw_score': round(float(weak_axis_score), 2),
        'threshold': BLACK_RETICLE_WEAK_AXIS_THRESHOLD,
        'candidate_pixels': int(np.count_nonzero(usable_mask)),
        'vertical_score': round(float(vertical_score), 2),
        'horizontal_score': round(float(horizontal_score), 2),
        'vertical_edge': round(float(vertical_edge), 2),
        'horizontal_edge': round(float(horizontal_edge), 2),
        'vertical_laplacian': round(float(vertical_laplacian), 2),
        'horizontal_laplacian': round(float(horizontal_laplacian), 2),
        'vertical_sharpness': round(float(vertical_sharpness), 2),
        'horizontal_sharpness': round(float(horizontal_sharpness), 2),
        'peak_in_field': bool(peak_in_field),
        'vertical_peak_x': vertical_peak_x,
        'horizontal_peak_y': horizontal_peak_y,
        'message': '黑色准线清晰' if is_clear else '黑色准线仍需调焦'
    }

def _thin_green_component_mask(green_mask):
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(green_mask.astype(np.uint8), 8)
    keep = np.zeros(green_mask.shape, dtype=np.uint8)

    for component_id in range(1, component_count):
        x, y, width, height, area = stats[component_id]
        if area < 12 or width < 4 or height < 4:
            continue

        fill_ratio = area / max(float(width * height), 1.0)
        aspect_ratio = width / max(float(height), 1.0)
        is_thin_or_cross = fill_ratio < 0.58 or aspect_ratio > 2.2 or aspect_ratio < 0.45
        if is_thin_or_cross:
            keep[labels == component_id] = 1

    return keep.astype(bool)

def _green_cross_shape_mask(green_mask):
    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(green_mask.astype(np.uint8), 8)
    cross_mask = np.zeros(green_mask.shape, dtype=np.uint8)
    horizontal_segments = []
    vertical_segments = []
    best_score = 0.0
    best_details = {}

    for component_id in range(1, component_count):
        x, y, width, height, area = stats[component_id]
        if area < 12 or width < 3 or height < 3:
            continue

        fill_ratio = area / max(float(width * height), 1.0)
        component = labels[y:y + height, x:x + width] == component_id
        row_counts = component.sum(axis=1)
        col_counts = component.sum(axis=0)
        horizontal_span = int(row_counts.max()) if row_counts.size else 0
        vertical_span = int(col_counts.max()) if col_counts.size else 0
        peak_row = int(row_counts.argmax()) if row_counts.size else 0
        peak_col = int(col_counts.argmax()) if col_counts.size else 0
        horizontal_thickness = int((row_counts >= max(3, horizontal_span * 0.45)).sum()) if horizontal_span else 0
        vertical_thickness = int((col_counts >= max(3, vertical_span * 0.45)).sum()) if vertical_span else 0
        horizontal_stroke_ratio = horizontal_thickness / max(float(vertical_span), 1.0)
        vertical_stroke_ratio = vertical_thickness / max(float(horizontal_span), 1.0)
        stroke_ratio = max(horizontal_stroke_ratio, vertical_stroke_ratio)

        min_horizontal = max(GREEN_CROSS_MIN_LINE_LENGTH, width * 0.35)
        min_vertical = max(GREEN_CROSS_MIN_LINE_LENGTH, height * 0.35)
        has_horizontal = horizontal_span >= min_horizontal
        has_vertical = vertical_span >= min_vertical
        center_patch = component[
            max(0, peak_row - 3):min(height, peak_row + 4),
            max(0, peak_col - 3):min(width, peak_col + 4)
        ]
        centered = (
            width * 0.12 <= peak_col <= width * 0.88
            and height * 0.12 <= peak_row <= height * 0.88
        )

        is_plus_component = (
            width >= GREEN_CROSS_MIN_LINE_LENGTH
            and height >= GREEN_CROSS_MIN_LINE_LENGTH
            and fill_ratio <= GREEN_CROSS_MAX_FILL_RATIO
            and stroke_ratio <= GREEN_CROSS_MAX_STROKE_RATIO
            and has_horizontal
            and has_vertical
            and bool(center_patch.any())
            and centered
        )

        if is_plus_component:
            cross_mask[labels == component_id] = 1
            shape_score = min(
                horizontal_span / max(min_horizontal, 1.0),
                vertical_span / max(min_vertical, 1.0),
                GREEN_CROSS_MAX_FILL_RATIO / max(fill_ratio, 0.01),
                GREEN_CROSS_MAX_STROKE_RATIO / max(stroke_ratio, 0.01)
            )
            if shape_score > best_score:
                best_score = float(shape_score)
                best_details = {
                    'cross_type': 'component',
                    'bbox': [int(x), int(y), int(width), int(height)],
                    'fill_ratio': round(float(fill_ratio), 3),
                    'stroke_ratio': round(float(stroke_ratio), 3),
                    'horizontal_thickness': horizontal_thickness,
                    'vertical_thickness': vertical_thickness,
                    'horizontal_span': horizontal_span,
                    'vertical_span': vertical_span
                }
            continue

        is_horizontal_segment = (
            width >= GREEN_CROSS_MIN_LINE_LENGTH
            and height <= max(7, width * GREEN_CROSS_MAX_STROKE_RATIO)
            and fill_ratio >= 0.12
        )
        is_vertical_segment = (
            height >= GREEN_CROSS_MIN_LINE_LENGTH
            and width <= max(7, height * GREEN_CROSS_MAX_STROKE_RATIO)
            and fill_ratio >= 0.12
        )

        centroid_x, centroid_y = centroids[component_id]
        segment = {
            'id': component_id,
            'x1': int(x),
            'y1': int(y),
            'x2': int(x + width),
            'y2': int(y + height),
            'cx': float(centroid_x),
            'cy': float(centroid_y),
            'length': int(max(width, height)),
            'thickness': int(min(width, height)),
            'area': int(area)
        }
        if is_horizontal_segment:
            horizontal_segments.append(segment)
        if is_vertical_segment:
            vertical_segments.append(segment)

    for horizontal in horizontal_segments:
        for vertical in vertical_segments:
            crosses_x = horizontal['x1'] - 6 <= vertical['cx'] <= horizontal['x2'] + 6
            crosses_y = vertical['y1'] - 6 <= horizontal['cy'] <= vertical['y2'] + 6
            if not (crosses_x and crosses_y):
                continue

            horizontal_position = (vertical['cx'] - horizontal['x1']) / max(horizontal['x2'] - horizontal['x1'], 1)
            vertical_position = (horizontal['cy'] - vertical['y1']) / max(vertical['y2'] - vertical['y1'], 1)
            if not (0.12 <= horizontal_position <= 0.88 and 0.12 <= vertical_position <= 0.88):
                continue

            cross_mask[labels == horizontal['id']] = 1
            cross_mask[labels == vertical['id']] = 1
            shape_score = min(
                horizontal['length'] / GREEN_CROSS_MIN_LINE_LENGTH,
                vertical['length'] / GREEN_CROSS_MIN_LINE_LENGTH,
                GREEN_CROSS_MAX_STROKE_RATIO / max(horizontal['thickness'] / max(float(horizontal['length']), 1.0), 0.01),
                GREEN_CROSS_MAX_STROKE_RATIO / max(vertical['thickness'] / max(float(vertical['length']), 1.0), 0.01)
            )
            if shape_score > best_score:
                best_score = float(shape_score)
                best_details = {
                    'cross_type': 'paired_lines',
                    'horizontal_bbox': [horizontal['x1'], horizontal['y1'], horizontal['x2'] - horizontal['x1'], horizontal['y2'] - horizontal['y1']],
                    'vertical_bbox': [vertical['x1'], vertical['y1'], vertical['x2'] - vertical['x1'], vertical['y2'] - vertical['y1']],
                    'horizontal_thickness': horizontal['thickness'],
                    'vertical_thickness': vertical['thickness']
                }

    return cross_mask.astype(bool), best_score, best_details

def _analyze_green_cross_color(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    height, width = gray.shape
    field_mask = _bright_field_mask(gray) | _inner_field_mask(height, width, 0.05, 0.90)

    b, g, r = cv2.split(img)
    hue = hsv[:, :, 0]
    green_mask = (
        field_mask
        & (g > 58)
        & (hsv[:, :, 1] > 18)
        & (hue >= 30)
        & (hue <= 105)
        & (g.astype(np.int16) > r.astype(np.int16) + 8)
        & (g.astype(np.int16) + 18 > b.astype(np.int16))
    )
    green_mask = cv2.morphologyEx(green_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1).astype(bool)

    cross_mask, shape_score, shape_details = _green_cross_shape_mask(green_mask)
    if np.count_nonzero(cross_mask) > 0:
        kernel = np.ones((3, 3), np.uint8)
        cross_mask_u8 = cross_mask.astype(np.uint8)
        dilated = cv2.dilate(cross_mask_u8, kernel, iterations=1).astype(bool)
        eroded = cv2.erode(cross_mask_u8, kernel, iterations=1).astype(bool)
        score_mask = dilated & ~eroded
    else:
        score_mask = cross_mask

    raw_score = _edge_focus_score(g, score_mask)
    candidate_pixels = int(np.count_nonzero(cross_mask))
    is_clear = raw_score >= GREEN_CROSS_CLEAR_THRESHOLD and shape_score >= 1.0 and candidate_pixels >= 12
    if candidate_pixels < 12 or shape_score < 1.0:
        message = '未检测到绿色十字叉丝'
    elif is_clear:
        message = '绿色十字叉丝清晰'
    else:
        message = '绿色十字叉丝仍需调焦'

    result = {
        'success': True,
        'target': 'green_cross',
        'is_clear': bool(is_clear),
        'score': _clear_score(raw_score, GREEN_CROSS_CLEAR_THRESHOLD),
        'raw_score': round(raw_score, 2),
        'threshold': GREEN_CROSS_CLEAR_THRESHOLD,
        'candidate_pixels': candidate_pixels,
        'shape_score': round(float(shape_score), 2),
        'message': message
    }
    if shape_details:
        result.update(shape_details)
    return result

def _analyze_green_cross_model(img):
    detections = _predict_focus_lines(img, conf=FOCUS_DETECT_CONF_THRESHOLD)
    horizontal = _select_line_detection(detections, 3, max_center_y=None)
    vertical = _select_line_detection(detections, 4, max_center_y=None)

    if horizontal is None or vertical is None:
        return {
            'success': True,
            'target': 'green_cross',
            'is_clear': False,
            'score': 0,
            'raw_score': 0,
            'threshold': 100,
            'model_detected': False,
            'message': '未检测到绿色十字叉丝'
        }

    horizontal_sharpness = _bbox_laplacian_score(img, horizontal, channel='green')
    vertical_sharpness = _bbox_laplacian_score(img, vertical, channel='green')
    horizontal_quality = _oriented_green_line_quality(img, horizontal, 'horizontal')
    vertical_quality = _oriented_green_line_quality(img, vertical, 'vertical')
    geometry_score = _line_pair_geometry_score(horizontal, vertical)
    horizontal_confidence = float(horizontal.get('confidence', 0))
    vertical_confidence = float(vertical.get('confidence', 0))

    normalized_score = min(
        horizontal_confidence / GREEN_CROSS_MODEL_CONF_THRESHOLD,
        vertical_confidence / GREEN_CROSS_MODEL_CONF_THRESHOLD,
        horizontal_sharpness / GREEN_CROSS_HORIZONTAL_SHARPNESS_THRESHOLD,
        vertical_sharpness / GREEN_CROSS_VERTICAL_SHARPNESS_THRESHOLD,
        horizontal_quality['contrast'] / GREEN_CROSS_HORIZONTAL_CONTRAST_THRESHOLD,
        vertical_quality['contrast'] / GREEN_CROSS_VERTICAL_CONTRAST_THRESHOLD,
        geometry_score / GREEN_CROSS_MODEL_GEOMETRY_THRESHOLD
    )
    display_score = round(float(min(100.0, normalized_score * 100.0)), 1)
    is_clear = normalized_score >= 1.0
    message = '绿色十字叉丝清晰' if is_clear else '绿色十字叉丝虚或偏浅，仍需调焦'

    return {
        'success': True,
        'target': 'green_cross',
        'is_clear': bool(is_clear),
        'score': display_score,
        'raw_score': round(float(min(horizontal_sharpness, vertical_sharpness)), 2),
        'threshold': 100,
        'model_detected': True,
        'horizontal_detection': _serialize_detection(horizontal),
        'vertical_detection': _serialize_detection(vertical),
        'horizontal_confidence': round(horizontal_confidence, 3),
        'vertical_confidence': round(vertical_confidence, 3),
        'horizontal_sharpness': round(float(horizontal_sharpness), 2),
        'vertical_sharpness': round(float(vertical_sharpness), 2),
        'horizontal_quality': horizontal_quality,
        'vertical_quality': vertical_quality,
        'geometry_score': round(float(geometry_score), 3),
        'message': message
    }

def _analyze_green_cross(img):
    model_result = _analyze_green_cross_model(img)
    return model_result

def analyze_focus_quality(image_data, target='black_reticle'):
    img = decode_image_data(image_data)
    if img is None or len(img.shape) < 2:
        return {
            'success': False,
            'target': target,
            'is_clear': False,
            'score': 0,
            'message': '图像数据无效'
        }

    normalized_target = (target or 'black_reticle').strip().lower()
    if normalized_target in ('black_reticle', 'reticle', 'black', 'eyepiece'):
        return _analyze_black_reticle(img)
    if normalized_target in ('green_cross', 'green', 'collimator'):
        return _analyze_green_cross(img)

    return {
        'success': False,
        'target': target,
        'is_clear': False,
        'score': 0,
        'message': f'未知调焦目标: {target}'
    }

def get_focus_command(detection_result):
    if isinstance(detection_result, dict):
        crosses = detection_result.get('crosses', [])
    else:
        crosses = detection_result

    if not crosses:
        return {
            'need_adjust': False,
            'command': 'no_target',
            'message': '未检测到十字叉丝',
            'offset_x': 0,
            'offset_y': 0
        }

    cross = crosses[0]
    center_x = (cross['x1'] + cross['x2']) / 2
    center_y = (cross['y1'] + cross['y2']) / 2
    
    img_center_x = 640
    img_center_y = 480
    
    offset_x = center_x - img_center_x
    offset_y = center_y - img_center_y
    
    threshold = 20
    
    if abs(offset_x) < threshold and abs(offset_y) < threshold:
        command = 'astop'
        message = '已对焦'
        need_adjust = False
    elif offset_y > threshold:
        command = 'aout'
        message = '需要向外调节目镜'
        need_adjust = True
    elif offset_y < -threshold:
        command = 'ain'
        message = '需要向内调节目镜'
        need_adjust = True
    else:
        command = 'nostop'
        message = '水平偏移较大，暂不调整焦距'
        need_adjust = False

    return {
        'need_adjust': need_adjust,
        'command': command,
        'message': message,
        'offset_x': offset_x,
        'offset_y': offset_y,
        'confidence': cross.get('confidence', 0)
    }

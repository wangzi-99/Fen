import os
import subprocess
import sys


DEFAULT_RUNTIME_PYTHON = r"D:\spectrometer-py310\python.exe"


def bootstrap_default_runtime():
    if getattr(sys, "frozen", False) or hasattr(sys, "_MEIPASS"):
        return
    if os.environ.get("SPECTROMETER_SKIP_RUNTIME_BOOTSTRAP") == "1":
        return

    expected = os.path.normcase(os.path.abspath(DEFAULT_RUNTIME_PYTHON))
    current = os.path.normcase(os.path.abspath(sys.executable))
    if current == expected:
        return
    if not os.path.exists(DEFAULT_RUNTIME_PYTHON):
        print(f"警告: 默认运行环境不存在: {DEFAULT_RUNTIME_PYTHON}")
        return

    env = os.environ.copy()
    env["SPECTROMETER_DEFAULT_RUNTIME"] = DEFAULT_RUNTIME_PYTHON
    raise SystemExit(subprocess.call([DEFAULT_RUNTIME_PYTHON, *sys.argv], env=env))


bootstrap_default_runtime()

from flask import Flask, render_template, request, redirect, url_for, session, Response, jsonify, make_response, send_file
import requests
import csv
import hashlib
import hmac
import html
import json
import re
import base64
import datetime
import ipaddress
import platform
import secrets
import shutil
import socket
import threading
import time
from functools import wraps
from 问答板块.knowledge_base import get_database_path, search_knowledge
from 问答板块.qianfan_model import get_llm_status, stream_qianfan_model

def no_cache(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        response = make_response(f(*args, **kwargs))
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '-1'
        return response
    return decorated_function


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return jsonify({"success": False, "message": "请先登录"}), 401
        return f(*args, **kwargs)
    return decorated_function


def is_loopback_remote_addr(remote_addr):
    try:
        return ipaddress.ip_address(remote_addr or "").is_loopback
    except ValueError:
        return remote_addr in ("localhost",)


def get_resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_PATH = os.path.join(os.path.expanduser("~"), "Documents", "分光计图像识别系统")
if not os.path.exists(DOCUMENTS_PATH):
    os.makedirs(DOCUMENTS_PATH, exist_ok=True)

if hasattr(sys, "_MEIPASS"):
    DATA_STORAGE_PATH = os.path.join(DOCUMENTS_PATH, "数据存储")
else:
    DATA_STORAGE_PATH = os.path.join(BASE_DIR, "数据存储")
CONFIG_PATH = os.path.join(DATA_STORAGE_PATH, "系统配置")
REPORTS_PATH = os.path.join(DATA_STORAGE_PATH, "实验报告")
REPORT_INDEX_PATH = os.path.join(REPORTS_PATH, "reports_index.csv")
APP_CONFIG_FILE = os.path.join(CONFIG_PATH, "app_config.json")
PASSWORD_FILE = os.path.join(CONFIG_PATH, "admin_password.json")
LOGIN_MAX_FAILURES = 5
LOGIN_LOCK_SECONDS = 5 * 60
LOGIN_ATTEMPTS = {}


def ensure_directory(path):
    os.makedirs(path, exist_ok=True)
    return path


for required_dir in (DATA_STORAGE_PATH, CONFIG_PATH, REPORTS_PATH):
    ensure_directory(required_dir)


def read_json_file(path, default=None):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"读取 JSON 文件失败 {path}: {e}")
    return default if default is not None else {}


def write_json_file(path, data):
    ensure_directory(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def safe_filename(value, fallback="未命名"):
    text = re.sub(r"\s+", "_", str(value or "").strip())
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = text.strip("._ ")
    return text[:60] or fallback


def password_hash(password, salt_hex=None):
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200000)
    return salt.hex(), digest.hex()


def verify_password(password, credential):
    salt_hex = credential.get("salt", "")
    stored_hash = credential.get("password_hash", "")
    if not salt_hex or not stored_hash:
        return False

    _, candidate_hash = password_hash(password, salt_hex)
    return hmac.compare_digest(candidate_hash, stored_hash)


def load_app_config():
    config = read_json_file(APP_CONFIG_FILE, {})
    changed = False

    if not config.get("secret_key"):
        config["secret_key"] = secrets.token_hex(32)
        changed = True

    if changed:
        write_json_file(APP_CONFIG_FILE, config)

    return config


def load_admin_credential():
    return read_json_file(PASSWORD_FILE, {})


def save_admin_credential(username, password):
    salt_hex, hashed = password_hash(password)
    credential = {
        "username": username,
        "salt": salt_hex,
        "password_hash": hashed,
        "hash_algorithm": "pbkdf2_hmac_sha256",
        "iterations": 200000,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds")
    }
    write_json_file(PASSWORD_FILE, credential)
    return credential


def admin_configured():
    credential = load_admin_credential()
    return bool(credential.get("username") and credential.get("password_hash") and credential.get("salt"))


def get_client_key():
    forwarded = request.headers.get("X-Forwarded-For", "")
    ip = forwarded.split(",")[0].strip() if forwarded else request.remote_addr
    return ip or "local"


def get_login_lock_remaining(client_key):
    attempt = LOGIN_ATTEMPTS.get(client_key)
    if not attempt:
        return 0

    locked_until = attempt.get("locked_until", 0)
    remaining = int(locked_until - time.time())
    if remaining <= 0:
        if locked_until:
            LOGIN_ATTEMPTS.pop(client_key, None)
        return 0
    return remaining


def record_login_failure(client_key):
    attempt = LOGIN_ATTEMPTS.setdefault(client_key, {"count": 0, "locked_until": 0})
    attempt["count"] = attempt.get("count", 0) + 1
    if attempt["count"] >= LOGIN_MAX_FAILURES:
        attempt["locked_until"] = time.time() + LOGIN_LOCK_SECONDS
    return attempt


def clear_login_failures(client_key):
    LOGIN_ATTEMPTS.pop(client_key, None)


APP_CONFIG = load_app_config()

TEACHER_DISCOVERY_PORT = 51230
TEACHER_DISCOVERY_MESSAGE = b"SPECTROMETER_TEACHER_DISCOVER_V1"
INSTANCE_ID = secrets.token_hex(16)
TEACHER_RECEIVER_STATE = {
    "active": False,
    "thread_started": False,
    "last_error": "",
}
TEACHER_RECEIVER_LOCK = threading.Lock()

SAVE_PATH = os.path.join(DOCUMENTS_PATH, "表盘存储")
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH, exist_ok=True)

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
    SERIAL_PORT = None
    BAUD_RATE = 9600
    SERIAL_IMPORT_ERROR = ""
    print("串口功能: 已启用")
except ImportError as e:
    serial = None
    SERIAL_AVAILABLE = False
    SERIAL_PORT = None
    BAUD_RATE = 9600
    SERIAL_IMPORT_ERROR = str(e)
    if hasattr(sys, "_MEIPASS"):
        print("警告: 打包程序缺少 pyserial，串口功能已禁用。请重新安装最新安装包。")
    else:
        print("警告: 未安装 pyserial，串口功能已禁用。请先运行: pip install -r requirements.txt")

SERIAL_LOCK = threading.RLock()

def normalize_serial_port_name(port_name):
    port_name = (port_name or '').strip()
    if sys.platform.startswith('win'):
        match = re.fullmatch(r'com\s*(\d+)', port_name, flags=re.IGNORECASE)
        if match:
            return f"COM{match.group(1)}"
    return port_name

def get_serial_port_list():
    ports = []
    for port in serial.tools.list_ports.comports():
        ports.append({
            "device": port.device,
            "name": port.name,
            "description": port.description,
            "manufacturer": port.manufacturer,
            "vid": port.vid,
            "pid": port.pid
        })
    return ports

def resolve_available_serial_port(port_name, port_list):
    target = normalize_serial_port_name(port_name)
    for port in port_list:
        device = port.get("device") or ""
        if device.lower() == target.lower():
            return device
    return None
        
def init_serial(timeout_seconds=10):
    global SERIAL_PORT
    if not SERIAL_AVAILABLE:
        print("串口功能不可用")
        return False
    
    with SERIAL_LOCK:
        start_time = time.time()
        try:
            ports = serial.tools.list_ports.comports()
            for port in ports:
                if time.time() - start_time > timeout_seconds:
                    print("串口初始化超时")
                    return False
                    
                if 'USB' in port.device or 'COM' in port.device:
                    try:
                        SERIAL_PORT = serial.Serial(port.device, BAUD_RATE, timeout=1, write_timeout=1)
                        time.sleep(1)
                        print(f"已连接到串口: {port.device}")
                        return True
                    except Exception as e:
                        print(f"尝试连接 {port.device} 失败: {e}")
                        continue
            print("未找到可用串口")
            return False
        except Exception as e:
            print(f"串口初始化失败: {e}")
            return False

def send_serial_command(command, timeout=3):
    global SERIAL_PORT
    if not SERIAL_AVAILABLE:
        return None

    with SERIAL_LOCK:
        if SERIAL_PORT and SERIAL_PORT.is_open:
            start_time = time.time()
            try:
                SERIAL_PORT.write(f"{command}\n".encode())
                
                while time.time() - start_time < timeout:
                    if SERIAL_PORT.in_waiting > 0:
                        response = SERIAL_PORT.readline().decode().strip()
                        return response
                    time.sleep(0.05)
                
                print(f"串口读取超时 ({timeout}秒)")
                return None
            except serial.SerialTimeoutException:
                print("串口写入超时")
                return None
            except Exception as e:
                print(f"串口发送失败: {e}")
                return None
    return None

def close_serial():
    global SERIAL_PORT
    if not SERIAL_AVAILABLE:
        return
    with SERIAL_LOCK:
        if SERIAL_PORT and SERIAL_PORT.is_open:
            SERIAL_PORT.close()
            print("串口已关闭")

MOTOR_TYPES = ('eyepiece', 'collimator', 'base', 'reserved')
CONTROL_PANEL_MOTOR_ORDER = ('eyepiece', 'reserved', 'collimator', 'base')
MOTOR_STOP_ACTIONS = {'stop'}
MOTOR_COMMAND_MAPPING = {
    ('eyepiece', 'in'): 'ain',
    ('eyepiece', 'out'): 'aout',
    ('eyepiece', 'stop'): 'astop',
    ('reserved', 'forward'): 'dforward',
    ('reserved', 'backward'): 'dbackward',
    ('reserved', 'stop'): 'dstop',
    ('collimator', 'in'): 'bin',
    ('collimator', 'out'): 'bout',
    ('collimator', 'stop'): 'bstop',
    ('base', 'left'): 'cleft',
    ('base', 'right'): 'cright',
    ('base', 'stop'): 'cstop',
}
MOTOR_LABELS = {
    'eyepiece': '目镜',
    'reserved': '目镜电机2',
    'collimator': '平行光管',
    'base': '底座',
}
ACTION_LABELS = {
    'in': '调近',
    'out': '调远',
    'forward': '调近',
    'backward': '调远',
    'left': '左转',
    'right': '右转',
    'stop': '停止',
}
CURRENT_MOTOR_STATUS = {
    motor: {'status': 'stopped', 'position': 0}
    for motor in MOTOR_TYPES
}

def is_serial_connected():
    with SERIAL_LOCK:
        return SERIAL_PORT is not None and SERIAL_PORT.is_open

def set_motor_status(motor, status=None, action=None, position=None):
    if motor not in CURRENT_MOTOR_STATUS:
        return

    if status is None:
        status = 'stopped' if action in MOTOR_STOP_ACTIONS else 'running'

    CURRENT_MOTOR_STATUS[motor]['status'] = status
    if position is not None:
        try:
            CURRENT_MOTOR_STATUS[motor]['position'] = float(position)
        except (TypeError, ValueError):
            pass

def set_all_motor_status(status):
    for motor in MOTOR_TYPES:
        set_motor_status(motor, status=status)

def motor_status_response(extra=None):
    payload = {
        "success": True,
        "order": list(CONTROL_PANEL_MOTOR_ORDER),
        **{motor: dict(CURRENT_MOTOR_STATUS[motor]) for motor in MOTOR_TYPES}
    }
    if extra:
        payload.update(extra)
    return jsonify(payload)

def get_motor_command(motor, action):
    return MOTOR_COMMAND_MAPPING.get((motor, action))

def get_motor_label(motor):
    return MOTOR_LABELS.get(motor, motor)

def get_action_label(action):
    return ACTION_LABELS.get(action, action)

app = Flask(__name__)
app.secret_key = os.environ.get("SPECTROMETER_SECRET_KEY") or APP_CONFIG["secret_key"]
DESKTOP_LAUNCH_TOKEN = os.environ.get("SPECTROMETER_DESKTOP_TOKEN", "").strip()
DESKTOP_TOKEN_SESSION_KEY = "desktop_launch_token_ok"
APP_BUILD_VERSION = "qa-db-20260614-2"
DIAL_RECOGNITION_DEFAULT_MAX_IMAGE_BYTES = 12 * 1024 * 1024
DIAL_RECOGNITION_MAX_REQUEST_BYTES = max(
    DIAL_RECOGNITION_DEFAULT_MAX_IMAGE_BYTES + 1024 * 1024,
    DIAL_RECOGNITION_DEFAULT_MAX_IMAGE_BYTES * 2,
)
MODEL_PRELOAD_LOCK = threading.Lock()
MODEL_PRELOAD_STATE = {
    "status": "idle",
    "message": "模型尚未预热",
    "started_at": "",
    "finished_at": "",
    "error": "",
}


def get_dial_recognition_service():
    from 图像识别.image_recognition import (
        MAX_IMAGE_BYTES,
        recognize_image_with_timeout,
    )
    return MAX_IMAGE_BYTES, recognize_image_with_timeout


def get_focus_detection_service():
    from 自动对焦.cross_detector import (
        analyze_focus_quality as analyze_focus_quality_impl,
        detect_cross_from_image_with_timeout,
    )
    return analyze_focus_quality_impl, detect_cross_from_image_with_timeout


def model_preload_snapshot():
    with MODEL_PRELOAD_LOCK:
        return dict(MODEL_PRELOAD_STATE)


def set_model_preload_state(**updates):
    with MODEL_PRELOAD_LOCK:
        MODEL_PRELOAD_STATE.update(updates)


def preload_models_worker():
    try:
        set_model_preload_state(
            status="loading",
            message="正在加载图像识别模型",
            error="",
            started_at=datetime.datetime.now().isoformat(timespec="seconds"),
            finished_at="",
        )

        from 图像识别 import image_recognition as dial_recognition
        dial_model = dial_recognition.load_model()
        if dial_model is None:
            raise RuntimeError(dial_recognition.LAST_MODEL_ERROR or "图像识别模型加载失败")

        set_model_preload_state(message="正在加载自动对焦模型")
        from 自动对焦 import cross_detector
        cross_detector.load_cross_model()

        set_model_preload_state(
            status="ready",
            message="图像识别与自动对焦模型已就绪",
            finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
            error="",
        )
    except Exception as e:
        set_model_preload_state(
            status="error",
            message="模型预热失败",
            finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
            error=str(e),
        )
        print(f"模型预热失败: {e}")


def start_model_preload():
    with MODEL_PRELOAD_LOCK:
        if MODEL_PRELOAD_STATE["status"] in ("loading", "ready"):
            return dict(MODEL_PRELOAD_STATE)
        MODEL_PRELOAD_STATE.update({
            "status": "loading",
            "message": "模型预热任务已启动",
            "error": "",
            "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "finished_at": "",
        })

    thread = threading.Thread(target=preload_models_worker, daemon=True)
    thread.start()
    return model_preload_snapshot()


@app.before_request
def enforce_desktop_launch_token():
    if not DESKTOP_LAUNCH_TOKEN or request.endpoint == 'static':
        return None
    if not is_loopback_remote_addr(request.remote_addr):
        return None

    provided_token = request.args.get("desktop_token", "")
    if provided_token and hmac.compare_digest(provided_token, DESKTOP_LAUNCH_TOKEN):
        session[DESKTOP_TOKEN_SESSION_KEY] = True
        return None

    if session.get(DESKTOP_TOKEN_SESSION_KEY):
        return None

    return make_response("本地桌面会话令牌无效，请从分光计启动器打开系统。", 403)


@app.after_request
def add_app_version_header(response):
    response.headers["X-Spectrometer-Build"] = APP_BUILD_VERSION
    return response

VOICE_TEXT_REPLACEMENTS = [
    (r"分光机|分光基|分光剂|分工计|分光记", "分光计"),
    (r"望远境|望远近|望远景", "望远镜"),
    (r"平行光馆|平行光罐|平行光感|平行管", "平行光管"),
    (r"再物台|在物台|载物抬|物座|物坐", "载物台"),
    (r"木镜", "目镜"),
    (r"勿镜", "物镜"),
    (r"叉丝|差丝|插丝|叉十", "叉丝"),
    (r"霞缝|下缝|夹缝", "狭缝"),
    (r"游标|油标|由标", "游标"),
    (r"左标", "左游标"),
    (r"右标", "右游标"),
    (r"主尺度|主吃|主尺子", "主尺"),
    (r"科度盘|刻度版", "刻度盘"),
    (r"光山|光删|光珊", "光栅"),
    (r"光栅常熟|光栅常书|光栅长数", "光栅常数"),
    (r"普线|谱现|谱限", "谱线"),
    (r"顶脚", "顶角"),
    (r"偏向脚|偏像角", "偏向角"),
    (r"最小偏像角|最小偏向脚", "最小偏向角"),
    (r"折射绿|折射律", "折射率"),
    (r"演射角|衍射脚", "衍射角"),
    (r"波常", "波长"),
    (r"条平|调凭", "调平"),
    (r"度数", "读数"),
]

def normalize_voice_text(text):
    normalized = re.sub(r"\s+", "", text or "")
    normalized = re.sub(r"[，。！？；：,.!?;:]+$", "", normalized).strip()

    for pattern, replacement in VOICE_TEXT_REPLACEMENTS:
        normalized = re.sub(pattern, replacement, normalized)

    return normalized


def normalize_report_payload(data):
    recognition_records = data.get("recognition_records", [])
    chat_history = data.get("chat_history", [])
    captured_photos = data.get("captured_photos", [])
    score_details = data.get("score_details", {})

    return {
        "username": session.get("username", ""),
        "submission_id": data.get("submission_id") or data.get("client_report_id") or secrets.token_hex(16),
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "student": {
            "name": data.get("studentName", ""),
            "id": data.get("studentId", ""),
            "class": data.get("studentClass", "")
        },
        "experiment_date": data.get("experimentDate", ""),
        "score": {
            "total": data.get("total_score", 0),
            "grade": data.get("grade", ""),
            "sections": score_details.get("sections", {}),
            "feedback": score_details.get("feedback", [])
        },
        "answers": data.get("answers", {}),
        "history_refs": {
            "recognition_count": len(recognition_records) if isinstance(recognition_records, list) else 0,
            "chat_count": len(chat_history) if isinstance(chat_history, list) else 0,
            "captured_photo_count": len(captured_photos) if isinstance(captured_photos, list) else 0
        },
        "recognition_records": recognition_records if isinstance(recognition_records, list) else [],
        "chat_history": chat_history if isinstance(chat_history, list) else [],
        "captured_photos": captured_photos if isinstance(captured_photos, list) else []
    }


def flatten_answers(prefix, value, rows):
    if isinstance(value, dict):
        for key, child in value.items():
            flatten_answers(f"{prefix}.{key}" if prefix else str(key), child, rows)
    elif isinstance(value, list):
        rows.append((prefix, "、".join(str(item) for item in value)))
    else:
        rows.append((prefix, "" if value is None else str(value)))


def write_report_csv(report_data, csv_path):
    rows = [
        ("提交用户", report_data["username"]),
        ("提交时间", report_data["timestamp"]),
        ("学生姓名", report_data["student"]["name"]),
        ("学号", report_data["student"]["id"]),
        ("班级", report_data["student"]["class"]),
        ("实验日期", report_data["experiment_date"]),
        ("总分", report_data["score"]["total"]),
        ("等级", report_data["score"]["grade"]),
        ("识别记录数", report_data["history_refs"]["recognition_count"]),
        ("问答记录数", report_data["history_refs"]["chat_count"]),
        ("照片记录数", report_data["history_refs"]["captured_photo_count"]),
    ]

    flatten_answers("answers", report_data["answers"], rows)

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["字段", "内容"])
        writer.writerows(rows)


def render_report_html(report_data):
    student = report_data["student"]
    score = report_data["score"]
    answer_rows = []
    flatten_answers("", report_data["answers"], answer_rows)
    feedback = score.get("feedback", [])

    answer_html = "\n".join(
        f"<tr><th>{html.escape(key)}</th><td>{html.escape(str(value))}</td></tr>"
        for key, value in answer_rows
    ) or "<tr><td colspan=\"2\">暂无答案</td></tr>"
    feedback_html = "\n".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('question', '')))}</td>"
        f"<td>{html.escape(str(item.get('score', '')))}/{html.escape(str(item.get('max', '')))}</td>"
        f"<td>{html.escape(str(item.get('comment', '')))}</td>"
        "</tr>"
        for item in feedback
    ) or "<tr><td colspan=\"3\">暂无评分反馈</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>分光计实验报告</title>
    <style>
        body {{ font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif; margin: 32px; color: #0e1a2b; }}
        h1 {{ font-size: 24px; margin: 0 0 16px; }}
        h2 {{ font-size: 18px; margin-top: 28px; border-bottom: 1px solid #cbd7e0; padding-bottom: 8px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
        th, td {{ border: 1px solid #cbd7e0; padding: 8px 10px; text-align: left; vertical-align: top; }}
        th {{ width: 180px; background: #f4f7f8; }}
        .score {{ display: inline-block; padding: 8px 12px; border-radius: 8px; background: #d9f2e8; color: #0c7b57; font-weight: 700; }}
    </style>
</head>
<body>
    <h1>分光计实验报告</h1>
    <p>提交时间：{html.escape(report_data["timestamp"])}</p>
    <p class="score">总分：{html.escape(str(score.get("total", 0)))}，等级：{html.escape(str(score.get("grade", "")))}</p>
    <h2>学生信息</h2>
    <table>
        <tr><th>姓名</th><td>{html.escape(str(student.get("name", "")))}</td></tr>
        <tr><th>学号</th><td>{html.escape(str(student.get("id", "")))}</td></tr>
        <tr><th>班级</th><td>{html.escape(str(student.get("class", "")))}</td></tr>
        <tr><th>实验日期</th><td>{html.escape(str(report_data.get("experiment_date", "")))}</td></tr>
    </table>
    <h2>评分反馈</h2>
    <table>
        <tr><th>题目</th><th>得分</th><th>反馈</th></tr>
        {feedback_html}
    </table>
    <h2>报告答案</h2>
    <table>{answer_html}</table>
    <h2>历史记录引用</h2>
    <table>
        <tr><th>识别记录</th><td>{report_data["history_refs"]["recognition_count"]} 条</td></tr>
        <tr><th>问答记录</th><td>{report_data["history_refs"]["chat_count"]} 条</td></tr>
        <tr><th>照片记录</th><td>{report_data["history_refs"]["captured_photo_count"]} 张</td></tr>
    </table>
</body>
</html>"""


def pdf_hex_text(text):
    return str(text).encode("utf-16-be").hex().upper()


def wrap_pdf_line(text, width=46):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return [""]
    return [text[index:index + width] for index in range(0, len(text), width)]


def build_report_pdf_lines(report_data):
    lines = [
        "分光计实验报告",
        f"提交时间: {report_data['timestamp']}",
        f"提交用户: {report_data['username']}",
        "",
        "学生信息",
        f"姓名: {report_data['student']['name']}",
        f"学号: {report_data['student']['id']}",
        f"班级: {report_data['student']['class']}",
        f"实验日期: {report_data['experiment_date']}",
        "",
        "评分结果",
        f"总分: {report_data['score']['total']}",
        f"等级: {report_data['score']['grade']}",
        f"分项得分: {json.dumps(report_data['score'].get('sections', {}), ensure_ascii=False)}",
        "",
        "历史记录引用",
        f"识别记录: {report_data['history_refs']['recognition_count']} 条",
        f"问答记录: {report_data['history_refs']['chat_count']} 条",
        f"照片记录: {report_data['history_refs']['captured_photo_count']} 张",
        "",
        "评分反馈",
    ]

    feedback = report_data["score"].get("feedback", [])
    if feedback:
        for item in feedback:
            lines.extend(wrap_pdf_line(
                f"{item.get('question', '')}: {item.get('score', '')}/{item.get('max', '')}，{item.get('comment', '')}"
            ))
    else:
        lines.append("暂无评分反馈")

    lines.extend(["", "报告答案"])
    answer_rows = []
    flatten_answers("", report_data["answers"], answer_rows)
    if answer_rows:
        for key, value in answer_rows:
            lines.extend(wrap_pdf_line(f"{key}: {value}"))
    else:
        lines.append("暂无答案")

    return lines


def create_text_pdf(lines, pdf_path):
    page_width = 595
    page_height = 842
    margin_x = 48
    top_y = 792
    bottom_y = 48
    line_height = 18
    pages = []
    current_page = []
    y = top_y

    for line in lines:
        if y < bottom_y:
            pages.append(current_page)
            current_page = []
            y = top_y
        current_page.append((line, y))
        y -= line_height

    if current_page:
        pages.append(current_page)

    objects = [None] * 5
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = (
        b"<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light "
        b"/Encoding /UniGB-UCS2-H /DescendantFonts [4 0 R] >>"
    )
    objects[3] = (
        b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /STSong-Light "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> "
        b"/FontDescriptor 5 0 R >>"
    )
    objects[4] = (
        b"<< /Type /FontDescriptor /FontName /STSong-Light /Flags 4 "
        b"/FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 880 "
        b"/Descent -120 /CapHeight 700 /StemV 80 >>"
    )

    page_ids = []
    for page_lines in pages:
        content_lines = ["BT", "/F1 12 Tf"]
        for line, y in page_lines:
            font_size = 18 if line == "分光计实验报告" else 12
            content_lines.append(f"/F1 {font_size} Tf")
            content_lines.append(f"1 0 0 1 {margin_x} {y} Tm")
            content_lines.append(f"<{pdf_hex_text(line)}> Tj")
        content_lines.append("ET")
        content_bytes = "\n".join(content_lines).encode("ascii")
        content_id = len(objects) + 2
        page_id = len(objects) + 1
        page_ids.append(page_id)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} {page_height}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes
            + b"\nendstream"
        )

    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    pdf_bytes = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_id, content in enumerate(objects, start=1):
        offsets.append(len(pdf_bytes))
        pdf_bytes.extend(f"{object_id} 0 obj\n".encode("ascii"))
        pdf_bytes.extend(content)
        pdf_bytes.extend(b"\nendobj\n")

    xref_offset = len(pdf_bytes)
    pdf_bytes.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf_bytes.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf_bytes.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf_bytes.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )

    with open(pdf_path, "wb") as f:
        f.write(pdf_bytes)


def update_report_index(report_data, report_dir, files):
    is_new_file = not os.path.exists(REPORT_INDEX_PATH)
    with open(REPORT_INDEX_PATH, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp",
                "student_name",
                "student_id",
                "student_class",
                "total_score",
                "grade",
                "report_dir",
                "json_file",
                "csv_file",
                "pdf_file"
            ]
        )
        if is_new_file:
            writer.writeheader()
        writer.writerow({
            "timestamp": report_data["timestamp"],
            "student_name": report_data["student"]["name"],
            "student_id": report_data["student"]["id"],
            "student_class": report_data["student"]["class"],
            "total_score": report_data["score"]["total"],
            "grade": report_data["score"]["grade"],
            "report_dir": report_dir,
            "json_file": files.get("json", ""),
            "csv_file": files.get("csv", ""),
            "pdf_file": files.get("pdf", "")
        })


def get_app_http_port():
    configured_port = os.environ.get("SPECTROMETER_APP_PORT", "").strip()
    if configured_port.isdigit():
        return int(configured_port)
    return 5000


def get_lan_ipv4_addresses():
    addresses = set()

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            address = info[4][0]
            ip = ipaddress.ip_address(address)
            if not ip.is_loopback and not ip.is_link_local:
                addresses.add(address)
    except Exception as e:
        print(f"获取主机名局域网地址失败: {e}")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            address = sock.getsockname()[0]
            ip = ipaddress.ip_address(address)
            if not ip.is_loopback and not ip.is_link_local:
                addresses.add(address)
    except Exception:
        pass

    return sorted(addresses)


def is_lan_request(remote_addr):
    try:
        ip = ipaddress.ip_address(remote_addr or "")
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def get_response_url_for_peer(peer_host):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((peer_host, TEACHER_DISCOVERY_PORT))
            address = probe.getsockname()[0]
    except Exception:
        addresses = get_lan_ipv4_addresses()
        address = addresses[0] if addresses else "127.0.0.1"

    return f"http://{address}:{get_app_http_port()}"


def teacher_discovery_worker():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", TEACHER_DISCOVERY_PORT))
            while True:
                data, peer = sock.recvfrom(2048)
                if data != TEACHER_DISCOVERY_MESSAGE:
                    continue
                with TEACHER_RECEIVER_LOCK:
                    active = TEACHER_RECEIVER_STATE["active"]
                if not active:
                    continue

                payload = {
                    "type": "SPECTROMETER_TEACHER_RECEIVER_V1",
                    "instance_id": INSTANCE_ID,
                    "url": get_response_url_for_peer(peer[0]),
                    "port": get_app_http_port(),
                    "build": APP_BUILD_VERSION,
                }
                sock.sendto(json.dumps(payload, ensure_ascii=False).encode("utf-8"), peer)
    except Exception as e:
        with TEACHER_RECEIVER_LOCK:
            TEACHER_RECEIVER_STATE["last_error"] = str(e)
        print(f"教师端发现服务异常: {e}")


def enable_teacher_receiver():
    with TEACHER_RECEIVER_LOCK:
        TEACHER_RECEIVER_STATE["active"] = True
        if TEACHER_RECEIVER_STATE["thread_started"]:
            return
        TEACHER_RECEIVER_STATE["thread_started"] = True

    thread = threading.Thread(target=teacher_discovery_worker, daemon=True)
    thread.start()


def disable_teacher_receiver():
    with TEACHER_RECEIVER_LOCK:
        TEACHER_RECEIVER_STATE["active"] = False


def discover_teacher_receivers(timeout_seconds=1.8):
    receivers = []
    seen = set()
    deadline = time.time() + timeout_seconds

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(0.35)
            sock.sendto(TEACHER_DISCOVERY_MESSAGE, ("255.255.255.255", TEACHER_DISCOVERY_PORT))

            while time.time() < deadline:
                try:
                    data, peer = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                try:
                    payload = json.loads(data.decode("utf-8"))
                except Exception:
                    continue
                if payload.get("type") != "SPECTROMETER_TEACHER_RECEIVER_V1":
                    continue
                receiver_id = payload.get("instance_id", "")
                url = str(payload.get("url") or "").rstrip("/")
                if not url or receiver_id == INSTANCE_ID or url in seen:
                    continue
                seen.add(url)
                receivers.append({
                    "url": url,
                    "instance_id": receiver_id,
                    "peer": peer[0],
                    "build": payload.get("build", ""),
                })
    except Exception as e:
        print(f"发现教师端失败: {e}")

    return receivers


def normalize_received_report_payload(data):
    report = data.get("report") if isinstance(data.get("report"), dict) else data
    if not isinstance(report, dict):
        raise ValueError("报告数据格式无效")

    if isinstance(report.get("student"), dict) and isinstance(report.get("score"), dict):
        report_data = dict(report)
        report_data.setdefault("username", data.get("source_username") or "student")
        report_data.setdefault("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        report_data.setdefault("experiment_date", "")
        report_data.setdefault("answers", {})
        report_data.setdefault("history_refs", {})
        report_data.setdefault("recognition_records", [])
        report_data.setdefault("chat_history", [])
        report_data.setdefault("captured_photos", [])
        report_data.setdefault(
            "submission_id",
            data.get("submission_id") or report.get("submission_id") or secrets.token_hex(16)
        )
        return report_data

    return normalize_report_payload({
        **report,
        "submission_id": data.get("submission_id") or report.get("submission_id"),
    })


def find_report_by_submission_id(submission_id):
    if not submission_id or not os.path.isdir(REPORTS_PATH):
        return None
    for entry in os.scandir(REPORTS_PATH):
        if not entry.is_dir():
            continue
        report_json = os.path.join(entry.path, "report.json")
        if not os.path.isfile(report_json):
            continue
        report_data = read_json_file(report_json, {})
        if report_data.get("submission_id") == submission_id:
            return entry.path
    return None


def rebuild_report_index():
    if os.path.exists(REPORT_INDEX_PATH):
        os.remove(REPORT_INDEX_PATH)

    if not os.path.isdir(REPORTS_PATH):
        ensure_directory(REPORTS_PATH)
        return

    report_entries = []
    for entry in os.scandir(REPORTS_PATH):
        if not entry.is_dir():
            continue
        report_json = os.path.join(entry.path, "report.json")
        if not os.path.isfile(report_json):
            continue
        report_data = read_json_file(report_json, {})
        if not report_data:
            continue
        report_entries.append((entry.path, report_data))

    report_entries.sort(key=lambda item: item[1].get("timestamp", ""))
    for report_dir, report_data in report_entries:
        files = {
            "json": os.path.join(report_dir, "report.json"),
            "csv": os.path.join(report_dir, "report.csv"),
            "pdf": os.path.join(report_dir, "report.pdf"),
        }
        update_report_index(report_data, report_dir, files)


def resolve_report_dir_by_key(report_key):
    key = str(report_key or "").strip()
    if (
        not key
        or os.path.basename(key) != key
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', key)
    ):
        return None

    base = os.path.abspath(REPORTS_PATH)
    target = os.path.abspath(os.path.join(REPORTS_PATH, key))
    if target == base or not target.startswith(base + os.sep):
        return None
    return target


def delete_report_by_key(report_key):
    target = resolve_report_dir_by_key(report_key)
    if not target or not os.path.isdir(target):
        return False

    shutil.rmtree(target)
    rebuild_report_index()
    return True


def clear_all_reports():
    ensure_directory(REPORTS_PATH)
    deleted_count = 0
    for entry in os.scandir(REPORTS_PATH):
        if entry.is_dir():
            shutil.rmtree(entry.path)
            deleted_count += 1
        elif entry.is_file() and entry.name == os.path.basename(REPORT_INDEX_PATH):
            os.remove(entry.path)

    if os.path.exists(REPORT_INDEX_PATH):
        os.remove(REPORT_INDEX_PATH)
    return deleted_count


def forward_report_to_teacher(report_data):
    receivers = discover_teacher_receivers()
    if not receivers:
        return {
            "success": False,
            "message": "未发现同一热点内已打开教师端评分系统的电脑",
            "receivers": [],
        }

    errors = []
    for receiver in receivers:
        try:
            response = requests.post(
                f"{receiver['url']}/teacher/receive_report",
                json={
                    "source_instance_id": INSTANCE_ID,
                    "source_username": session.get("username", "student"),
                    "submission_id": report_data.get("submission_id"),
                    "report": report_data,
                },
                timeout=4,
            )
            result = response.json()
            if response.ok and result.get("success"):
                return {
                    "success": True,
                    "message": result.get("message", "已同步到教师端"),
                    "teacher_url": receiver["url"],
                    "report_dir": result.get("report_dir", ""),
                }
            errors.append(f"{receiver['url']}: {result.get('message', response.status_code)}")
        except Exception as e:
            errors.append(f"{receiver['url']}: {e}")

    return {
        "success": False,
        "message": "发现教师端但同步失败",
        "receivers": receivers,
        "errors": errors,
    }


def save_report_bundle(report_data):
    timestamp_slug = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    student_name = safe_filename(report_data["student"].get("name"), "未命名学生")
    student_id = safe_filename(report_data["student"].get("id"), "无学号")
    report_dir = os.path.join(REPORTS_PATH, f"{timestamp_slug}_{student_name}_{student_id}")
    history_dir = os.path.join(report_dir, "历史引用")
    ensure_directory(history_dir)

    files = {
        "json": os.path.join(report_dir, "report.json"),
        "csv": os.path.join(report_dir, "report.csv"),
        "html": os.path.join(report_dir, "report.html"),
        "recognition_records": os.path.join(history_dir, "recognition_records.json"),
        "chat_history": os.path.join(history_dir, "chat_history.json"),
        "captured_photos": os.path.join(history_dir, "captured_photos.json"),
    }
    files["pdf"] = os.path.join(report_dir, "report.pdf")

    write_json_file(files["json"], report_data)
    write_json_file(files["recognition_records"], report_data["recognition_records"])
    write_json_file(files["chat_history"], report_data["chat_history"])
    write_json_file(files["captured_photos"], report_data["captured_photos"])
    write_report_csv(report_data, files["csv"])

    with open(files["html"], "w", encoding="utf-8") as f:
        f.write(render_report_html(report_data))

    create_text_pdf(build_report_pdf_lines(report_data), files["pdf"])
    pdf_success = True
    pdf_message = "已生成文本版 PDF，完整可打印版同步保存为 report.html"

    update_report_index(report_data, report_dir, files)

    return {
        "report_dir": report_dir,
        "files": files,
        "pdf_success": pdf_success,
        "pdf_message": pdf_message
    }


def report_file_download_url(report_dir, filename):
    return url_for(
        'download_report_file',
        report_dir=os.path.basename(report_dir),
        filename=filename
    )


def read_saved_reports():
    reports = []
    if not os.path.isdir(REPORTS_PATH):
        return reports

    for entry in os.scandir(REPORTS_PATH):
        if not entry.is_dir():
            continue

        report_json = os.path.join(entry.path, "report.json")
        if not os.path.isfile(report_json):
            continue

        report_data = read_json_file(report_json, {})
        if not report_data:
            continue

        student = report_data.get("student", {}) if isinstance(report_data.get("student"), dict) else {}
        score = report_data.get("score", {}) if isinstance(report_data.get("score"), dict) else {}
        history_refs = report_data.get("history_refs", {}) if isinstance(report_data.get("history_refs"), dict) else {}

        reports.append({
            "report_dir": entry.path,
            "report_key": entry.name,
            "timestamp": report_data.get("timestamp", ""),
            "username": report_data.get("username", ""),
            "student": {
                "name": student.get("name") or "未填写",
                "id": student.get("id") or "未填写",
                "class": student.get("class") or "未填写",
            },
            "experiment_date": report_data.get("experiment_date", ""),
            "score": {
                "total": score.get("total", 0),
                "grade": score.get("grade", ""),
                "sections": score.get("sections", {}),
                "feedback": score.get("feedback", []),
            },
            "history_refs": {
                "recognition_count": history_refs.get("recognition_count", 0),
                "chat_count": history_refs.get("chat_count", 0),
                "captured_photo_count": history_refs.get("captured_photo_count", 0),
            },
            "downloads": {
                "json": report_file_download_url(entry.path, "report.json"),
                "csv": report_file_download_url(entry.path, "report.csv"),
                "html": report_file_download_url(entry.path, "report.html"),
                "pdf": report_file_download_url(entry.path, "report.pdf"),
            }
        })

    reports.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
    return reports


def build_teacher_report_summary():
    reports = read_saved_reports()
    grade_order = ["A", "B", "C", "D", "F"]
    grade_counts = {grade: 0 for grade in grade_order}
    class_counts = {}
    question_stats = {}
    total_scores = []

    for report in reports:
        score = report.get("score", {})
        try:
            total_scores.append(float(score.get("total", 0) or 0))
        except (TypeError, ValueError):
            total_scores.append(0)

        grade = score.get("grade") or "未评级"
        grade_counts[grade] = grade_counts.get(grade, 0) + 1

        class_name = report.get("student", {}).get("class") or "未填写"
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

        feedback = score.get("feedback", [])
        if not isinstance(feedback, list):
            continue

        for item in feedback:
            if not isinstance(item, dict):
                continue
            question = str(item.get("question") or "未命名题目")
            stat = question_stats.setdefault(question, {
                "question": question,
                "score_sum": 0.0,
                "max_sum": 0.0,
                "count": 0,
                "full_count": 0,
                "low_count": 0,
            })
            try:
                item_score = float(item.get("score", 0) or 0)
                item_max = float(item.get("max", 0) or 0)
            except (TypeError, ValueError):
                item_score = 0
                item_max = 0

            stat["score_sum"] += item_score
            stat["max_sum"] += item_max
            stat["count"] += 1
            if item_max > 0 and item_score >= item_max:
                stat["full_count"] += 1
            if item_max > 0 and (item_score / item_max) < 0.6:
                stat["low_count"] += 1

    question_summary = []
    for stat in question_stats.values():
        accuracy = round((stat["score_sum"] / stat["max_sum"]) * 100, 1) if stat["max_sum"] else 0
        question_summary.append({
            "question": stat["question"],
            "accuracy": accuracy,
            "average_score": round(stat["score_sum"] / stat["count"], 1) if stat["count"] else 0,
            "average_max": round(stat["max_sum"] / stat["count"], 1) if stat["count"] else 0,
            "submission_count": stat["count"],
            "full_count": stat["full_count"],
            "low_count": stat["low_count"],
        })
    question_summary.sort(key=lambda item: item["question"])

    report_count = len(reports)
    average_score = round(sum(total_scores) / report_count, 1) if report_count else 0
    pass_count = sum(1 for score in total_scores if score >= 60)
    latest_timestamp = reports[0]["timestamp"] if reports else ""

    return {
        "reports": reports,
        "report_count": report_count,
        "average_score": average_score,
        "pass_rate": round((pass_count / report_count) * 100, 1) if report_count else 0,
        "latest_timestamp": latest_timestamp,
        "grade_counts": grade_counts,
        "class_counts": class_counts,
        "question_summary": question_summary,
    }


def get_lan_access_urls(port=None):
    port = port or request.host.split(":")[-1]
    addresses = set()

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            address = info[4][0]
            ip = ipaddress.ip_address(address)
            if not ip.is_loopback and not ip.is_link_local:
                addresses.add(address)
    except Exception as e:
        print(f"获取主机名局域网地址失败: {e}")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            address = sock.getsockname()[0]
            ip = ipaddress.ip_address(address)
            if not ip.is_loopback and not ip.is_link_local:
                addresses.add(address)
    except Exception:
        pass

    return [f"http://{address}:{port}" for address in sorted(addresses)]


@app.route('/', methods=['GET', 'POST'])
def login():
    is_setup = not admin_configured()
    client_key = get_client_key()
    lock_remaining = get_login_lock_remaining(client_key)

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user_role = request.form.get('user_role', 'student').strip()
        if user_role not in ('student', 'teacher'):
            user_role = 'student'

        if is_setup:
            confirm_password = request.form.get('confirm_password', '')
            if not username or not password:
                return render_template('login.html', error="请设置管理员用户名和密码", is_setup=True)
            if len(password) < 8:
                return render_template('login.html', error="管理员密码至少需要 8 位", is_setup=True)
            if password != confirm_password:
                return render_template('login.html', error="两次输入的密码不一致", is_setup=True)

            save_admin_credential(username, password)
            session['username'] = username
            session['user_role'] = 'teacher'
            enable_teacher_receiver()
            return redirect(url_for('index'))

        if lock_remaining > 0:
            minutes = max(1, lock_remaining // 60)
            return render_template(
                'login.html',
                error=f"登录失败次数过多，请 {minutes} 分钟后再试",
                is_setup=False
            )

        credential = load_admin_credential()
        if username == credential.get("username") and verify_password(password, credential):
            clear_login_failures(client_key)
            session['username'] = username
            session['user_role'] = user_role
            if user_role == 'teacher':
                enable_teacher_receiver()
            return redirect(url_for('index'))

        attempt = record_login_failure(client_key)
        remaining_attempts = max(0, LOGIN_MAX_FAILURES - attempt.get("count", 0))
        if remaining_attempts:
            return render_template(
                'login.html',
                error=f"用户名或密码错误，还可尝试 {remaining_attempts} 次",
                is_setup=False
            )
        return render_template('login.html', error="登录失败次数过多，账号已临时锁定 5 分钟", is_setup=False)
    
    return render_template('login.html', is_setup=is_setup)

@app.route('/index')
@no_cache
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    return render_template('index.html', username=session['username'], user_role=session.get('user_role', 'student'))

@app.route('/app_version')
def app_version():
    return jsonify({
        "success": True,
        "version": APP_BUILD_VERSION,
        "qa_database": get_database_path(),
        "llm": get_llm_status()
    })


@app.route('/preload_models', methods=['POST'])
@no_cache
def preload_models():
    return jsonify({
        "success": True,
        "preload": start_model_preload(),
    })


@app.route('/preload_models/status')
@no_cache
def preload_models_status():
    return jsonify({
        "success": True,
        "preload": model_preload_snapshot(),
    })


@app.route('/ask_stream', methods=['POST'])
def ask_stream():
    if 'username' not in session:
        return jsonify({"error": "请先登录"}), 401
    
    data = request.get_json(silent=True) or {}
    question = str(data.get('question', '')).strip()
    if not question:
        return jsonify({"error": "请输入问题"}), 400
    
    history = data.get('history', [])
    if not isinstance(history, list):
        history = []

    return Response(stream_qianfan_model(question, history=history), content_type='text/plain; charset=utf-8')

@app.route('/ask_voice', methods=['POST'])
def ask_voice():
    if 'username' not in session:
        return jsonify({"error": "请先登录"}), 401
    
    data = request.get_json(silent=True) or {}
    question = str(data.get('question', '')).strip()
    if not question:
        return jsonify({"error": "请输入问题"}), 400
    
    history = data.get('history', [])
    if not isinstance(history, list):
        history = []

    return Response(stream_qianfan_model(question, history=history, is_voice=True), content_type='text/plain; charset=utf-8')

@app.route('/normalize_voice_text', methods=['POST'])
def normalize_voice_text_route():
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录", "text": ""})

    try:
        text = request.json.get('text', '')
        return jsonify({
            "success": True,
            "text": normalize_voice_text(text)
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"语音文本规范化失败: {str(e)}",
            "text": ""
        })

@app.route('/qa_knowledge_search', methods=['POST'])
def qa_knowledge_search():
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})

    try:
        data = request.get_json(silent=True) or {}
        query = str(data.get('query', '')).strip()
        matches = search_knowledge(query, limit=5)
        return jsonify({
            "success": True,
            "database": get_database_path(),
            "matches": [
                {
                    "title": item["title"],
                    "category": item["category"],
                    "source": item["source"],
                    "score": item["score"],
                }
                for item in matches
            ]
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"知识库检索失败: {str(e)}"
        })

@app.route('/recognize_image', methods=['POST'])
def image_recognition():
    if 'username' not in session:
        return jsonify({"error": "请先登录"})
    
    try:
        if request.content_length and request.content_length > DIAL_RECOGNITION_MAX_REQUEST_BYTES:
            max_mb = DIAL_RECOGNITION_MAX_REQUEST_BYTES // (1024 * 1024)
            return jsonify({
                "success": False,
                "message": f"图片请求过大，请上传不超过 {max_mb}MB 的图片",
                "results": []
            }), 413

        data = request.get_json(silent=True) or {}
        image_data = data.get('image', '')
        recognition_type = data.get('type', 'default')
        camera_id = str(data.get('camera_id', '')).strip()
        if recognition_type == 'default' and camera_id in ('1', '2'):
            recognition_type = f'camera_{camera_id}'
        
        if not image_data:
            return jsonify({
                "success": False,
                "message": "未提供图片数据",
                "results": []
            })

        _, recognize_image = get_dial_recognition_service()
        result = recognize_image(image_data, recognition_type)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"图像识别出错: {str(e)}",
            "results": []
        })

@app.route('/save_camera_image', methods=['POST'])
def save_camera_image():
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})
    
    try:
        data = request.json
        image_data = data.get('image', '')
        camera_id = data.get('camera_id', '1')
        
        if not image_data:
            return jsonify({"success": False, "message": "未提供图片数据"})
        
        if not os.path.exists(SAVE_PATH):
            os.makedirs(SAVE_PATH)
        
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        
        filename = f"camera-{camera_id}-{int(datetime.datetime.now().timestamp())}.png"
        filepath = os.path.join(SAVE_PATH, filename)
        
        with open(filepath, 'wb') as f:
            f.write(image_bytes)
        
        return jsonify({
            "success": True,
            "message": f"图片已保存到 {filepath}",
            "filepath": filepath
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"保存图片失败: {str(e)}"
        })

@app.route('/control')
@no_cache
def control():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    return render_template('control.html', username=session['username'], user_role=session.get('user_role', 'student'))

@app.route('/control_motor', methods=['POST'])
def control_motor():
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})
    
    try:
        data = request.json
        motor = data.get('motor', '')
        action = data.get('action', '')
        speed = data.get('speed', 50)
        
        if not motor or not action:
            return jsonify({"success": False, "message": "缺少参数"})
        
        if motor not in MOTOR_TYPES:
            return jsonify({"success": False, "message": "无效的电机类型"})
        
        command = get_motor_command(motor, action)
        if not command:
            return jsonify({"success": False, "message": "无效的动作命令"})
        
        motor_label = get_motor_label(motor)
        action_label = get_action_label(action)
        print(f"发送电机控制命令: {command}")
        
        serial_connected = is_serial_connected()
        response = send_serial_command(command)
        
        if response is not None:
            try:
                cleaned_response = ''.join(filter(lambda c: c.isprintable(), response))
                parts = cleaned_response.split(',')
                position = 0
                if len(parts) > 0 and parts[0].strip():
                    try:
                        position = float(parts[0].strip())
                    except ValueError:
                        position = 0
                set_motor_status(motor, action=action, position=position)
                return jsonify({
                    "success": True,
                    "message": f"{motor_label} {action_label} 命令已发送",
                    "position": position,
                    "response": cleaned_response,
                    "simulated": False,
                    "serial_connected": True
                })
            except Exception as e:
                print(f"解析串口响应失败: {e}, 原始响应: {response}")
                set_motor_status(motor, action=action)
                return jsonify({
                    "success": True,
                    "message": f"{motor_label} {action_label} 命令已发送（响应解析异常）",
                    "position": 0,
                    "response": "解析错误",
                    "simulated": False,
                    "serial_connected": True
                })
        else:
            if serial_connected:
                set_motor_status(motor, action=action)
                return jsonify({
                    "success": True,
                    "message": f"{motor_label} {action_label} 命令已发送（未收到串口回包）",
                    "position": CURRENT_MOTOR_STATUS[motor]["position"],
                    "simulated": False,
                    "serial_connected": True
                })

            set_motor_status(motor, action=action)
            return jsonify({
                "success": True,
                "message": f"{motor_label} {action_label} 命令已发送（串口未连接，模拟模式）",
                "position": CURRENT_MOTOR_STATUS[motor]["position"],
                "simulated": True,
                "serial_connected": False
            })
        
    except Exception as e:
        return jsonify({"success": False, "message": f"控制失败: {str(e)}"})

@app.route('/pulse_motor', methods=['POST'])
def pulse_motor():
    """短脉冲移动电机，并在同一个请求内强制停止。用于自动调焦闭环。"""
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})

    try:
        data = request.json or {}
        motor = data.get('motor', '')
        action = data.get('action', '')
        duration_ms = int(data.get('duration_ms', 260))
        duration_ms = max(80, min(duration_ms, 900))

        if motor not in MOTOR_TYPES:
            return jsonify({"success": False, "message": "无效的电机类型"})
        if action == 'stop':
            return jsonify({"success": False, "message": "脉冲动作不能为停止"})

        move_command = get_motor_command(motor, action)
        stop_command = get_motor_command(motor, 'stop')
        if not move_command or not stop_command:
            return jsonify({"success": False, "message": "无效的脉冲动作"})

        motor_label = get_motor_label(motor)
        action_label = get_action_label(action)
        serial_connected = is_serial_connected()
        print(f"发送电机脉冲命令: {move_command} -> {stop_command}, {duration_ms}ms")

        move_response = send_serial_command(move_command, timeout=0.45)
        set_motor_status(motor, action=action)
        time.sleep(duration_ms / 1000.0)
        stop_response = send_serial_command(stop_command, timeout=0.45)
        set_motor_status(motor, action='stop')

        return jsonify({
            "success": True,
            "message": f"{motor_label} {action_label} 脉冲完成",
            "duration_ms": duration_ms,
            "move_response": move_response,
            "stop_response": stop_response,
            "simulated": not serial_connected,
            "serial_connected": serial_connected
        })

    except Exception as e:
        return jsonify({"success": False, "message": f"脉冲控制失败: {str(e)}"})

@app.route('/rotate_to_angle', methods=['POST'])
def rotate_to_angle():
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})
    
    try:
        data = request.json
        angle = data.get('angle', 0)
        direction = data.get('direction', 'clockwise')
        speed = data.get('speed', 50)
        
        command = 'right' if direction == 'clockwise' else 'left'
        print(f"发送旋转命令: {command}")
        
        response = send_serial_command(command)
        
        if response is not None:
            parts = response.split(',')
            position = float(parts[0]) if len(parts) > 0 else angle
            return jsonify({
                "success": True,
                "message": f"正在{direction}旋转至 {angle}°",
                "position": position,
                "response": response
            })
        else:
            return jsonify({
                "success": True,
                "message": f"正在{direction}旋转至 {angle}°（串口未连接，模拟模式）",
                "position": angle
            })
        
    except Exception as e:
        return jsonify({"success": False, "message": f"旋转失败: {str(e)}"})

@app.route('/emergency_stop', methods=['POST'])
def emergency_stop():
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})
    
    try:
        command = "stop"
        print("执行紧急停止")
        
        serial_connected = is_serial_connected()
        response = send_serial_command(command)
        
        if response is not None:
            set_all_motor_status('stopped')
            return jsonify({
                "success": True,
                "message": "紧急停止已执行，所有电机已停止",
                "response": response,
                "simulated": False,
                "serial_connected": True
            })
        elif serial_connected:
            set_all_motor_status('stopped')
            return jsonify({
                "success": True,
                "message": "紧急停止已执行（未收到串口回包）",
                "simulated": False,
                "serial_connected": True
            })
        else:
            set_all_motor_status('stopped')
            return jsonify({
                "success": True,
                "message": "紧急停止已执行（串口未连接，模拟模式）",
                "simulated": True,
                "serial_connected": False
            })
        
    except Exception as e:
        return jsonify({"success": False, "message": f"紧急停止失败: {str(e)}"})

@app.route('/detect_cross', methods=['POST'])
def detect_cross():
    """十字叉丝检测接口"""
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})
    
    try:
        data = request.json
        image_data = data.get('image', '')
        
        if not image_data:
            return jsonify({"success": False, "message": "未提供图片数据"})

        _, detect_cross_from_image = get_focus_detection_service()
        result = detect_cross_from_image(image_data)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"success": False, "message": f"检测失败: {str(e)}"})

@app.route('/analyze_focus_quality', methods=['POST'])
def analyze_focus_quality_route():
    """调焦清晰度分析接口"""
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})

    try:
        data = request.json or {}
        image_data = data.get('image', '')
        target = data.get('target', 'black_reticle')

        if not image_data:
            return jsonify({"success": False, "message": "未提供图片数据"})

        analyze_focus_quality, _ = get_focus_detection_service()
        return jsonify(analyze_focus_quality(image_data, target))

    except Exception as e:
        return jsonify({"success": False, "message": f"清晰度分析失败: {str(e)}"})

@app.route('/auto_focus_step', methods=['POST'])
def auto_focus_step():
    """兼容旧前端的单帧清晰度分析接口，不直接移动电机。"""
    if 'username' not in session:
        return jsonify({"success": False, "message": "请先登录"})
    
    try:
        data = request.json or {}
        image_data = data.get('image', '')
        target = data.get('target', 'black_reticle')
        
        if not image_data:
            return jsonify({"success": False, "message": "未提供图片数据"})

        analyze_focus_quality, _ = get_focus_detection_service()
        analysis = analyze_focus_quality(image_data, target)
        return jsonify({
            "success": analysis.get("success", False),
            "analysis": analysis,
            "message": analysis.get("message", "")
        })
        
    except Exception as e:
        return jsonify({"success": False, "message": f"自动对焦失败: {str(e)}"})

@app.route('/check_connection')
@login_required
def check_connection():
    try:
        connected = is_serial_connected()
        return jsonify({"connected": connected})
    except Exception as e:
        return jsonify({"connected": False})

@app.route('/list_serial_ports')
@login_required
def list_serial_ports():
    """列出所有可用的串口设备"""
    if not SERIAL_AVAILABLE:
        return jsonify({"success": False, "message": "串口功能不可用", "ports": []})
    
    try:
        port_list = get_serial_port_list()
        
        print(f"检测到 {len(port_list)} 个串口设备:")
        
        for port in port_list:
            print(f"  - {port['device']}: {port['description']}")
        
        if len(port_list) == 0:
            print("警告: 未检测到任何串口设备")
        
        return jsonify({"success": True, "ports": port_list})
    except Exception as e:
        print(f"获取串口列表失败: {str(e)}")
        return jsonify({"success": False, "message": f"获取串口列表失败: {str(e)}", "ports": []})

@app.route('/connect_serial', methods=['POST'])
@login_required
def connect_serial():
    """手动连接指定串口"""
    global SERIAL_PORT
    
    if not SERIAL_AVAILABLE:
        return jsonify({"success": False, "message": "串口功能不可用"})
    
    try:
        data = request.json or {}
        requested_port = data.get('port', '')
        port_name = normalize_serial_port_name(requested_port)
        
        if not port_name:
            return jsonify({"success": False, "message": "请指定串口名称"})

        port_list = get_serial_port_list()
        available_devices = [port["device"] for port in port_list]
        resolved_port = resolve_available_serial_port(port_name, port_list)

        if not resolved_port:
            available_text = "、".join(available_devices) if available_devices else "无"
            print(f"连接失败: 请求串口 {requested_port} -> {port_name}，当前系统可用串口: {available_text}")
            return jsonify({
                "success": False,
                "message": f"未检测到串口 {port_name}。当前可用串口: {available_text}",
                "available_ports": available_devices,
                "requested_port": requested_port,
                "normalized_port": port_name
            })
        
        with SERIAL_LOCK:
            # 关闭已有的连接
            if SERIAL_PORT and SERIAL_PORT.is_open:
                SERIAL_PORT.close()
            
            # 尝试连接指定串口
            SERIAL_PORT = serial.Serial(resolved_port, BAUD_RATE, timeout=1, write_timeout=1)
            time.sleep(1)
            
            if SERIAL_PORT.is_open:
                print(f"手动连接串口成功: {resolved_port}")
                return jsonify({"success": True, "message": f"已连接到 {resolved_port}"})
            else:
                return jsonify({"success": False, "message": "连接失败"})
            
    except Exception as e:
        return jsonify({"success": False, "message": f"连接失败: {str(e)}"})

@app.route('/get_motor_status')
@login_required
def get_motor_status():
    try:
        if is_serial_connected():
            # 发送查询状态的命令
            response = send_serial_command("status")
            if response:
                parts = response.split(',')
                # 假设返回格式: eyepiece_status,collimator_status,base_status,reserved_status,eyepiece_pos,collimator_pos,base_pos,reserved_pos
                if len(parts) >= 8:
                    for index, motor in enumerate(MOTOR_TYPES):
                        set_motor_status(
                            motor,
                            status=parts[index].strip() or CURRENT_MOTOR_STATUS[motor]['status'],
                            position=parts[index + 4].strip() if parts[index + 4] else None
                        )
                    return motor_status_response({
                        "serial_connected": True,
                        "simulated": False,
                        "source": "serial"
                    })

            return motor_status_response({
                "serial_connected": True,
                "simulated": False,
                "source": "cached"
            })

        # 串口未连接，返回模拟状态
        return jsonify({
            "success": True,
            "serial_connected": False,
            "simulated": True,
            "source": "simulated",
            "eyepiece": {"status": "stopped", "position": 0},
            "collimator": {"status": "stopped", "position": 0},
            "base": {"status": "stopped", "position": 0},
            "reserved": {"status": "stopped", "position": 0}
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

@app.route('/grading')
@no_cache
def grading():
    if 'username' not in session:
        return redirect(url_for('login'))

    user_role = session.get('user_role', 'student')
    if user_role == 'teacher':
        enable_teacher_receiver()
        return render_template(
            'teacher_grading.html',
            username=session['username'],
            user_role=user_role,
            summary=build_teacher_report_summary(),
            lan_urls=get_lan_access_urls()
        )

    return render_template(
        'grading.html',
        username=session['username'],
        user_role=user_role,
        is_teacher=user_role == 'teacher'
    )


@app.route('/submit_grade', methods=['POST'])
def submit_grade():
    if 'username' not in session:
        return jsonify({'success': False, 'message': '请先登录'})
    
    try:
        data = request.get_json()
        
        grade_data = {
            'username': session['username'],
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_score': data.get('total_score', 0),
            'step_scores': data.get('step_scores', {}),
            'grade': data.get('grade', ''),
            'comments': data.get('comments', '')
        }
        
        print(f"收到评分提交: {grade_data}")
        
        return jsonify({
            'success': True,
            'message': '评分提交成功',
            'data': grade_data
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'评分提交失败: {str(e)}'
        })


@app.route('/submit_report', methods=['POST'])
@no_cache
def submit_report():
    if 'username' not in session:
        return jsonify({'success': False, 'message': '请先登录'})
    
    try:
        data = request.get_json() or {}
        report_data = normalize_report_payload(data)
        saved = save_report_bundle(report_data)
        print(f"实验报告已保存: {saved['report_dir']}")

        with TEACHER_RECEIVER_LOCK:
            saved_on_current_teacher = TEACHER_RECEIVER_STATE["active"]
        if saved_on_current_teacher:
            teacher_sync = {
                "success": True,
                "message": "已保存到当前教师端",
                "teacher_url": request.host_url.rstrip("/"),
                "report_dir": saved["report_dir"],
            }
        else:
            teacher_sync = forward_report_to_teacher(report_data)
        
        return jsonify({
            'success': True,
            'message': '实验报告已保存到本地',
            'data': report_data,
            'report_dir': saved['report_dir'],
            'files': saved['files'],
            'download_url': url_for('download_report_file', report_dir=os.path.basename(saved['report_dir']), filename='report.json'),
            'pdf_success': saved['pdf_success'],
            'pdf_message': saved['pdf_message'],
            'teacher_sync': teacher_sync
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'实验报告提交失败: {str(e)}'
        })


@app.route('/teacher/receive_report', methods=['POST'])
@no_cache
def receive_teacher_report():
    if not is_lan_request(request.remote_addr):
        return jsonify({'success': False, 'message': '仅允许同一局域网内提交报告'}), 403

    with TEACHER_RECEIVER_LOCK:
        receiver_active = TEACHER_RECEIVER_STATE["active"]
    if not receiver_active:
        return jsonify({'success': False, 'message': '教师端接收服务未开启，请先登录教师端并打开评分系统'}), 409

    try:
        data = request.get_json(silent=True) or {}
        if data.get("source_instance_id") == INSTANCE_ID:
            return jsonify({'success': True, 'message': '当前教师端已保存该报告', 'same_instance': True})

        report_data = normalize_received_report_payload(data)
        existing_report_dir = find_report_by_submission_id(report_data.get("submission_id"))
        if existing_report_dir:
            return jsonify({
                'success': True,
                'message': '教师端已接收过该报告',
                'duplicate': True,
                'report_dir': existing_report_dir,
            })

        saved = save_report_bundle(report_data)
        print(f"教师端接收学生报告: {saved['report_dir']}")
        return jsonify({
            'success': True,
            'message': '教师端已接收报告',
            'report_dir': saved['report_dir'],
            'download_url': url_for('download_report_file', report_dir=os.path.basename(saved['report_dir']), filename='report.json'),
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'教师端接收报告失败: {str(e)}'}), 400


@app.route('/download_report/<path:report_dir>/<path:filename>')
def download_report_file(report_dir, filename):
    if 'username' not in session:
        return redirect(url_for('login'))

    base = os.path.abspath(REPORTS_PATH)
    requested_path = os.path.abspath(os.path.join(REPORTS_PATH, report_dir, filename))
    if not requested_path.startswith(base + os.sep) or not os.path.isfile(requested_path):
        return jsonify({'success': False, 'message': '报告文件不存在'}), 404

    return send_file(requested_path, as_attachment=True)


@app.route('/teacher/reports')
@no_cache
def teacher_reports():
    if 'username' not in session:
        return jsonify({'success': False, 'message': '请先登录'}), 401
    if session.get('user_role') != 'teacher':
        return jsonify({'success': False, 'message': '仅教师端可查看报告汇总'}), 403
    enable_teacher_receiver()

    return jsonify({
        'success': True,
        'summary': build_teacher_report_summary()
    })


@app.route('/teacher/delete_report', methods=['POST'])
@no_cache
def teacher_delete_report():
    if 'username' not in session:
        return jsonify({'success': False, 'message': '请先登录'}), 401
    if session.get('user_role') != 'teacher':
        return jsonify({'success': False, 'message': '仅教师端可删除报告数据'}), 403

    data = request.get_json(silent=True) or {}
    report_key = data.get("report_key", "")
    if not delete_report_by_key(report_key):
        return jsonify({'success': False, 'message': '报告记录不存在或路径无效'}), 404

    return jsonify({
        'success': True,
        'message': '报告记录已删除',
        'summary': build_teacher_report_summary(),
    })


@app.route('/teacher/clear_reports', methods=['POST'])
@no_cache
def teacher_clear_reports():
    if 'username' not in session:
        return jsonify({'success': False, 'message': '请先登录'}), 401
    if session.get('user_role') != 'teacher':
        return jsonify({'success': False, 'message': '仅教师端可清空报告数据'}), 403

    deleted_count = clear_all_reports()
    return jsonify({
        'success': True,
        'message': f'已清空 {deleted_count} 份实验报告',
        'deleted_count': deleted_count,
        'summary': build_teacher_report_summary(),
    })


@app.route('/open_report_dir', methods=['POST'])
def open_report_dir():
    if 'username' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    try:
        data = request.get_json() or {}
        target = data.get('path') or REPORTS_PATH
        base = os.path.abspath(DATA_STORAGE_PATH)
        target_abs = os.path.abspath(target)

        if target_abs != base and not target_abs.startswith(base + os.sep):
            return jsonify({'success': False, 'message': '只能打开数据存储目录内的文件夹'})
        if not os.path.isdir(target_abs):
            return jsonify({'success': False, 'message': '报告目录不存在'})

        system_name = platform.system()
        if system_name == 'Windows':
            os.startfile(target_abs)
        elif system_name == 'Darwin':
            subprocess.Popen(['open', target_abs])
        else:
            subprocess.Popen(['xdg-open', target_abs])

        return jsonify({'success': True, 'path': target_abs})
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'无法自动打开目录: {str(e)}',
            'path': os.path.abspath(data.get('path') or REPORTS_PATH) if 'data' in locals() else REPORTS_PATH
        })


@app.route('/logout')
def logout():
    if session.get('user_role') == 'teacher':
        disable_teacher_receiver()
    session.pop('username', None)
    session.pop('user_role', None)
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

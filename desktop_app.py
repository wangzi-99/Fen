"""
分光计图像识别系统 - 独立桌面应用启动器
使用 PyWebView + 系统 Edge 浏览器（对摄像头/麦克风和语音识别支持更完善）
"""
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

import importlib.util
import threading
import time
import ctypes
import secrets
import socket
import urllib.request
import webbrowser

try:
    import pyi_splash
except ImportError:
    pyi_splash = None

_startup_window = None
_startup_lock = threading.Lock()
_startup_state = {
    'percent': 5,
    'status': '正在初始化运行环境...',
    'detail': '首次启动需要解压组件，请稍候。',
}


def update_startup_progress(percent, status, detail=''):
    """Update the native PyInstaller splash and the in-window loading page."""
    percent = max(0, min(100, int(percent)))

    with _startup_lock:
        _startup_state.update({
            'percent': percent,
            'status': status,
            'detail': detail,
        })

    print(f"[启动] {percent}% {status} {detail}".rstrip())

    if pyi_splash:
        try:
            pyi_splash.update_text(f"{status}\n{percent}%")
        except Exception:
            pass

    window = _startup_window
    if window is not None:
        try:
            window.evaluate_js(
                "window.setStartupProgress && "
                f"window.setStartupProgress({percent}, {status!r}, {detail!r});"
            )
        except Exception:
            pass


def close_native_splash():
    if pyi_splash:
        try:
            pyi_splash.close()
        except Exception:
            pass

def get_resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base_path, relative_path))

def hide_console():
    """隐藏控制台窗口"""
    try:
        ctypes.windll.user32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 0)
        return True
    except:
        return False

def is_admin():
    try:
        return ctypes.windll.shell32.IsUserAnAdmin()
    except:
        return False

# 检查管理员权限，但不强制退出 - 优化版
admin_status = is_admin()
if not admin_status:
    print("=" * 50)
    print("  分光计图像识别系统")
    print("=" * 50)
    print()
    print("提示：建议以管理员身份运行以获得完整串口功能")
    print("（当前非管理员模式启动）")
else:
    hide_console()

BASE_DIR = get_resource_path('.')
os.environ['PYTHONPATH'] = BASE_DIR
sys.path.insert(0, BASE_DIR)

print("=" * 50)
print("  分光计图像识别系统")
print(f"  管理员权限: {'已启用' if admin_status else '未启用'}")
print("=" * 50)
print()

def check_required_dependencies():
    """Check startup dependencies without changing the runtime environment."""
    missing_packages = []
    try:
        import webview
    except ImportError:
        missing_packages.append('pywebview')
    
    try:
        import flask
    except ImportError:
        missing_packages.append('flask')
    
    if missing_packages:
        package_text = ', '.join(missing_packages)
        if hasattr(sys, "_MEIPASS"):
            message = f"安装包缺少运行组件: {package_text}。请重新安装最新版本。"
            detail = '请重新安装最新版本。'
        else:
            message = (
                f"缺少运行依赖: {package_text}\n"
                "请先在项目目录运行: pip install -r requirements.txt"
            )
            detail = '请先运行 pip install -r requirements.txt。'
        print(message)
        update_startup_progress(100, '运行依赖缺失', detail)
        close_native_splash()
        sys.exit(message)

update_startup_progress(10, '正在准备桌面窗口...', '正在加载 PyWebView 运行组件。')
check_required_dependencies()

# 导入模块````
import webview

APP_BIND_HOST = '0.0.0.0'
APP_HOST = '127.0.0.1'
APP_PORT = None
APP_URL = ''
APP_LAUNCH_URL = ''
DESKTOP_TOKEN_PARAM = 'desktop_token'
DESKTOP_LAUNCH_TOKEN = secrets.token_urlsafe(32)
os.environ['SPECTROMETER_DESKTOP_TOKEN'] = DESKTOP_LAUNCH_TOKEN


def set_app_port(port):
    global APP_PORT, APP_URL, APP_LAUNCH_URL
    APP_PORT = int(port)
    APP_URL = f'http://{APP_HOST}:{APP_PORT}'
    APP_LAUNCH_URL = f'{APP_URL}/?{DESKTOP_TOKEN_PARAM}={DESKTOP_LAUNCH_TOKEN}'


def is_port_available(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        if probe.connect_ex((APP_HOST, port)) == 0:
            return False

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((APP_BIND_HOST, port))
        return True
    except OSError:
        return False


def choose_available_port():
    for _ in range(20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((APP_BIND_HOST, 0))
            candidate = sock.getsockname()[1]
        if is_port_available(candidate):
            return candidate
    raise RuntimeError('无法分配本地随机端口')


set_app_port(choose_available_port())

STARTUP_HTML = """
<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <style>
        :root {
            --rail: #08141f;
            --rail-2: #102637;
            --surface: #f4f7f8;
            --ink: #0e1a2b;
            --muted: #526173;
            --primary: #0f6d7c;
            --primary-strong: #095b68;
            --accent: #b97416;
            --border: #cbd7e0;
        }
        * {
            box-sizing: border-box;
        }
        html, body {
            width: 100%;
            height: 100%;
            margin: 0;
            overflow: hidden;
            background:
                linear-gradient(90deg, rgba(255, 255, 255, 0.032) 1px, transparent 1px),
                linear-gradient(0deg, rgba(255, 255, 255, 0.022) 1px, transparent 1px),
                linear-gradient(135deg, #07131f 0%, #102235 54%, #071018 100%);
            background-size: 56px 56px, 56px 56px, auto;
            font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
            color: #e9f3f4;
        }
        body {
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .startup {
            width: min(560px, calc(100vw - 48px));
            padding: 34px 36px 32px;
            border: 1px solid rgba(203, 215, 224, 0.28);
            border-radius: 12px;
            background:
                linear-gradient(180deg, rgba(255, 255, 255, 0.085), rgba(255, 255, 255, 0.035)),
                rgba(8, 20, 31, 0.74);
            box-shadow: 0 22px 54px rgba(0, 0, 0, 0.32);
        }
        .kicker {
            margin-bottom: 10px;
            color: rgba(156, 219, 224, 0.82);
            font-size: 12px;
            font-weight: 700;
        }
        .title {
            font-size: 25px;
            line-height: 1.28;
            font-weight: 700;
            margin-bottom: 22px;
        }
        .status-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            margin-bottom: 10px;
        }
        .status {
            min-width: 0;
            font-size: 14px;
            color: #dceff1;
        }
        .percent {
            color: #f5c982;
            font-size: 13px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }
        .progress {
            position: relative;
            height: 10px;
            overflow: hidden;
            border-radius: 999px;
            background: rgba(203, 215, 224, 0.18);
            box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.08);
        }
        .bar {
            width: 22%;
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, var(--primary), #45b7bd 72%, #f5c982);
            transition: width 260ms cubic-bezier(0.22, 1, 0.36, 1);
        }
        .progress::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.22), transparent);
            transform: translateX(-100%);
            animation: sweep 1.4s ease-in-out infinite;
        }
        .detail {
            min-height: 22px;
            margin-top: 12px;
            color: rgba(229, 238, 248, 0.68);
            font-size: 13px;
            line-height: 1.5;
        }
        .steps {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 8px;
            margin-top: 22px;
        }
        .step {
            min-height: 34px;
            padding: 8px 9px;
            border: 1px solid rgba(203, 215, 224, 0.16);
            border-radius: 8px;
            color: rgba(229, 238, 248, 0.54);
            font-size: 12px;
            line-height: 1.35;
        }
        .step.active {
            border-color: rgba(15, 109, 124, 0.58);
            background: rgba(15, 109, 124, 0.16);
            color: #e9f3f4;
        }
        .step.done {
            border-color: rgba(12, 123, 87, 0.48);
            color: rgba(229, 238, 248, 0.82);
        }
        @keyframes sweep {
            to { transform: translateX(100%); }
        }
        @media (prefers-reduced-motion: reduce) {
            .bar {
                transition: none;
            }
            .progress::after {
                animation: none;
            }
        }
    </style>
</head>
<body>
    <div class="startup">
        <div class="kicker">SPECTROMETER LAB</div>
        <div class="title">分光计图像识别系统</div>
        <div class="status-row">
            <div class="status" id="startup-status">正在创建启动窗口...</div>
            <div class="percent" id="startup-percent">22%</div>
        </div>
        <div class="progress" aria-label="启动进度">
            <div class="bar" id="startup-bar"></div>
        </div>
        <div class="detail" id="startup-detail">应用窗口即将显示。</div>
        <div class="steps" aria-hidden="true">
            <div class="step done" data-step="20">运行环境</div>
            <div class="step active" data-step="45">识别组件</div>
            <div class="step" data-step="68">本地服务</div>
            <div class="step" data-step="90">登录界面</div>
        </div>
    </div>
    <script>
        const statusEl = document.getElementById('startup-status');
        const percentEl = document.getElementById('startup-percent');
        const detailEl = document.getElementById('startup-detail');
        const barEl = document.getElementById('startup-bar');
        const steps = Array.from(document.querySelectorAll('.step'));

        window.setStartupProgress = function(percent, status, detail) {
            const value = Math.max(0, Math.min(100, Math.round(percent || 0)));
            statusEl.textContent = status || '正在启动...';
            percentEl.textContent = value + '%';
            detailEl.textContent = detail || '';
            barEl.style.width = value + '%';

            steps.forEach((step) => {
                const threshold = Number(step.dataset.step || 0);
                step.classList.toggle('done', value > threshold);
                step.classList.toggle('active', value <= threshold && value > threshold - 25);
            });
        };

        window.setStartupProgress(22, '正在创建启动窗口...', '应用窗口即将显示。');
    </script>
</body>
</html>
"""

def check_image_dependencies():
    """Lightweight dependency scan. Heavy model imports happen on first recognition use."""
    update_startup_progress(34, '正在检查识别组件...', '正在快速确认组件文件。')
    print("\n快速检查图像识别依赖...")

    for package_name in ("cv2", "PIL", "numpy", "ultralytics", "torch"):
        status = "OK" if importlib.util.find_spec(package_name) else "未安装"
        print(f"  {package_name}: {status}")

    print("识别组件快速检查完成，模型将在首次识别时加载\n")
    update_startup_progress(52, '识别组件检查完成', '模型将在首次识别时按需加载。')

def run_flask_server():
    """在后台线程运行 Flask 服务器"""
    try:
        os.chdir(BASE_DIR)
        os.environ['SPECTROMETER_APP_PORT'] = str(APP_PORT)
        print(f"Flask 工作目录: {os.getcwd()}")
        print(f"Flask 监听地址: {APP_URL}")
        update_startup_progress(60, '正在启动本地服务...', '正在加载应用路由与实验模块。')
        from app import app
        update_startup_progress(72, '本地服务已启动', '正在等待登录界面就绪。')
        app.run(host=APP_BIND_HOST, port=APP_PORT, debug=False, threaded=True, use_reloader=False)
    except Exception as e:
        print(f"Flask 服务器错误: {e}")
        import traceback
        traceback.print_exc()

def check_server_ready():
    """检查 Flask 服务器是否就绪"""
    try:
        response = urllib.request.urlopen(APP_LAUNCH_URL, timeout=1)
        return response.status == 200 and bool(response.headers.get('X-Spectrometer-Build'))
    except:
        return False

def wait_for_login_page(timeout_seconds=120):
    """等待 Flask 登录页主体内容可访问。"""
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        try:
            with urllib.request.urlopen(APP_LAUNCH_URL, timeout=1) as response:
                html = response.read(51200).decode('utf-8', errors='ignore')
                if response.status == 200 and response.headers.get('X-Spectrometer-Build') and 'login-container' in html:
                    return True
        except Exception:
            pass
        time.sleep(0.2)

    return False

def show_window_when_ready(window):
    update_startup_progress(78, '正在加载登录界面...', '正在连接本地应用服务。')
    if wait_for_login_page():
        print('[OK] 登录界面已就绪')
        update_startup_progress(92, '登录界面已就绪', '正在打开应用窗口。')
    else:
        print('[WARN] 登录界面检测超时，继续打开窗口')
        update_startup_progress(88, '登录界面检测超时', '将继续打开应用窗口。')

    def on_loaded():
        print('[OK] 页面加载完成')
        update_startup_progress(100, '启动完成', '可以开始使用系统。')
        close_native_splash()

    try:
        window.events.loaded += on_loaded
    except Exception as e:
        print(f'绑定页面加载事件失败: {e}')

    window.load_url(APP_LAUNCH_URL)

def start_server_before_window():
    """Start Flask first, then let the desktop window open the ready login page directly."""
    update_startup_progress(30, '正在准备本地服务...', '正在继续加载识别与实验服务。')

    check_image_dependencies()

    print('正在启动服务器...')
    print(f'本次启动使用端口: {APP_PORT}')

    server_thread = threading.Thread(target=run_flask_server, daemon=True)
    server_thread.start()

    print('等待登录界面就绪...')
    update_startup_progress(78, '正在加载登录界面...', '正在连接本地应用服务。')
    if wait_for_login_page():
        print('[OK] 登录界面已就绪')
        update_startup_progress(92, '登录界面已就绪', '正在打开应用窗口。')
        return True

    print('[WARN] 登录界面检测超时，继续打开窗口')
    update_startup_progress(88, '登录界面检测超时', '将继续打开应用窗口。')
    return False

def run_boot_sequence(window):
    """Run slow startup work after the lightweight WebView loading page appears."""
    update_startup_progress(30, '启动窗口已显示', '正在继续加载识别与实验服务。')
    close_native_splash()

    check_image_dependencies()

    print('正在启动服务器...')
    print(f'本次启动使用端口: {APP_PORT}')

    # 在后台线程启动 Flask 服务器
    server_thread = threading.Thread(target=run_flask_server, daemon=True)
    server_thread.start()

    # 可靠的服务器就绪检测
    print('等待服务器完全就绪...')
    server_ready = False
    for i in range(20):  # 最多等4秒，每0.2秒检测一次
        time.sleep(0.2)
        try:
            response = urllib.request.urlopen(APP_LAUNCH_URL, timeout=0.5)
            if response.status == 200 and response.headers.get('X-Spectrometer-Build'):
                server_ready = True
                update_startup_progress(82, '本地服务响应正常', '正在准备登录界面。')
                break
        except:
            pass

    if server_ready:
        print('[OK] 服务器已就绪')
    else:
        print('[WARN] 服务器检测超时，继续尝试启动...')

    print(f'服务器地址: {APP_URL}')
    print()

    show_window_when_ready(window)

def boot_application(window):
    boot_thread = threading.Thread(target=run_boot_sequence, args=(window,), daemon=True)
    boot_thread.start()

def run_browser_fallback(reason, server_started=False):
    """Start the local server and open the app in the system browser."""
    print(f'启动浏览器兜底模式: {reason}')
    close_native_splash()

    if not server_started:
        check_image_dependencies()

        print('正在启动服务器...')
        print(f'本次启动使用端口: {APP_PORT}')
        server_thread = threading.Thread(target=run_flask_server, daemon=True)
        server_thread.start()

    if wait_for_login_page():
        print(f'[OK] 登录界面已就绪，正在打开默认浏览器: {APP_URL}')
    else:
        print(f'[WARN] 登录界面检测超时，仍将打开默认浏览器: {APP_URL}')

    webbrowser.open(APP_LAUNCH_URL)
    print('服务器将继续运行，按 Ctrl+C 停止...')
    while True:
        time.sleep(1)

def main():
    global _startup_window

    server_started = False

    # 尝试创建 PyWebView 窗口
    try:
        print('正在准备应用服务...')
        start_server_before_window()
        server_started = True

        print('正在准备应用窗口...')
        
        update_startup_progress(94, '正在创建应用窗口...', '登录界面即将显示。')
        window = webview.create_window(
            title='分光计图像识别系统',
            url=APP_LAUNCH_URL,
            width=1400,
            height=900,
            min_size=(1024, 768),
            resizable=True,
            fullscreen=False,
            confirm_close=True,
            background_color='#0a192f',
            easy_drag=True,
            on_top=False
        )
        _startup_window = window

        def on_loaded():
            print('[OK] 页面加载完成')
            update_startup_progress(100, '启动完成', '可以开始使用系统。')
            close_native_splash()

        try:
            window.events.loaded += on_loaded
        except Exception as e:
            print(f'绑定页面加载事件失败: {e}')
            close_native_splash()
        
        # 启动窗口（尝试使用不同引擎）
        print('正在加载页面...')
        try:
            # 尝试使用 edgechromium 引擎
            update_startup_progress(96, '应用窗口已创建', '正在进入桌面应用运行循环。')
            webview.start(gui='edgechromium', debug=False, http_server=False)
        except Exception as e1:
            print(f'Edge 引擎失败: {e1}')
            try:
                # 尝试使用默认引擎
                print('使用默认引擎...')
                webview.start(debug=False, http_server=False)
            except Exception as e2:
                print(f'启动失败: {e2}')
                run_browser_fallback(f'桌面窗口启动失败: {e2}', server_started=server_started)
    except Exception as e:
        print(f'窗口创建失败: {e}')
        run_browser_fallback(f'窗口创建失败: {e}', server_started=server_started)

if __name__ == '__main__':
    main()


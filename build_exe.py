"""
分光计图像识别系统 - onedir + 安装包构建脚本

输出内容：
1. dist/分光计图像识别系统/                 目录版程序，启动更快
2. dist/分光计图像识别系统_Portable.zip     便携压缩包
3. dist/分光计图像识别系统_Setup.exe        安装包，优先用 Inno Setup，缺失时用 NSIS
"""
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


APP_NAME = "分光计图像识别系统"
APP_EXE = f"{APP_NAME}.exe"
PROJECT_DIR = Path(__file__).resolve().parent
BUILD_WORK_DIR = PROJECT_DIR / "build" / "build"
DIST_DIR = PROJECT_DIR / "dist"
DIST_APP_DIR = DIST_DIR / APP_NAME
PORTABLE_ZIP = DIST_DIR / f"{APP_NAME}_Portable.zip"
SETUP_EXE = DIST_DIR / f"{APP_NAME}_Setup.exe"
NSIS_VERSION = "3.12"
NSIS_ZIP = PROJECT_DIR / "build" / f"nsis-{NSIS_VERSION}.zip"
NSIS_DIR = PROJECT_DIR / "build" / f"nsis-{NSIS_VERSION}"


def run(cmd, **kwargs):
    print(" ".join(str(part) for part in cmd))
    subprocess.check_call([str(part) for part in cmd], **kwargs)


def check_pyinstaller():
    try:
        import PyInstaller  # noqa: F401
        print("[OK] PyInstaller 已安装")
    except ImportError:
        print("[INFO] PyInstaller 未安装，正在安装...")
        run([sys.executable, "-m", "pip", "install", "pyinstaller", "--quiet"])


def clean_build():
    for path in (BUILD_WORK_DIR, DIST_DIR):
        if path.exists():
            print(f"清理 {path}...")
            shutil.rmtree(path, ignore_errors=True)

    BUILD_WORK_DIR.mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)


def build_onedir():
    print("\n开始 PyInstaller onedir 打包...")
    run([
        sys.executable,
        "-m",
        "PyInstaller",
        "build.spec",
        "--noconfirm",
        "--clean",
        "--workpath",
        BUILD_WORK_DIR,
        "--distpath",
        DIST_DIR,
    ], cwd=PROJECT_DIR)

    exe_path = DIST_APP_DIR / APP_EXE
    if not exe_path.exists():
        raise FileNotFoundError(f"未找到打包结果: {exe_path}")

    print(f"[OK] 目录版程序已生成: {DIST_APP_DIR}")
    return exe_path


def create_portable_zip():
    if PORTABLE_ZIP.exists():
        PORTABLE_ZIP.unlink()

    print(f"\n创建便携版压缩包: {PORTABLE_ZIP}")
    with zipfile.ZipFile(PORTABLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for file_path in DIST_APP_DIR.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(DIST_DIR)
                zipf.write(file_path, arcname)

    print("[OK] 便携版压缩包创建完成")
    return PORTABLE_ZIP


def find_executable(names):
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def find_nsis_compiler():
    found = find_executable(["makensis.exe", "makensis"])
    if found:
        return found

    candidates = [
        PROJECT_DIR / "build",
        Path(os.environ.get("LOCALAPPDATA", "")),
        Path("C:/Program Files (x86)"),
        Path("C:/Program Files"),
    ]
    for base in candidates:
        if not base or not base.exists():
            continue
        for compiler in base.glob("**/makensis.exe"):
            return compiler
    return None


def find_inno_compiler():
    found = find_executable(["ISCC.exe", "ISCC"])
    if found:
        return found

    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path("C:/Program Files (x86)/Inno Setup 6/ISCC.exe"),
        Path("C:/Program Files/Inno Setup 6/ISCC.exe"),
    ]
    for compiler in candidates:
        if compiler.exists():
            return compiler
    return None


def is_zip_file(path):
    try:
        with path.open("rb") as file:
            return file.read(2) == b"PK"
    except OSError:
        return False


def download_nsis_portable():
    NSIS_DIR.mkdir(parents=True, exist_ok=True)
    NSIS_ZIP.parent.mkdir(parents=True, exist_ok=True)

    urls = [
        f"https://downloads.sourceforge.net/project/nsis/NSIS%203/{NSIS_VERSION}/nsis-{NSIS_VERSION}.zip?download",
        f"https://sourceforge.net/projects/nsis/files/NSIS%203/{NSIS_VERSION}/nsis-{NSIS_VERSION}.zip/download",
    ]

    for url in urls:
        print(f"\n尝试下载 NSIS {NSIS_VERSION}: {url}")
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            NSIS_ZIP.write_bytes(data)
            if not is_zip_file(NSIS_ZIP):
                print("[WARN] 下载结果不是 zip，继续尝试备用地址")
                continue

            if NSIS_DIR.exists():
                shutil.rmtree(NSIS_DIR, ignore_errors=True)
            shutil.unpack_archive(NSIS_ZIP, NSIS_DIR)
            compiler = find_nsis_compiler()
            if compiler:
                print(f"[OK] NSIS 编译器已就绪: {compiler}")
                return compiler
        except Exception as exc:
            print(f"[WARN] NSIS 下载失败: {exc}")

    return None


def build_nsis_installer(compiler):
    script = PROJECT_DIR / "installer.nsi"
    if not script.exists():
        raise FileNotFoundError(f"未找到 NSIS 脚本: {script}")

    print(f"\n开始生成安装包: {SETUP_EXE}")
    run([
        compiler,
        f"/DAPP_NAME={APP_NAME}",
        f"/DAPP_EXE={APP_EXE}",
        f"/DAPP_DIR={DIST_APP_DIR}",
        f"/DOUT_FILE={SETUP_EXE}",
        script,
    ], cwd=PROJECT_DIR)

    if not SETUP_EXE.exists():
        raise FileNotFoundError(f"安装包生成失败: {SETUP_EXE}")

    print(f"[OK] 安装包已生成: {SETUP_EXE}")
    return SETUP_EXE


def build_inno_installer(compiler):
    script = PROJECT_DIR / "installer.iss"
    if not script.exists():
        raise FileNotFoundError(f"未找到 Inno Setup 脚本: {script}")

    print(f"\n开始生成 Inno Setup 安装包: {SETUP_EXE}")
    run([
        compiler,
        f"/DAppName={APP_NAME}",
        f"/DAppExe={APP_EXE}",
        f"/DAppDir={DIST_APP_DIR}",
        f"/DOutputDir={DIST_DIR}",
        f"/DOutputBaseFilename={APP_NAME}_Setup",
        script,
    ], cwd=PROJECT_DIR)

    if not SETUP_EXE.exists():
        raise FileNotFoundError(f"安装包生成失败: {SETUP_EXE}")

    print(f"[OK] 安装包已生成: {SETUP_EXE}")
    return SETUP_EXE


def build_installer():
    inno_compiler = find_inno_compiler()
    if inno_compiler:
        return build_inno_installer(inno_compiler)

    nsis_compiler = find_nsis_compiler()
    if not nsis_compiler:
        nsis_compiler = download_nsis_portable()

    if not nsis_compiler:
        print("\n[WARN] 未找到 NSIS 编译器，已跳过安装包生成。")
        print("      目录版和便携 zip 已可分发；安装 Inno Setup 或 NSIS 后重新运行本脚本即可生成 Setup.exe。")
        return None

    return build_nsis_installer(nsis_compiler)


def build_all():
    print("\n" + "=" * 60)
    print("  分光计图像识别系统 - onedir + 安装包构建")
    print("=" * 60)

    check_pyinstaller()
    clean_build()
    build_onedir()
    create_portable_zip()
    build_installer()

    print("\n" + "=" * 60)
    print("[OK] 打包流程完成")
    print("=" * 60)
    print(f"目录版: {DIST_APP_DIR}")
    print(f"便携版: {PORTABLE_ZIP}")
    if SETUP_EXE.exists():
        print(f"安装包: {SETUP_EXE}")
    else:
        print("安装包: 未生成，缺少 NSIS 编译器")


if __name__ == "__main__":
    os.chdir(PROJECT_DIR)
    try:
        build_all()
        code = 0
    except Exception as exc:
        print(f"\n[FAIL] 打包失败: {exc}")
        code = 1

    print()
    try:
        input("按回车键退出...")
    except EOFError:
        pass
    sys.exit(code)

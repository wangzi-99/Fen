# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller 打包配置文件 - onedir 安装版
用于将分光计图像识别系统打包成目录版可执行程序，再交给安装器封装。
"""

import os
import sys
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)
from PyInstaller.utils.hooks.tcl_tk import tcltk_info

SPEC_DIR = os.path.dirname(os.path.abspath(SPEC))
SPLASH_IMAGE = os.path.join(
    SPEC_DIR,
    'static',
    '分光计模型',
    '实验室分光计实验仪器模型',
    '总装图.png',
)
CONDA_TCL_DLL = os.path.join(sys.prefix, 'Library', 'bin', 'tcl86t.dll')
CONDA_TK_DLL = os.path.join(sys.prefix, 'Library', 'bin', 'tk86t.dll')

# Conda's _tkinter.pyd can load Tcl/Tk correctly, but PyInstaller may fail to
# infer the linked DLL paths. The native Splash target requires these paths.
if os.path.exists(CONDA_TCL_DLL) and os.path.exists(CONDA_TK_DLL):
    _ = tcltk_info.available
    if tcltk_info.tcl_shared_library is None:
        tcltk_info.tcl_shared_library = CONDA_TCL_DLL
    if tcltk_info.tk_shared_library is None:
        tcltk_info.tk_shared_library = CONDA_TK_DLL

block_cipher = None

a = Analysis(
    ['desktop_app.py'],
    pathex=[SPEC_DIR],
    binaries=[],
    datas=[
        ('templates', 'templates'),
        ('static', 'static'),
        ('图像识别', '图像识别'),
        ('自动对焦', '自动对焦'),
        ('问答板块', '问答板块'),
    ],
    hiddenimports=[
        'flask',
        'webview',
        'webview.platforms',
        'webview.platforms.winforms',
        'webview.platforms.edgechromium',
        'torch',
        'torch.fx.experimental.symbolic_shapes',
        'sympy',
        'mpmath',
        'torchvision',
        'ultralytics',
        'ultralytics.nn.tasks',
        'ultralytics.nn.modules',
        'ultralytics.nn.modules.block',
        'ultralytics.nn.modules.conv',
        'ultralytics.nn.modules.head',
        'ultralytics.models',
        'ultralytics.models.yolo',
        'ultralytics.models.yolo.detect',
        'cv2',
        'numpy',
        'PIL',
        'PIL._tkinter_finder',
        'serial',
        'serial.tools.list_ports',
        '图像识别.image_recognition',
        '自动对焦.cross_detector',
        '问答板块.qianfan_model',
        '问答板块.knowledge_base',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['pyinstaller_runtime_hook.py'],
    excludes=[
        'scipy',
        'pandas',
        'PyQt5',
        'PySide6',
        'PySide2',
        'notebook',
        'IPython',
        'sklearn',
        'scikit-image',
        'polars',
        '_polars_runtime_32',
        '_polars_runtime_64',
    ],
    win_no_prefer_redirects=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

splash = Splash(
    SPLASH_IMAGE,
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(54, 352),
    text_size=18,
    text_font='Microsoft YaHei UI',
    text_color='#0e1a2b',
    text_default='正在启动分光计图像识别系统...',
    minify_script=True,
    always_on_top=True,
)

exe = EXE(
    pyz,
    a.scripts,
    splash,
    [],
    name='分光计图像识别系统',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    exclude_binaries=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
    version=VSVersionInfo(
        ffi=FixedFileInfo(
            filevers=(1, 0, 0, 0),
            prodvers=(1, 0, 0, 0),
            mask=0x3F,
            flags=0x0,
            OS=0x40004,
            fileType=0x1,
            subtype=0x0,
            date=(0, 0),
        ),
        kids=[
            StringFileInfo([
                StringTable(
                    '080404b0',
                    [
                        StringStruct('CompanyName', 'Spectrometer Lab'),
                        StringStruct('FileDescription', '分光计图像识别与控制实验系统'),
                        StringStruct('FileVersion', '1.0.0.0'),
                        StringStruct('InternalName', 'SpectrometerSystem'),
                        StringStruct('OriginalFilename', '分光计图像识别系统.exe'),
                        StringStruct('ProductName', '分光计图像识别系统'),
                        StringStruct('ProductVersion', '1.0.0.0'),
                        StringStruct('LegalCopyright', 'Copyright (C) 2024'),
                    ],
                )
            ]),
            VarFileInfo([VarStruct('Translation', [2052, 1200])]),
        ],
    ),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    splash.binaries,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='分光计图像识别系统',
)

# 分光计图像识别系统

已按核心模块整理：

- `app.py`：Flask 主服务
- `desktop_app.py`：桌面启动器
- `图像识别/`：表盘读数识别
- `自动对焦/`：叉丝检测与对焦
- `问答板块/`：本地知识库和大模型问答
- `templates/`、`static/`：页面与前端资源
- `build.spec`、`build_exe.py`、`installer.*`：打包脚本
- `train_*.py`、`evaluate_dial_reading.py`：训练和评测脚本

保留的必要资源：

- `图像识别/best.pt`
- `图像识别/best_dial_digits.pt`
- `图像识别/yolov8n.pt`
- `自动对焦/best.pt`
- `数据集/表盘数据/dial_reading_ground_truth.json`
- `static/分光计模型/实验室分光计实验仪器模型/总装图.png`

其余训练集、缓存、构建产物和本地数据存储已排除。

import argparse
import random
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "数据集" / "表盘数据"
SOURCE_SETS = {
    "camera": [
        (DATA_ROOT / "jpg", DATA_ROOT / "2222222"),
    ],
    "all": [
        (DATA_ROOT / "新建文件夹(1)", DATA_ROOT / "11111111"),
        (DATA_ROOT / "jpg", DATA_ROOT / "2222222"),
    ],
}
DATASET_DIR = DATA_ROOT / "yolo_digits_dataset"
MODEL_DIR = ROOT / "图像识别"
BASE_WEIGHTS = MODEL_DIR / "best.pt"
FALLBACK_WEIGHTS = MODEL_DIR / "yolov8n.pt"
OUTPUT_WEIGHTS = MODEL_DIR / "best_dial_digits.pt"
CLASS_NAMES = [str(i) for i in range(10)]


def reset_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def collect_samples(source="camera"):
    samples = []
    missing_labels = []
    source_sets = SOURCE_SETS.get(source)
    if source_sets is None:
        raise ValueError(f"未知数据源 {source}，可选: {', '.join(SOURCE_SETS)}")

    for image_dir, label_dir in source_sets:
        if not image_dir.exists() or not label_dir.exists():
            continue
        for image_path in sorted(image_dir.glob("*.jpg")):
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                samples.append((image_path, label_path))
            else:
                missing_labels.append(image_path)
    if not samples:
        raise RuntimeError("没有找到可训练的表盘图片和 YOLO 标签")
    return samples, missing_labels


def validate_label(label_path):
    valid_lines = []
    for line_no, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw_line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no} 不是 YOLO 5列格式")
        cls = int(float(parts[0]))
        if cls < 0 or cls >= len(CLASS_NAMES):
            raise ValueError(f"{label_path}:{line_no} 类别 {cls} 超出 0-9")
        coords = [float(v) for v in parts[1:]]
        if any(v < 0 or v > 1 for v in coords):
            raise ValueError(f"{label_path}:{line_no} 坐标不在 0-1 范围")
        valid_lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in coords))
    return "\n".join(valid_lines) + ("\n" if valid_lines else "")


def prepare_dataset(val_ratio=0.2, seed=20260611, source="camera"):
    samples, missing_labels = collect_samples(source=source)
    random.Random(seed).shuffle(samples)

    val_count = max(1, int(round(len(samples) * val_ratio)))
    val_samples = set(path for path, _ in samples[:val_count])

    for split in ("train", "val"):
        reset_dir(DATASET_DIR / "images" / split)
        reset_dir(DATASET_DIR / "labels" / split)

    for image_path, label_path in samples:
        split = "val" if image_path in val_samples else "train"
        shutil.copy2(image_path, DATASET_DIR / "images" / split / image_path.name)
        cleaned_label = validate_label(label_path)
        (DATASET_DIR / "labels" / split / f"{image_path.stem}.txt").write_text(
            cleaned_label,
            encoding="utf-8",
        )

    yaml_path = DATASET_DIR / "dial_digits.yaml"
    names = "\n".join(f"  {idx}: '{name}'" for idx, name in enumerate(CLASS_NAMES))
    yaml_path.write_text(
        "\n".join([
            f"path: {DATASET_DIR.as_posix()}",
            "train: images/train",
            "val: images/val",
            f"nc: {len(CLASS_NAMES)}",
            "names:",
            names,
            "",
        ]),
        encoding="utf-8",
    )

    return {
        "yaml": yaml_path,
        "total": len(samples),
        "train": len(samples) - val_count,
        "val": val_count,
        "missing_labels": missing_labels,
    }


def train_model(args):
    from ultralytics import YOLO

    prepared = prepare_dataset(val_ratio=args.val_ratio, seed=args.seed, source=args.source)
    if args.weights:
        weights = Path(args.weights)
        if not weights.is_absolute():
            weights = ROOT / weights
    elif args.base == "nano":
        weights = FALLBACK_WEIGHTS
    else:
        weights = BASE_WEIGHTS if BASE_WEIGHTS.exists() else FALLBACK_WEIGHTS

    if not weights.exists():
        raise FileNotFoundError("没有找到可用于微调的 YOLO 权重")

    print(f"[数据集] source={args.source} 总数={prepared['total']} train={prepared['train']} val={prepared['val']}")
    if prepared["missing_labels"]:
        print(f"[数据集] 有 {len(prepared['missing_labels'])} 张图片没有标签，已跳过")
    print(f"[模型] 从 {weights} 开始微调")

    model = YOLO(str(weights))
    if args.source == "camera":
        augment = {
            "mosaic": 0.0,
            "erasing": 0.0,
            "degrees": 0.8,
            "translate": 0.025,
            "scale": 0.12,
            "shear": 0.2,
            "perspective": 0.0002,
            "hsv_h": 0.01,
            "hsv_s": 0.35,
            "hsv_v": 0.25,
            "close_mosaic": 0,
        }
    else:
        augment = {
            "mosaic": 1.0,
            "erasing": 0.4,
            "degrees": 1.5,
            "translate": 0.04,
            "scale": 0.25,
            "shear": 0.5,
            "perspective": 0.0008,
            "hsv_h": 0.015,
            "hsv_s": 0.5,
            "hsv_v": 0.35,
            "close_mosaic": max(0, min(10, args.epochs // 3)),
        }

    results = model.train(
        data=str(prepared["yaml"]),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs" / "dial_digits"),
        name=args.name,
        exist_ok=True,
        patience=max(8, args.epochs // 3),
        close_mosaic=augment["close_mosaic"],
        hsv_h=augment["hsv_h"],
        hsv_s=augment["hsv_s"],
        hsv_v=augment["hsv_v"],
        degrees=augment["degrees"],
        translate=augment["translate"],
        scale=augment["scale"],
        shear=augment["shear"],
        perspective=augment["perspective"],
        fliplr=0.0,
        flipud=0.0,
        mosaic=augment["mosaic"],
        erasing=augment["erasing"],
        cache=False,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    trained_best = save_dir / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"训练完成但未找到最佳权重: {trained_best}")

    shutil.copy2(trained_best, OUTPUT_WEIGHTS)
    print(f"[完成] 最佳权重已保存到 {OUTPUT_WEIGHTS}")
    print(f"[完成] 训练目录: {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="训练 JJY1 分光计表盘数字检测模型")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--source", choices=sorted(SOURCE_SETS.keys()), default="camera")
    parser.add_argument("--base", choices=("current", "nano"), default="current")
    parser.add_argument("--weights", default="")
    parser.add_argument("--seed", type=int, default=20260611)
    parser.add_argument("--name", default="train")
    args = parser.parse_args()
    train_model(args)


if __name__ == "__main__":
    main()

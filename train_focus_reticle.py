import argparse
import random
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT / "数据集" / "十字叉丝"
DATASET_DIR = SOURCE_ROOT / "yolo_focus_dataset"
MODEL_DIR = ROOT / "自动对焦"
BASE_WEIGHTS = ROOT / "图像识别" / "yolov8n.pt"
OUTPUT_WEIGHTS = MODEL_DIR / "best.pt"

CLASS_NAMES = {
    0: "black_reticle_horizontal",
    1: "black_reticle_vertical",
    2: "unused",
    3: "green_cross_horizontal",
    4: "green_cross_vertical",
}

LABELED_SOURCES = [
    (SOURCE_ROOT / "test" / "清晰", SOURCE_ROOT / "3"),
    (SOURCE_ROOT / "test" / "十字叉丝", SOURCE_ROOT / "4"),
]
BLURRY_DIR = SOURCE_ROOT / "test" / "模糊"


def reset_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def read_label_lines(label_path):
    lines = []
    for line_no, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw_line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no} is not YOLO 5-column format")
        raw_cls = int(float(parts[0]))
        x, y, w, h = [float(value) for value in parts[1:]]
        if any(value < 0 or value > 1 for value in (x, y, w, h)):
            raise ValueError(f"{label_path}:{line_no} has normalized values outside 0..1")

        if raw_cls in (0, 1):
            cls = raw_cls
        else:
            cls = 3 if w >= h else 4
        lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def collect_labeled_samples():
    samples = []
    missing = []
    for image_dir, label_dir in LABELED_SOURCES:
        if not image_dir.exists() or not label_dir.exists():
            continue
        for image_path in sorted(image_dir.glob("*.jpg")):
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                samples.append((image_path, label_path))
            else:
                missing.append(image_path)
    if not samples:
        raise RuntimeError("No labeled focus-reticle samples were found")
    return samples, missing


def collect_blurry_samples():
    if not BLURRY_DIR.exists():
        return []
    return sorted(BLURRY_DIR.glob("*.jpg"))


def write_dataset_yaml():
    names = "\n".join(f"  {idx}: {name}" for idx, name in CLASS_NAMES.items())
    yaml_path = DATASET_DIR / "focus_reticle.yaml"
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
    return yaml_path


def prepare_dataset(val_ratio=0.2, seed=20260613):
    samples, missing = collect_labeled_samples()
    rng = random.Random(seed)
    rng.shuffle(samples)

    val_count = max(1, int(round(len(samples) * val_ratio)))
    val_images = {image_path for image_path, _ in samples[:val_count]}

    for split in ("train", "val"):
        reset_dir(DATASET_DIR / "images" / split)
        reset_dir(DATASET_DIR / "labels" / split)

    split_counts = {"train": 0, "val": 0}
    label_counts = {class_id: 0 for class_id in CLASS_NAMES}
    for image_path, label_path in samples:
        split = "val" if image_path in val_images else "train"
        shutil.copy2(image_path, DATASET_DIR / "images" / split / image_path.name)
        label_text = read_label_lines(label_path)
        for line in label_text.splitlines():
            if line.strip():
                label_counts[int(line.split()[0])] += 1
        (DATASET_DIR / "labels" / split / f"{image_path.stem}.txt").write_text(
            label_text,
            encoding="utf-8",
        )
        split_counts[split] += 1

    blurry_samples = collect_blurry_samples()
    eval_list = DATASET_DIR / "blurry_eval.txt"
    eval_list.write_text(
        "\n".join(path.as_posix() for path in blurry_samples) + ("\n" if blurry_samples else ""),
        encoding="utf-8",
    )

    return {
        "yaml": write_dataset_yaml(),
        "total": len(samples),
        "train": split_counts["train"],
        "val": split_counts["val"],
        "missing": missing,
        "label_counts": label_counts,
        "blurry_eval": len(blurry_samples),
    }


def train_model(args):
    from ultralytics import YOLO

    prepared = prepare_dataset(
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    weights = Path(args.weights) if args.weights else BASE_WEIGHTS
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.exists():
        raise FileNotFoundError(f"Base weights not found: {weights}")

    print(f"[dataset] total={prepared['total']} train={prepared['train']} val={prepared['val']}")
    print(f"[dataset] label_counts={prepared['label_counts']} blurry_eval={prepared['blurry_eval']}")
    if prepared["missing"]:
        print(f"[dataset] skipped {len(prepared['missing'])} images without labels")
    print(f"[model] fine-tuning from {weights}")

    model = YOLO(str(weights))
    results = model.train(
        data=str(prepared["yaml"]),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs" / "focus_reticle"),
        name=args.name,
        exist_ok=True,
        patience=max(12, args.epochs // 3),
        close_mosaic=0,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.45,
        degrees=0.4,
        translate=0.025,
        scale=0.16,
        shear=0.2,
        perspective=0.0002,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        erasing=0.0,
        cache=False,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    trained_best = save_dir / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Training completed but best weights were not found: {trained_best}")

    OUTPUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_best, OUTPUT_WEIGHTS)
    print(f"[done] best weights copied to {OUTPUT_WEIGHTS}")
    print(f"[done] training directory: {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train the eyepiece focus reticle detector")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--weights", default="")
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--name", default="focus_reticle_train")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    if args.prepare_only:
        prepared = prepare_dataset(
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        print(prepared)
        return

    train_model(args)


if __name__ == "__main__":
    main()

import argparse
import contextlib
import io
import json
import re
import statistics
from pathlib import Path


READING_PATTERN = re.compile(r"^\s*(\d{1,3})\s*[°º]\s*(?:(\d{1,2})\s*(?:[′'’‘`]|分)?)?\s*$")
FULL_CIRCLE_MINUTES = 360 * 60


def parse_reading(value):
    match = READING_PATTERN.match(str(value or ""))
    if not match:
        raise ValueError(f"无法解析读数: {value!r}")
    degrees = int(match.group(1)) % 360
    minutes = int(match.group(2) or 0)
    if minutes >= 60:
        raise ValueError(f"分值超出范围: {value!r}")
    return degrees * 60 + minutes


def format_reading(total_minutes):
    normalized = int(total_minutes) % FULL_CIRCLE_MINUTES
    return f"{normalized // 60}°{normalized % 60:02d}′"


def circular_error(predicted, expected):
    delta = abs(int(predicted) - int(expected)) % FULL_CIRCLE_MINUTES
    return min(delta, FULL_CIRCLE_MINUTES - delta)


def resolve_image_path(data_root, image_name):
    image_path = data_root / str(image_name)
    if image_path.is_file():
        return image_path

    image_text = str(image_name).replace("\\", "/")
    known_dir = "表盘"
    if image_text.startswith(known_dir) and not image_text.startswith(known_dir + "/"):
        fallback = data_root / known_dir / image_text[len(known_dir):].lstrip("/\\")
        if fallback.is_file():
            return fallback

    fallback = data_root / known_dir / Path(image_text).name
    if fallback.is_file():
        return fallback
    return image_path


def run_evaluation(records, data_root, timeout):
    from 图像识别.image_recognition import recognize_image_with_timeout

    output_records = []
    for index, record in enumerate(records, start=1):
        image_path = resolve_image_path(data_root, record["image"])
        expected = parse_reading(record["answer"])
        result = {
            "image": str(record["image"]),
            "camera": str(record.get("camera") or "default"),
            "split": str(record.get("split") or ""),
            "answer": format_reading(expected),
            "success": False,
        }

        if not image_path.is_file():
            result["message"] = f"图片不存在: {image_path}"
            output_records.append(result)
            continue

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                recognition = recognize_image_with_timeout(
                    image_path.read_bytes(),
                    recognition_type=result["camera"],
                    timeout=timeout,
                )
            result["success"] = bool(recognition.get("success"))
            result["message"] = recognition.get("message", "")
            result["predicted"] = recognition.get("final_reading")
            result["confidence"] = recognition.get("confidence")
            result["calculation_details"] = recognition.get("calculation_details", {})
            if result["predicted"]:
                predicted = parse_reading(result["predicted"])
                result["error_minutes"] = circular_error(predicted, expected)
                result["exact_match"] = predicted == expected
        except Exception as exc:
            result["message"] = f"{type(exc).__name__}: {exc}"

        output_records.append(result)
        predicted_text = result.get("predicted") or "-"
        error_text = result.get("error_minutes", "-")
        print(f"[{index:02d}/{len(records):02d}] {Path(result['image']).name}: {predicted_text} / {result['answer']} / {error_text}′")

    return output_records


def build_summary(results):
    successful = [item for item in results if item.get("predicted")]
    errors = [int(item["error_minutes"]) for item in successful if "error_minutes" in item]
    exact = sum(1 for item in successful if item.get("exact_match"))
    within_one = sum(1 for error in errors if error <= 1)
    within_two = sum(1 for error in errors if error <= 2)
    return {
        "total": len(results),
        "successful": len(successful),
        "failed": len(results) - len(successful),
        "exact_match": exact,
        "exact_rate": exact / len(results) if results else 0.0,
        "within_1_minute": within_one,
        "within_1_minute_rate": within_one / len(results) if results else 0.0,
        "within_2_minutes": within_two,
        "within_2_minutes_rate": within_two / len(results) if results else 0.0,
        "mean_absolute_error_minutes": statistics.mean(errors) if errors else None,
        "median_absolute_error_minutes": statistics.median(errors) if errors else None,
        "max_absolute_error_minutes": max(errors) if errors else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate dial reading against dial_reading_ground_truth.json")
    parser.add_argument(
        "--ground-truth",
        default="数据集/表盘数据/dial_reading_ground_truth.json",
        help="ground truth JSON path",
    )
    parser.add_argument(
        "--data-root",
        default="数据集/表盘数据",
        help="root directory used to resolve image paths",
    )
    parser.add_argument("--camera", default="", help="only evaluate one camera profile")
    parser.add_argument("--split", default="", help="only evaluate one split")
    parser.add_argument("--limit", type=int, default=0, help="only evaluate the first N records")
    parser.add_argument("--timeout", type=int, default=60, help="per-image recognition timeout in seconds")
    parser.add_argument(
        "--output",
        default="runs/dial_reading_eval.json",
        help="output JSON path",
    )
    args = parser.parse_args()

    ground_truth_path = Path(args.ground_truth)
    data_root = Path(args.data_root)
    records = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("ground truth must be a JSON array")

    selected = [
        record for record in records
        if (not args.camera or record.get("camera") == args.camera)
        and (not args.split or record.get("split") == args.split)
    ]
    if args.limit > 0:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError("没有符合条件的验证样本")

    print(f"Evaluating {len(selected)} samples...")
    results = run_evaluation(selected, data_root, args.timeout)
    payload = {
        "ground_truth": str(ground_truth_path),
        "data_root": str(data_root),
        "camera": args.camera,
        "split": args.split,
        "summary": build_summary(results),
        "results": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()

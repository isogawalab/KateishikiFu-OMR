#!/usr/bin/env python3
"""Evaluate Ultralytics prediction JSON files against YOLO labels."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)


def load_data_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    root = Path(data.get("path", path.parent)).expanduser()
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    data["_root"] = root
    return data


def names_from_data(data: dict) -> dict[int, str]:
    names = data["names"]
    if isinstance(names, list):
        return {i: str(name) for i, name in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def resolve_split_dir(data: dict, key: str, kind: str) -> Path:
    split = data[key]
    if isinstance(split, list):
        split = split[0]
    split_path = Path(split)
    if not split_path.is_absolute():
        split_path = data["_root"] / split_path
    parts = list(split_path.parts)
    if kind == "labels":
        parts = ["labels" if part == "images" else part for part in parts]
        split_path = Path(*parts)
    return split_path


def xywhn_to_xyxy(values: list[float], width: int, height: int) -> list[float]:
    x, y, w, h = values
    return [
        (x - w / 2) * width,
        (y - h / 2) * height,
        (x + w / 2) * width,
        (y + h / 2) * height,
    ]


def xywh_to_xyxy(values: list[float]) -> list[float]:
    x, y, w, h = values
    return [x, y, x + w, y + h]


def box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=float)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    iw = np.maximum(ix2 - ix1, 0.0)
    ih = np.maximum(iy2 - iy1, 0.0)
    inter = iw * ih
    area1 = max((box[2] - box[0]) * (box[3] - box[1]), 0.0)
    area2 = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 0.0)
    union = area1 + area2 - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    if recall.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(trapezoid(np.interp(x, mrec, mpre), x))


def image_size(image_dir: Path, image_id: str) -> tuple[int, int]:
    matches = sorted(image_dir.glob(f"{image_id}.*"))
    if not matches:
        raise FileNotFoundError(f"image not found for image_id={image_id} in {image_dir}")
    with Image.open(matches[0]) as im:
        return im.size


def load_ground_truths(label_dir: Path, image_dir: Path, class_names: dict[int, str]) -> dict[str, list[dict]]:
    gt_by_image: dict[str, list[dict]] = {}
    for label_path in sorted(label_dir.glob("*.txt")):
        image_id = label_path.stem
        width, height = image_size(image_dir, image_id)
        items = []
        with label_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                cls = int(float(parts[0]))
                if cls not in class_names:
                    continue
                items.append({"class_id": cls, "bbox": xywhn_to_xyxy([float(v) for v in parts[1:5]], width, height)})
        gt_by_image[image_id] = items
    return gt_by_image


def load_predictions(path: Path, class_offset: int, valid_classes: set[int]) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    preds = []
    for item in raw:
        cls = int(item["category_id"]) + class_offset
        if cls not in valid_classes:
            continue
        preds.append(
            {
                "image_id": str(item["image_id"]),
                "class_id": cls,
                "bbox": xywh_to_xyxy([float(v) for v in item["bbox"]]),
                "score": float(item.get("score", 1.0)),
            }
        )
    return preds


def evaluate_at_iou(preds: list[dict], gt_by_image: dict[str, list[dict]], class_id: int, iou_thr: float) -> dict:
    gt_for_class: dict[str, np.ndarray] = {}
    total_gt = 0
    for image_id, items in gt_by_image.items():
        boxes = [item["bbox"] for item in items if item["class_id"] == class_id]
        total_gt += len(boxes)
        gt_for_class[image_id] = np.array(boxes, dtype=float)

    class_preds = sorted((p for p in preds if p["class_id"] == class_id), key=lambda x: x["score"], reverse=True)
    matched = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in gt_for_class.items()}
    tp = np.zeros(len(class_preds), dtype=float)
    fp = np.zeros(len(class_preds), dtype=float)

    for i, pred in enumerate(class_preds):
        boxes = gt_for_class.get(pred["image_id"], np.zeros((0, 4), dtype=float))
        if len(boxes) == 0:
            fp[i] = 1
            continue
        ious = box_iou_one_to_many(np.array(pred["bbox"], dtype=float), boxes)
        best = int(np.argmax(ious))
        if ious[best] >= iou_thr and not matched[pred["image_id"]][best]:
            tp[i] = 1
            matched[pred["image_id"]][best] = True
        else:
            fp[i] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall_curve = tp_cum / total_gt if total_gt else np.zeros_like(tp_cum)
    precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-16)
    ap = compute_ap(recall_curve, precision_curve) if total_gt else None
    tp_total = int(tp.sum())
    fp_total = int(fp.sum())
    fn_total = int(total_gt - tp_total)
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    recall = tp_total / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "ap": ap,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "num_predictions": len(class_preds),
        "num_ground_truths": total_gt,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate(preds: list[dict], gt_by_image: dict[str, list[dict]], class_names: dict[int, str]) -> dict:
    per_class = {}
    class_metrics = []
    micro_counts = defaultdict(int)

    for class_id, name in class_names.items():
        by_iou = {float(t): evaluate_at_iou(preds, gt_by_image, class_id, float(t)) for t in IOU_THRESHOLDS}
        iou50 = by_iou[0.5]
        aps = [m["ap"] for m in by_iou.values() if m["ap"] is not None]
        metric = {
            "class_id": class_id,
            "class_name": name,
            "precision": iou50["precision"],
            "recall": iou50["recall"],
            "f1": iou50["f1"],
            "map50": iou50["ap"],
            "map50_95": float(np.mean(aps)) if aps else None,
            "tp": iou50["tp"],
            "fp": iou50["fp"],
            "fn": iou50["fn"],
            "num_predictions": iou50["num_predictions"],
            "num_ground_truths": iou50["num_ground_truths"],
        }
        per_class[str(class_id)] = metric
        if metric["num_ground_truths"] > 0:
            class_metrics.append(metric)
        for key in ("tp", "fp", "fn", "num_predictions", "num_ground_truths"):
            micro_counts[key] += metric[key]

    macro = {
        "precision": float(np.mean([m["precision"] for m in class_metrics])) if class_metrics else 0.0,
        "recall": float(np.mean([m["recall"] for m in class_metrics])) if class_metrics else 0.0,
        "f1": float(np.mean([m["f1"] for m in class_metrics])) if class_metrics else 0.0,
        "map50": float(np.mean([m["map50"] for m in class_metrics if m["map50"] is not None])) if class_metrics else 0.0,
        "map50_95": float(np.mean([m["map50_95"] for m in class_metrics if m["map50_95"] is not None])) if class_metrics else 0.0,
        "classes_with_ground_truth": len(class_metrics),
    }
    tp, fp, fn = micro_counts["tp"], micro_counts["fp"], micro_counts["fn"]
    micro_precision = tp / (tp + fp) if (tp + fp) else 0.0
    micro_recall = tp / (tp + fn) if (tp + fn) else 0.0
    macro.update(
        {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "num_predictions": micro_counts["num_predictions"],
            "num_ground_truths": micro_counts["num_ground_truths"],
            "micro_precision": micro_precision,
            "micro_recall": micro_recall,
            "micro_f1": 2 * micro_precision * micro_recall / (micro_precision + micro_recall)
            if (micro_precision + micro_recall)
            else 0.0,
        }
    )
    return {"all": macro, "per_class": per_class}


def discover_prediction_jsons(result_root: Path) -> list[Path]:
    return sorted(
        result_root.glob("conf_*/**/predictions.json"),
        key=lambda p: (float(p.parts[p.parts.index(result_root.name) + 1].replace("conf_", "")), len(p.parts), str(p)),
    )


def confidence_from_path(path: Path) -> float | None:
    for part in path.parts:
        if part.startswith("conf_"):
            try:
                return float(part.replace("conf_", ""))
            except ValueError:
                return None
    return None


def choose_class_offset(pred_path: Path, gt_by_image: dict[str, list[dict]], class_names: dict[int, str]) -> int:
    candidates = [0, -1]
    scored = []
    valid_classes = set(class_names)
    for offset in candidates:
        preds = load_predictions(pred_path, offset, valid_classes)
        metrics = evaluate(preds, gt_by_image, class_names)
        scored.append((metrics["all"]["map50"], offset))
    return max(scored)[1]


def build_summary_table(thresholds: dict[str, dict]) -> tuple[list[dict], str]:
    rows = []
    for conf, metrics in thresholds.items():
        all_metrics = metrics["all"]
        rows.append(
            {
                "conf": conf,
                "precision": all_metrics["precision"],
                "recall": all_metrics["recall"],
                "f1": all_metrics["f1"],
                "map50": all_metrics["map50"],
                "map50_95": all_metrics["map50_95"],
            }
        )

    text_lines = ["conf  P       R       F1      mAP50   mAP50-95"]
    for row in rows:
        text_lines.append(
            f"{row['conf']:<5} "
            f"{row['precision']:.4f}  "
            f"{row['recall']:.4f}  "
            f"{row['f1']:.4f}  "
            f"{row['map50']:.4f}  "
            f"{row['map50_95']:.4f}"
        )
    return rows, "\n".join(text_lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--result-root", type=Path, default=Path("yolo_all_score/result"))
    parser.add_argument("--output", type=Path, default=Path("yolo_all_score/result/metrics_by_conf.json"))
    parser.add_argument(
        "--class-offset",
        type=int,
        choices=[-1, 0],
        default=None,
        help="Offset added to prediction category_id. Default: auto-detect per JSON.",
    )
    args = parser.parse_args()

    data = load_data_yaml(args.data)
    class_names = names_from_data(data)
    image_dir = resolve_split_dir(data, args.split, "images")
    label_dir = resolve_split_dir(data, args.split, "labels")
    gt_by_image = load_ground_truths(label_dir, image_dir, class_names)

    pred_paths = discover_prediction_jsons(args.result_root)
    if not pred_paths:
        raise FileNotFoundError(f"no predictions.json files found below {args.result_root}")

    output = {
        "data_yaml": str(args.data),
        "split": args.split,
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "class_offset_applied_to_category_id": args.class_offset if args.class_offset is not None else "auto_per_json",
        "iou_for_precision_recall_f1": 0.5,
        "map_iou_thresholds": [float(x) for x in IOU_THRESHOLDS],
        "thresholds": {},
    }

    valid_classes = set(class_names)
    for pred_path in pred_paths:
        class_offset = (
            args.class_offset
            if args.class_offset is not None
            else choose_class_offset(pred_path, gt_by_image, class_names)
        )
        preds = load_predictions(pred_path, class_offset, valid_classes)
        metrics = evaluate(preds, gt_by_image, class_names)
        conf = confidence_from_path(pred_path)
        key = f"{conf:g}" if conf is not None else str(pred_path.parent)
        metrics["prediction_json"] = str(pred_path)
        metrics["class_offset_applied_to_category_id"] = class_offset
        output["thresholds"][key] = metrics

    thresholds = output.pop("thresholds")
    output["summary_table"], output["summary_table_text"] = build_summary_table(thresholds)
    output["thresholds"] = thresholds

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()

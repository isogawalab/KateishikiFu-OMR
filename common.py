"""提案手法で共用する入出力・評価処理。元の評価定義を保持する。"""
from __future__ import annotations
import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
import yaml
from PIL import Image
EVAL_SCRIPT = Path(__file__).resolve().parent / "bbox_evaluator.py"



def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def levenshtein_distance(predicted: list[str], reference: list[str]) -> int:
    previous = list(range(len(reference) + 1))
    for pred_index, pred_symbol in enumerate(predicted, start=1):
        current = [pred_index]
        for ref_index, ref_symbol in enumerate(reference, start=1):
            insert_cost = current[ref_index - 1] + 1
            delete_cost = previous[ref_index] + 1
            replace_cost = previous[ref_index - 1] + (pred_symbol != ref_symbol)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def assign_cell_id(x_center: float, y_center: float, rows: int = 4, columns: int = 4) -> int:
    column = min(columns - 1, max(0, int(x_center * columns)))
    row = min(rows - 1, max(0, int(y_center * rows)))
    return (columns - 1 - column) * rows + row + 1


def load_external_prediction_sequences(
    eval_mod,
    prediction_path: Path,
    data_yaml: Path,
    class_names: dict[int, str],
) -> dict[str, list[str]]:
    data = eval_mod.load_data_yaml(data_yaml)
    image_dir = eval_mod.resolve_split_dir(data, "test", "images")
    label_dir = eval_mod.resolve_split_dir(data, "test", "labels")
    gt_by_image = eval_mod.load_ground_truths(label_dir, image_dir, class_names)
    class_offset = eval_mod.choose_class_offset(prediction_path, gt_by_image, class_names)
    predictions = eval_mod.load_predictions(prediction_path, class_offset, set(class_names))
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    image_sizes: dict[str, tuple[int, int]] = {}
    for path in image_dir.iterdir():
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                image_sizes[path.stem] = image.size
        except OSError:
            continue
    for pred in predictions:
        x1, y1, x2, y2 = [float(value) for value in pred["bbox"]]
        width, height = image_sizes.get(str(pred["image_id"]), (1, 1))
        x_center = ((x1 + x2) / 2) / width
        y_center = ((y1 + y2) / 2) / height
        by_image[str(pred["image_id"])].append(
            {
                "symbol": class_names.get(int(pred["class_id"]), str(pred["class_id"])),
                "cell_id": assign_cell_id(x_center, y_center),
                "x_center": x_center,
                "y_center": y_center,
            }
        )
    output = {}
    for image_id, items in by_image.items():
        ordered = sorted(items, key=lambda item: (item["cell_id"], item["y_center"], -item["x_center"]))
        output[image_id] = [str(item["symbol"]) for item in ordered]
    return output


def load_eval_module():
    spec = importlib.util.spec_from_file_location("evaluate_prediction_jsons", EVAL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load evaluator: {EVAL_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module.np, "trapz") and hasattr(module.np, "trapezoid"):
        module.np.trapz = module.np.trapezoid
    return module


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def class_names(data_yaml: Path) -> dict[int, str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names)}


def evaluate_predictions(eval_mod, data_yaml: Path, predictions_path: Path) -> dict[str, Any]:
    data = eval_mod.load_data_yaml(data_yaml)
    names = eval_mod.names_from_data(data)
    image_dir = eval_mod.resolve_split_dir(data, "test", "images")
    label_dir = eval_mod.resolve_split_dir(data, "test", "labels")
    gt_by_image = eval_mod.load_ground_truths(label_dir, image_dir, names)
    valid_classes = set(names)
    class_offset = eval_mod.choose_class_offset(predictions_path, gt_by_image, names)
    preds = eval_mod.load_predictions(predictions_path, class_offset, valid_classes)
    metrics = eval_mod.evaluate(preds, gt_by_image, names)["all"]
    metrics["class_offset_applied_to_category_id"] = class_offset
    return metrics


def mean_ser(
    eval_mod,
    sequences: list[dict[str, Any]],
    prediction_path: Path,
    data_yaml: Path,
    names: dict[int, str],
) -> dict[str, Any]:
    predicted = load_external_prediction_sequences(eval_mod, prediction_path, data_yaml, names)
    ratios = []
    edit_distance_total = 0
    reference_length_total = 0
    hypothesis_length_total = 0
    for row in sequences:
        image_id = str(row["image_id"])
        reference = [str(symbol) for symbol in row.get("ground_truth", [])]
        hypothesis = predicted.get(image_id, [])
        edit_distance = levenshtein_distance(hypothesis, reference)
        reference_length = len(reference)
        ratios.append(edit_distance / reference_length if reference_length else 0.0)
        edit_distance_total += edit_distance
        reference_length_total += reference_length
        hypothesis_length_total += len(hypothesis)
    return {
        "ser": sum(ratios) / len(ratios) if ratios else 0.0,
        "ser_samples": len(ratios),
        "edit_distance_total": edit_distance_total,
        "reference_length_total": reference_length_total,
        "hypothesis_length_total": hypothesis_length_total,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def filter_predictions(source: Path, destination: Path, threshold: float) -> list[dict[str, Any]]:
    records = json.loads(source.read_text(encoding="utf-8"))
    filtered = [record for record in records if float(record.get("score", 1.0)) >= threshold]
    write_json(destination, filtered)
    return filtered

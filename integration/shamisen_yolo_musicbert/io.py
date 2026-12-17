"""YOLO推論JSON，YOLOラベル，クラス名を読み込む．"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

import yaml
from PIL import Image

from .models import Detection


def load_class_names(path: Path) -> Dict[int, str]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {int(key): str(value) for key, value in data.items()}
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        names = data["names"]
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        return {index: str(value) for index, value in enumerate(names)}
    return {
        index: line.strip()
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines())
        if line.strip()
    }


def _records(data: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(data, list):
        yield from data
        return
    if not isinstance(data, dict):
        raise ValueError("YOLO推論JSONのルートは配列またはオブジェクトである必要があります")
    for key in ("images", "results", "predictions"):
        if isinstance(data.get(key), list):
            yield from data[key]
            return
    # image_idをキーとする辞書形式も受け付けます．
    for image_id, value in data.items():
        if isinstance(value, list):
            yield {"image_id": image_id, "detections": value}


def _bbox(record: Dict[str, Any], bbox_format: str) -> List[float]:
    raw = record.get("bbox", record.get("xywh", record.get("box")))
    if raw is None and "x_center" in record:
        raw = [record["x_center"], record["y_center"], record["width"], record["height"]]
    if isinstance(raw, dict):
        if "x_center" in raw:
            return [raw["x_center"], raw["y_center"], raw["width"], raw["height"]]
        raw = [raw["x"], raw["y"], raw["width"], raw["height"]]
    if raw is None or len(raw) != 4:
        raise ValueError(f"bboxを解釈できません: {record}")
    x, y, width, height = map(float, raw)
    if bbox_format == "xyxy":
        return [(x + width) / 2, (y + height) / 2, width - x, height - y]
    if bbox_format == "coco_xywh":
        return [x + width / 2, y + height / 2, width, height]
    return [x, y, width, height]


def _image_sizes(image_dir: Path | None) -> Dict[str, tuple[int, int]]:
    if image_dir is None:
        return {}
    sizes = {}
    for path in image_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                sizes[path.stem] = image.size
        except OSError:
            continue
    return sizes


def load_predictions(
    path: Path,
    class_names: Dict[int, str],
    bbox_format: str,
    normalized: bool,
    image_dir: Path | None = None,
) -> Dict[str, List[Detection]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    sizes = _image_sizes(image_dir)
    output: Dict[str, List[Detection]] = {}
    for image_record in _records(data):
        image_id = str(image_record.get("image_id", image_record.get("file_name", image_record.get("name", ""))))
        detections = image_record.get("detections", image_record.get("boxes"))
        if detections is None:
            detections = [image_record]
        if not image_id:
            raise ValueError(f"image_idがありません: {image_record}")
        default_width, default_height = sizes.get(Path(image_id).stem, (1, 1))
        image_width = float(image_record.get("width", image_record.get("image_width", default_width)))
        image_height = float(image_record.get("height", image_record.get("image_height", default_height)))
        for item in detections:
            class_id = int(item.get("class_id", item.get("category_id", item.get("class", item.get("cls")))))
            confidence = float(item.get("confidence", item.get("score", item.get("conf", 1.0))))
            x, y, width, height = _bbox(item, bbox_format)
            if not normalized:
                x, width = x / image_width, width / image_width
                y, height = y / image_height, height / image_height
            output.setdefault(Path(image_id).stem, []).append(Detection(
                image_id=Path(image_id).stem,
                class_id=class_id,
                symbol=class_names.get(class_id, str(class_id)),
                confidence=confidence,
                x_center=x,
                y_center=y,
                width=width,
                height=height,
            ))
    return output


def load_ground_truth(
    labels_dir: Path,
    class_names: Dict[int, str],
    image_ids: Set[str] | None = None,
) -> Dict[str, List[Detection]]:
    output: Dict[str, List[Detection]] = {}
    paths = [labels_dir] if labels_dir.is_file() else sorted(labels_dir.rglob("*.txt"))
    for path in paths:
        if image_ids is not None and path.stem not in image_ids:
            continue
        if path.stem in output:
            raise ValueError(f"duplicate YOLO label stem under {labels_dir}: {path.stem}")
        detections = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"{path}:{line_number}: YOLOラベルは5列必要です")
            class_id = int(parts[0])
            x, y, width, height = map(float, parts[1:])
            detections.append(Detection(
                image_id=path.stem,
                class_id=class_id,
                symbol=class_names.get(class_id, str(class_id)),
                confidence=1.0,
                x_center=x,
                y_center=y,
                width=width,
                height=height,
            ))
        output[path.stem] = detections
    return output

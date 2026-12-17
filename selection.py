"""補正候補を保持する仮説と削除する仮説を比較する。"""
from __future__ import annotations
import math
import json
import os
from pathlib import Path
from typing import Any
import torch
import yaml
from PIL import Image
from musicbert_scoring import pitch_mapped_indices, neighbor_indices, score_targets



def record_center(record: dict[str, Any], size: tuple[int, int]) -> tuple[float, float]:
    width, height = size
    x, y, box_width, box_height = [float(value) for value in record["bbox"]]
    return (x + box_width / 2) / width, (y + box_height / 2) / height


def match_record(
    records: list[dict[str, Any]],
    used: set[int],
    item: dict[str, Any],
    size: tuple[int, int],
) -> int | None:
    same_class = [
        index
        for index, record in enumerate(records)
        if index not in used and int(record["category_id"]) == int(item["class_id"])
    ]
    pool = same_class or [index for index in range(len(records)) if index not in used]
    if not pool:
        return None
    target_conf = float(item["confidence"])
    target_x = float(item["x_center"])
    target_y = float(item["y_center"])

    def distance(index: int) -> float:
        record = records[index]
        cx, cy = record_center(record, size)
        return (
            abs(float(record.get("score", 1.0)) - target_conf) * 10
            + abs(cx - target_x)
            + abs(cy - target_y)
        )

    return min(pool, key=distance)


def top_candidate_symbol(item: dict[str, Any]) -> str:
    candidates = item.get("lm_candidates") or []
    if candidates:
        return str(candidates[0].get("symbol", item.get("final_symbol", item["symbol"])))
    return str(item.get("final_symbol", item["symbol"]))


def replaced_items(items: list[dict[str, Any]], index: int, symbol: str) -> list[dict[str, Any]]:
    output = [dict(item) for item in items]
    output[index]["symbol"] = symbol
    output[index]["final_symbol"] = symbol
    return output


def adjusted_targets_after_delete(targets: list[int], deleted_index: int) -> list[int]:
    return [target if target < deleted_index else target - 1 for target in targets if target != deleted_index]


def score_keep_v2_delete(
    evaluator,
    model,
    dictionary,
    device: torch.device,
    row: dict[str, Any],
    index: int,
    symbol_to_pitch: dict[str, int],
    defaults: dict[str, int],
    window: int,
) -> dict[str, Any] | None:
    items = row["items"]
    item = items[index]
    keep_symbol = top_candidate_symbol(item)
    if keep_symbol not in symbol_to_pitch:
        return None

    keep_items = replaced_items(items, index, keep_symbol)
    keep_mapped = pitch_mapped_indices(keep_items, symbol_to_pitch)
    keep_targets = neighbor_indices(index, len(keep_items), keep_mapped, window)
    keep_targets.append(index)
    keep_targets = sorted(set(keep_targets))

    delete_items = items[:index] + items[index + 1 :]
    delete_targets = adjusted_targets_after_delete(keep_targets, index)

    keep_score, keep_count = score_targets(
        evaluator, model, dictionary, device, keep_items, symbol_to_pitch, defaults, keep_targets
    )
    delete_score, delete_count = score_targets(
        evaluator, model, dictionary, device, delete_items, symbol_to_pitch, defaults, delete_targets
    )
    if keep_count == 0 or delete_count == 0 or math.isnan(keep_score) or math.isnan(delete_score):
        return None

    return {
        "dataset": "",
        "image_id": row["image_id"],
        "index": index,
        "source_symbol": item["symbol"],
        "keep_v2_symbol": keep_symbol,
        "class_id": item["class_id"],
        "confidence": float(item["confidence"]),
        "cell_id": item["cell_id"],
        "x_center": item["x_center"],
        "y_center": item["y_center"],
        "keep_v2_score": keep_score,
        "delete_score": delete_score,
        "score_delta_keep_minus_delete": keep_score - delete_score,
        "neighbor_count": min(keep_count, delete_count),
        "decision": "keep_v2" if keep_score >= delete_score else "delete",
    }


def image_sizes_recursive(images_dir: Path) -> dict[str, tuple[int, int]]:
    sizes: dict[str, tuple[int, int]] = {}
    for path in images_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                sizes[path.stem] = image.size
        except OSError:
            continue
    return sizes


def build_records(
    base_predictions: Path,
    sequence_rows: list[dict[str, Any]],
    decisions: dict[tuple[str, int], dict[str, Any]],
    symbol_to_class: dict[str, int],
    sizes: dict[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    base = json.loads(base_predictions.read_text(encoding="utf-8"))
    by_image: dict[str, list[dict[str, Any]]] = {}
    for record in base:
        by_image.setdefault(Path(str(record["image_id"])).stem, []).append(dict(record))
    output: list[dict[str, Any]] = []
    for row in sequence_rows:
        image_id = str(row["image_id"])
        records = by_image.get(image_id, [])
        used: set[int] = set()
        deleted: set[int] = set()
        for index, item in enumerate(row["items"]):
            decision = decisions.get((image_id, index))
            if not item.get("masked") and decision is None:
                continue
            matched = match_record(records, used, item, sizes[image_id])
            if matched is None:
                continue
            used.add(matched)
            if decision and decision["decision"] == "delete":
                deleted.add(matched)
                continue
            symbol = str(decision["keep_v2_symbol"] if decision else item.get("final_symbol", item["symbol"]))
            if symbol in symbol_to_class:
                records[matched]["category_id"] = symbol_to_class[symbol]
        output.extend(record for i, record in enumerate(records) if i not in deleted)
    return output

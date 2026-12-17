"""YOLO + MusicBERT評価パイプライン本体．"""

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from .fusion import apply_fusion
from .io import load_class_names, load_ground_truth, load_predictions
from .metrics import aggregate, sequence_metrics
from .musicbert import MusicBERTWrapper
from .sequence import make_octuple, to_sequence


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _load_image_ids(path: Path) -> set[str]:
    return {
        Path(line.strip()).stem
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def run(config: Dict[str, Any], config_path: Path) -> Dict[str, Any]:
    base = config_path.parent.parent.resolve()
    paths = config["paths"]
    yolo_config = config["yolo"]
    musicbert_config = config["musicbert"]
    class_names = load_class_names(_resolve(base, paths["class_names"]))
    selected_ids = _load_image_ids(_resolve(base, paths["image_list"])) if paths.get("image_list") else None
    predictions = load_predictions(
        _resolve(base, paths["yolo_predictions"]),
        class_names,
        str(yolo_config.get("prediction_bbox_format", "xywh")),
        bool(yolo_config.get("normalized_coordinates", True)),
        _resolve(base, paths["yolo_images"]) if paths.get("yolo_images") else None,
    )
    if selected_ids is not None:
        predictions = {image_id: value for image_id, value in predictions.items() if image_id in selected_ids}
    ground_truth = load_ground_truth(_resolve(base, paths["yolo_labels"]), class_names, selected_ids)
    image_ids = sorted(selected_ids if selected_ids is not None else set(predictions) | set(ground_truth))
    missing_ground_truth = set(image_ids) - set(ground_truth)
    if missing_ground_truth:
        raise FileNotFoundError(f"ground-truth labels missing for images: {sorted(missing_ground_truth)}")
    sequences = {}
    references = {}
    lm_input = []
    symbol_to_pitch = {str(key): int(value) for key, value in musicbert_config["symbol_to_pitch"].items()}
    pitch_to_symbol = {pitch: symbol for symbol, pitch in symbol_to_pitch.items()}

    for image_id in image_ids:
        sequence = to_sequence(
            predictions.get(image_id, []),
            int(yolo_config["grid_rows"]),
            int(yolo_config["grid_columns"]),
            float(yolo_config["confidence_threshold"]),
        )
        reference_items = to_sequence(
            ground_truth.get(image_id, []),
            int(yolo_config["grid_rows"]),
            int(yolo_config["grid_columns"]),
            0.0,
        )
        sequences[image_id] = sequence
        references[image_id] = [item.symbol for item in reference_items]
        octuple, mask_indices = make_octuple(sequence, symbol_to_pitch, musicbert_config["octuple_defaults"])
        if mask_indices:
            lm_input.append({
                "id": image_id,
                "octuple": octuple,
                "mask_indices": mask_indices,
                "allowed_pitches": sorted(pitch_to_symbol),
            })

    lm_output = {}
    if musicbert_config.get("enabled", True) and lm_input:
        wrapper = MusicBERTWrapper(
            _resolve(base, paths["musicbert_repo"]),
            _resolve(base, paths["musicbert_checkpoint"]),
            musicbert_config,
        )
        lm_output = wrapper.predict(lm_input)
    for image_id, sequence in sequences.items():
        apply_fusion(
            sequence,
            lm_output.get(image_id, []),
            pitch_to_symbol,
            len(class_names),
            config["fusion"],
        )

    output_dir = _resolve(base, paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image = []
    error_cases = []
    serializable_sequences = []
    for image_id in image_ids:
        reference = references[image_id]
        yolo_symbols = [item.symbol for item in sequences[image_id]]
        fused_symbols = [item.final_symbol for item in sequences[image_id]]
        yolo_metrics = sequence_metrics(reference, yolo_symbols)
        fused_metrics = sequence_metrics(reference, fused_symbols)
        row = {"image_id": image_id}
        row.update({f"yolo_{key}": value for key, value in yolo_metrics.items()})
        row.update({f"fused_{key}": value for key, value in fused_metrics.items()})
        per_image.append(row)
        serializable_sequences.append({
            "image_id": image_id,
            "ground_truth": reference,
            "yolo": yolo_symbols,
            "fused": fused_symbols,
            "items": [asdict(item) for item in sequences[image_id]],
        })
        if reference != fused_symbols or reference != yolo_symbols:
            error_cases.append({
                "image_id": image_id,
                "ground_truth": " ".join(reference),
                "yolo_sequence": " ".join(yolo_symbols),
                "fused_sequence": " ".join(fused_symbols),
                "masked_positions": " ".join(str(i) for i, item in enumerate(sequences[image_id]) if item.masked),
                "yolo_accuracy": yolo_metrics["accuracy"],
                "fused_accuracy": fused_metrics["accuracy"],
                "yolo_edit_distance": yolo_metrics["edit_distance"],
                "fused_edit_distance": fused_metrics["edit_distance"],
            })

    yolo_rows = [{key.removeprefix("yolo_"): value for key, value in row.items() if key.startswith("yolo_")} for row in per_image]
    fused_rows = [{key.removeprefix("fused_"): value for key, value in row.items() if key.startswith("fused_")} for row in per_image]
    summary = {
        "images": len(image_ids),
        "masked_positions": sum(item.masked for sequence in sequences.values() for item in sequence),
        "yolo_only": aggregate(yolo_rows),
        "musicbert_corrected": aggregate(fused_rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "sequences.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in serializable_sequences),
        encoding="utf-8",
    )
    _write_csv(output_dir / "per_image.csv", per_image)
    _write_csv(output_dir / "error_cases.csv", error_cases, [
        "image_id", "ground_truth", "yolo_sequence", "fused_sequence", "masked_positions",
        "yolo_accuracy", "fused_accuracy", "yolo_edit_distance", "fused_edit_distance",
    ])
    return summary


def _write_csv(path: Path, rows, fieldnames=None):
    fieldnames = fieldnames or (list(rows[0]) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not fieldnames:
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

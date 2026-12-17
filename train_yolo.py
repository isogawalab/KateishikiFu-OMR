#!/usr/bin/env python3
"""Train YOLO folds one at a time, checkpointing the manifest after every fold."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument(
        "--patience", type=int, default=None,
        help="Early-stop patience in epochs. Omit to retain Ultralytics' default.",
    )
    return parser.parse_args()


def completed_epochs(results_csv: Path) -> int:
    if not results_csv.is_file():
        return 0
    with results_csv.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def evaluate(model_path: Path, data_yaml: Path, project_dir: Path, args: argparse.Namespace) -> dict:
    from ultralytics import YOLO

    evaluator = YOLO(str(model_path))
    evaluations = {}
    for split in ("val", "test"):
        result = evaluator.val(
            data=str(data_yaml.resolve()), split=split, imgsz=args.imgsz,
            batch=args.batch, conf=args.conf, iou=args.iou, save_json=True,
            project=str(project_dir), name=split, exist_ok=True, device=args.device,
        )
        evaluations[split] = {
            "save_dir": str(result.save_dir),
            "metrics": {
                key: float(value)
                for key, value in result.results_dict.items()
                if isinstance(value, (int, float))
            },
        }
    return evaluations


def run_fold(args: argparse.Namespace, fold_dir: Path) -> dict:
    from ultralytics import YOLO

    name = fold_dir.name
    project_dir = (args.output_dir / name).resolve()
    train_dir = project_dir / "train"
    data_yaml = fold_dir / "data.yaml"
    fold_manifest = project_dir / "fold_manifest.json"

    if fold_manifest.is_file():
        print(f"[resume] {name}: complete; using {fold_manifest}", flush=True)
        return json.loads(fold_manifest.read_text(encoding="utf-8"))

    best = train_dir / "weights" / "best.pt"
    last = train_dir / "weights" / "last.pt"
    epochs_done = completed_epochs(train_dir / "results.csv")
    if epochs_done >= args.epochs and (best.is_file() or last.is_file()):
        weights = best if best.is_file() else last
        print(f"[resume] {name}: {epochs_done} epochs already trained; evaluating only", flush=True)
    else:
        print(f"[train] {name}: starting a clean {args.epochs}-epoch run", flush=True)
        model = YOLO(args.model)
        train_options = dict(
            data=str(data_yaml.resolve()), project=str(project_dir), name="train",
            epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            seed=args.seed, exist_ok=True, device=args.device,
        )
        if args.patience is not None:
            train_options["patience"] = args.patience
        result = model.train(**train_options)
        best = Path(result.save_dir) / "weights" / "best.pt"
        last = Path(result.save_dir) / "weights" / "last.pt"
        weights = best if best.is_file() else last
        epochs_done = completed_epochs(Path(result.save_dir) / "results.csv")
        if not weights.is_file():
            raise RuntimeError(f"{name}: trained weights not found: {weights}")

    record = {
        "split": name,
        "weights": str(weights.resolve()),
        "completed_epochs": epochs_done,
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "evaluations": evaluate(weights, data_yaml, project_dir, args),
    }
    write_json_atomic(fold_manifest, record)
    print(f"[done] {name}: manifest saved", flush=True)
    return record


def main() -> None:
    args = parse_args()
    folds = sorted((args.split_dir / "folds").glob("fold_*"))
    if not folds:
        raise FileNotFoundError(f"No folds found under {args.split_dir / 'folds'}")
    records = []
    for fold in folds:
        records.append(run_fold(args, fold))
        write_json_atomic(args.output_dir / "training_manifest.partial.json", records)
    write_json_atomic(args.output_dir / "training_manifest.json", records)
    print("[done] all folds completed", flush=True)


if __name__ == "__main__":
    main()

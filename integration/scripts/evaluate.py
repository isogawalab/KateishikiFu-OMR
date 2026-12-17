#!/usr/bin/env python3
"""設定ファイルから統合評価を実行する．"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shamisen_yolo_musicbert.pipeline import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--image-list", type=Path, help="Restrict both methods to this split .txt")
    parser.add_argument("--predictions", type=Path, help="Override paths.yolo_predictions")
    parser.add_argument("--labels", type=Path, help="Override paths.yolo_labels (may contain split subdirs)")
    parser.add_argument("--images", type=Path, help="Override paths.yolo_images")
    parser.add_argument("--output-dir", type=Path, help="Override paths.output_dir")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    overrides = {
        "image_list": args.image_list,
        "yolo_predictions": args.predictions,
        "yolo_labels": args.labels,
        "yolo_images": args.images,
        "output_dir": args.output_dir,
    }
    for key, value in overrides.items():
        if value is not None:
            config["paths"][key] = str(value.resolve())
    print(json.dumps(run(config, args.config.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

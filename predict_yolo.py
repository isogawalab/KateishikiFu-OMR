"""Export test predictions from trained YOLO weights using the recorded settings."""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, required=True,
                        help='Output of prepare_splits.py (contains folds/)')
    parser.add_argument('--weights-root', type=Path, required=True,
                        help='Contains fold_N/train/weights/best.pt')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New output root for fold_N/test/predictions.json')
    parser.add_argument('--folds', nargs='+', choices=('fold_1', 'fold_2', 'fold_3'),
                        default=['fold_1', 'fold_2', 'fold_3'])
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    if len(args.folds) != len(set(args.folds)):
        parser.error('--folds must not contain duplicates')
    jobs = []
    for fold in args.folds:
        weights = args.weights_root.resolve() / fold / 'train/weights/best.pt'
        data = args.split_dir.resolve() / 'folds' / fold / 'data.yaml'
        project = args.output_dir.resolve() / fold
        if not weights.is_file() or not data.is_file():
            parser.error(f'Missing weights or split configuration: {weights}, {data}')
        if (project / 'test').exists():
            parser.error(f'Choose a new output directory; already exists: {project / "test"}')
        jobs.append((weights, data, project))
    from ultralytics import YOLO
    for weights, data, project in jobs:
        model = YOLO(str(weights))
        result = model.val(
            data=str(data), split='test', imgsz=1280, batch=2,
            conf=0.05, iou=0.6, save_json=True,
            project=str(project), name='test', exist_ok=True, device=args.device,
        )
        predictions = Path(result.save_dir) / 'predictions.json'
        if not predictions.is_file():
            raise FileNotFoundError(f'Ultralytics did not export predictions: {predictions}')
        print(predictions)


if __name__ == '__main__':
    main()

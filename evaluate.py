"""提案手法の予測を、元実験と同じP/R/F1・ページ平均SERで評価する。"""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import yaml
from common import class_names, evaluate_predictions, load_eval_module, mean_ser, read_jsonl, write_json
from prepare_splits import index_files, IMAGE_SUFFIXES


def make_eval_view(output: Path, sequences: list[dict], names: dict, dataset: Path) -> Path:
    view = output.resolve() / 'eval_view'
    images = index_files(dataset / 'images', IMAGE_SUFFIXES)
    labels = index_files(dataset / 'labels', {'.txt'})
    for kind, source in (('images', images), ('labels', labels)):
        directory = view / kind
        directory.mkdir(parents=True, exist_ok=True)
        expected = {source[str(row['image_id'])].name for row in sequences}
        stale = {p.name for p in directory.iterdir()} - expected
        if stale:
            raise ValueError(f'以前の評価ファイルが残っています。新しい出力先を指定してください: {stale}')
        for row in sequences:
            path = source[str(row['image_id'])]
            target = directory / path.name
            if target.is_symlink() or target.exists():
                if target.resolve() != path:
                    raise ValueError(f'評価用リンクの参照先が不一致: {target}')
            else:
                os.symlink(path, target)
    data = view / 'data.yaml'
    data.write_text(yaml.safe_dump({'path': str(view), 'test': 'images', 'names': names, 'nc': len(names)}, sort_keys=False))
    return data


def evaluate(predictions: Path, sequences_path: Path, dataset: Path, output: Path) -> dict:
    sequences = read_jsonl(sequences_path)
    if not sequences or len({str(row['image_id']) for row in sequences}) != len(sequences):
        raise ValueError('評価対象は空でなく、ページIDが一意である必要があります')
    names = class_names(dataset / 'data.yaml')
    view = make_eval_view(output, sequences, names, dataset)
    evaluator = load_eval_module()
    metrics = evaluate_predictions(evaluator, view, predictions)
    ser = mean_ser(evaluator, sequences, predictions, view, names)
    result = {key: metrics[key] for key in ('precision', 'recall', 'f1', 'tp', 'fp', 'fn')}
    result.update(ser)
    write_json(output / 'metrics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--sequences', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(evaluate(args.predictions.resolve(), args.sequences.resolve(), args.dataset.resolve(), args.output.resolve()))


if __name__ == '__main__':
    main()

"""YOLO予測、MusicBERT補正、Keep/Delete選択、評価をfoldごとに実行する。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import yaml

from common import class_names, filter_predictions, read_jsonl, write_csv, write_json
from evaluate import evaluate
from prepare_splits import prepare

ROOT = Path(__file__).resolve().parent


def make_config(settings, dataset, split, predictions, checkpoint, output, repo, python, device):
    return {
        'paths': {'yolo_predictions': str(predictions), 'yolo_labels': str(dataset / 'labels'),
                  'yolo_images': str(dataset / 'images'), 'class_names': str(dataset / 'data.yaml'),
                  'image_list': str(split / 'test.txt'), 'output_dir': str(output),
                  'musicbert_repo': str(repo), 'musicbert_checkpoint': str(checkpoint)},
        'yolo': {'grid_rows': 4, 'grid_columns': 4, 'confidence_threshold': settings['tau'],
                 'detector_confidence_filter': settings['confidence'],
                 'prediction_bbox_format': 'coco_xywh', 'normalized_coordinates': False},
        'musicbert': {'enabled': True, 'python': str(python), 'device': device, 'top_k': 5,
                      'timeout_seconds': 600, 'symbol_to_pitch': settings['symbol_to_pitch'],
                      'octuple_defaults': settings['octuple_defaults']},
        'fusion': {'yolo_weight': 1.0, 'musicbert_weight': 1.0, 'probability_floor': 1e-8,
                   'correct_masked_only': True},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=('page', 'piece'), required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split-source', type=Path, required=True, help='利用者が用意したfolds/を含む分割ルート')
    parser.add_argument('--yolo-root', type=Path, required=True)
    parser.add_argument('--musicbert-fold-root', type=Path, required=True)
    parser.add_argument('--musicbert-repo', type=Path, required=True)
    parser.add_argument('--musicbert-python', type=Path, default=Path(sys.executable))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--folds', nargs='+', choices=('fold_1', 'fold_2', 'fold_3'), default=['fold_1', 'fold_2', 'fold_3'])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--prepare-only', action='store_true', help='設定と分割を生成し、推論・採点は実行しない')
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / 'configs' / f'{args.protocol}.yaml').read_text())
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if len(args.folds) != len(set(args.folds)):
        parser.error('--foldsに重複があります')
    if (output / 'run_manifest.json').exists():
        parser.error('既存結果の上書きを避けるため、新しい--outputを指定してください')
    splits = prepare(dataset, output / 'splits', args.split_source)
    manifest = {'settings': settings, 'dataset': str(dataset), 'folds': {}, 'prepare_only': args.prepare_only}
    metrics = []
    for fold in args.folds:
        directory = output / fold
        predictions = directory / 'predictions/yolo_filtered.json'
        source = args.yolo_root.resolve() / fold / 'test/predictions.json'
        checkpoint = args.musicbert_fold_root.resolve() / fold / 'checkpoint/checkpoint_last.pt'
        if not checkpoint.is_file():
            checkpoint = checkpoint.with_name('checkpoint_best.pt')
        if not source.is_file() or not checkpoint.is_file():
            raise FileNotFoundError(f'YOLO予測またはMusicBERT重みが不足: {source}, {checkpoint}')
        filter_predictions(source, predictions, settings['confidence'])
        pipeline = directory / 'completion'
        config = make_config(settings, dataset, splits / 'folds' / fold, predictions, checkpoint,
                             pipeline, args.musicbert_repo.resolve(), args.musicbert_python.resolve(), args.device)
        config_path = directory / 'evaluation.yaml'
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        manifest['folds'][fold] = {'config': str(config_path), 'source_predictions': str(source), 'checkpoint': str(checkpoint)}
        if args.prepare_only:
            continue
        from musicbert_scoring import load_evaluator
        from selection import build_records, image_sizes_recursive, score_keep_v2_delete
        env = dict(os.environ, PYTHONNOUSERSITE='1')
        subprocess.run([str(args.musicbert_python), str(ROOT / 'integration/scripts/evaluate.py'), '--config', str(config_path)], env=env, check=True)
        sequences = read_jsonl(pipeline / 'sequences.jsonl')
        scorer = load_evaluator(args.musicbert_repo.resolve())
        device = scorer.choose_device(args.device)
        model, dictionary = scorer.load_model(str(checkpoint), device)
        scores = []
        for sequence in sequences:
            for index, item in enumerate(sequence['items']):
                if item.get('masked'):
                    row = score_keep_v2_delete(scorer, model, dictionary, device, sequence, index,
                                              settings['symbol_to_pitch'], settings['octuple_defaults'], settings['window'])
                    if row is not None:
                        row['dataset'] = fold
                        scores.append(row)
        names = class_names(dataset / 'data.yaml')
        decisions = {(str(row['image_id']), int(row['index'])): row for row in scores}
        records = build_records(predictions, sequences, decisions, {name: key for key, name in names.items()}, image_sizes_recursive(dataset / 'images'))
        ours = directory / 'predictions/ours.json'
        write_json(ours, records)
        write_json(directory / 'keep_delete_scores.json', scores)
        write_csv(directory / 'keep_delete_scores.csv', scores)
        result = evaluate(ours, pipeline / 'sequences.jsonl', dataset, directory)
        result['fold'] = fold
        metrics.append(result)
        del model
    write_json(output / 'run_manifest.json', manifest)
    if metrics:
        summary = {key: {'mean': statistics.mean(row[key] for row in metrics),
                         'sample_std': statistics.stdev(row[key] for row in metrics) if len(metrics) > 1 else None}
                   for key in ('precision', 'recall', 'f1', 'ser')}
        write_json(output / 'summary.json', {'folds': metrics, 'summary': summary})
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

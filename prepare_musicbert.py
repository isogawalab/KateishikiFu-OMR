"""保存済み分割に対応するMIDIの準備、符号化、MusicBERT追加学習を行う。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-root', type=Path, required=True, help='folds/を含むprepare_splits.pyの出力')
    parser.add_argument('--midi-source', type=Path, required=True)
    parser.add_argument('--musicbert-repo', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--fairseq-preprocess', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    repo, output = args.musicbert_repo.resolve(), args.output.resolve()
    required = [args.checkpoint, args.midi_source, repo / 'evaluation/prepare_domain_adaptation_data.py',
                repo / 'evaluation/fairseq_musicbert_train.py', args.fairseq_preprocess]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    commands = []
    for fold in ('fold_1', 'fold_2', 'fold_3'):
        split = args.split_root.resolve() / 'folds' / fold
        if not (split / 'train.txt').is_file():
            raise FileNotFoundError(split / 'train.txt')
        directory = output / fold
        midi, prefix = directory / 'midi', directory / 'musicbert_data'
        stages = [
            (midi / 'manifest.json', [str(args.python), str(ROOT / 'integration/scripts/prepare_piece_midi_split.py'),
             '--split-dir', str(split), '--midi-dir', str(args.midi_source.resolve()), '--output-dir', str(midi)]),
            (Path(f'{prefix}_data_raw/manifest.json'), [str(args.python), str(repo / 'evaluation/prepare_domain_adaptation_data.py')]),
            (Path(f'{prefix}_data_bin/valid.bin'), ['bash', str(repo / 'binarize_pretrain.sh'), str(prefix)]),
            (directory / 'checkpoint/checkpoint_last.pt', [str(args.python), str(ROOT / 'train_musicbert.py'),
             '--repo', str(repo), '--data', f'{prefix}_data_bin', '--checkpoint', str(args.checkpoint.resolve()),
             '--output', str(directory / 'checkpoint'), '--python', str(args.python), '--updates', '100', '--epochs', '100']),
        ]
        env = dict(os.environ, PYTHONNOUSERSITE='1', WANDB_MODE='disabled',
                   SHAMISEN_SPLIT_INPUT=str(midi), OUTPUT_PREFIX=str(prefix),
                   SEED='42', SAMPLE_LEN_MAX='1000', SAMPLE_OVERLAP_RATE='4',
                   FAIRSEQ_PREPROCESS=str(args.fairseq_preprocess.resolve()))
        for marker, command in stages:
            commands.append({'fold': fold, 'command': command, 'already_exists': marker.is_file()})
            if not args.dry_run and not marker.is_file():
                subprocess.run(command, cwd=repo, env=env, check=True)
    print(json.dumps(commands, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

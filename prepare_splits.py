"""利用者が用意した分割一覧を、データの配置先に合わせて書き換える。"""
from __future__ import annotations

import argparse
from pathlib import Path
import yaml

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def index_files(root: Path, suffixes: set[str]) -> dict[str, Path]:
    result = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if path.stem in result:
            raise ValueError(f'重複したページID: {path.stem}')
        result[path.stem] = path.resolve()
    return result


def prepare(dataset: Path, output: Path, split_source: Path) -> Path:
    dataset, output, split_source = dataset.resolve(), output.resolve(), split_source.resolve()
    images = index_files(dataset / 'images', IMAGE_SUFFIXES)
    labels = index_files(dataset / 'labels', {'.txt'})
    names = yaml.safe_load((dataset / 'data.yaml').read_text())['names']
    tests = set()
    for fold in ('fold_1', 'fold_2', 'fold_3'):
        source = split_source / 'folds' / fold
        lists = {}
        for split in ('train', 'val', 'test'):
            ids = [Path(line).stem for line in (source / f'{split}.txt').read_text().splitlines() if line.strip()]
            if len(ids) != len(set(ids)):
                raise ValueError(f'分割内でページが重複: {fold}/{split}')
            for page in ids:
                if page not in images or page not in labels:
                    raise FileNotFoundError(f'画像またはラベルが不足: {page}')
                image = images[page]
                parts = list(image.parts)
                parts[parts.index('images')] = 'labels'
                if Path(*parts).with_suffix('.txt') != labels[page]:
                    raise ValueError(f'画像とラベルの相対配置が不一致: {page}')
            lists[split] = ids
        for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
            if set(lists[a]) & set(lists[b]):
                raise ValueError(f'分割間でページが重複: {fold}/{a}/{b}')
        if tests & set(lists['test']):
            raise ValueError(f'fold間でtestページが重複: {fold}')
        tests.update(lists['test'])
        target = output / 'folds' / fold
        target.mkdir(parents=True, exist_ok=True)
        for split, ids in lists.items():
            (target / f'{split}.txt').write_text(''.join(f'{images[page]}\n' for page in ids))
        data = {'path': str(dataset), 'names': names,
                **{split: str(target / f'{split}.txt') for split in lists}}
        (target / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-source', type=Path, required=True, help='利用者が用意したfolds/を含む分割ルート')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.dataset, args.output, args.split_source))


if __name__ == '__main__':
    main()

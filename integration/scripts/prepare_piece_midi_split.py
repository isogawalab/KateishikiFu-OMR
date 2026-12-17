#!/usr/bin/env python3
"""Create a MusicBERT MIDI split matching an existing YOLO page split.

Example:
    python scripts/prepare_piece_midi_split.py \
        --split-dir splits/piece_level \
        --midi-dir /path/to/page_midis \
        --output-dir splits/piece_level/midi

Each image and MIDI file is matched only by an identical filename stem. The
script fails on missing or duplicate stems and writes ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}
MIDI_SUFFIXES = {".mid", ".midi"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--midi-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def index_midis(midi_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(midi_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in MIDI_SUFFIXES:
            continue
        if path.stem in index:
            raise ValueError(
                f"duplicate MIDI stem {path.stem!r}: {index[path.stem]} and {path}"
            )
        index[path.stem] = path.resolve()
    if not index:
        raise ValueError(f"no MIDI files found under {midi_dir}")
    return index


def read_page_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    page_ids = [Path(line.strip()).stem for line in path.read_text().splitlines() if line.strip()]
    if len(page_ids) != len(set(page_ids)):
        raise ValueError(f"duplicate page IDs in {path}")
    return page_ids


def main() -> None:
    args = parse_args()
    midi_index = index_midis(args.midi_dir)
    split_pages = {
        target: read_page_ids(args.split_dir / f"{source}.txt")
        for source, target in SPLIT_NAMES.items()
    }
    all_pages = [page for pages in split_pages.values() for page in pages]
    if len(all_pages) != len(set(all_pages)):
        raise ValueError("the YOLO split files contain overlapping page IDs")
    missing = sorted(set(all_pages) - set(midi_index))
    if missing:
        raise ValueError(f"MIDI files missing for page IDs: {', '.join(missing)}")

    manifest = {"source_midi_dir": str(args.midi_dir.resolve()), "splits": {}}
    for split, page_ids in split_pages.items():
        target_dir = args.output_dir / split
        target_dir.mkdir(parents=True, exist_ok=True)
        expected_names = set()
        files = []
        for page_id in page_ids:
            source = midi_index[page_id]
            target = target_dir / source.name
            expected_names.add(target.name)
            shutil.copy2(source, target)
            files.append({"page_id": page_id, "source": str(source), "path": str(target.resolve())})
        unexpected = [
            path for path in target_dir.iterdir()
            if path.is_file() and path.suffix.lower() in MIDI_SUFFIXES and path.name not in expected_names
        ]
        if unexpected:
            raise ValueError(f"unexpected stale MIDI files in {target_dir}: {unexpected}")
        manifest["splits"][split] = {"page_count": len(page_ids), "files": files}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({name: data["page_count"] for name, data in manifest["splits"].items()}))
    print(f"manifest: {manifest_path.resolve()}")


if __name__ == "__main__":
    main()

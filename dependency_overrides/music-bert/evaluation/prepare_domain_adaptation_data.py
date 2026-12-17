#!/usr/bin/env python3
"""Prepare MusicBERT masked-LM data for Shamisen domain adaptation."""

import io
import json
import os
import random
import shutil
import sys
import zipfile
from pathlib import Path

import miditoolkit

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import preprocess


MIDI_SUFFIXES = (".mid", ".midi")
TOKENS_PER_NOTE = 8
DEFAULT_SHAMISEN_INPUT = ""


def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


class Config(object):
    def __init__(
            self, shamisen_input, shamisen_split_input, output_prefix, seed, train_ratio,
            valid_ratio, test_ratio, sample_len_max, sample_overlap_rate,
            deduplicate, mix_input, mix_train_files, split_midi_dir):
        self.shamisen_input = shamisen_input
        self.shamisen_split_input = shamisen_split_input
        self.output_prefix = output_prefix
        self.seed = seed
        self.train_ratio = train_ratio
        self.valid_ratio = valid_ratio
        self.test_ratio = test_ratio
        self.sample_len_max = sample_len_max
        self.sample_overlap_rate = sample_overlap_rate
        self.deduplicate = deduplicate
        self.mix_input = mix_input
        self.mix_train_files = mix_train_files
        self.split_midi_dir = split_midi_dir

    @classmethod
    def from_env(cls):
        return cls(
            shamisen_input=os.environ.get(
                "SHAMISEN_INPUT", DEFAULT_SHAMISEN_INPUT),
            shamisen_split_input=os.environ.get("SHAMISEN_SPLIT_INPUT"),
            output_prefix=os.environ.get("OUTPUT_PREFIX", "shamisen_omr"),
            seed=int(os.environ.get("SEED", "1")),
            train_ratio=float(os.environ.get("TRAIN_RATIO", "0.8")),
            valid_ratio=float(os.environ.get("VALID_RATIO", "0.1")),
            test_ratio=float(os.environ.get("TEST_RATIO", "0.1")),
            sample_len_max=int(os.environ.get("SAMPLE_LEN_MAX", "1000")),
            sample_overlap_rate=int(os.environ.get(
                "SAMPLE_OVERLAP_RATE", "4")),
            deduplicate=env_bool("DEDUPLICATE", False),
            mix_input=os.environ.get("MIX_INPUT"),
            mix_train_files=int(os.environ.get("MIX_TRAIN_FILES", "0")),
            split_midi_dir=os.environ.get("SPLIT_MIDI_DIR"),
        )


def validate_ratios(config):
    total = config.train_ratio + config.valid_ratio + config.test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")
    if (config.train_ratio <= 0 or config.valid_ratio <= 0 or
            config.test_ratio <= 0):
        raise ValueError("split ratios must all be positive")


def midi_input_reader(path):
    input_path = Path(path)
    if input_path.is_dir():
        paths = sorted(
            item for item in input_path.rglob("*")
            if item.is_file() and item.suffix.lower() in MIDI_SUFFIXES)
        if not paths:
            raise ValueError("no MIDI files found in directory: {}".format(path))
        names = [str(item) for item in paths]
        by_name = dict((str(item), item) for item in paths)
        return names, lambda name: by_name[name].read_bytes(), by_name
    if input_path.suffix.lower() in MIDI_SUFFIXES:
        names = [str(input_path)]
        return names, lambda name: input_path.read_bytes(), {str(input_path): input_path}
    if zipfile.is_zipfile(str(input_path)):
        with zipfile.ZipFile(str(input_path)) as midi_zip:
            names = sorted(
                name for name in midi_zip.namelist()
                if name.lower().endswith(MIDI_SUFFIXES))
        if not names:
            raise ValueError("no MIDI files found in zip: {}".format(path))

        def read_zip_member(name):
            with zipfile.ZipFile(str(input_path)) as midi_zip:
                return midi_zip.read(name)

        return names, read_zip_member, None
    raise ValueError(
        "MIDI input must be a .mid/.midi file, directory, or zip: {}".format(path))


def split_names(names, rng, train_ratio, valid_ratio):
    shuffled = list(names)
    rng.shuffle(shuffled)
    total = len(shuffled)
    train_end = max(1, int(round(total * train_ratio)))
    valid_end = train_end + max(1, int(round(total * valid_ratio)))
    if valid_end >= total:
        valid_end = max(train_end + 1, total - 1)
    return {
        "train": shuffled[:train_end],
        "valid": shuffled[train_end:valid_end],
        "test": shuffled[valid_end:],
    }


def split_input_readers(path):
    root = Path(path)
    split_map = {}
    readers = {}
    path_maps = {}
    for split in ("train", "valid", "test"):
        split_path = root / split
        names, read_midi, path_map = midi_input_reader(split_path)
        split_map[split] = names
        readers[split] = read_midi
        path_maps[split] = path_map
    return split_map, readers, path_maps


def offset_encoding(encoding, rng):
    bar_index_list = [item[0] for item in encoding if item[0] is not None]
    bar_index_min = min(bar_index_list) if bar_index_list else 0
    bar_index_max = max(bar_index_list) if bar_index_list else 0
    offset_lower_bound = -bar_index_min
    offset_upper_bound = preprocess.bar_max - 1 - bar_index_max
    if offset_lower_bound <= offset_upper_bound:
        bar_index_offset = rng.randint(offset_lower_bound, offset_upper_bound)
    else:
        bar_index_offset = offset_lower_bound
    return bar_index_offset


def encoding_to_segments(encoding, rng, sample_len_max, sample_overlap_rate):
    output = []
    sample_step = max(round(sample_len_max / sample_overlap_rate), 1)
    start = 0 - rng.randint(0, sample_len_max - 1)
    for pos in range(start, len(encoding), sample_step):
        left = max(pos, 0)
        right = min(pos + sample_len_max, len(encoding)) - 1
        if right < left:
            continue
        segment = encoding[left:right + 1]
        bar_index_offset = offset_encoding(segment, rng)
        encoded_segment = []
        for item in segment:
            if item[0] is None or item[0] + bar_index_offset < preprocess.bar_max:
                encoded_segment.append(item)
            else:
                break
        words = (["<s>"] * TOKENS_PER_NOTE)
        for item in encoded_segment:
            for field, value in enumerate(item):
                if value is None:
                    words.append("<unk>")
                elif field == 0:
                    words.append("<{}-{}>".format(field, value + bar_index_offset))
                else:
                    words.append("<{}-{}>".format(field, value))
        words += ["</s>"] * (TOKENS_PER_NOTE - 1)
        if len(words) > TOKENS_PER_NOTE * 2 - 1:
            output.append(" ".join(words))
    return output


def midi_to_segments(name, read_midi, rng, config):
    midi_obj = miditoolkit.MidiFile(file=io.BytesIO(read_midi(name)))
    encoding = preprocess.MIDI_to_encoding(midi_obj)
    if not encoding:
        raise ValueError("empty encoding")
    return encoding_to_segments(
        encoding, rng, config.sample_len_max, config.sample_overlap_rate)


def write_split(
        split, names, read_midi, raw_dir, rng, config, dedup_hashes, source,
        append=False):
    output_path = raw_dir / "midi_{}.txt".format(split)
    rows = []
    ok = 0
    skipped = 0
    mode = "a" if append else "w"
    with output_path.open(mode) as output:
        for name in names:
            try:
                midi_obj = miditoolkit.MidiFile(file=io.BytesIO(read_midi(name)))
                encoding = preprocess.MIDI_to_encoding(midi_obj)
                if not encoding:
                    raise ValueError("empty encoding")
                if config.deduplicate:
                    digest = preprocess.get_hash(encoding)
                    if digest in dedup_hashes:
                        skipped += 1
                        rows.append({
                            "name": name,
                            "split": split,
                            "source": source,
                            "status": "duplicate",
                            "segments": 0,
                        })
                        continue
                    dedup_hashes.add(digest)
                segments = encoding_to_segments(
                    encoding, rng, config.sample_len_max,
                    config.sample_overlap_rate)
                for segment in segments:
                    output.write(segment + "\n")
                ok += 1
                rows.append({
                    "name": name,
                    "split": split,
                    "source": source,
                    "status": "ok",
                    "segments": len(segments),
                    "notes": len(encoding),
                })
            except Exception as error:
                skipped += 1
                rows.append({
                    "name": name,
                    "split": split,
                    "source": source,
                    "status": "error: {}".format(error),
                    "segments": 0,
                })
    return rows, ok, skipped


def write_split_midi_dirs(split_map, path_map, split_midi_dir):
    if path_map is None:
        return
    root = Path(split_midi_dir)
    for split, names in split_map.items():
        target_dir = root / split
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            source = path_map[name]
            target = target_dir / source.name
            if target.exists():
                continue
            shutil.copy2(str(source), str(target))


def main():
    config = Config.from_env()
    rng = random.Random(config.seed)
    raw_dir = Path(config.output_prefix + "_data_raw")
    if raw_dir.exists():
        raise SystemExit("output directory already exists: {}".format(raw_dir))
    raw_dir.mkdir(parents=True)
    preprocess.gen_dictionary(str(raw_dir / "dict.txt"))

    if config.shamisen_split_input:
        split_map, split_readers, split_path_maps = split_input_readers(
            config.shamisen_split_input)
    else:
        validate_ratios(config)
        shamisen_names, read_shamisen, shamisen_path_map = midi_input_reader(
            config.shamisen_input)
        split_map = split_names(
            shamisen_names, rng, config.train_ratio, config.valid_ratio)
        split_readers = dict((split, read_shamisen)
                             for split in ("train", "valid", "test"))
        split_path_maps = dict((split, shamisen_path_map)
                               for split in ("train", "valid", "test"))
    if not split_map["test"]:
        raise SystemExit("test split is empty; provide more MIDI files")
    if config.split_midi_dir:
        for split in ("train", "valid", "test"):
            write_split_midi_dirs(
                {split: split_map[split]},
                split_path_maps[split],
                config.split_midi_dir)

    manifest = {
        "seed": config.seed,
        "shamisen_input": config.shamisen_input,
        "shamisen_split_input": config.shamisen_split_input,
        "output_prefix": config.output_prefix,
        "split_counts": dict((k, len(v)) for k, v in split_map.items()),
        "mix_input": config.mix_input,
        "mix_train_files": config.mix_train_files,
        "files": [],
    }
    dedup_hashes = set()
    totals = {}
    for split in ("train", "valid", "test"):
        rows, ok, skipped = write_split(
            split, split_map[split], split_readers[split], raw_dir, rng, config,
            dedup_hashes, "shamisen")
        manifest["files"].extend(rows)
        totals[split] = {"ok": ok, "skipped": skipped}

    if config.mix_input and config.mix_train_files > 0:
        mix_names, read_mix, _ = midi_input_reader(config.mix_input)
        rng.shuffle(mix_names)
        selected = mix_names[:config.mix_train_files]
        rows, ok, skipped = write_split(
            "train", selected, read_mix, raw_dir, rng, config, dedup_hashes,
            "mix", append=True)
        manifest["files"].extend(rows)
        totals["mixed_train"] = {"ok": ok, "skipped": skipped}

    manifest["processed_counts"] = totals
    with (raw_dir / "manifest.json").open("w") as output:
        json.dump(manifest, output, indent=2, sort_keys=True)
    print(json.dumps({
        "raw_dir": str(raw_dir),
        "split_counts": manifest["split_counts"],
        "processed_counts": totals,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

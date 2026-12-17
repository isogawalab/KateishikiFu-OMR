#!/usr/bin/env python3
"""既存MusicBERT評価モジュールを利用してpitch候補を出力する．"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def _patch_numpy_aliases():
    for name, value in {
        "bool": bool,
        "float": float,
        "int": int,
        "object": object,
    }.items():
        if not hasattr(np, name):
            setattr(np, name, value)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--musicbert-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def load_evaluator(repo_root: Path):
    _patch_numpy_aliases()
    sys.path.insert(0, str(repo_root))
    path = repo_root / "evaluation" / "eval_masked_midi.py"
    spec = importlib.util.spec_from_file_location("external_musicbert_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    args = parse_args()
    evaluator = load_evaluator(args.musicbert_repo.resolve())
    torch = evaluator.torch
    device = evaluator.choose_device(args.device)
    model, dictionary = evaluator.load_model(str(args.checkpoint), device)
    records = json.loads(args.input.read_text(encoding="utf-8"))
    output = {}
    for record in records:
        source = evaluator.token_ids(record["octuple"], dictionary)
        positions = [8 + int(index) * 8 + 3 for index in record["mask_indices"]]
        model_input = source.clone()
        model_input[positions] = dictionary.index("<mask>")
        with torch.no_grad():
            logits, _ = model(model_input.unsqueeze(0).to(device))
            probabilities = torch.softmax(logits[0, positions], dim=-1)
        rows = []
        for sequence_index, probability_row in zip(record["mask_indices"], probabilities):
            pitch_candidates = []
            for pitch in sorted(set(record["allowed_pitches"])):
                token_id = dictionary.index(f"<3-{pitch}>")
                pitch_candidates.append((pitch, float(probability_row[token_id].item())))
            pitch_candidates.sort(key=lambda item: item[1], reverse=True)
            rows.append({
                "sequence_index": sequence_index,
                "candidates": [
                    {"pitch": pitch, "score": score, "rank": rank}
                    for rank, (pitch, score) in enumerate(pitch_candidates[:args.top_k], start=1)
                ],
            })
        output[str(record["id"])] = rows
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

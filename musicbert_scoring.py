"""MusicBERTによる局所擬似対数尤度の計算。"""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
from typing import Any
import numpy as np
import torch



def patch_numpy_aliases() -> None:
    for name, value in {
        "bool": bool,
        "float": float,
        "int": int,
        "object": object,
    }.items():
        if not hasattr(np, name):
            setattr(np, name, value)


def load_evaluator(repo_root: Path):
    patch_numpy_aliases()
    sys.path.insert(0, str(repo_root))
    path = repo_root / "evaluation" / "eval_masked_midi.py"
    spec = importlib.util.spec_from_file_location("external_musicbert_evaluator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evaluator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_octuple(items: list[dict[str, Any]], symbol_to_pitch: dict[str, int], defaults: dict[str, int]) -> list[list[int]]:
    cell_offsets: dict[int, int] = {}
    octuple = []
    for item in items:
        cell_id = int(item["cell_id"])
        offset = cell_offsets.get(cell_id, 0)
        cell_offsets[cell_id] = offset + 1
        pitch = symbol_to_pitch.get(str(item["symbol"]), int(defaults.get("unknown_pitch", 60)))
        octuple.append(
            [
                min(255, cell_id - 1),
                min(127, offset * 16),
                int(defaults["program"]),
                int(pitch),
                int(defaults["duration"]),
                int(defaults["velocity"]),
                int(defaults["time_signature"]),
                int(defaults["tempo"]),
            ]
        )
    return octuple


def pitch_mapped_indices(items: list[dict[str, Any]], symbol_to_pitch: dict[str, int]) -> set[int]:
    return {index for index, item in enumerate(items) if str(item["symbol"]) in symbol_to_pitch}


def neighbor_indices(index: int, length: int, mapped: set[int], window: int) -> list[int]:
    start = max(0, index - window)
    end = min(length - 1, index + window)
    return [i for i in range(start, end + 1) if i != index and i in mapped]


def token_ids(evaluator, encoding: list[list[int]], dictionary) -> torch.Tensor:
    return evaluator.token_ids(encoding, dictionary)


def score_targets(
    evaluator,
    model,
    dictionary,
    device: torch.device,
    items: list[dict[str, Any]],
    symbol_to_pitch: dict[str, int],
    defaults: dict[str, int],
    target_indices: list[int],
) -> tuple[float, int]:
    if not target_indices:
        return float("nan"), 0
    octuple = make_octuple(items, symbol_to_pitch, defaults)
    source = token_ids(evaluator, octuple, dictionary)
    mask_id = dictionary.index("<mask>")
    batch = []
    positions = []
    token_ids_for_targets = []
    for index in target_indices:
        symbol = str(items[index]["symbol"])
        if symbol not in symbol_to_pitch:
            continue
        position = 8 + index * 8 + 3
        row = source.clone()
        row[position] = mask_id
        batch.append(row)
        positions.append(position)
        token_ids_for_targets.append(dictionary.index(f"<3-{symbol_to_pitch[symbol]}>"))
    if not batch:
        return float("nan"), 0
    batch_tensor = torch.stack(batch).to(device)
    with torch.no_grad():
        logits, _ = model(batch_tensor)
        log_probs = torch.log_softmax(logits, dim=-1)
    values = []
    for row_index, (position, token_id) in enumerate(zip(positions, token_ids_for_targets)):
        values.append(float(log_probs[row_index, position, token_id].item()))
    return sum(values) / len(values), len(values)

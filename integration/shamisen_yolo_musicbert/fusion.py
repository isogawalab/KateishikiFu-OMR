"""YOLO confidenceとMusicBERT確率を統合する．"""

import math
from typing import Dict, List

from .models import SequenceItem


def apply_fusion(
    sequence: List[SequenceItem],
    lm_rows: List[Dict],
    pitch_to_symbol: Dict[int, str],
    class_count: int,
    config: Dict,
) -> None:
    floor = float(config.get("probability_floor", 1.0e-8))
    yolo_weight = float(config.get("yolo_weight", 1.0))
    lm_weight = float(config.get("musicbert_weight", 1.0))
    masked_only = bool(config.get("correct_masked_only", True))
    rows_by_index = {int(row["sequence_index"]): row for row in lm_rows}
    for index, item in enumerate(sequence):
        if masked_only and not item.masked:
            continue
        row = rows_by_index.get(index)
        if row is None:
            continue
        best_symbol = item.symbol
        best_score = float("-inf")
        item.lm_candidates = []
        for candidate in row["candidates"]:
            symbol = pitch_to_symbol.get(int(candidate["pitch"]))
            if symbol is None:
                continue
            lm_probability = max(floor, float(candidate["score"]))
            if symbol == item.symbol:
                yolo_probability = max(floor, item.confidence)
            else:
                remaining = max(floor, 1.0 - item.confidence)
                yolo_probability = max(floor, remaining / max(1, class_count - 1))
            score = (
                yolo_weight * math.log(yolo_probability)
                + lm_weight * math.log(lm_probability)
            )
            item.lm_candidates.append({
                "symbol": symbol,
                "pitch": int(candidate["pitch"]),
                "musicbert_score": lm_probability,
                "fusion_score": score,
                "rank": int(candidate["rank"]),
            })
            if score > best_score:
                best_score = score
                best_symbol = symbol
        item.final_symbol = best_symbol


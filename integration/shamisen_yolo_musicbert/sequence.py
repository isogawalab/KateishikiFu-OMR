"""bbox中心をセルへ割り当て，記号列へ変換する．"""

from collections import defaultdict
from typing import Dict, Iterable, List

from .models import Detection, SequenceItem


def assign_cell_id(detection: Detection, rows: int, columns: int) -> int:
    # 右上を1として，下方向，次に左方向へ進みます．
    column = min(columns - 1, max(0, int(detection.x_center * columns)))
    row = min(rows - 1, max(0, int(detection.y_center * rows)))
    return (columns - 1 - column) * rows + row + 1


def to_sequence(
    detections: Iterable[Detection],
    rows: int,
    columns: int,
    confidence_threshold: float,
) -> List[SequenceItem]:
    cells: Dict[int, List[Detection]] = defaultdict(list)
    for detection in detections:
        detection.cell_id = assign_cell_id(detection, rows, columns)
        cells[detection.cell_id].append(detection)

    result = []
    for cell_id in sorted(cells):
        # 同一セル内は上から下，同じ高さなら右から左へ並べます．
        ordered = sorted(cells[cell_id], key=lambda item: (item.y_center, -item.x_center))
        for item in ordered:
            result.append(SequenceItem(
                image_id=item.image_id,
                class_id=item.class_id,
                symbol=item.symbol,
                confidence=item.confidence,
                cell_id=cell_id,
                x_center=item.x_center,
                y_center=item.y_center,
                masked=item.confidence < confidence_threshold,
                final_symbol=item.symbol,
            ))
    return result


def make_octuple(sequence: List[SequenceItem], symbol_to_pitch: Dict[str, int], defaults: Dict[str, int]):
    octuple = []
    mask_indices = []
    cell_offsets: Dict[int, int] = defaultdict(int)
    for index, item in enumerate(sequence):
        offset = cell_offsets[item.cell_id]
        cell_offsets[item.cell_id] += 1
        position = min(127, offset * 16)
        pitch = symbol_to_pitch.get(item.symbol)
        if pitch is None:
            pitch = int(defaults.get("unknown_pitch", 60))
            # MusicBERTのpitch候補から元記号へ戻せない記号は補正しません．
            item.masked = False
        octuple.append([
            min(255, item.cell_id - 1),
            position,
            int(defaults["program"]),
            int(pitch),
            int(defaults["duration"]),
            int(defaults["velocity"]),
            int(defaults["time_signature"]),
            int(defaults["tempo"]),
        ])
        if item.masked:
            mask_indices.append(index)
    return octuple, mask_indices

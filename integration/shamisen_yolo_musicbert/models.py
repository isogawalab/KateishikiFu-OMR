"""パイプライン内で共有するデータ構造．"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Detection:
    image_id: str
    class_id: int
    symbol: str
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float
    cell_id: int = 0


@dataclass
class SequenceItem:
    image_id: str
    class_id: int
    symbol: str
    confidence: float
    cell_id: int
    x_center: float
    y_center: float
    masked: bool = False
    lm_candidates: List[Dict[str, float]] = field(default_factory=list)
    final_symbol: str = ""


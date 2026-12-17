"""系列accuracy，macro F1，edit distanceを計算する．"""

from collections import defaultdict
from typing import Dict, List, Tuple


def align(reference: List[str], hypothesis: List[str]) -> List[Tuple[str, str]]:
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    costs = [[0] * columns for _ in range(rows)]
    back = [[""] * columns for _ in range(rows)]
    for i in range(1, rows):
        costs[i][0], back[i][0] = i, "delete"
    for j in range(1, columns):
        costs[0][j], back[0][j] = j, "insert"
    for i in range(1, rows):
        for j in range(1, columns):
            choices = [
                (costs[i - 1][j] + 1, "delete"),
                (costs[i][j - 1] + 1, "insert"),
                (costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]), "match"),
            ]
            costs[i][j], back[i][j] = min(choices, key=lambda item: item[0])
    aligned = []
    i, j = len(reference), len(hypothesis)
    while i or j:
        operation = back[i][j]
        if operation == "match":
            aligned.append((reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif operation == "delete":
            aligned.append((reference[i - 1], ""))
            i -= 1
        else:
            aligned.append(("", hypothesis[j - 1]))
            j -= 1
    return list(reversed(aligned))


def sequence_metrics(reference: List[str], hypothesis: List[str]) -> Dict[str, float]:
    aligned = align(reference, hypothesis)
    matches = sum(expected == predicted for expected, predicted in aligned if expected and predicted)
    edit_distance = sum(expected != predicted for expected, predicted in aligned)
    labels = sorted(set(reference) | set(hypothesis))
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for expected, predicted in aligned:
        if expected == predicted and expected:
            counts[expected]["tp"] += 1
        else:
            if expected:
                counts[expected]["fn"] += 1
            if predicted:
                counts[predicted]["fp"] += 1
    f1_values = []
    for label in labels:
        item = counts[label]
        denominator = 2 * item["tp"] + item["fp"] + item["fn"]
        f1_values.append(2 * item["tp"] / denominator if denominator else 0.0)
    tp = sum(item["tp"] for item in counts.values())
    fp = sum(item["fp"] for item in counts.values())
    fn = sum(item["fn"] for item in counts.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": matches / max(1, len(aligned)),
        "macro_f1": sum(f1_values) / max(1, len(f1_values)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ser": edit_distance / max(1, len(reference)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "edit_distance": edit_distance,
        "normalized_edit_distance": edit_distance / max(1, len(reference)),
        "reference_length": len(reference),
        "hypothesis_length": len(hypothesis),
    }


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {
            "accuracy": 0.0, "macro_f1": 0.0, "precision": 0.0, "recall": 0.0,
            "f1": 0.0, "ser": 0.0, "edit_distance": 0, "normalized_edit_distance": 0.0,
        }
    tp = sum(row.get("tp", 0) for row in rows)
    fp = sum(row.get("fp", 0) for row in rows)
    fn = sum(row.get("fn", 0) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    reference_length = sum(row.get("reference_length", 0) for row in rows)
    edit_distance = int(sum(row["edit_distance"] for row in rows))
    return {
        "accuracy": sum(row["accuracy"] for row in rows) / len(rows),
        "macro_f1": sum(row["macro_f1"] for row in rows) / len(rows),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ser": edit_distance / max(1, reference_length),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "edit_distance": edit_distance,
        "normalized_edit_distance": sum(row["normalized_edit_distance"] for row in rows) / len(rows),
    }

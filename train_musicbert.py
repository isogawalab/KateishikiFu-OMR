#!/usr/bin/env python3
"""Fine-tune MusicBERT with checkpoint writes only at the final update."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--python", type=Path, required=True)
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--epochs", type=int, default=100)
    a = p.parse_args()
    wrapper = a.repo / "evaluation" / "fairseq_musicbert_train.py"
    a.output.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(a.python), str(wrapper), str(a.data), "--user-dir", "musicbert",
        "--restore-file", str(a.checkpoint), "--reset-optimizer", "--reset-dataloader",
        "--reset-meters", "--task", "masked_lm", "--criterion", "masked_lm",
        "--arch", "musicbert_base", "--sample-break-mode", "complete",
        "--tokens-per-sample", "8192", "--num-workers", "0", "--optimizer", "adam",
        "--adam-betas", "(0.9,0.98)", "--adam-eps", "1e-6", "--clip-norm", "0.0",
        "--lr-scheduler", "polynomial_decay", "--lr", "0.00005", "--warmup-updates", "10",
        "--total-num-update", str(a.updates), "--dropout", "0.1", "--attention-dropout", "0.1",
        "--weight-decay", "0.01", "--batch-size", "2", "--update-freq", "1",
        "--max-update", str(a.updates), "--max-epoch", str(a.epochs), "--seed", "42",
        "--log-format", "simple", "--log-interval", "1", "--save-dir", str(a.output),
        "--save-interval", "1000", "--save-interval-updates", str(a.updates),
        "--keep-interval-updates", "1", "--no-epoch-checkpoints", "--disable-validation",
    ]
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    subprocess.run(cmd, cwd=a.repo, env=env, check=True)


if __name__ == "__main__":
    main()

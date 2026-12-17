#!/usr/bin/env python
"""Run fairseq-train with MusicBERT registered.

Fairseq 0.10.2's dataclass argparse glue can treat ``Optional[str]`` as an
argument type on newer Python versions. That breaks flags like
``--user-dir musicbert`` and ``--batch-size 2``. This wrapper normalizes those
dataclass field annotations before delegating to fairseq.
"""

from __future__ import annotations

import sys
import types
import os
from pathlib import Path
from typing import Union, get_args, get_origin

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _patch_numpy_legacy_aliases() -> None:
    """Restore aliases removed in NumPy 1.24 for Fairseq 0.10.x."""
    import numpy as np

    if "float" not in np.__dict__:
        np.float = float
    if "int" not in np.__dict__:
        np.int = int


def _patch_torch_load_weights_only() -> None:
    import torch

    original_load = torch.load

    def load_with_legacy_checkpoint_default(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = load_with_legacy_checkpoint_default


def _unwrap_optional(annotation):
    origin = get_origin(annotation)
    if origin not in (Union, types.UnionType):
        return annotation
    args = get_args(annotation)
    non_none_args = [arg for arg in args if arg is not type(None)]
    if len(non_none_args) == 1 and len(non_none_args) != len(args):
        return non_none_args[0]
    return annotation


def _patch_fairseq_optional_dataclasses() -> None:
    import fairseq.dataclass.data_class as data_class
    from fairseq.dataclass.utils import FairseqDataclass

    for value in vars(data_class).values():
        if not isinstance(value, type) or not issubclass(value, FairseqDataclass):
            continue
        for field in getattr(value, "__dataclass_fields__", {}).values():
            field.type = _unwrap_optional(field.type)


def _init_wandb_if_requested() -> None:
    if os.environ.get("WANDB_ENABLED") != "1":
        return
    try:
        import wandb
    except ImportError as error:
        raise RuntimeError(
            "WANDB_ENABLED=1 but wandb is not installed. "
            "Install it with: python -m pip install wandb tensorboardX"
        ) from error
    wandb.init(
        project=os.environ.get("WANDB_PROJECT", "music-bert"),
        name=os.environ.get("WANDB_RUN_NAME"),
        entity=os.environ.get("WANDB_ENTITY") or None,
        sync_tensorboard=False,
        config={
            "run_name": os.environ.get("WANDB_RUN_NAME"),
            "tensorboard_logdir": os.environ.get("TENSORBOARD_LOGDIR"),
            "log_by_epoch": os.environ.get("WANDB_LOG_BY_EPOCH") == "1",
        },
    )
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("valid/*", step_metric="epoch")


def _patch_tensorboard_epoch_logging() -> None:
    """Write only epoch summaries to TensorBoard/W&B, using epoch as step."""
    if os.environ.get("WANDB_LOG_BY_EPOCH") != "1":
        return

    from fairseq.logging.progress_bar import TensorboardProgressBarWrapper
    from fairseq.logging.meters import AverageMeter
    from numbers import Number

    def wandb_stats(stats, tag, epoch):
        if os.environ.get("WANDB_ENABLED") != "1":
            return
        import torch
        import wandb

        values = {"epoch": epoch}
        prefix = tag or "metrics"
        for key, value in stats.items():
            if key == "num_updates":
                continue
            if isinstance(value, AverageMeter):
                value = value.avg
            elif torch.is_tensor(value) and value.numel() == 1:
                value = value.item()
            if isinstance(value, Number):
                values[f"{prefix}/{key}"] = value
        wandb.log(values)

    def log(self, stats, tag=None, step=None):
        # Keep console progress, but do not forward per-update values to W&B.
        self.wrapped_bar.log(stats, tag=tag, step=step)

    def print_epoch(self, stats, tag=None, step=None):
        epoch = getattr(self.wrapped_bar, "epoch", None)
        if epoch is None:
            epoch = stats.get("epoch", step)
        epoch = int(epoch)
        self._log_to_tensorboard(stats, tag=tag, step=epoch)
        wandb_stats(stats, tag, epoch)
        self.wrapped_bar.print(stats, tag=tag, step=step)

    TensorboardProgressBarWrapper.log = log
    TensorboardProgressBarWrapper.print = print_epoch


_patch_numpy_legacy_aliases()
_patch_torch_load_weights_only()
_patch_fairseq_optional_dataclasses()
_patch_tensorboard_epoch_logging()
_init_wandb_if_requested()
import musicbert  # noqa: F401
from fairseq_cli.train import cli_main


def _strip_user_dir(argv: list[str]) -> list[str]:
    cleaned: list[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--user-dir":
            index += 2
            continue
        if arg.startswith("--user-dir="):
            index += 1
            continue
        cleaned.append(arg)
        index += 1
    return cleaned


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *_strip_user_dir(sys.argv[1:])]
    sys.exit(cli_main())

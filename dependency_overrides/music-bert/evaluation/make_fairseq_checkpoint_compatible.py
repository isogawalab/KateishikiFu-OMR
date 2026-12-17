#!/usr/bin/env python3
"""Write a fairseq-0.10-compatible checkpoint copy.

Published MusicBERT checkpoints in this workspace store training arguments under
``cfg`` and leave ``args`` as ``None``.  fairseq-train 0.10 still expects
``state["args"]`` while restoring, so this script copies ``cfg.model`` there.
"""

import os
from pathlib import Path

import torch


class Config(object):
    @classmethod
    def from_env(cls):
        config = cls()
        config.input_checkpoint = os.environ["INPUT_CHECKPOINT"]
        config.output_checkpoint = os.environ.get("OUTPUT_CHECKPOINT")
        if not config.output_checkpoint:
            source = Path(config.input_checkpoint)
            config.output_checkpoint = str(
                source.with_name(source.stem + "_fairseq010" + source.suffix))
        return config


def main():
    config = Config.from_env()
    state = torch.load(config.input_checkpoint, map_location="cpu", weights_only=False)
    if state.get("args") is None:
        state["args"] = state["cfg"].model
    output = Path(config.output_checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(output))
    print(str(output))


if __name__ == "__main__":
    main()

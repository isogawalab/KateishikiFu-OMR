# Kateishiki-fu OMR

[Project page](https://isogawalab.github.io/KateishikiFu-OMR/)

Code for **Optical Music Recognition for Handwritten Kateishiki-fu Scores using Symbol Detection and Melody Completion** (ACCV 2026).
YOLO11s → MusicBERT melody completion → Keep-v2/Delete selection.

## Setup

Use separate environments for YOLO (PyTorch, Ultralytics) and MusicBERT
(Python 3.10, PyTorch, fairseq 0.10.2, NumPy, miditoolkit, mido, PyYAML, Pillow).
Install the shared dependencies in each environment:

```bash
pip install -r requirements-eval.txt
```

The required derivative MusicBERT source is being prepared for release.

## 1. Prepare data

Provide the following files. Images must have unique filename stems, with
matching YOLO labels and page MIDI. Use the class mapping in `configs/classes.yaml`.

```text
dataset/
  data.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
page-midi/                         # Matching .mid/.midi files
user-splits/folds/
  fold_1/{train,val,test}.txt
  fold_2/{train,val,test}.txt
  fold_3/{train,val,test}.txt
```

Split lists contain image filename stems. All three folds are required;
lists within each fold must be disjoint, and test pages must not repeat across folds.
The dataset, original splits, and checkpoints are not included.
MusicBERT weight distribution remains on hold pending confirmation of redistribution terms.

```bash
export DATASET=/path/to/dataset
export SPLIT_SOURCE=/path/to/user-splits
export MIDI_SOURCE=/path/to/page-midi
export MUSICBERT_REPO=/path/to/prepared-musicbert-source
export YOLO_INIT=/path/to/yolo11s.pt
export MUSICBERT_INIT=/path/to/base_fairseq010.pt
export WORK=/path/to/new-output

python prepare_splits.py --dataset "$DATASET" \
  --split-source "$SPLIT_SOURCE" --output "$WORK/splits"
```

## 2. Train

Run YOLO training in the YOLO environment. This also evaluates and exports
predictions for the validation and test sets.

```bash
python train_yolo.py --split-dir "$WORK/splits" --model "$YOLO_INIT" \
  --output-dir "$WORK/yolo" --epochs 100 --imgsz 1280 --batch 2 --device 0
```

Run MusicBERT fine-tuning in the MusicBERT environment using a fairseq-0.10-compatible
base checkpoint. This trains all three folds; validation during fine-tuning is disabled.

```bash
PYTHONNOUSERSITE=1 python prepare_musicbert.py \
  --split-root "$WORK/splits" --midi-source "$MIDI_SOURCE" \
  --musicbert-repo "$MUSICBERT_REPO" --checkpoint "$MUSICBERT_INIT" \
  --output "$WORK/musicbert" --python "$(command -v python)" \
  --fairseq-preprocess "$(command -v fairseq-preprocess)"
```

## 3. Evaluate

Run completion, selection, and test-set evaluation in the MusicBERT environment.

```bash
PYTHONNOUSERSITE=1 python run_pipeline.py \
  --protocol page --dataset "$DATASET" --split-source "$SPLIT_SOURCE" \
  --yolo-root "$WORK/yolo" --musicbert-fold-root "$WORK/musicbert" \
  --musicbert-repo "$MUSICBERT_REPO" --output "$WORK/evaluation" --device auto
```

Results are written to `$WORK/evaluation/summary.json`.
For `--protocol piece`, supply piece-grouped splits and matching trained weights.
MusicBERT pitch correction covers `ichi`–`shichi`, as in the original settings.

## Citation

```bibtex
@inproceedings{kurita2026kateishikifu,
  title     = {Optical Music Recognition for Handwritten Kateishiki-fu Scores using Symbol Detection and Melody Completion},
  author    = {Kurita, Emika and Ikeda, Wataru and Yamada, Shuhei and Suzuki, Haruyoshi and Sugimoto, Maki and Isogawa, Mariko},
  booktitle = {Asian Conference on Computer Vision (ACCV)},
  year      = {2026}
}
```

## License

[AGPL-3.0-only](LICENSE). Original third-party notices and disclaimers remain
applicable to their portions. The code license grants no rights to datasets or weights.

- [Microsoft MusicBERT](https://github.com/microsoft/muzic): MIT,
  Copyright (c) Microsoft Corporation. [License text](dependency_overrides/music-bert/LICENSE).
  MIDI preparation adapts its OctupleMIDI conversion and preprocessing.
- [fairseq](https://github.com/facebookresearch/fairseq): MIT,
  Copyright (c) Facebook, Inc. and its affiliates. [License text](LICENSES/fairseq-MIT.txt).
- [Ultralytics](https://github.com/ultralytics/ultralytics): AGPL-3.0.
  The bounding-box evaluator uses an AP calculation approach shared with
  [Ultralytics metrics](https://github.com/ultralytics/ultralytics/blob/v8.3.0/ultralytics/utils/metrics.py).

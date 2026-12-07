# HER2 Graphomer retraining and representative MD structures

This repository provides the Graphomer revision used in the HER2 computational analysis, four trained checkpoints, the curated kinetics training table, the exact frozen ESM-2 checkpoint and tokenizer files used for training, prediction replay inputs, and representative HER2–antibody MD structures. The revision is **not checkpoint-compatible** with the upstream [PPI-Graphomer](https://github.com/xiebaoshu058/ppi-graphomer) architecture. The `c1` checkpoints (seeds 42 and 2026) were selected by validation score; the `c0` checkpoints document the comparison.

## Model and replay

- `model.py`: revised pair-attention model.
- `train_graphomer.py`: retrospective training pipeline using frozen ESM-2 embeddings.
- `verify_replay.py`: loads selected weights strictly and reproduces 16 candidate predictions from `candidate_segment_features.npz`.
- `protocol.json`, `model_selection.json`, `metrics.json`, and `evaluation_predictions.csv`: parameters and retrospective evaluation output.
- `candidates.csv` and `candidate_predictions.csv`: candidate inputs and prediction table.
- [Retraining inputs release](https://github.com/glmwxw/her2-graphomer-md/releases/tag/v1.1.0): `retraining_inputs_v1.1.0.zip` contains `data/curated_kinetics.csv` (1,464 records with sequences, labels, group identifiers, and fixed split assignments: 988 train, 234 validation, 219 test, 23 historical external) and `esm150/` (the exact frozen `facebook/esm2_t30_150M_UR50D` checkpoint, configuration, tokenizer files, and upstream MIT license). Extract the ZIP into the repository root before training. The checkpoint file is 595,257,706 bytes and has SHA-256 `c3f1da8aea53bddd32c246c86168c23b9fd72341fb9db9a94436f855f5053566`.

Run with Python 3.9, PyTorch 2.1.2, NumPy 1.26.2, Transformers 4.41.1, and Matplotlib 3.9.4:

```bash
git clone https://github.com/glmwxw/her2-graphomer-md.git
cd her2-graphomer-md
# Download retraining_inputs_v1.1.0.zip from the release link above,
# then extract it here so data/ and esm150/ are in this directory.
python train_graphomer.py --root . --epochs 100 --device cuda:0
python verify_replay.py --root .
```

The verification passed on the source server: strict checkpoint load; 16 candidate rows; maximum absolute log10 prediction difference `4.76837158203125e-07` (tolerance `1e-4`). The curated source table and ESM-2 files are now included, so the reported retrospective training can be rerun from the listed inputs. Hardware, CUDA, and library differences may cause small numerical changes. This retrospective round was developed after earlier test-set inspection and is **not a fresh independent validation**. Its predictions should not be treated as experimental HER2 kinetic measurements or proof of a 20–100 nM affinity window.

## MD structures

For each of `origin`, `design6`, and `cluster68`, a multi-model PDB contains 14 frames sampled every 5 ns from 230 through 295 ns (inclusive). Three single-frame PDBs at 230, 260, and 290 ns are also provided. Coordinates were extracted from the existing GROMACS trajectories with cluster periodic-boundary treatment. These are representative coordinate trajectories, not full solvent-containing production XTC files. `design15` is omitted from this release per the data owner's instruction.

## Provenance and scope

Source: `/data/glm/graphomer_retraining/retraining_round2_20261021_093037` and `/data/glm/1n8z/analysis_20261011` on the project server. The ESM-2 files come from [Meta's ESM-2 150M model](https://huggingface.co/facebook/esm2_t30_150M_UR50D), distributed under the MIT license included in the ZIP as `esm150/LICENSE_META_ESM.txt`. The upstream PPI-Graphomer repository is a separate project; no upstream PPI-Graphomer code or pretrained weights are copied here. Structural coordinate files are research outputs and should be cited with the eventual manuscript. See `SHA256SUMS.txt` for root repository files and `SHA256SUMS_RETRAINING.txt` inside the ZIP for retraining inputs. The complete solvent-containing production XTC trajectories and the design15 trajectory are outside this repository; the released coordinate trajectories cover only origin, design6, and cluster68 as requested by the data owner.

# HER2 Graphomer retraining and representative MD structures

This repository provides the Graphomer revision used in the HER2 computational analysis, four trained checkpoints, prediction replay inputs, and representative HER2–antibody MD structures. The revision is **not checkpoint-compatible** with the upstream [PPI-Graphomer](https://github.com/xiebaoshu058/ppi-graphomer) architecture. The `c1` checkpoints (seeds 42 and 2026) were selected by validation score; the `c0` checkpoints document the comparison.

## Model and replay

- `model.py`: revised pair-attention model.
- `train_graphomer.py`: retrospective training pipeline using frozen ESM-2 embeddings.
- `verify_replay.py`: loads selected weights strictly and reproduces 16 candidate predictions from `candidate_segment_features.npz`.
- `protocol.json`, `model_selection.json`, `metrics.json`, and `evaluation_predictions.csv`: parameters and retrospective evaluation output.
- `candidates.csv` and `candidate_predictions.csv`: candidate inputs and prediction table.

Run with Python 3.9, PyTorch 2.1.2, NumPy 1.26.2, Transformers 4.41.1, and Matplotlib 3.9.4:

```bash
python verify_replay.py --root .
```

The verification passed on the source server: strict checkpoint load; 16 candidate rows; maximum absolute log10 prediction difference `4.76837158203125e-07` (tolerance `1e-4`). Full retraining requires the curated source kinetics table and ESM-2 `esm2_t30_150M_UR50D` weights, which are not redistributed here. This retrospective round was developed after earlier test-set inspection and is **not a fresh independent validation**. Its predictions should not be treated as experimental HER2 kinetic measurements or proof of a 20–100 nM affinity window.

## MD structures

For each of `origin`, `design6`, and `cluster68`, a multi-model PDB contains 14 frames sampled every 5 ns from 230 through 295 ns (inclusive). Three single-frame PDBs at 230, 260, and 290 ns are also provided. Coordinates were extracted from the existing GROMACS trajectories with cluster periodic-boundary treatment. These are representative coordinate trajectories, not full solvent-containing production XTC files. `design15` is omitted from this release per the data owner's instruction.

## Provenance and scope

Source: `/data/glm/graphomer_retraining/retraining_round2_20261021_093037` and `/data/glm/1n8z/analysis_20261011` on the project server. The upstream PPI-Graphomer repository is a separate project; no upstream code or pretrained weights are copied here. Structural coordinate files are research outputs and should be cited with the eventual manuscript. See `SHA256SUMS.txt` for file integrity.

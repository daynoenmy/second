# Week 1-2 Status

Date: 2026-05-31

## Completed

- Fixed the initial research route: public brain graph learning, starting from ABIDE-style connectome classification.
- Fixed the reproducible data interface: `.npz` with `X`, `y`, and optional `site`.
- Implemented three first-pass baselines in pure NumPy:
  - `stats_logreg`
  - `edge_logreg`
  - `population_gcn`
- Added the Nilearn ABIDE preparation path:
  - `src/prepare_abide_nilearn.py`
  - `requirements-abide.txt`
- Generated a deterministic ABIDE-like smoke-test dataset.
- Ran 5-fold x 3-repeat stratified cross-validation.
- Saved summary and fold-level results.

## Current Smoke-Test Results

These results are from synthetic ABIDE-like connectomes, not real ABIDE data. Their role is to verify that the experiment code, metrics, cross-validation, and result logging all work.

| Model | Runs | Accuracy | AUC | F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| `stats_logreg` | 15 | 0.6417 +/- 0.0834 | 0.6891 +/- 0.1121 | 0.6368 +/- 0.0896 | 0.6333 +/- 0.1105 | 0.6500 +/- 0.1077 |
| `edge_logreg` | 15 | 0.8833 +/- 0.0608 | 0.9586 +/- 0.0266 | 0.8861 +/- 0.0583 | 0.9083 +/- 0.0742 | 0.8583 +/- 0.0800 |
| `population_gcn` | 15 | 0.9062 +/- 0.0472 | 0.9698 +/- 0.0287 | 0.9044 +/- 0.0475 | 0.8875 +/- 0.0588 | 0.9250 +/- 0.0588 |

## Files Produced

- `src/brain_graph_baselines.py`: baseline runner.
- `src/prepare_abide_nilearn.py`: ABIDE PCP downloader and connectome builder through Nilearn.
- `requirements-abide.txt`: optional dependencies for the real ABIDE path.
- `data/demo_abide_like.npz`: smoke-test data.
- `data/demo_abide_like.metadata.json`: demo data generation metadata.
- `results/week1_2_demo_results.csv`: mean/std result table.
- `results/week1_2_demo_results.details.csv`: fold-level result table.
- `docs/week_1_2_protocol.md`: experiment protocol.

## Interpretation

The smoke test behaves as expected:

- graph statistics are weaker because they ignore specific ROI-to-ROI disease edges
- edge-level features are stronger because the synthetic signal is edge-localized
- the population GCN is strongest because it combines selected edge features with subject-neighborhood smoothing

This gives a usable baseline scaffold for the real ABIDE experiment.

## Week 3 Entry Checklist

Before implementing the causal/counterfactual module:

- prepare real ABIDE connectome matrices in the same `.npz` format
- recommended command: `python -X utf8 src/prepare_abide_nilearn.py --data-dir data/abide_raw --out data/abide_connectomes.npz --pipeline cpac --atlas cc200 --connectivity correlation --quality-checked`
- rerun the three baselines on real data
- select one implementation base, likely `population_gcn`
- add node/edge mask learning and counterfactual graph perturbation

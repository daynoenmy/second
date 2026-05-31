# Reproducible Brain Graph Learning Project

This workspace is set up for the first two weeks of a 3-month conference-paper plan.

## Week 1-2 Decision

- Working title: **Causal Invariant Graph Learning for Robust Brain Disorder Diagnosis**
- Primary task: binary brain-disorder classification from subject-level brain connectivity graphs.
- Primary public dataset target: **ABIDE** functional-connectivity graphs.
- Backup public dataset targets: ADNI/TADPOLE, PPMI, or other connectome matrices supported by BrainGB-style pipelines.
- Venue target: a MICCAI-style medical-imaging workshop or short-paper venue that accepts graph learning / trustworthy ML for medicine.

The first implementation goal is intentionally modest: establish a clean, reproducible baseline table before adding the causal/counterfactual module.

## What Is Implemented

The current code provides a pure NumPy baseline runner that works without PyTorch, scikit-learn, or PyG:

- `stats_logreg`: logistic regression on graph-level summary statistics.
- `edge_logreg`: logistic regression on upper-triangular edge weights.
- `population_gcn`: a transductive population-GCN baseline inspired by subject-graph disease prediction.

The script accepts `.npz` connectome data with:

- `X`: shape `[n_subjects, n_rois, n_rois]`
- `y`: binary labels, shape `[n_subjects]`
- optional `site`: acquisition/site IDs, shape `[n_subjects]`

## Quickstart

Generate a deterministic ABIDE-like demo dataset and run the three baselines:

```powershell
& 'C:\Users\intma\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 src\brain_graph_baselines.py --make-demo --data data\demo_abide_like.npz --out results\week1_2_demo_results.csv
```

## ABIDE With Nilearn

Install the optional ABIDE dependencies:

```powershell
& 'C:\Users\intma\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m pip install -r requirements-abide.txt
```

Download ABIDE PCP through Nilearn, compute CC200 functional-connectivity graphs, and save them in the project `.npz` format:

```powershell
& 'C:\Users\intma\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 src\prepare_abide_nilearn.py --data-dir data\abide_raw --out data\abide_connectomes.npz --pipeline cpac --atlas cc200 --connectivity correlation --quality-checked
```

For a smaller download smoke test, add `--n-subjects 30`.

Run the baselines on real ABIDE connectomes:

```powershell
& 'C:\Users\intma\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 src\brain_graph_baselines.py --data data\abide_connectomes.npz --out results\abide_baseline_results.csv
```

## Manual Connectome Packing

If you already have connectome matrices, pack them with a manifest:

```powershell
& 'C:\Users\intma\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 src\make_npz_from_manifest.py --manifest data\manifest.csv --out data\abide_connectomes.npz
```

The manifest must contain:

```csv
subject_id,label,matrix_path,site
sub001,0,connectomes\sub001.csv,site_a
sub002,1,connectomes\sub002.csv,site_b
```

## Expected Week 1-2 Deliverables

- Dataset choice and venue target: documented in `docs/week_1_2_protocol.md`.
- Baseline code: `src/brain_graph_baselines.py`.
- First smoke-test result table: `results/week1_2_demo_results.csv`.
- Fold-level raw records: `results/week1_2_demo_results.details.csv`.

## Next Step

Replace the demo `.npz` with real ABIDE functional connectivity matrices, then rerun the same command to obtain the first real baseline table.

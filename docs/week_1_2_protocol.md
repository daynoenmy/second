# Week 1-2 Protocol

## Research Direction

The target direction follows the supplied Parkinson's/QSM paper:

- medicine + graph learning
- weak or coarse supervision
- graph-level disease or symptom classification
- interpretable node/edge importance
- robustness against spurious correlations

The 3-month paper should avoid private QSM data as the only evidence. The first reproducible route is to use public brain-connectivity data and add a causal/counterfactual graph module after the baselines are stable.

## Proposed Paper Topic

**Causal Invariant Graph Learning for Robust Brain Disorder Diagnosis**

Core hypothesis:

> A classifier that is forced to rely on stable causal subgraphs should be more robust across data splits and acquisition-site shifts than a standard brain-network GNN.

## Dataset Decision

Primary dataset:

- **ABIDE** functional-connectivity graphs.
- Reason: public, widely used in brain graph learning, supported by many existing baselines.
- Initial task: ASD vs control classification.
- Download/preparation route: `src/prepare_abide_nilearn.py`, using `nilearn.datasets.fetch_abide_pcp`.
- Default preprocessing choice: CPAC pipeline, CC200 ROI time series, correlation connectomes, quality-checked subjects only.

Backup datasets:

- ADNI or TADPOLE for Alzheimer's disease.
- PPMI for Parkinson's disease if access and preprocessing are ready.

## Baseline Decision

The first two weeks use three baselines:

1. `stats_logreg`
   - Fast sanity baseline on graph statistics.
   - Tells whether there is an obvious dataset signal.

2. `edge_logreg`
   - Strong non-GNN baseline using all connectome edges.
   - Useful because many brain-network datasets are small.

3. `population_gcn`
   - Subject-level graph baseline.
   - Each subject is a node; subject features are selected connectome edges; kNN forms the population graph.

These three baselines are deliberately simple and reproducible. Later work can add BrainGB, BrainGNN, FBNetGen, or Brain Network Transformer as stronger references once the environment and real ABIDE files are ready.

## Evaluation Protocol

Use repeated stratified cross-validation:

- default: 5 folds x 3 repeats
- metrics: accuracy, balanced accuracy, AUC, F1, sensitivity, specificity
- report: mean +/- std

For the actual paper, increase to:

- 5 folds x 10 repeats
- fixed random seeds
- paired significance tests against the strongest baseline

## Week 1-2 Completion Criteria

Done when:

- the data format is fixed
- at least three baselines run from one command
- a result CSV is generated
- fold-level raw records are saved
- the next experiment can swap demo data for ABIDE without code changes

## Week 3 Entry Criteria

Before starting the causal module:

- real ABIDE `.npz` data exists under `data/`
- first real baseline table exists under `results/`
- one baseline is selected as the implementation base for the new method

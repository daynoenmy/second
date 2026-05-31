from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Any

import numpy as np


ATLAS_TO_DERIVATIVE = {
    "aal": "rois_aal",
    "cc200": "rois_cc200",
    "cc400": "rois_cc400",
    "dosenbach160": "rois_dosenbach160",
    "ez": "rois_ez",
    "ho": "rois_ho",
    "tt": "rois_tt",
}


def import_nilearn() -> tuple[Any, Any]:
    try:
        from nilearn import datasets
        from nilearn.connectome import ConnectivityMeasure
    except ImportError as exc:
        raise SystemExit(
            "Nilearn is not installed. Install the ABIDE dependencies first:\n"
            "  pip install -r requirements-abide.txt\n"
            "or:\n"
            "  pip install nilearn pandas scikit-learn scipy joblib nibabel requests"
        ) from exc
    return datasets, ConnectivityMeasure


def as_column(data: Any, name: str) -> np.ndarray:
    if hasattr(data, "__getitem__"):
        try:
            return np.asarray(data[name])
        except Exception:
            pass
    raise KeyError(f"Phenotypic table does not contain column {name!r}.")


def load_roi_timeseries(path: str) -> np.ndarray:
    try:
        ts = np.loadtxt(path)
    except ValueError:
        ts = np.genfromtxt(path, delimiter=",")
    ts = np.asarray(ts, dtype=np.float64)
    if ts.ndim != 2:
        raise ValueError(f"ROI time series must be 2D: {path}")
    finite_rows = np.isfinite(ts).all(axis=1)
    ts = ts[finite_rows]
    if ts.shape[0] < 2 or ts.shape[1] < 2:
        raise ValueError(f"ROI time series is too small after cleanup: {path}")
    return ts


def write_subject_manifest(path: str, subject_ids: np.ndarray, labels: np.ndarray, sites: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["subject_id", "label", "site"])
        writer.writeheader()
        for subject_id, label, site in zip(subject_ids, labels, sites):
            writer.writerow({"subject_id": subject_id, "label": int(label), "site": site})


def save_phenotypic_csv(path: str, phenotypic: Any) -> None:
    if hasattr(phenotypic, "to_csv"):
        phenotypic.to_csv(path, index=False)
        return
    arr = np.asarray(phenotypic)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerows(arr.tolist())


def fetch_abide(args: argparse.Namespace) -> None:
    datasets, ConnectivityMeasure = import_nilearn()

    derivative = ATLAS_TO_DERIVATIVE[args.atlas]
    abide = datasets.fetch_abide_pcp(
        data_dir=args.data_dir,
        n_subjects=args.n_subjects,
        pipeline=args.pipeline,
        band_pass_filtering=args.band_pass_filtering,
        global_signal_regression=args.global_signal_regression,
        derivatives=[derivative],
        quality_checked=args.quality_checked,
        verbose=args.verbose,
    )

    roi_files = list(getattr(abide, derivative))
    phenotypic = abide.phenotypic
    dx_group = as_column(phenotypic, "DX_GROUP").astype(int)
    labels = (dx_group == 1).astype(np.int64)
    subject_ids = as_column(phenotypic, "SUB_ID").astype(str)
    sites = as_column(phenotypic, "SITE_ID").astype(str)

    if len(roi_files) != len(labels):
        raise ValueError(
            f"Mismatch between ROI files ({len(roi_files)}) and phenotypic rows ({len(labels)})."
        )

    ts_list = []
    keep_idx = []
    for idx, path in enumerate(roi_files):
        try:
            ts_list.append(load_roi_timeseries(path))
            keep_idx.append(idx)
        except ValueError as exc:
            if args.strict:
                raise
            print(f"Skipping subject {subject_ids[idx]}: {exc}")

    if not ts_list:
        raise ValueError("No usable ROI time series were loaded.")

    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    labels = labels[keep_idx]
    subject_ids = subject_ids[keep_idx]
    sites = sites[keep_idx]

    connectivity = ConnectivityMeasure(kind=args.connectivity, standardize=args.standardize)
    graphs = connectivity.fit_transform(ts_list)
    graphs = np.asarray(graphs, dtype=np.float64)
    graphs = np.nan_to_num(graphs, nan=0.0, posinf=0.0, neginf=0.0)
    for graph in graphs:
        np.fill_diagonal(graph, 0.0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        X=graphs,
        y=labels,
        site=sites,
        subject_id=subject_ids,
        atlas=args.atlas,
        derivative=derivative,
        pipeline=args.pipeline,
        connectivity=args.connectivity,
    )

    manifest_path = os.path.splitext(args.out)[0] + ".subjects.csv"
    phenotypic_path = os.path.splitext(args.out)[0] + ".phenotypic.csv"
    metadata_path = os.path.splitext(args.out)[0] + ".metadata.json"
    write_subject_manifest(manifest_path, subject_ids, labels, sites)
    save_phenotypic_csv(phenotypic_path, phenotypic)
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "source": "nilearn.datasets.fetch_abide_pcp",
                "data_dir": args.data_dir,
                "n_subjects_requested": args.n_subjects,
                "n_subjects_saved": int(len(labels)),
                "pipeline": args.pipeline,
                "atlas": args.atlas,
                "derivative": derivative,
                "connectivity": args.connectivity,
                "quality_checked": args.quality_checked,
                "band_pass_filtering": args.band_pass_filtering,
                "global_signal_regression": args.global_signal_regression,
                "label_mapping": {"1": "ASD", "0": "Control"},
                "shape": list(graphs.shape),
            },
            fh,
            indent=2,
        )

    print(f"Wrote connectomes: {args.out}")
    print(f"Shape: {graphs.shape}")
    print(f"Labels: ASD={int(np.sum(labels == 1))}, Control={int(np.sum(labels == 0))}")
    print(f"Wrote subjects: {manifest_path}")
    print(f"Wrote phenotypic table: {phenotypic_path}")
    print(f"Wrote metadata: {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ABIDE PCP with Nilearn and save connectomes for graph baselines."
    )
    parser.add_argument("--data-dir", default="data/abide_raw")
    parser.add_argument("--out", default="data/abide_connectomes.npz")
    parser.add_argument("--n-subjects", type=int, default=None)
    parser.add_argument("--pipeline", choices=["ccs", "cpac", "dparsf", "niak"], default="cpac")
    parser.add_argument("--atlas", choices=sorted(ATLAS_TO_DERIVATIVE), default="cc200")
    parser.add_argument(
        "--connectivity",
        choices=["correlation", "partial correlation", "tangent", "covariance", "precision"],
        default="correlation",
    )
    parser.add_argument("--quality-checked", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--band-pass-filtering", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--global-signal-regression", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--standardize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()
    fetch_abide(args)


if __name__ == "__main__":
    main()

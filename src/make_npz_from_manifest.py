from __future__ import annotations

import argparse
import csv
import os

import numpy as np


def read_matrix(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        matrix = np.load(path)
    elif ext in {".csv", ".txt"}:
        matrix = np.loadtxt(path, delimiter=",")
    else:
        raise ValueError(f"Unsupported matrix file type: {path}")
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Matrix must be square: {path}")
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack connectome matrices into the project .npz format.")
    parser.add_argument("--manifest", required=True, help="CSV with columns: subject_id,label,matrix_path[,site]")
    parser.add_argument("--out", required=True, help="Output .npz path.")
    args = parser.parse_args()

    rows = []
    with open(args.manifest, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"subject_id", "label", "matrix_path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError("Manifest has no rows.")

    base_dir = os.path.dirname(os.path.abspath(args.manifest))
    graphs = []
    labels = []
    sites = []
    subject_ids = []
    for row in rows:
        matrix_path = row["matrix_path"]
        if not os.path.isabs(matrix_path):
            matrix_path = os.path.join(base_dir, matrix_path)
        graphs.append(read_matrix(matrix_path))
        labels.append(int(row["label"]))
        sites.append(row.get("site", ""))
        subject_ids.append(row["subject_id"])

    shapes = {graph.shape for graph in graphs}
    if len(shapes) != 1:
        raise ValueError(f"All matrices must have the same shape, found: {sorted(shapes)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        X=np.stack(graphs, axis=0),
        y=np.asarray(labels, dtype=np.int64),
        site=np.asarray(sites),
        subject_id=np.asarray(subject_ids),
    )
    print(f"Wrote {args.out}: {len(graphs)} subjects, matrix shape {graphs[0].shape}")


if __name__ == "__main__":
    main()

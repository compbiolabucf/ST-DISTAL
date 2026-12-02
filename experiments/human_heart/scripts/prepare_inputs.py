#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import load_config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_header(path: Path) -> list[str]:
    with path.open() as handle:
        return handle.readline().rstrip("\n").split("\t")[1:]


def marker_panel(counts: sp.csr_matrix, labels: np.ndarray, genes: np.ndarray,
                 top_n: int, min_fraction: float) -> tuple[list[str], pd.DataFrame]:
    library = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(1e4, library, out=np.zeros_like(library, dtype=float), where=library > 0)
    normalized = sp.diags(scale) @ counts.astype(float)
    normalized.data = np.log1p(normalized.data)
    cell_types = pd.unique(labels)
    means, fractions = {}, {}
    binary = counts.copy()
    binary.data = np.ones_like(binary.data)
    for cell_type in cell_types:
        mask = labels == cell_type
        means[cell_type] = np.asarray(normalized[mask].mean(axis=0)).ravel()
        fractions[cell_type] = np.asarray(binary[mask].mean(axis=0)).ravel()
    means_df = pd.DataFrame(means, index=genes)
    rows, selected = [], []
    for cell_type in cell_types:
        other_max = means_df.drop(columns=[cell_type]).max(axis=1)
        score = means_df[cell_type] - other_max
        eligible = np.asarray(fractions[cell_type]) >= min_fraction
        ranked = score[eligible].sort_values(ascending=False).head(top_n)
        selected.extend(ranked.index)
        for rank, (gene, value) in enumerate(ranked.items(), 1):
            rows.append({"cell_type": cell_type, "rank": rank, "gene": gene,
                         "mean_log_expression_difference": value,
                         "within_type_detection_fraction": fractions[cell_type][np.where(genes == gene)[0][0]]})
    return sorted(set(selected)), pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/default.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    processed = Path(cfg["data"]["processed_root"])
    source = Path(cfg["data"]["source_root"])
    out = Path(cfg["data"]["prepared_input_root"])
    shared = out / "shared" / "sc_data"
    sections_out = out / "sections"
    if (out / "PREPARED").exists() and not args.overwrite:
        raise SystemExit(f"Inputs already prepared at {out}. Use --overwrite to rebuild.")
    shared.mkdir(parents=True, exist_ok=True)
    sections_out.mkdir(parents=True, exist_ok=True)

    sections = pd.read_csv(processed / "section_summary.tsv", sep="\t").sort_values("section_number")
    section_paths = {row.section: processed / "sections" / row.section for row in sections.itertuples()}
    gene_sets = [set(read_header(path / "ST_data.tsv")) for path in section_paths.values()]

    sc = ad.read_h5ad(source / "all_cells_count_filtered_matrix.h5ad")
    sc_meta = pd.read_csv(source / "all_cells_meta_data_filtered.tsv", sep="\t", index_col=0)
    if list(sc.obs_names) != list(sc_meta.index):
        raise ValueError("Single-cell H5AD and metadata do not align")
    all_section_genes = set.intersection(*gene_sets)
    common_genes = [gene for gene in sc.var_names if gene in all_section_genes]
    if not common_genes:
        raise ValueError("No genes are shared by the reference and all 19 sections")

    rng = np.random.default_rng(cfg["project"]["seed"])
    selected_cells = []
    cap = cfg["reference"]["max_cells_per_type"]
    for _, ids in sc_meta.groupby("celltype", sort=False).groups.items():
        ids = np.asarray(list(ids))
        take = min(len(ids), cap) if cap is not None else len(ids)
        selected_cells.extend(rng.choice(ids, size=take, replace=False).tolist())
    selected_cells = sorted(selected_cells)
    cell_idx = sc.obs_names.get_indexer(selected_cells)
    gene_idx = sc.var_names.get_indexer(common_genes)
    counts = sc.X[cell_idx][:, gene_idx]
    counts = sp.csr_matrix(counts)
    labels = sc_meta.loc[selected_cells, "celltype"].to_numpy()
    markers, marker_table = marker_panel(
        counts, labels, np.asarray(common_genes),
        cfg["reference"]["marker_genes_per_type"],
        cfg["reference"]["min_within_type_fraction"],
    )
    marker_idx = pd.Index(common_genes).get_indexer(markers)
    sc_selected = pd.DataFrame(counts[:, marker_idx].toarray().astype(np.int32),
                               index=selected_cells, columns=markers)
    sc_selected.to_csv(shared / "sc_data.tsv", sep="\t")
    sc_meta.loc[selected_cells, ["celltype"]].rename(columns={"celltype": "cell_type"}).to_csv(
        shared / "sc_label.tsv", sep="\t"
    )
    sc_meta.loc[selected_cells].to_csv(shared / "sc_metadata.tsv", sep="\t")
    pd.Series(markers).to_csv(shared / "marker_genes.tsv", index=False, header=False)
    marker_table.to_csv(shared / "marker_genes_by_cell_type.tsv", sep="\t", index=False)

    manifest_rows = []
    marker_set = set(markers)
    for row in sections.itertuples(index=False):
        source_dir = section_paths[row.section]
        target = sections_out / row.section / "ST_data"
        target.mkdir(parents=True, exist_ok=True)
        expression = pd.read_csv(source_dir / "ST_data.tsv", sep="\t", index_col=0,
                                 usecols=lambda x: x == "" or x.startswith("Unnamed:") or x in marker_set)
        # pandas' callable usecols can omit an unnamed index column on some versions.
        if expression.shape[1] != len(markers):
            expression = pd.read_csv(source_dir / "ST_data.tsv", sep="\t", index_col=0)[markers]
        else:
            expression = expression[markers]
        expression.to_csv(target / "ST_data.tsv", sep="\t")
        shutil.copy2(source_dir / "coordinates.csv", target / "coordinates.csv")
        shutil.copy2(source_dir / "metadata.tsv", target / "metadata.tsv")
        coords = pd.read_csv(target / "coordinates.csv", index_col=0)
        if not expression.index.equals(coords.index):
            raise ValueError(f"Expression/coordinate mismatch for {row.section}")
        manifest_rows.append({
            "section_number": int(row.section_number), "section": row.section,
            "developmental_stage": row.developmental_stage, "spots": len(expression),
            "marker_genes": len(markers), "input_dir": str(target),
        })
        print(f"Prepared {row.section}: {len(expression)} spots x {len(markers)} markers", flush=True)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out / "section_manifest.tsv", sep="\t", index=False)
    audit = {
        "sections": 19,
        "stages": manifest.groupby("developmental_stage").size().to_dict(),
        "spatial_spots": int(manifest.spots.sum()),
        "reference_cells": len(selected_cells),
        "reference_cells_by_type": sc_meta.loc[selected_cells, "celltype"].value_counts().to_dict(),
        "genes_shared_by_all_sections_and_reference": len(common_genes),
        "selected_marker_genes": len(markers),
        "source_files": {
            "spatial_h5ad": {"path": str(source / "filtered_matrix_ST.h5ad"),
                             "sha256": sha256(source / "filtered_matrix_ST.h5ad")},
            "single_cell_h5ad": {"path": str(source / "all_cells_count_filtered_matrix.h5ad"),
                                 "sha256": sha256(source / "all_cells_count_filtered_matrix.h5ad")},
        },
    }
    (out / "input_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    (out / "PREPARED").write_text("ST-DISTAL heart inputs prepared successfully.\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()

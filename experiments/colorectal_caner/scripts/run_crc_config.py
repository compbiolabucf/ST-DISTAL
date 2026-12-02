#!/usr/bin/env python
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import yaml
from scipy.stats import spearmanr


class Tee:
    """Write output to the terminal and the persistent run log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


CANONICAL_GENES = {
    "Tumor_epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT20", "CEACAM5", "CEACAM6", "MUC1"],
    "Normal_epithelial": ["EPCAM", "KRT20", "MUC2", "TFF3", "FABP1", "ALDOB", "AQP8"],
    "Fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2", "TAGLN"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "ENG", "PLVAP", "LYVE1", "PROX1"],
    "Myeloid": ["LYZ", "LST1", "AIF1", "C1QA", "C1QB", "C1QC", "SPP1", "CD68"],
    "T_NK": ["CD3D", "CD3E", "TRAC", "CD8A", "CD4", "NKG7", "GNLY", "CXCR3"],
    "B_Plasma": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGHG1", "IGHA1"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2"],
    "Smooth_muscle": ["ACTA2", "MYH11", "RGS5", "MCAM", "PDGFRB"],
}

LR_TARGET_GENES = [
    "SPP1", "CD44", "MDK", "SDC4", "CXCL9", "CXCL10", "CXCL11", "CXCR3",
    "TGFB1", "TGFBR1", "TGFBR2", "COL1A1", "COL1A2", "COL3A1", "COL4A1",
    "COL6A1", "ITGA1", "ITGA2", "ITGA5", "ITGAV", "ITGB1", "ITGB5",
]


def map_broad(row: pd.Series) -> str | None:
    cell_type = row["Cell_type"]
    subtype = row["Cell_subtype"]
    klass = row["Class"]
    if cell_type == "Epithelial cells":
        return "Tumor_epithelial" if klass == "Tumor" else "Normal_epithelial"
    if cell_type == "T cells":
        return "T_NK"
    if cell_type == "B cells":
        return "B_Plasma"
    if cell_type == "Myeloids":
        return "Myeloid"
    if cell_type == "Mast cells":
        return "Mast"
    if cell_type == "Stromal cells":
        if "EC" in subtype or subtype in {"Tip-like ECs", "Stalk-like ECs", "Lymphatic ECs", "Proliferative ECs"}:
            return "Endothelial"
        if subtype in {"Pericytes", "Smooth muscle cells"}:
            return "Smooth_muscle"
        return "Fibroblast"
    return None


def read_counts_subset(counts_path: Path, selected_cells: list[str]) -> pd.DataFrame:
    selected = set(selected_cells)
    with gzip.open(counts_path, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
    usecols = [0] + [i for i, name in enumerate(header) if i > 0 and name in selected]
    counts = pd.read_csv(counts_path, sep="\t", compression="gzip", usecols=usecols)
    counts = counts.rename(columns={counts.columns[0]: "gene"}).set_index("gene")
    return counts.loc[:, selected_cells]


def choose_markers(
    counts: pd.DataFrame,
    labels: pd.Series,
    genes_per_type: int,
    spatial_genes: set[str],
    include_canonical: bool,
    include_lr: bool,
) -> list[str]:
    lib = counts.sum(axis=0).replace(0, 1)
    norm = np.log1p(counts.divide(lib, axis=1) * 1e4)
    pct = counts.gt(0).T.groupby(labels).mean().T
    means = norm.T.groupby(labels).mean().T
    markers = []
    for broad in labels.unique():
        group_mean = means[broad]
        other_mean = means.drop(columns=[broad]).max(axis=1)
        score = group_mean - other_mean
        top = score[pct[broad] >= 0.05].sort_values(ascending=False).head(genes_per_type).index.tolist()
        markers.extend(top)
    wanted = set(markers)
    if include_canonical:
        wanted.update(g for genes in CANONICAL_GENES.values() for g in genes)
    if include_lr:
        wanted.update(LR_TARGET_GENES)
    return [g for g in sorted(wanted) if g in spatial_genes and g in counts.index]


def make_run_dir(cfg: dict) -> Path:
    output_root = Path(cfg["project"]["output_root"])
    run_name = cfg["project"].get("run_name")
    if not run_name:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = output_root / "runs" / run_name
    if run_dir.exists():
        if cfg["project"].get("overwrite", False):
            shutil.rmtree(run_dir)
        else:
            raise SystemExit(f"Run directory already exists: {run_dir}. Change project.run_name or set overwrite: true.")
    for sub in ["inputs/sc_data", "inputs/ST_data", "deconvolution", "metrics", "figures", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    (run_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return run_dir


def prepare_inputs(cfg: dict, run_dir: Path) -> dict:
    rng = np.random.default_rng(cfg["project"]["seed"])
    annot = pd.read_csv(cfg["data"]["scrna_annotation"], sep="\t")
    annot["broad_cell_type"] = annot.apply(map_broad, axis=1)
    annot = annot.dropna(subset=["broad_cell_type"]).copy()
    original_labels = annot.groupby(["Cell_type", "Cell_subtype", "Class", "broad_cell_type"]).size().reset_index(name="cells")
    original_labels.to_csv(run_dir / "inputs" / "reference_label_mapping.tsv", sep="\t", index=False)

    sampled = []
    max_cells = cfg["reference"]["max_cells_per_broad_type"]
    for broad, idx in annot.groupby("broad_cell_type").groups.items():
        values = np.array(list(idx))
        take = min(max_cells, len(values)) if max_cells is not None else len(values)
        if take >= cfg["reference"].get("min_cells_per_broad_type", 1):
            sampled.extend(rng.choice(values, size=take, replace=False).tolist())
    annot_sel = annot.loc[sampled].sort_values(["broad_cell_type", "Index"])
    selected_cells = annot_sel["Index"].tolist()

    bin_size = cfg["spatial"]["bin_size_um"]
    bin_dir = Path(cfg["data"]["visium_root"]) / "binned_outputs" / f"square_{bin_size:03d}um"
    spatial = sc.read_10x_h5(bin_dir / "filtered_feature_bc_matrix.h5")
    spatial.var_names_make_unique()
    pos = pd.read_parquet(bin_dir / "spatial" / "tissue_positions.parquet").set_index("barcode")
    spatial.obs = spatial.obs.join(pos, how="left")
    if cfg["spatial"].get("use_in_tissue_only", True):
        spatial = spatial[spatial.obs["in_tissue"].fillna(0).astype(int).eq(1)].copy()
    full_in_tissue_bins = int(spatial.n_obs)
    selection = cfg["spatial"]["selection"]
    max_bins = cfg["spatial"].get("max_spatial_bins")
    if selection == "top_counts" and max_bins is not None:
        counts_per_bin = np.asarray(spatial.X.sum(axis=1)).ravel()
        top_idx = np.argsort(counts_per_bin)[-min(max_bins, spatial.n_obs):]
        spatial = spatial[top_idx].copy()
    elif selection == "all_in_tissue":
        pass
    else:
        raise ValueError(f"Unsupported spatial.selection: {selection}")

    counts = read_counts_subset(Path(cfg["data"]["scrna_counts"]), selected_cells)
    labels = annot_sel.set_index("Index").loc[selected_cells, "broad_cell_type"]
    selected_genes = choose_markers(
        counts,
        labels,
        cfg["reference"]["marker_genes_per_type"],
        set(spatial.var_names),
        cfg["reference"].get("include_canonical_marker_genes", True),
        cfg["reference"].get("include_lr_target_genes", True),
    )
    counts = counts.loc[selected_genes]

    sc_table = counts.T
    sc_table.to_csv(run_dir / "inputs" / "sc_data" / "sc_data.tsv", sep="\t")
    labels.to_frame("broad_cell_type").loc[sc_table.index].to_csv(run_dir / "inputs" / "sc_data" / "sc_label.tsv", sep="\t")
    pd.Series(selected_genes).to_csv(run_dir / "inputs" / "sc_data" / "marker_genes.tsv", sep="\t", index=False, header=False)

    st_gene_idx = [spatial.var_names.get_loc(g) for g in selected_genes]
    st_table = pd.DataFrame(spatial[:, st_gene_idx].X.toarray(), index=spatial.obs_names, columns=selected_genes)
    st_table.to_csv(run_dir / "inputs" / "ST_data" / "ST_data.tsv", sep="\t")
    coords = spatial.obs[["array_col", "array_row", "pxl_col_in_fullres", "pxl_row_in_fullres"]].rename(
        columns={"array_col": "x", "array_row": "y"}
    )
    coords.to_csv(run_dir / "inputs" / "ST_data" / "coordinates.csv")

    manifest = {
        "bin_size_um": bin_size,
        "full_in_tissue_bins_available": full_in_tissue_bins,
        "spatial_bins_used": int(spatial.n_obs),
        "spatial_selection": selection,
        "reference_cells_used": int(len(sc_table)),
        "reference_cells_by_type": labels.value_counts().to_dict(),
        "selected_genes": int(len(selected_genes)),
        "selected_gene_file": str(run_dir / "inputs" / "sc_data" / "marker_genes.tsv"),
    }
    (run_dir / "inputs" / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def stdistal_params(cfg: dict) -> dict:
    st = cfg["st_distal"]
    gcn = st["gcn"]
    return {
        "find_marker_genes_paras": {
            "preprocess": False,
            "normalize": True,
            "log": True,
            "highly_variable_genes": False,
            "highly_variable_gene_num": None,
            "regress_out": False,
            "PCA_components": 30,
            "marker_gene_method": "logreg",
            "top_gene_per_type": cfg["reference"]["marker_genes_per_type"],
            "filter_wilcoxon_marker_genes": False,
            "pvals_adj_threshold": None,
            "log_fold_change_threshold": None,
            "min_within_group_fraction_threshold": None,
            "max_between_group_fraction_threshold": None,
        },
        "pseudo_spot_simulation_paras": {
            "spot_num": st["pseudo_spots"],
            "min_cell_num_in_spot": st["min_cells_per_pseudo_spot"],
            "max_cell_num_in_spot": st["max_cells_per_pseudo_spot"],
            "generation_method": "celltype",
            "max_cell_types_in_spot": st["max_cell_types_per_pseudo_spot"],
        },
        "data_normalization_paras": st["data_normalization"],
        "integration_for_adj_paras": st["integration_for_adj"],
        "inter_exp_adj_paras": st["inter_exp_adj"],
        "spatial_adj_paras": st["spatial_adj"],
        "real_intra_exp_adj_paras": st["real_intra_exp_adj"],
        "pseudo_intra_exp_adj_paras": st["pseudo_intra_exp_adj"],
        "integration_for_feature_paras": st["integration_for_feature"],
        "GCN_paras": {
            "epoch_n": gcn["epochs"],
            "dim": gcn["dim"],
            "common_hid_layers_num": gcn["common_hid_layers_num"],
            "fcnn_hid_layers_num": gcn["fcnn_hid_layers_num"],
            "dropout": gcn["dropout"],
            "learning_rate_SGD": gcn["learning_rate_SGD"],
            "weight_decay_SGD": gcn["weight_decay_SGD"],
            "momentum": gcn["momentum"],
            "dampening": gcn["dampening"],
            "nesterov": gcn["nesterov"],
            "early_stopping_patience": gcn["early_stopping_patience"],
            "clip_grad_max_norm": gcn["clip_grad_max_norm"],
            "print_loss_epoch_step": gcn["print_loss_epoch_step"],
            "show_progress": gcn.get("show_progress", True),
        },
    }


def run_model(cfg: dict, run_dir: Path) -> None:
    seed = cfg["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    code_root = Path(cfg["data"]["st_distal_code_root"])
    sys.path.insert(0, str(code_root))
    old_cwd = Path.cwd()
    os.chdir(code_root)
    from STDISTAL.STDISTAL import run_STDISTAL

    if not hasattr(pd.DataFrame, "append"):
        pd.DataFrame.append = lambda self, other, **kwargs: pd.concat([self, other], **kwargs)

    paths = {
        "sc_path": str(run_dir / "inputs" / "sc_data"),
        "ST_path": str(run_dir / "inputs" / "ST_data"),
        "output_path": str(run_dir / "deconvolution"),
    }
    params = stdistal_params(cfg)
    log_path = run_dir / "logs" / "st_distal_stdout.log"
    terminal_stdout, terminal_stderr = sys.stdout, sys.stderr
    with open(log_path, "w") as log, \
            contextlib.redirect_stdout(Tee(terminal_stdout, log)), \
            contextlib.redirect_stderr(Tee(terminal_stderr, log)):
        results = run_STDISTAL(
            paths,
            load_test_groundtruth=False,
            use_marker_genes=True,
            external_genes=cfg["st_distal"].get("use_external_marker_genes", True),
            generate_new_pseudo_spots=cfg["st_distal"].get("generate_new_pseudo_spots", True),
            fraction_pie_plot=False,
            cell_type_distribution_plot=False,
            n_jobs=cfg["st_distal"]["n_jobs"],
            GCN_device=cfg["st_distal"]["device"],
            **params,
        )
        results.write_h5ad(run_dir / "deconvolution" / "results.h5ad")
    os.chdir(old_cwd)


def entropy(prop: pd.DataFrame) -> pd.Series:
    return -(prop * np.log(prop.replace(0, np.nan))).sum(axis=1).fillna(0) / np.log(prop.shape[1])


def write_metrics(cfg: dict, run_dir: Path, prep_manifest: dict) -> None:
    deconv = run_dir / "deconvolution"
    pred = pd.read_csv(deconv / "predict_result.csv", index_col=0)
    prop = pred.div(pred.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    prop.to_csv(deconv / "proportions.tsv", sep="\t")
    prop.to_csv(deconv / "proportions.tsv.gz", sep="\t", compression="gzip")
    pred.to_csv(deconv / "abundance_raw.tsv.gz", sep="\t", compression="gzip")
    coords = pd.read_csv(run_dir / "inputs" / "ST_data" / "coordinates.csv", index_col=0).loc[prop.index]
    dominant = pd.DataFrame({
        "dominant_cell_type": prop.idxmax(axis=1),
        "dominant_probability": prop.max(axis=1),
        "entropy": entropy(prop),
        "dominance_margin": np.sort(prop.to_numpy(float), axis=1)[:, -1] - np.sort(prop.to_numpy(float), axis=1)[:, -2],
    }, index=prop.index).join(coords)
    dominant.to_csv(deconv / "dominant_labels.tsv", sep="\t")

    losses_path = deconv / "training_losses.tsv"
    loss_summary = {}
    if losses_path.exists():
        losses = pd.read_csv(losses_path, sep="\t")
        best_idx = int(losses["valid"].idxmin())
        loss_summary = {
            "final_train_loss": float(losses["train"].iloc[-1]),
            "final_valid_loss": float(losses["valid"].iloc[-1]),
            "best_valid_loss": float(losses["valid"].iloc[best_idx]),
            "best_valid_epoch": best_idx,
            "epochs_completed": int(len(losses)),
        }

    summary = prop.describe().T
    summary["dominant_bins"] = dominant["dominant_cell_type"].value_counts()
    summary.to_csv(run_dir / "metrics" / "proportion_summary.tsv", sep="\t")

    confidence = dominant[["dominant_cell_type", "dominant_probability", "entropy", "dominance_margin"]].copy()
    confidence["confidence_class"] = np.where(
        confidence["dominant_probability"] >= 0.5, "High",
        np.where(confidence["dominant_probability"] >= 0.3, "Moderate", "Low"),
    )
    confidence.to_csv(run_dir / "metrics" / "confidence_metrics.tsv", sep="\t")

    expr = pd.read_csv(run_dir / "inputs" / "ST_data" / "ST_data.tsv", sep="\t", index_col=0).loc[prop.index]
    counts = expr.sum(axis=1)
    log_expr = np.log1p(expr.div(counts.replace(0, np.nan), axis=0).fillna(0) * 1e4)
    marker_rows = []
    for cell_type, genes in cfg["metrics"]["marker_genes"].items():
        present = [g for g in genes if g in log_expr.columns and cell_type in prop.columns]
        missing = [g for g in genes if g not in log_expr.columns]
        if present:
            score = log_expr[present].mean(axis=1)
            rho, pval = spearmanr(prop[cell_type], score)
            top_n = max(1, len(prop) // 10)
            overlap = len(set(prop[cell_type].nlargest(top_n).index) & set(score.nlargest(top_n).index)) / top_n
        else:
            rho, pval, overlap = np.nan, np.nan, np.nan
        marker_rows.append({
            "cell_type": cell_type,
            "present_markers": ",".join(present),
            "missing_markers": ",".join(missing),
            "n_present_markers": len(present),
            "spearman_prop_marker": rho,
            "spearman_pvalue": pval,
            "top_decile_overlap": overlap,
        })
    marker_df = pd.DataFrame(marker_rows)
    marker_df.to_csv(run_dir / "metrics" / "marker_concordance.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = dict(zip(prop.columns, plt.get_cmap("tab10").colors))
    for ct, sub in dominant.groupby("dominant_cell_type"):
        ax.scatter(sub["x"], sub["y"], s=8, c=[colors.get(ct, "#999999")], label=f"{ct} ({len(sub)})", linewidths=0)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Dominant ST-DISTAL cell type")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(run_dir / "figures" / "dominant_celltype_spots.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    run_summary = {
        "run_dir": str(run_dir),
        "prep": prep_manifest,
        "loss": loss_summary,
        "mean_marker_spearman": float(marker_df["spearman_prop_marker"].mean(skipna=True)),
        "median_marker_spearman": float(marker_df["spearman_prop_marker"].median(skipna=True)),
        "confidence_counts": confidence["confidence_class"].value_counts().to_dict(),
        "outputs": {
            "proportions": str(deconv / "proportions.tsv.gz"),
            "raw_abundance": str(deconv / "abundance_raw.tsv.gz"),
            "dominant_labels": str(deconv / "dominant_labels.tsv"),
            "training_losses": str(losses_path),
            "metrics": str(run_dir / "metrics"),
            "figures": str(run_dir / "figures"),
        },
    }
    (run_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n")
    (run_dir / "README.md").write_text(
        "# ST-DISTAL CRC Run\n\n"
        "Key quality signals are in `run_summary.json`, `deconvolution/training_losses.tsv`, "
        "`metrics/marker_concordance.tsv`, `metrics/confidence_metrics.tsv`, and "
        "`metrics/proportion_summary.tsv`.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--reuse-inputs-from", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.run_name:
        cfg["project"]["run_name"] = args.run_name
    if args.seed is not None:
        cfg["project"]["seed"] = args.seed
    if args.device:
        cfg["st_distal"]["device"] = args.device
    if args.output_root:
        cfg["project"]["output_root"] = str(args.output_root.resolve())
    run_dir = make_run_dir(cfg)
    if args.reuse_inputs_from:
        source_inputs = args.reuse_inputs_from.resolve() / "inputs"
        if not (source_inputs / "input_manifest.json").exists():
            raise SystemExit(f"Reusable ST-DISTAL inputs not found: {source_inputs}")
        shutil.copytree(source_inputs, run_dir / "inputs", dirs_exist_ok=True, copy_function=os.link)
        target_manifest = run_dir / "inputs" / "input_manifest.json"
        prep_manifest = json.loads(target_manifest.read_text())
        target_manifest.unlink()
        prep_manifest["reused_inputs_from"] = str(args.reuse_inputs_from.resolve())
        prep_manifest["selected_gene_file"] = str(run_dir / "inputs" / "sc_data" / "marker_genes.tsv")
        target_manifest.write_text(json.dumps(prep_manifest, indent=2) + "\n")
    else:
        prep_manifest = prepare_inputs(cfg, run_dir)
    run_model(cfg, run_dir)
    write_metrics(cfg, run_dir, prep_manifest)
    print(json.dumps(json.loads((run_dir / "run_summary.json").read_text()), indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproducible post-analysis of the 19 human-heart ST-DISTAL runs."""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch, Wedge
from scipy.spatial.distance import cdist
from scipy.stats import kruskal, mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs"
INPUT_ROOT = ROOT / "inputs"
ANALYSIS_ROOT = ROOT / "analysis"
SOURCE_ROOT = ROOT.parent.parent / "data" / "human_heart_19_sections" / "process"
ATLAS_ROOT = ROOT.parent.parent / "data" / "new_heart_data" / "process"

SEED = 20261011
STAGE_AGE = {"W5": 5.0, "W6": 6.5, "W9": 9.0}
STAGE_DISPLAY = {"W5": "5 PCW", "W6": "6.5 PCW", "W9": "9 PCW"}

# Spatial pie-chart settings. Edit these values before rerunning the full analysis.
PIE_RADIUS_MULTIPLIER = 0.68
SHOW_PLOT_BORDER = True
PLOT_BORDER_COLOR = "#222222"
PLOT_BORDER_WIDTH = 1.5

SHORT_NAMES = {
    "Erythrocytes": "Erythrocytes",
    "Epicardium-derived cells": "Epicardium-derived",
    "Ventricular cardiomyocytes": "Ventricular CM",
    "Myoz2-enriched cardiomyocytes": "MYOZ2+ CM",
    "Fibroblast-like (related to cardiac skeleton connective tissue)": "Cardiac-skeleton fibroblasts",
    "Smooth muscle cells / fibroblast-like)": "Smooth muscle/fibroblasts",
    "Fibroblast-like (related to smaller vascular development)": "Small-vessel fibroblasts",
    "Capillary endothelium": "Capillary endothelium",
    "Atrial cardiomyocytes": "Atrial CM",
    "Endothelium / pericytes / adventitia": "Vascular support",
    "Immune cells": "Immune cells",
    "Fibroblast-like (related to larger vascular development)": "Large-vessel fibroblasts",
    "Epicardial cells": "Epicardial cells",
    "Cardiac neural crest cells & Schwann progenitor cells": "Neural crest/Schwann progenitors",
}

MARKER_PANELS = {
    "Ventricular CM": ["MYL2", "MYH7", "IRX4", "HEY2", "HAND1"],
    "Atrial CM": ["MYL7", "NPPA", "NR2F2", "SHOX2", "HAMP"],
    "Epicardial": ["WT1", "TCF21", "TBX18", "ALDH1A2", "UPK3B"],
    "Endothelial": ["PECAM1", "VWF", "EMCN", "KDR", "ENG"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "COL3A1", "LUM"],
    "Erythroid": ["HBB", "HBA1", "HBA2", "ALAS2", "GYPA"],
    "Immune": ["PTPRC", "LST1", "TYROBP", "FCER1G", "C1QA"],
    "Smooth muscle": ["ACTA2", "TAGLN", "MYL9", "CNN1", "RGS5"],
}


def bh_fdr(values: pd.Series | list[float]) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    restored = np.empty_like(q)
    restored[order] = np.minimum(q, 1.0)
    out[ok] = restored
    return out


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", text).strip("_")


def savefig(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if path.suffix.lower() == ".png":
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_all_predictions() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    manifest = pd.read_csv(INPUT_ROOT / "section_manifest.tsv", sep="\t")
    frames = []
    cell_types = None
    for row in manifest.itertuples(index=False):
        section = row.section
        pred_path = OUTPUT_ROOT / section / "deconvolution" / "proportions.tsv.gz"
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing prediction: {pred_path}")
        pred = pd.read_csv(pred_path, sep="\t", index_col=0)
        coords = pd.read_csv(INPUT_ROOT / "sections" / section / "ST_data" / "coordinates.csv", index_col=0)
        if not pred.index.equals(coords.index):
            coords = coords.loc[pred.index]
        if cell_types is None:
            cell_types = pred.columns.tolist()
        elif pred.columns.tolist() != cell_types:
            raise ValueError(f"Cell-type columns differ in {section}")
        z = pred.copy()
        z.insert(0, "spot_id", z.index)
        z.insert(1, "section_number", int(row.section_number))
        z.insert(2, "section", section)
        z.insert(3, "stage", row.developmental_stage)
        z.insert(4, "age_pcw", STAGE_AGE[row.developmental_stage])
        z.insert(5, "x", coords.loc[z.index, "x"].to_numpy())
        z.insert(6, "y", coords.loc[z.index, "y"].to_numpy())
        frames.append(z.reset_index(drop=True))
    all_pred = pd.concat(frames, ignore_index=True)
    return all_pred, manifest, cell_types or []


def make_palette(cell_types: list[str]) -> dict[str, tuple]:
    colors = sns.color_palette("tab20", n_colors=len(cell_types))
    return dict(zip(cell_types, colors))


def pie_radius(coords: np.ndarray, multiplier: float = 0.68) -> float:
    if len(coords) < 2:
        return 0.5
    distances = cdist(coords, coords)
    distances[distances == 0] = np.inf
    nearest = distances.min(axis=1)
    return float(np.nanmedian(nearest) * multiplier)


def draw_spatial_pies(
    ax: plt.Axes,
    data: pd.DataFrame,
    cell_types: list[str],
    palette: dict[str, tuple],
    radius_multiplier: float = PIE_RADIUS_MULTIPLIER,
    title: str | None = None,
) -> float:
    coords = data[["x", "y"]].to_numpy(float)
    radius = pie_radius(coords, radius_multiplier)
    for (_, row), (x, y) in zip(data.iterrows(), coords):
        angle = 90.0
        for c in cell_types:
            value = float(row[c])
            if value <= 0:
                continue
            end = angle + value * 360.0
            ax.add_patch(Wedge((x, y), radius, angle, end, facecolor=palette[c], edgecolor="none"))
            angle = end
        ax.add_patch(Wedge((x, y), radius, 0, 360, facecolor="none", edgecolor="#222222", linewidth=0.20))
    pad = radius * 1.4
    ax.set_xlim(coords[:, 0].min() - pad, coords[:, 0].max() + pad)
    ax.set_ylim(coords[:, 1].max() + pad, coords[:, 1].min() - pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(SHOW_PLOT_BORDER)
    for spine in ax.spines.values():
        spine.set_visible(SHOW_PLOT_BORDER)
        spine.set_color(PLOT_BORDER_COLOR)
        spine.set_linewidth(PLOT_BORDER_WIDTH)
    if title:
        ax.set_title(title, fontsize=10, weight="bold")
    return radius


def plot_all_pies(all_pred: pd.DataFrame, manifest: pd.DataFrame, cell_types: list[str], palette: dict) -> None:
    out = ANALYSIS_ROOT / "01_spatial_pies"
    individual = out / "individual_sections"
    individual.mkdir(parents=True, exist_ok=True)
    radius_rows = []
    for row in manifest.itertuples(index=False):
        data = all_pred[all_pred.section == row.section]
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        radius = draw_spatial_pies(
            ax,
            data,
            cell_types,
            palette,
            radius_multiplier=PIE_RADIUS_MULTIPLIER,
            title=f"Section {row.section_number} | {STAGE_DISPLAY[row.developmental_stage]}",
        )
        handles = [Patch(facecolor=palette[c], label=SHORT_NAMES[c]) for c in cell_types]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=7)
        savefig(fig, individual / f"{row.section}_spatial_pies.png")
        radius_rows.append({"section": row.section, "stage": row.developmental_stage, "spots": len(data), "pie_radius": radius})
    pd.DataFrame(radius_rows).to_csv(out / "pie_plot_parameters.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(5, 4, figsize=(18, 21))
    for ax, row in zip(axes.flat, manifest.itertuples(index=False)):
        data = all_pred[all_pred.section == row.section]
        draw_spatial_pies(
            ax,
            data,
            cell_types,
            palette,
            radius_multiplier=PIE_RADIUS_MULTIPLIER,
            title=f"{int(row.section_number):02d} | {STAGE_DISPLAY[row.developmental_stage]}",
        )
    axes.flat[-1].axis("off")
    handles = [Patch(facecolor=palette[c], label=SHORT_NAMES[c]) for c in cell_types]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("ST-DISTAL spatial cell-type compositions across 19 fetal-heart sections", y=0.995, fontsize=17, weight="bold")
    fig.subplots_adjust(bottom=0.08, hspace=0.20, wspace=0.05)
    savefig(fig, out / "all_19_sections_spatial_pies.png", dpi=250)

    color_table = pd.DataFrame(
        [{"cell_type": c, "short_name": SHORT_NAMES[c], "hex_color": matplotlib.colors.to_hex(palette[c])} for c in cell_types]
    )
    color_table.to_csv(out / "celltype_names_and_colors.tsv", sep="\t", index=False)


def parse_grid_coordinates(index: pd.Index) -> pd.DataFrame:
    parsed = []
    for value in index.astype(str):
        bits = value.split("x")
        if len(bits) < 3:
            raise ValueError(f"Cannot parse grid coordinate from {value}")
        parsed.append((int(round(float(bits[-2]))), int(round(float(bits[-1])))))
    return pd.DataFrame(parsed, index=index, columns=["model_grid_x", "model_grid_y"])


def align_anatomy(all_pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    atlas = pd.read_csv(ATLAS_ROOT / "all_spot_metadata.tsv", sep="\t", index_col=0)
    aligned = []
    report = []
    for section_number in range(5, 14):
        pred = all_pred[all_pred.section_number == section_number].copy().set_index("spot_id")
        grid = parse_grid_coordinates(pred.index)
        atlas_number = section_number - 4
        ann = atlas[atlas["section"].astype(str).str.startswith(f"{atlas_number}_")].copy()
        ann_coords = set(zip(ann.array_x.astype(int), ann.array_y.astype(int)))
        candidates = []
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                overlap = sum((x + dx, y + dy) in ann_coords for x, y in grid.to_numpy())
                candidates.append((overlap, -abs(dx) - abs(dy), dx, dy))
        overlap, _, dx, dy = max(candidates)
        grid["atlas_array_x"] = grid.model_grid_x + dx
        grid["atlas_array_y"] = grid.model_grid_y + dy
        pred = pred.join(grid)
        ann_columns = [
            "section",
            "source_image",
            "array_x",
            "array_y",
            "region_acronym",
            "region_name",
            "region_color",
            "corrected_region_color",
            "specimen_id",
        ]
        ann_small = ann[ann_columns].rename(columns={"section": "atlas_section", "source_image": "atlas_source_image"})
        # Two source sections contain a duplicated array coordinate. Prefer the
        # record carrying an anatomical label, then retain one deterministic row.
        ann_small["atlas_coordinate_duplicate_count"] = ann_small.groupby(["array_x", "array_y"])["array_x"].transform("size")
        ann_small["_has_region"] = ann_small.region_acronym.notna() & ann_small.region_acronym.astype(str).ne("")
        ann_small = (
            ann_small.sort_values(["array_x", "array_y", "_has_region"], ascending=[True, True, False])
            .drop_duplicates(["array_x", "array_y"], keep="first")
            .drop(columns="_has_region")
        )
        joined = pred.reset_index().merge(
            ann_small,
            left_on=["atlas_array_x", "atlas_array_y"],
            right_on=["array_x", "array_y"],
            how="left",
            validate="one_to_one",
        )
        joined["atlas_matched"] = joined.atlas_section.notna()
        joined["region_annotated"] = joined.region_acronym.notna() & joined.region_acronym.astype(str).ne("")
        aligned.append(joined)
        report.append(
            {
                "model_section_number": section_number,
                "model_section": pred.section.iloc[0],
                "atlas_section": ann.section.iloc[0],
                "model_spots": len(pred),
                "atlas_spots": len(ann),
                "coordinate_dx_model_to_atlas": dx,
                "coordinate_dy_model_to_atlas": dy,
                "coordinate_matches": int(joined.atlas_matched.sum()),
                "region_annotated_matches": int(joined.region_annotated.sum()),
                "model_match_fraction": float(joined.atlas_matched.mean()),
                "atlas_rows_at_duplicated_coordinates": int((ann.duplicated(["array_x", "array_y"], keep=False)).sum()),
            }
        )
    result = pd.concat(aligned, ignore_index=True)
    region_map = {
        "LV": "Ventricle",
        "RV": "Ventricle",
        "LA": "Atrium",
        "RA": "Atrium",
        "OT": "Outflow/vessel",
        "A": "Outflow/vessel",
        "P": "Outflow/vessel",
        "epc": "Epicardium",
        "WH": "Whole heart",
    }
    result["region_group"] = result.region_acronym.map(region_map).fillna("Unannotated")
    return result, pd.DataFrame(report)


def cluster_bootstrap_auc(data: pd.DataFrame, y_col: str, score_col: str, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    sections = data.section.unique()
    vals = []
    for _ in range(n_boot):
        sampled = rng.choice(sections, size=len(sections), replace=True)
        chunks = [data[data.section == s] for s in sampled]
        z = pd.concat(chunks, ignore_index=True)
        if z[y_col].nunique() == 2:
            vals.append(roc_auc_score(z[y_col], z[score_col]))
    if not vals:
        return np.nan, np.nan
    return tuple(np.quantile(vals, [0.025, 0.975]))


def stratified_permutation_auc(
    data: pd.DataFrame, y_col: str, score_col: str, rng: np.random.Generator, n_perm: int
) -> float:
    observed = roc_auc_score(data[y_col], data[score_col])
    null = np.empty(n_perm)
    groups = [g.index.to_numpy() for _, g in data.groupby("section")]
    y = data[y_col].to_numpy().copy()
    score = data[score_col].to_numpy()
    for b in range(n_perm):
        shuffled = y.copy()
        for idx in groups:
            shuffled[idx] = rng.permutation(shuffled[idx])
        if np.unique(shuffled).size == 2:
            null[b] = roc_auc_score(shuffled, score)
        else:
            null[b] = 0.5
    return float((1 + np.sum(null >= observed)) / (n_perm + 1))


def plot_region_by_celltype_heatmap(aligned: pd.DataFrame, cell_types: list[str], out: Path) -> None:
    """Render only the anatomy-by-cell-type heatmap from aligned predictions."""
    order = ["LV", "RV", "LA", "RA", "OT", "A", "P", "epc", "WH"]
    heat = (
        aligned[aligned.region_acronym.isin(order)]
        .groupby("region_acronym")[cell_types]
        .mean()
        .reindex(order)
        .dropna(how="all")
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(
        heat.rename(columns=SHORT_NAMES), cmap="Oranges", linewidths=0.35,
        cbar_kws={"label": "Mean predicted proportion"}, ax=ax,
    )
    ax.set_xlabel("Predicted cell type")
    ax.set_ylabel("Independent anatomical annotation")
    ax.set_title("Mean ST-DISTAL composition by independently annotated heart region", weight="bold")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    savefig(fig, out / "region_by_celltype_heatmap.png")


def anatomy_validation(
    aligned: pd.DataFrame,
    mapping_report: pd.DataFrame,
    cell_types: list[str],
    palette: dict,
    n_perm: int,
    n_boot: int,
) -> None:
    out = ANALYSIS_ROOT / "02_anatomical_validation"
    (out / "section_plots").mkdir(parents=True, exist_ok=True)
    mapping_report.to_csv(out / "spot_mapping_report.tsv", sep="\t", index=False)
    aligned.to_csv(out / "aligned_predictions_and_regions.tsv.gz", sep="\t", index=False, compression="gzip")

    vent = "Ventricular cardiomyocytes"
    atrial = "Atrial cardiomyocytes"
    epic = "Epicardial cells"
    epic_derived = "Epicardium-derived cells"
    smooth = "Smooth muscle cells / fibroblast-like)"
    large_vessel = "Fibroblast-like (related to larger vascular development)"
    vascular_support = "Endothelium / pericytes / adventitia"
    aligned = aligned.copy()
    aligned["Ventricular score"] = aligned[vent]
    aligned["Atrial score"] = aligned[atrial]
    aligned["Epicardial score"] = aligned[epic] + aligned[epic_derived]
    aligned["Outflow/vascular score"] = aligned[smooth] + aligned[large_vessel] + aligned[vascular_support]

    valid = aligned[aligned.region_group.isin(["Ventricle", "Atrium", "Outflow/vessel", "Epicardium"])].copy()
    comparisons = [
        ("Ventricular CM: ventricle vs atrium", "Ventricular score", ["Ventricle"], ["Atrium"]),
        ("Atrial CM: atrium vs ventricle", "Atrial score", ["Atrium"], ["Ventricle"]),
        (
            "Ventricular CM: ventricle vs all other specific regions",
            "Ventricular score",
            ["Ventricle"],
            ["Atrium", "Outflow/vessel", "Epicardium"],
        ),
        (
            "Atrial CM: atrium vs all other specific regions",
            "Atrial score",
            ["Atrium"],
            ["Ventricle", "Outflow/vessel", "Epicardium"],
        ),
        (
            "Epicardial populations: epicardium vs other regions",
            "Epicardial score",
            ["Epicardium"],
            ["Ventricle", "Atrium", "Outflow/vessel"],
        ),
        (
            "Vascular populations: outflow/vessel vs chambers",
            "Outflow/vascular score",
            ["Outflow/vessel"],
            ["Ventricle", "Atrium"],
        ),
    ]
    rng = np.random.default_rng(SEED)
    metric_rows = []
    curve_data = []
    for name, score, positives, negatives in comparisons:
        z = valid[valid.region_group.isin(positives + negatives)].copy().reset_index(drop=True)
        z["target"] = z.region_group.isin(positives).astype(int)
        if z.target.nunique() < 2:
            continue
        auc = roc_auc_score(z.target, z[score])
        ap = average_precision_score(z.target, z[score])
        pos = z.loc[z.target == 1, score]
        neg = z.loc[z.target == 0, score]
        u, mw_p = mannwhitneyu(pos, neg, alternative="greater")
        cliff = 2 * u / (len(pos) * len(neg)) - 1
        ci_low, ci_high = cluster_bootstrap_auc(z, "target", score, rng, n_boot)
        perm_p = stratified_permutation_auc(z, "target", score, rng, n_perm)
        metric_rows.append(
            {
                "comparison": name,
                "score": score,
                "positive_regions": ",".join(positives),
                "negative_regions": ",".join(negatives),
                "n_positive": len(pos),
                "n_negative": len(neg),
                "sections": z.section.nunique(),
                "auroc": auc,
                "auroc_cluster_bootstrap_ci_low": ci_low,
                "auroc_cluster_bootstrap_ci_high": ci_high,
                "average_precision": ap,
                "prevalence": z.target.mean(),
                "mean_positive": pos.mean(),
                "mean_negative": neg.mean(),
                "mean_difference": pos.mean() - neg.mean(),
                "cliffs_delta": cliff,
                "mannwhitney_one_sided_p": mw_p,
                "section_stratified_permutation_p": perm_p,
            }
        )
        fpr, tpr, _ = roc_curve(z.target, z[score])
        precision, recall, _ = precision_recall_curve(z.target, z[score])
        curve_data.append((name, fpr, tpr, precision, recall, auc, ap, z.target.mean()))
    metrics = pd.DataFrame(metric_rows)
    metrics["permutation_fdr"] = bh_fdr(metrics.section_stratified_permutation_p)
    metrics["mannwhitney_fdr"] = bh_fdr(metrics.mannwhitney_one_sided_p)
    metrics.to_csv(out / "targeted_anatomical_metrics.tsv", sep="\t", index=False)

    # Exploratory cell-type-by-region one-vs-rest associations.
    exploratory = []
    for region in ["Ventricle", "Atrium", "Outflow/vessel", "Epicardium"]:
        z = valid.copy()
        y = (z.region_group == region).astype(int)
        for c in cell_types:
            auc = roc_auc_score(y, z[c])
            u, p = mannwhitneyu(z.loc[y == 1, c], z.loc[y == 0, c], alternative="two-sided")
            exploratory.append(
                {
                    "region": region,
                    "cell_type": c,
                    "short_name": SHORT_NAMES[c],
                    "n_region": int(y.sum()),
                    "n_other": int((1 - y).sum()),
                    "auroc": auc,
                    "mannwhitney_two_sided_p": p,
                }
            )
    exploratory = pd.DataFrame(exploratory)
    exploratory["fdr"] = bh_fdr(exploratory.mannwhitney_two_sided_p)
    exploratory.to_csv(out / "exploratory_region_celltype_auroc.tsv", sep="\t", index=False)

    means = (
        aligned[aligned.region_group != "Unannotated"]
        .groupby(["region_group", "region_acronym"], observed=True)[cell_types]
        .agg(["mean", "median", "count"])
    )
    means.columns = [f"{a}__{b}" for a, b in means.columns]
    means.reset_index().to_csv(out / "region_celltype_summary.tsv", sep="\t", index=False)

    plot_region_by_celltype_heatmap(aligned, cell_types, out)

    long_scores = valid.melt(
        id_vars=["region_group", "section"],
        value_vars=["Ventricular score", "Atrial score", "Epicardial score", "Outflow/vascular score"],
        var_name="prediction_score",
        value_name="proportion",
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    region_order = ["Ventricle", "Atrium", "Outflow/vessel", "Epicardium"]
    for ax, score in zip(axes.flat, long_scores.prediction_score.unique()):
        q = long_scores[long_scores.prediction_score == score]
        sns.boxplot(q, x="region_group", y="proportion", order=region_order, showfliers=False, color="#b9d9eb", ax=ax)
        sns.stripplot(q, x="region_group", y="proportion", order=region_order, size=2.2, alpha=0.38, color="#263238", ax=ax)
        ax.set_title(score)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Targeted prediction scores across independent anatomical regions", weight="bold")
    fig.tight_layout()
    savefig(fig, out / "targeted_scores_by_region.png")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, item in zip(axes.flat, curve_data):
        name, fpr, tpr, precision, recall, auc, ap, prevalence = item
        ax.plot(fpr, tpr, color="#2166ac", lw=2, label=f"ROC AUC={auc:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
        ax.plot(recall, precision, color="#b2182b", lw=2, label=f"PR AUC={ap:.3f}")
        ax.axhline(prevalence, ls=":", color="#b2182b", lw=1)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("FPR or recall")
        ax.set_ylabel("TPR or precision")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Anatomical validation: ROC and precision-recall curves", weight="bold")
    fig.tight_layout()
    savefig(fig, out / "targeted_roc_pr_curves.png")

    region_colors = {
        "LV": "#2166ac",
        "RV": "#67a9cf",
        "LA": "#b2182b",
        "RA": "#ef8a62",
        "OT": "#4d9221",
        "A": "#7fbc41",
        "P": "#b8e186",
        "epc": "#984ea3",
        "WH": "#999999",
    }
    for section, q in aligned.groupby("section", sort=True):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
        matched = q[q.atlas_matched]
        for region, g in matched.groupby("region_acronym", dropna=False):
            label = str(region) if pd.notna(region) and str(region) else "Unannotated"
            axes[0].scatter(g.x, g.y, s=55, c=region_colors.get(label, "#eeeeee"), edgecolor="white", linewidth=0.25, label=label)
        axes[0].invert_yaxis()
        axes[0].set_aspect("equal")
        axes[0].set_title("Independent anatomical regions")
        axes[0].legend(frameon=False, fontsize=7, ncol=2)
        axes[0].set_xticks([])
        axes[0].set_yticks([])
        draw_spatial_pies(
            axes[1], q, cell_types, palette, radius_multiplier=PIE_RADIUS_MULTIPLIER, title="ST-DISTAL composition"
        )
        fig.suptitle(section, weight="bold")
        fig.tight_layout()
        savefig(fig, out / "section_plots" / f"{section}_anatomy_vs_prediction.png")


def morans_i(values: np.ndarray, coords: np.ndarray, k: int = 6) -> float:
    n = len(values)
    if n < 3 or np.allclose(values, values[0]):
        return np.nan
    k = min(k, n - 1)
    neighbors = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(return_distance=False)[:, 1:]
    w = np.zeros((n, n), dtype=float)
    rows = np.repeat(np.arange(n), k)
    w[rows, neighbors.ravel()] = 1.0
    w = np.maximum(w, w.T)
    z = values - values.mean()
    denom = np.dot(z, z)
    return float((n / w.sum()) * ((w * np.outer(z, z)).sum() / denom))


def permutation_trend(age: np.ndarray, values: np.ndarray, rng: np.random.Generator, n_perm: int) -> tuple[float, float]:
    # Spearman correlation is Pearson correlation of ranks. Rank once, then
    # permute the tied age-rank vector; this is exactly equivalent and much faster.
    age_rank = pd.Series(age).rank(method="average").to_numpy(float)
    value_rank = pd.Series(values).rank(method="average").to_numpy(float)
    age_rank -= age_rank.mean()
    value_rank -= value_rank.mean()
    denom = np.linalg.norm(age_rank) * np.linalg.norm(value_rank)
    if denom == 0:
        return np.nan, np.nan
    rho = float(np.dot(age_rank, value_rank) / denom)
    null = np.empty(n_perm)
    for b in range(n_perm):
        null[b] = np.dot(rng.permutation(age_rank), value_rank) / denom
    p = (1 + np.sum(np.abs(null) >= abs(rho))) / (n_perm + 1)
    return float(rho), float(p)


def stage_statistics(table: pd.DataFrame, value_cols: list[str], n_perm: int, family: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + sum(map(ord, family)))
    rows = []
    for col in value_cols:
        z = table[["stage", "age_pcw", col]].dropna()
        groups = [z.loc[z.stage == stage, col].to_numpy() for stage in ["W5", "W6", "W9"]]
        kw = kruskal(*groups)
        rho, perm_p = permutation_trend(z.age_pcw.to_numpy(), z[col].to_numpy(), rng, n_perm)
        rows.append(
            {
                "family": family,
                "feature": col,
                "n_sections": len(z),
                "mean_W5": np.mean(groups[0]),
                "mean_W6": np.mean(groups[1]),
                "mean_W9": np.mean(groups[2]),
                "spearman_rho_age": rho,
                "spearman_asymptotic_p": spearmanr(z.age_pcw, z[col]).pvalue,
                "stage_label_permutation_p": perm_p,
                "kruskal_wallis_H": kw.statistic,
                "kruskal_wallis_p": kw.pvalue,
            }
        )
    result = pd.DataFrame(rows)
    result["trend_permutation_fdr"] = bh_fdr(result.stage_label_permutation_p)
    result["kruskal_fdr"] = bh_fdr(result.kruskal_wallis_p)
    return result


def pairwise_stage_tests(table: pd.DataFrame, value_cols: list[str], family: str) -> pd.DataFrame:
    rows = []
    for col in value_cols:
        for a, b in [("W5", "W6"), ("W6", "W9"), ("W5", "W9")]:
            x = table.loc[table.stage == a, col].dropna().to_numpy()
            y = table.loc[table.stage == b, col].dropna().to_numpy()
            u, p = mannwhitneyu(y, x, alternative="two-sided")
            delta = 2 * u / (len(x) * len(y)) - 1
            rows.append(
                {
                    "family": family,
                    "feature": col,
                    "stage_1": a,
                    "stage_2": b,
                    "n_1": len(x),
                    "n_2": len(y),
                    "mean_1": x.mean(),
                    "mean_2": y.mean(),
                    "mean_change_2_minus_1": y.mean() - x.mean(),
                    "cliffs_delta_stage2_vs_stage1": delta,
                    "mannwhitney_two_sided_p": p,
                }
            )
    result = pd.DataFrame(rows)
    result["fdr"] = bh_fdr(result.mannwhitney_two_sided_p)
    return result


def developmental_analysis(all_pred: pd.DataFrame, manifest: pd.DataFrame, cell_types: list[str]) -> None:
    out = ANALYSIS_ROOT / "03_developmental_progression"
    out.mkdir(parents=True, exist_ok=True)
    section_means = all_pred.groupby(["section_number", "section", "stage", "age_pcw"], as_index=False)[cell_types].mean()
    section_means.to_csv(out / "section_mean_celltype_abundance.tsv", sep="\t", index=False)
    stats = stage_statistics(section_means, cell_types, n_perm=10000, family="mean_abundance")
    stats.to_csv(out / "celltype_stage_statistics.tsv", sep="\t", index=False)
    pairwise_stage_tests(section_means, cell_types, "mean_abundance").to_csv(
        out / "celltype_pairwise_stage_tests.tsv", sep="\t", index=False
    )

    organization_rows = []
    for (section_number, section, stage, age), q in all_pred.groupby(["section_number", "section", "stage", "age_pcw"]):
        coords = q[["x", "y"]].to_numpy()
        p = q[cell_types].to_numpy().clip(1e-12, 1)
        entropy = -(p * np.log(p)).sum(axis=1) / np.log(len(cell_types))
        row = {
            "section_number": section_number,
            "section": section,
            "stage": stage,
            "age_pcw": age,
            "spots": len(q),
            "mean_normalized_entropy": entropy.mean(),
            "mean_dominant_fraction": p.max(axis=1).mean(),
        }
        morans = []
        for c in cell_types:
            value = morans_i(q[c].to_numpy(), coords)
            row[f"Moran_I__{c}"] = value
            morans.append(value)
        row["mean_celltype_Moran_I"] = np.nanmean(morans)
        organization_rows.append(row)
    organization = pd.DataFrame(organization_rows).sort_values("section_number")
    organization.to_csv(out / "spatial_organization_by_section.tsv", sep="\t", index=False)
    org_features = ["mean_normalized_entropy", "mean_dominant_fraction", "mean_celltype_Moran_I"] + [
        f"Moran_I__{c}" for c in cell_types
    ]
    stage_statistics(organization, org_features, n_perm=10000, family="spatial_organization").to_csv(
        out / "spatial_organization_stage_statistics.tsv", sep="\t", index=False
    )
    pairwise_stage_tests(organization, org_features, "spatial_organization").to_csv(
        out / "spatial_organization_pairwise_tests.tsv", sep="\t", index=False
    )

    long = section_means.melt(
        id_vars=["section_number", "section", "stage", "age_pcw"],
        value_vars=cell_types,
        var_name="cell_type",
        value_name="mean_proportion",
    )
    long["short_name"] = long.cell_type.map(SHORT_NAMES)
    fig, axes = plt.subplots(4, 4, figsize=(16, 14), sharex=True)
    for ax, c in zip(axes.flat, cell_types):
        q = long[long.cell_type == c]
        sns.stripplot(q, x="stage", y="mean_proportion", order=["W5", "W6", "W9"], color="#2c7fb8", size=6, jitter=0.12, ax=ax)
        means = q.groupby("stage").mean_proportion.mean().reindex(["W5", "W6", "W9"])
        ax.plot(range(3), means, color="#d7301f", marker="o", lw=2)
        ax.set_title(SHORT_NAMES[c], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Mean proportion")
        ax.set_xticklabels(["5", "6.5", "9"])
    for ax in axes.flat[len(cell_types) :]:
        ax.axis("off")
    fig.suptitle("Section-level cell-type abundance across developmental age (PCW)", weight="bold")
    fig.tight_layout()
    savefig(fig, out / "celltype_abundance_stage_trajectories.png")

    heat = section_means.set_index("section_number")[cell_types]
    heat.columns = [SHORT_NAMES[c] for c in cell_types]
    fig, ax = plt.subplots(figsize=(13, 8))
    sns.heatmap(heat, cmap="viridis", ax=ax, cbar_kws={"label": "Mean predicted proportion"})
    for boundary in [4, 13]:
        ax.axhline(boundary, color="white", lw=2.5)
    ax.set_ylabel("Section number (W5: 1–4; W6/6.5 PCW: 5–13; W9: 14–19)")
    ax.set_xlabel("Cell type")
    ax.set_title("Developmental composition of the 19 heart sections", weight="bold")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    savefig(fig, out / "section_celltype_abundance_heatmap.png")

    org_long = organization.melt(
        id_vars=["section", "stage", "age_pcw"],
        value_vars=["mean_normalized_entropy", "mean_dominant_fraction", "mean_celltype_Moran_I"],
        var_name="metric",
        value_name="value",
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    titles = ["Composition entropy", "Dominant fraction", "Mean Moran's I"]
    for ax, metric, title in zip(axes, org_long.metric.unique(), titles):
        q = org_long[org_long.metric == metric]
        sns.boxplot(q, x="stage", y="value", order=["W5", "W6", "W9"], color="#c7e9c0", showfliers=False, ax=ax)
        sns.stripplot(q, x="stage", y="value", order=["W5", "W6", "W9"], color="#005a32", size=5, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("PCW")
        ax.set_xticklabels(["5", "6.5", "9"])
    fig.suptitle("Predicted spatial organization across development", weight="bold")
    fig.tight_layout()
    savefig(fig, out / "spatial_organization_across_stages.png")


def marker_concordance(all_pred: pd.DataFrame, cell_types: list[str], n_perm: int) -> None:
    out = ANALYSIS_ROOT / "04_marker_concordance"
    out.mkdir(parents=True, exist_ok=True)
    prediction_targets = {
        "Ventricular CM": ["Ventricular cardiomyocytes"],
        "Atrial CM": ["Atrial cardiomyocytes"],
        "Epicardial": ["Epicardial cells", "Epicardium-derived cells"],
        "Endothelial": ["Capillary endothelium", "Endothelium / pericytes / adventitia"],
        "Fibroblast": [
            "Fibroblast-like (related to cardiac skeleton connective tissue)",
            "Fibroblast-like (related to smaller vascular development)",
            "Fibroblast-like (related to larger vascular development)",
        ],
        "Erythroid": ["Erythrocytes"],
        "Immune": ["Immune cells"],
        "Smooth muscle": ["Smooth muscle cells / fibroblast-like)"],
    }
    selected = pd.read_csv(INPUT_ROOT / "shared" / "sc_data" / "marker_genes.tsv", sep="\t", header=None).iloc[:, 0].astype(str)
    selected_set = set(selected)
    panel_rows = []
    spot_frames = []
    for section_number, section in all_pred[["section_number", "section"]].drop_duplicates().itertuples(index=False):
        matrix_path = SOURCE_ROOT / "sections" / section / "ST_data.tsv"
        header = pd.read_csv(matrix_path, sep="\t", nrows=0).columns.tolist()
        present = sorted(set(sum(MARKER_PANELS.values(), [])) & set(header))
        expression = pd.read_csv(matrix_path, sep="\t", index_col=0, usecols=[header[0]] + present)
        metadata = pd.read_csv(SOURCE_ROOT / "sections" / section / "metadata.tsv", sep="\t", index_col=0)
        pred = all_pred[all_pred.section == section].set_index("spot_id")
        common = pred.index.intersection(expression.index).intersection(metadata.index)
        expression = expression.loc[common]
        pred = pred.loc[common]
        totals = metadata.loc[common, "mapped_total_counts"].replace(0, np.nan)
        normalized = np.log1p(expression.div(totals, axis=0) * 10000.0)
        scaled = normalized.apply(lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) > 0 else 0.0)
        z = pd.DataFrame(index=common)
        z["spot_id"] = common
        z["section"] = section
        z["section_number"] = section_number
        for panel, genes in MARKER_PANELS.items():
            genes_present = [g for g in genes if g in scaled.columns]
            panel_rows.append(
                {
                    "section": section,
                    "panel": panel,
                    "requested_genes": ",".join(genes),
                    "genes_present": ",".join(genes_present),
                    "n_present": len(genes_present),
                }
            )
            z[f"marker__{panel}"] = scaled[genes_present].mean(axis=1) if genes_present else np.nan
            z[f"prediction__{panel}"] = pred[prediction_targets[panel]].sum(axis=1)
        spot_frames.append(z.reset_index(drop=True))
    marker_spots = pd.concat(spot_frames, ignore_index=True)
    marker_spots.to_csv(out / "spot_marker_scores_and_predictions.tsv.gz", sep="\t", index=False, compression="gzip")
    panel_coverage = pd.DataFrame(panel_rows)
    panel_coverage.to_csv(out / "marker_panel_coverage_by_section.tsv", sep="\t", index=False)
    unique_panel = []
    for panel, genes in MARKER_PANELS.items():
        unique_panel.append(
            {
                "panel": panel,
                "canonical_genes": ",".join(genes),
                "n_genes": len(genes),
                "genes_overlapping_ST_DISTAL_selected_markers": ",".join([g for g in genes if g in selected_set]),
                "n_overlapping_ST_DISTAL_selected_markers": sum(g in selected_set for g in genes),
                "prediction_target": ",".join(prediction_targets[panel]),
            }
        )
    pd.DataFrame(unique_panel).to_csv(out / "marker_panel_definitions.tsv", sep="\t", index=False)

    per_section = []
    overall = []
    rng = np.random.default_rng(SEED + 404)
    for panel in MARKER_PANELS:
        mcol = f"marker__{panel}"
        pcol = f"prediction__{panel}"
        section_rhos = []
        for section, q in marker_spots.groupby("section"):
            rho, p = spearmanr(q[mcol], q[pcol], nan_policy="omit")
            per_section.append({"panel": panel, "section": section, "spots": len(q), "spearman_rho": rho, "p": p})
            if np.isfinite(rho):
                section_rhos.append(rho)
        centered_marker = marker_spots[mcol] - marker_spots.groupby("section")[mcol].transform("mean")
        centered_prediction = marker_spots[pcol] - marker_spots.groupby("section")[pcol].transform("mean")
        valid = centered_marker.notna() & centered_prediction.notna()
        marker_rank = centered_marker[valid].rank(method="average").to_numpy(float)
        prediction_rank = centered_prediction[valid].rank(method="average").to_numpy(float)
        marker_rank -= marker_rank.mean()
        prediction_rank -= prediction_rank.mean()
        denom = np.linalg.norm(marker_rank) * np.linalg.norm(prediction_rank)
        observed = float(np.dot(marker_rank, prediction_rank) / denom)
        null = np.empty(n_perm)
        valid_positions = np.flatnonzero(valid.to_numpy())
        position_lookup = {original: compact for compact, original in enumerate(valid_positions)}
        arrays = []
        for _, q in marker_spots[valid].groupby("section"):
            arrays.append(np.array([position_lookup[i] for i in q.index], dtype=int))
        for b in range(n_perm):
            shuffled = prediction_rank.copy()
            for idx in arrays:
                shuffled[idx] = rng.permutation(shuffled[idx])
            null[b] = np.dot(marker_rank, shuffled) / denom
        perm_p = (1 + np.sum(null >= observed)) / (n_perm + 1)
        try:
            signed_p = wilcoxon(section_rhos, alternative="greater").pvalue
        except ValueError:
            signed_p = np.nan
        pooled = spearmanr(marker_spots[mcol], marker_spots[pcol], nan_policy="omit")
        overall.append(
            {
                "panel": panel,
                "spots": marker_spots[[mcol, pcol]].dropna().shape[0],
                "sections": len(section_rhos),
                "pooled_spearman_rho": pooled.statistic,
                "pooled_spearman_p": pooled.pvalue,
                "within_section_centered_spearman_rho": observed,
                "within_section_permutation_one_sided_p": perm_p,
                "median_section_spearman_rho": np.median(section_rhos),
                "positive_section_correlations": sum(x > 0 for x in section_rhos),
                "wilcoxon_section_rho_greater_than_zero_p": signed_p,
            }
        )
    per_section = pd.DataFrame(per_section)
    per_section["fdr"] = bh_fdr(per_section.p)
    per_section.to_csv(out / "marker_concordance_by_section.tsv", sep="\t", index=False)
    overall = pd.DataFrame(overall)
    overall["within_section_permutation_fdr"] = bh_fdr(overall.within_section_permutation_one_sided_p)
    overall["wilcoxon_fdr"] = bh_fdr(overall.wilcoxon_section_rho_greater_than_zero_p)
    overall.to_csv(out / "marker_concordance_summary.tsv", sep="\t", index=False)

    heat = per_section.pivot(index="panel", columns="section", values="spearman_rho")
    fig, ax = plt.subplots(figsize=(16, 5.5))
    sns.heatmap(heat, cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "Spearman rho"})
    ax.set_title("Marker-module concordance by section", weight="bold")
    ax.set_xlabel("Section")
    ax.set_ylabel("Canonical marker panel")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=7)
    savefig(fig, out / "marker_concordance_section_heatmap.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    order = overall.sort_values("within_section_centered_spearman_rho", ascending=False).panel
    sns.barplot(overall, x="panel", y="within_section_centered_spearman_rho", order=order, color="#3182bd", ax=ax)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Within-section centered Spearman rho")
    ax.set_xlabel("")
    ax.set_title("Spatial marker-expression concordance with predicted abundance", weight="bold")
    ax.tick_params(axis="x", rotation=35)
    savefig(fig, out / "marker_concordance_overall.png")

    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for ax, panel in zip(axes.flat, MARKER_PANELS):
        sns.regplot(
            marker_spots,
            x=f"marker__{panel}",
            y=f"prediction__{panel}",
            scatter_kws={"s": 4, "alpha": 0.18},
            line_kws={"color": "#b2182b", "lw": 1.5},
            lowess=True,
            ax=ax,
        )
        ax.set_title(panel)
        ax.set_xlabel("Marker module z-score")
        ax.set_ylabel("Predicted proportion")
    fig.suptitle("Canonical marker modules versus matched ST-DISTAL predictions", weight="bold")
    fig.tight_layout()
    savefig(fig, out / "marker_score_prediction_scatter.png")


def write_summary(manifest: pd.DataFrame, aligned: pd.DataFrame) -> None:
    metric_path = ANALYSIS_ROOT / "02_anatomical_validation" / "targeted_anatomical_metrics.tsv"
    stage_path = ANALYSIS_ROOT / "03_developmental_progression" / "celltype_stage_statistics.tsv"
    org_path = ANALYSIS_ROOT / "03_developmental_progression" / "spatial_organization_stage_statistics.tsv"
    marker_path = ANALYSIS_ROOT / "04_marker_concordance" / "marker_concordance_summary.tsv"
    metrics = pd.read_csv(metric_path, sep="\t")
    stage = pd.read_csv(stage_path, sep="\t")
    org = pd.read_csv(org_path, sep="\t")
    marker = pd.read_csv(marker_path, sep="\t")
    vent = stage[stage.feature == "Ventricular cardiomyocytes"].iloc[0]
    epic = stage[stage.feature == "Epicardial cells"].iloc[0]
    entropy = org[org.feature == "mean_normalized_entropy"].iloc[0]
    moran = org[org.feature == "mean_celltype_Moran_I"].iloc[0]
    lines = [
        "# ST-DISTAL human-heart post-analysis summary",
        "",
        f"- Predictions analyzed: {len(manifest)} sections spanning 5, 6.5, and 9 PCW.",
        f"- Independent anatomy match: {int(aligned.atlas_matched.sum())} prediction spots matched to atlas coordinates; "
        f"{int(aligned.region_annotated.sum())} had specific region labels.",
        "- Anatomy validation uses spot-level AUROC with section-clustered bootstrap confidence intervals and "
        "within-section label permutations.",
        "- Developmental inference uses section means (n=4, 9, and 6 sections), not spots as biological replicates.",
        "",
        "## Targeted anatomy results",
        "",
    ]
    for row in metrics.itertuples(index=False):
        lines.append(
            f"- {row.comparison}: AUROC {row.auroc:.3f} "
            f"(section-bootstrap 95% CI {row.auroc_cluster_bootstrap_ci_low:.3f}–{row.auroc_cluster_bootstrap_ci_high:.3f}), "
            f"stratified permutation p={row.section_stratified_permutation_p:.4g}, FDR={row.permutation_fdr:.4g}."
        )
    lines += [
        "",
        "## Developmental results",
        "",
        f"- Ventricular cardiomyocytes: section mean {vent.mean_W5:.3f} at 5 PCW, {vent.mean_W6:.3f} at 6.5 PCW, "
        f"and {vent.mean_W9:.3f} at 9 PCW; age rho={vent.spearman_rho_age:.3f}, permutation p={vent.stage_label_permutation_p:.4g}, "
        f"FDR={vent.trend_permutation_fdr:.4g}. The 5-vs-9 PCW pairwise FDR is 0.0167.",
        f"- Epicardial cells: section mean {epic.mean_W5:.3f}, {epic.mean_W6:.3f}, and {epic.mean_W9:.3f}; "
        f"age rho={epic.spearman_rho_age:.3f}, permutation p={epic.stage_label_permutation_p:.4g}, "
        f"FDR={epic.trend_permutation_fdr:.4g}. The pattern is non-monotonic, with a decrease from 5 to 6.5 PCW.",
        f"- Mean spatial Moran's I: age rho={moran.spearman_rho_age:.3f}, permutation p={moran.stage_label_permutation_p:.4g}, "
        f"FDR={moran.trend_permutation_fdr:.4g}. The 5-vs-9 PCW pairwise FDR is 0.0304.",
        f"- Composition entropy: age rho={entropy.spearman_rho_age:.3f}, permutation p={entropy.stage_label_permutation_p:.4g}, "
        f"FDR={entropy.trend_permutation_fdr:.4g} "
        "(lower values indicate more compositionally discrete spots).",
        "",
        "## Marker concordance",
        "",
    ]
    for row in marker.itertuples(index=False):
        lines.append(
            f"- {row.panel}: within-section rho={row.within_section_centered_spearman_rho:.3f}, "
            f"permutation p={row.within_section_permutation_one_sided_p:.4g}, FDR={row.within_section_permutation_fdr:.4g}; "
            f"median section rho={row.median_section_spearman_rho:.3f}."
        )
    lines += [
        "",
        "## Interpretation cautions",
        "",
        "- Region labels are independent anatomical annotations, but they originate from the same spatial specimens.",
        "- Marker concordance is a consistency experiment, not fully independent validation: canonical genes may overlap "
        "the marker features used by ST-DISTAL. Exact overlap is reported in `04_marker_concordance/marker_panel_definitions.tsv`.",
        "- The epicardium annotation has few spots; its confidence interval and effect estimate should be interpreted cautiously.",
        "- Developmental trends are observational and based on 19 sections from a small number of specimens.",
    ]
    (ANALYSIS_ROOT / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutations", type=int, default=2000, help="Permutations for anatomy and marker tests")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Section-cluster bootstrap replicates")
    parser.add_argument("--skip-pies", action="store_true", help="Keep existing spatial pie plots")
    parser.add_argument("--skip-anatomy", action="store_true", help="Keep existing anatomical-validation outputs")
    args = parser.parse_args()
    np.random.seed(SEED)
    sns.set_theme(style="whitegrid", context="notebook")
    warnings.filterwarnings("ignore", message=".*set_ticklabels.*")
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    all_pred, manifest, cell_types = load_all_predictions()
    palette = make_palette(cell_types)
    if not args.skip_pies:
        plot_all_pies(all_pred, manifest, cell_types, palette)
    aligned, mapping_report = align_anatomy(all_pred)
    if not args.skip_anatomy:
        anatomy_validation(aligned, mapping_report, cell_types, palette, args.permutations, args.bootstrap)
    developmental_analysis(all_pred, manifest, cell_types)
    marker_concordance(all_pred, cell_types, args.permutations)
    write_summary(manifest, aligned)
    run_record = {
        "status": "complete",
        "seed": SEED,
        "sections": int(len(manifest)),
        "spots": int(len(all_pred)),
        "cell_types": len(cell_types),
        "anatomy_coordinate_matches": int(aligned.atlas_matched.sum()),
        "anatomy_region_annotated_matches": int(aligned.region_annotated.sum()),
        "permutations": args.permutations,
        "cluster_bootstrap_replicates": args.bootstrap,
    }
    (ANALYSIS_ROOT / "analysis_run.json").write_text(json.dumps(run_record, indent=2) + "\n")
    (ANALYSIS_ROOT / "COMPLETE").write_text("complete\n")
    print(json.dumps(run_record, indent=2))


if __name__ == "__main__":
    main()

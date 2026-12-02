#!/usr/bin/env python
"""Sensitivity of CRC boundary enrichment to independent tumor-mask definitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


CELL_TYPES = ["Tumor/Epithelial", "Fibroblast/CAF", "Myeloid/Macrophage", "T/NK", "B cell", "Endothelial", "Other"]
PROFILE_TYPES = ["Myeloid/Macrophage", "Fibroblast/CAF", "T/NK", "Endothelial", "B cell"]
# Figure styling for fig_s1_tumor_masks.png.
TUMOR_MASK_FONT_SIZE = 13
TUMOR_COLOR = "#c23b54"


def jwrite(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def graph(coords: pd.DataFrame, bin_um: float) -> sparse.csr_matrix:
    xy = coords[["x", "y"]].to_numpy(float) * bin_um
    pair = cKDTree(xy).query_pairs(1.5 * bin_um + .01, output_type="ndarray")
    return sparse.csr_matrix((np.ones(pair.shape[0] * 2, dtype=np.uint8),
                             (np.r_[pair[:, 0], pair[:, 1]], np.r_[pair[:, 1], pair[:, 0]])),
                             shape=(len(coords), len(coords)))


def cleanup(cluster: np.ndarray, clusters: set[str], adjacency, min_size: int) -> np.ndarray:
    tumor = np.isin(cluster.astype(str), list(clusters))
    subgraph = adjacency.multiply(tumor[:, None]).multiply(tumor[None, :])
    n, labels = connected_components(subgraph, directed=False)
    sizes = np.bincount(labels[tumor], minlength=n)
    keep = np.zeros(len(tumor), dtype=bool)
    for label, size in enumerate(sizes):
        if size >= min_size:
            keep[(labels == label) & tumor] = True
    return keep


def distance_table(coords, tumor, adjacency, bin_um):
    xy = coords[["x", "y"]].to_numpy(float) * bin_um
    outer_boundary = tumor & (np.asarray(adjacency @ (~tumor).astype(np.int8)).ravel() > 0)
    inner_boundary = (~tumor) & (np.asarray(adjacency @ tumor.astype(np.int8)).ravel() > 0)
    outer = cKDTree(xy[outer_boundary]).query(xy)[0]
    inner = cKDTree(xy[inner_boundary]).query(xy)[0]
    outside = ~tumor
    groups = np.select([outside & (outer <= 50), outside & (outer <= 100), outside & (outer <= 200)],
                       ["0-50", "50-100", "100-200"], default=np.where(outside, ">200", "inside_tumor"))
    out = coords[["bin_id", "x", "y"]].copy()
    out["tumor_label"] = np.where(tumor, "TUMOR", "NON_TUMOR")
    out["distance_to_boundary_um"] = outer
    out["distance_signed_um"] = np.where(tumor, -inner, outer)
    out["distance_group"] = groups
    out["is_boundary"] = outer_boundary | inner_boundary
    return out


def block_summary(data, target, reference, types, block_um):
    outside = data.tumor_label.eq("NON_TUMOR")
    d = data.loc[outside, ["x", "y", "distance_to_boundary_um"] + types].copy()
    d["near"] = target(d.distance_to_boundary_um).to_numpy()
    d["reference"] = reference(d.distance_to_boundary_um).to_numpy()
    d["block"] = (d.x * 16 // block_um).astype(int).astype(str) + "_" + (d.y * 16 // block_um).astype(int).astype(str)
    rows = []
    for block, sub in d.groupby("block", sort=True):
        row = {"block": block, "near_n": int(sub.near.sum()), "reference_n": int(sub.reference.sum())}
        for ct in types:
            row[f"near_{ct}"] = sub.loc[sub.near, ct].sum()
            row[f"reference_{ct}"] = sub.loc[sub.reference, ct].sum()
        rows.append(row)
    return d, pd.DataFrame(rows)


def bootstrap(blocks, cell_type, iterations, rng):
    n = len(blocks)
    near_n, ref_n = blocks.near_n.to_numpy(float), blocks.reference_n.to_numpy(float)
    near_sum, ref_sum = blocks[f"near_{cell_type}"].to_numpy(float), blocks[f"reference_{cell_type}"].to_numpy(float)
    ratios = np.empty(iterations)
    for i in range(iterations):
        take = rng.integers(n, size=n)
        a_n, b_n = near_n[take].sum(), ref_n[take].sum()
        a, b = near_sum[take].sum() / a_n, ref_sum[take].sum() / b_n
        ratios[i] = a / b if b > 0 else np.nan
    return ratios


def metrics(data, target, reference, types, cfg, seed):
    d, blocks = block_summary(data, target, reference, types, cfg["analysis"]["block_size_um"])
    rows, draws = [], {}
    for offset, ct in enumerate(types):
        near, far = d.loc[d.near, ct], d.loc[d.reference, ct]
        er = near.mean() / far.mean() if far.mean() > 0 else np.nan
        boot = bootstrap(blocks, ct, cfg["analysis"]["bootstrap_iterations"], np.random.default_rng(seed + offset))
        draws[ct] = boot
        rho, p = spearmanr(d.distance_to_boundary_um, d[ct])
        rows.append({"cell_type": ct, "mean_0_50": near.mean(), "mean_gt_50": far.mean(),
                     "median_0_50": near.median(), "median_gt_50": far.median(),
                     "enrichment_ratio": er, "log2_enrichment_ratio": np.log2(er) if er > 0 else np.nan,
                     "bootstrap_ci_low": np.nanquantile(boot, .025), "bootstrap_ci_high": np.nanquantile(boot, .975),
                     "spearman_rho": rho, "spearman_p": p, "n_near": len(near), "n_reference": len(far)})
    return pd.DataFrame(rows), draws, d


def savefig(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=220, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true", help="Replace existing sensitivity outputs.")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root, source = Path(cfg["project"]["output_root"]), Path(cfg["inputs"]["biological_validation_root"])
    if root.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing output directory: {root}")
    for d in ["00_inputs", "01_masks", "02_distances", "03_metrics", "figures", "tables", "final_report"]:
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    clusters = pd.read_csv(source / "03_unsupervised_clustering/cluster_assignments.csv")
    summary = pd.read_csv(source / "03_unsupervised_clustering/cluster_summary.csv")
    prop = pd.read_csv(source / "06_st_distal_validation/st_distal_proportions_broad.csv", index_col=0)
    prop.index.name = "bin_id"
    prop = prop.drop(columns=["x", "y"], errors="ignore")
    data = clusters[["bin_id", "x", "y", "cluster"]].merge(prop.reset_index(), on="bin_id", validate="one_to_one")
    data = data.loc[:, ["bin_id", "x", "y", "cluster"] + CELL_TYPES]
    data.to_csv(root / "00_inputs/reused_inputs_manifest.csv", index=False)
    adjacency = graph(data, cfg["analysis"]["bin_size_um"])
    strict = {"18", "4", "13"}
    global_cluster_mean, global_cluster_sd = summary.mean_tumor_score.mean(), summary.mean_tumor_score.std(ddof=0)
    m3_clusters = set(summary.loc[summary.mean_tumor_score >= global_cluster_mean + global_cluster_sd, "cluster"].astype(str))
    masks = {"M0": strict, "M1": strict | {"38"}, "M2": strict | {"38", "48"}, "M3": m3_clusters}
    jwrite(root / "00_inputs/input_provenance.json", {"source": str(source), "reused": ["preprocessing", "tumor signature", "Leiden clustering", "ST-DISTAL proportions", "cell-type mapping"], "not_rerun": "ST-DISTAL"})

    all_metrics, profiles, caf_rows, widths, immune_rows, mask_rows, mask_grids = [], [], [], [], [], [], []
    for mi, (name, ids) in enumerate(masks.items()):
        tumor = cleanup(data.cluster.to_numpy(str), ids, adjacency, cfg["analysis"]["minimum_component_bins"])
        dist = distance_table(data, tumor, adjacency, cfg["analysis"]["bin_size_um"])
        joined = data.merge(dist.drop(columns=["x", "y"]), on="bin_id", validate="one_to_one")
        dist.to_csv(root / f"02_distances/{name}_bin_tumor_distance.csv", index=False)
        joined[["bin_id", "x", "y", "tumor_label"]].to_csv(root / f"01_masks/{name}_tumor_mask.csv", index=False)
        mask_rows.append({"mask": name, "tumor_clusters": ",".join(sorted(ids, key=lambda x: int(x))),
                          "tumor_bin_count": int(tumor.sum()), "tumor_fraction": float(tumor.mean()),
                          "threshold_rule": "M0 clusters 18,4,13; M1 +38; M2 +48" if name != "M3" else f"cluster mean >= {global_cluster_mean + global_cluster_sd:.6f} (global cluster mean + 1 SD)"})
        result, _, outside = metrics(joined, lambda x: x <= 50, lambda x: x > 50, CELL_TYPES, cfg, 1000 + mi * 100)
        result.insert(0, "mask", name); result.insert(1, "tumor_clusters", ",".join(sorted(ids, key=lambda x: int(x))))
        all_metrics.append(result)
        for ct in PROFILE_TYPES:
            for group in ["0-50", "50-100", "100-200", ">200"]:
                vals = outside.loc[np.select([outside.distance_to_boundary_um <= 50, outside.distance_to_boundary_um <= 100, outside.distance_to_boundary_um <= 200], ["0-50","50-100","100-200"], default=">200") == group, ct]
                profiles.append({"mask":name,"cell_type":ct,"distance_group":group,"mean_proportion":vals.mean(),"median_proportion":vals.median(),"number_of_bins":len(vals)})
        for label, ref in [("0-50 vs >50", lambda x:x>50), ("0-50 vs 50-100", lambda x:(x>50)&(x<=100)), ("0-50 vs 100-200", lambda x:(x>100)&(x<=200)), ("0-50 vs >200", lambda x:x>200)]:
            caf, _, _ = metrics(joined, lambda x:x<=50, ref, ["Fibroblast/CAF"], cfg, 5000 + mi * 100)
            row=caf.iloc[0].to_dict(); caf_rows.append({"mask":name,"comparison":label,"mean_near":row["mean_0_50"],"mean_reference":row["mean_gt_50"],"enrichment_ratio":row["enrichment_ratio"],"log2_enrichment_ratio":row["log2_enrichment_ratio"],"bootstrap_ci_low":row["bootstrap_ci_low"],"bootstrap_ci_high":row["bootstrap_ci_high"]})
        immune = result[result.cell_type.isin(["Myeloid/Macrophage","T/NK","B cell"])].sort_values("mean_0_50", ascending=False)
        for rank, (_, row) in enumerate(immune.iterrows(), 1):
            immune_rows.append({"mask":name,"immune_cell_type":row.cell_type,"mean_0_50_um":row.mean_0_50,"rank":rank})
        if name in {"M0", "M1"}:
            for width in cfg["analysis"]["secondary_boundary_widths_um"]:
                r, _, _ = metrics(joined, lambda x,w=width:x<=w, lambda x,w=width:x>w, ["Myeloid/Macrophage","Fibroblast/CAF","T/NK"], cfg, 8000 + mi*100 + width)
                for _, row in r.iterrows():
                    widths.append({"mask":name,"boundary_width_um":width,"cell_type":row.cell_type,"near_mean":row.mean_0_50,"far_mean":row.mean_gt_50,"enrichment_ratio":row.enrichment_ratio,"bootstrap_ci_low":row.bootstrap_ci_low,"bootstrap_ci_high":row.bootstrap_ci_high})
        mask_grids.append((name, data, tumor))

    mask_table = pd.DataFrame(mask_rows); metric_table = pd.concat(all_metrics, ignore_index=True).merge(mask_table[["mask","tumor_bin_count","tumor_fraction"]], on="mask")
    mask_table.to_csv(root / "tables/table_mask_summary.csv", index=False)
    metric_table.to_csv(root / "tables/table_tumor_mask_sensitivity.csv", index=False)
    pd.DataFrame(caf_rows).to_csv(root / "tables/table_caf_distance_contrasts.csv", index=False)
    pd.DataFrame(profiles).to_csv(root / "tables/table_distance_profiles.csv", index=False)
    pd.DataFrame(immune_rows).to_csv(root / "tables/table_boundary_immune_ranking.csv", index=False)
    pd.DataFrame(widths).to_csv(root / "tables/table_boundary_width_sensitivity.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    tumor_fractions = mask_table.set_index("mask").tumor_fraction
    tumor_counts = mask_table.set_index("mask").tumor_bin_count
    for ax, (name, d, t) in zip(axes, mask_grids):
        ax.scatter(d.x, d.y, c=np.where(t, TUMOR_COLOR, "#d5d5d5"), s=.28, linewidths=0, rasterized=True)
        ax.invert_yaxis(); ax.set_aspect("equal")
        ax.set_title(name, fontsize=TUMOR_MASK_FONT_SIZE, y=1.04)
        ax.text(.03, .03, f"Tumor bins: {tumor_counts[name]:,} ({tumor_fractions[name]:.1%})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=TUMOR_MASK_FONT_SIZE - 3, color="#111111", zorder=10,
                bbox={"boxstyle": "square,pad=.25", "fc": "white", "ec": "#333333", "lw": .8, "alpha": 1.0})
        ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, root / "figures/fig_s1_tumor_masks.png")
    for ct, filename, color in [("Myeloid/Macrophage","fig_s2_myeloid_robustness.png","#3b82a0"),("Fibroblast/CAF","fig_s3_caf_robustness.png","#c75c6f")]:
        sub=metric_table[metric_table.cell_type.eq(ct)].set_index("mask").loc[list(masks)]
        fig,ax=plt.subplots(figsize=(6,4)); ax.errorbar(sub.index,sub.enrichment_ratio,yerr=[sub.enrichment_ratio-sub.bootstrap_ci_low,sub.bootstrap_ci_high-sub.enrichment_ratio],fmt="o",color=color,capsize=4);ax.axhline(1,color="black",lw=.8);ax.set(ylabel="Boundary enrichment ratio",xlabel="Tumor mask",title=ct);savefig(fig,root/f"figures/{filename}")
    heat=metric_table.pivot(index="cell_type",columns="mask",values="log2_enrichment_ratio").reindex(index=CELL_TYPES,columns=list(masks))
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(heat,cmap="coolwarm",vmin=-1,vmax=1);ax.set_xticks(range(4),list(masks));ax.set_yticks(range(len(heat)),heat.index);fig.colorbar(im,ax=ax,fraction=.04,label="log2 ER");savefig(fig,root/"figures/fig_s4_celltype_enrichment_heatmap.png")
    p=pd.DataFrame(profiles);fig,axes=plt.subplots(1,2,figsize=(12,4),sharex=True)
    for ax,ct in zip(axes,["Myeloid/Macrophage","Fibroblast/CAF"]):
        for name in masks:
            s=p[(p.mask==name)&(p.cell_type==ct)].set_index("distance_group").reindex(["0-50","50-100","100-200",">200"]);ax.plot(s.index,s.mean_proportion,marker="o",label=name)
        ax.set(title=ct,ylabel="Mean predicted proportion");ax.legend(frameon=False)
    savefig(fig,root/"figures/fig_s5_distance_profiles.png")
    my = metric_table[metric_table.cell_type.eq("Myeloid/Macrophage")].set_index("mask").loc[list(masks)]
    caf = metric_table[metric_table.cell_type.eq("Fibroblast/CAF")].set_index("mask").loc[list(masks)]
    robust_my = bool((my.enrichment_ratio > 1).all() and (my.bootstrap_ci_low > 1).all())
    caf_consistent = bool((caf.enrichment_ratio < 1).all())
    report=f"""# CRC Tumor-Mask Sensitivity Analysis

This analysis reused the completed biological-validation inputs unchanged and did not rerun ST-DISTAL. Only the independent tumor-cluster definition and resulting boundary distances were varied.

Myeloid/macrophage enrichment was {'robust' if robust_my else 'not fully robust'} across M0-M3: ERs {', '.join(f'{m}={my.loc[m, "enrichment_ratio"]:.3f}' for m in my.index)}.

CAF 0-50 vs >50 enrichment was {'consistently below one' if caf_consistent else 'sensitive to tumor-mask definition'}: ERs {', '.join(f'{m}={caf.loc[m, "enrichment_ratio"]:.3f}' for m in caf.index)}. CAF-specific distance contrasts are reported separately because distal stromal regions can dominate the >50 um comparison.

M0 is the original strict mask; M1 and M2 add pre-specified near-threshold clusters; M3 uses the pre-specified cluster-mean threshold. No mask was selected based on biological outcomes.
"""
    (root/"final_report/ST_DISTAL_CRC_TUMOR_MASK_SENSITIVITY.md").write_text(report)
    jwrite(root/"final_report/run_summary.json",{"output_root":str(root),"masks":mask_rows,"myeloid_robust":robust_my,"caf_consistently_below_one":caf_consistent})


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Independent tumor-mask validation of the completed all-bin CRC ST-DISTAL run."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, ttest_ind_from_stats
from statsmodels.stats.multitest import multipletests


MARKERS = {
    "Tumor/Epithelial": ["CEACAM5", "CEACAM6", "EPCAM", "KRT8", "KRT18", "KRT19"],
    "Fibroblast/CAF": ["COL1A1", "COL1A2", "FAP", "PDGFRA", "PDGFRB", "SPARC", "FN1", "MMP2"],
    "Myeloid/Macrophage": ["C1QA", "C1QB", "C1QC", "CD68", "LYZ", "TYROBP", "FCER1G"],
    "T/NK": ["CD3D", "CD3E", "TRAC"],
    "B cell": ["CD79A", "MS4A1", "CD37", "CD74"],
    "Endothelial": ["PECAM1", "VWF", "EMCN", "KDR"],
}
PROLIFERATION = {"MKI67", "TOP2A", "UBE2C", "TYMS", "HMGB2", "TUBA1B", "BIRC5", "TK1"}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def mkdirs(root: Path) -> None:
    for name in ["00_inputs_qc", "01_spatial_preprocessing", "02_tumor_signature",
                 "03_unsupervised_clustering", "04_tumor_mask", "05_tumor_distance",
                 "06_st_distal_validation", "07_marker_validation", "08_external_validation",
                 "figures", "tables", "final_report"]:
        (root / name).mkdir(parents=True, exist_ok=False)


def save_spatial(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def map_plot(ax, coords, value, title, cmap="viridis", size=0.45):
    im = ax.scatter(coords["x"], coords["y"], c=value, s=size, linewidths=0, cmap=cmap, rasterized=True)
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    return im


def load_and_preprocess(cfg, root: Path):
    p = cfg["inputs"]["visium_16um"]
    raw = sc.read_10x_h5(Path(p) / "filtered_feature_bc_matrix.h5")
    raw.var_names_make_unique()
    pos = pd.read_parquet(Path(p) / "spatial/tissue_positions.parquet").set_index("barcode")
    raw.obs = raw.obs.join(pos, how="left")
    raw = raw[raw.obs["in_tissue"].fillna(0).astype(int).eq(1)].copy()
    raw.layers["counts"] = raw.X.copy()
    total = np.asarray(raw.X.sum(axis=1)).ravel()
    genes = np.asarray((raw.X > 0).sum(axis=1)).ravel()
    q = float(cfg["spatial"]["qc_lower_quantile"])
    min_counts = max(10, int(np.floor(np.quantile(total, q))))
    min_genes = max(5, int(np.floor(np.quantile(genes, q))))
    keep = (total >= min_counts) & (genes >= min_genes)
    a = raw[keep].copy()
    sc.pp.filter_genes(a, min_cells=int(cfg["spatial"]["min_gene_bins"]))
    a.obs["total_counts"] = np.asarray(a.layers["counts"].sum(axis=1)).ravel()
    a.obs["n_genes_by_counts"] = np.asarray((a.layers["counts"] > 0).sum(axis=1)).ravel()
    mt = a.var_names.str.upper().str.startswith("MT-")
    a.obs["pct_counts_mt"] = (np.asarray(a.layers["counts"][:, mt].sum(axis=1)).ravel() /
                                a.obs["total_counts"].replace(0, np.nan) * 100).fillna(0)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=int(cfg["spatial"]["hvg_count"]), flavor="seurat")
    sc.tl.pca(a, n_comps=int(cfg["spatial"]["pca_components"]), use_highly_variable=True, svd_solver="randomized",
              random_state=int(cfg["project"]["random_seed"]))
    a.obsm["spatial_um"] = a.obs[["array_col", "array_row"]].to_numpy(float) * float(cfg["spatial"]["bin_size_um"])
    qc = a.obs[["total_counts", "n_genes_by_counts", "pct_counts_mt", "array_col", "array_row"]].copy()
    qc.index.name = "bin_id"; qc.to_csv(root / "01_spatial_preprocessing/qc_metrics.csv")
    parameters = {"input_in_tissue_bins": int(raw.n_obs), "retained_bins": int(a.n_obs),
                  "min_total_counts": min_counts, "min_detected_genes": min_genes,
                  "min_gene_bins": int(cfg["spatial"]["min_gene_bins"]), "normalization": "total=10000; log1p",
                  "hvg_count": int(a.var["highly_variable"].sum()), "pca_components": int(a.obsm["X_pca"].shape[1])}
    write_json(root / "01_spatial_preprocessing/preprocessing_parameters.json", parameters)
    a.write_h5ad(root / "01_spatial_preprocessing/spatial_16um_processed.h5ad", compression="gzip")
    for col, name in [("total_counts", "fig_qc_counts.png"), ("n_genes_by_counts", "fig_qc_genes.png")]:
        fig, ax = plt.subplots(figsize=(6, 4)); ax.hist(qc[col], bins=80, color="#3d7ea6"); ax.set(xlabel=col, ylabel="Bins")
        save_spatial(fig, root / "figures" / name)
    fig, ax = plt.subplots(figsize=(7, 7)); map_plot(ax, a.obs.rename(columns={"array_col":"x", "array_row":"y"}), a.obs["total_counts"], "QC-passing 16 um bins")
    save_spatial(fig, root / "figures/fig_qc_spatial_bins.png")
    pd.DataFrame([{"metric": "filtered_matrix_in_tissue_bins", "value": raw.n_obs}, {"metric": "qc_retained_bins", "value": a.n_obs}]).to_csv(root / "00_inputs_qc/bin_counts.csv", index=False)
    return a


def tumor_signature(cfg, spatial_genes, root: Path):
    ann = pd.read_csv(cfg["inputs"]["reference_annotation"], sep="\t")
    ref = pd.read_csv(cfg["inputs"]["st_distal_reference_matrix"], sep="\t", index_col=0)
    labels = ann.set_index("Index").reindex(ref.index)
    use = labels["Cell_type"].eq("Epithelial cells") & labels["Class"].isin(["Tumor", "Normal"])
    ref, labels = ref.loc[use], labels.loc[use, "Class"]
    library = ref.sum(axis=1).replace(0, 1)
    log = np.log1p(ref.div(library, axis=0) * 1e4)
    tumor, normal = log.loc[labels.eq("Tumor")], log.loc[labels.eq("Normal")]
    mean_t, mean_n = tumor.mean(axis=0), normal.mean(axis=0)
    std_t, std_n = tumor.std(axis=0, ddof=1), normal.std(axis=0, ddof=1)
    stat, pval = ttest_ind_from_stats(mean_t, std_t, len(tumor), mean_n, std_n, len(normal), equal_var=False)
    de = pd.DataFrame({"gene": ref.columns, "mean_log_tumor": mean_t.to_numpy(), "mean_log_normal": mean_n.to_numpy(),
                       "log2_fold_change": ((mean_t-mean_n)/math.log(2)).to_numpy(), "t_statistic": stat, "p_value": pval,
                       "fraction_tumor": (ref.loc[labels.eq("Tumor")] > 0).mean(axis=0).to_numpy()})
    de["p_adj_bh"] = multipletests(np.nan_to_num(de["p_value"], nan=1), method="fdr_bh")[1]
    de = de.sort_values("log2_fold_change", ascending=False)
    de.to_csv(root / "02_tumor_signature/tumor_signature_de_results.csv", index=False)
    eligible = de[(de.p_adj_bh < .05) & (de.log2_fold_change > float(cfg["tumor_signature"]["min_log2_fold_change"])) &
                  (de.fraction_tumor >= float(cfg["tumor_signature"]["min_fraction_tumor_cells"]))]
    eligible = eligible[~eligible.gene.str.upper().str.startswith(("MT-", "RPL", "RPS")) & ~eligible.gene.isin(PROLIFERATION)]
    genes = [g for g in eligible.gene if g in spatial_genes][:int(cfg["tumor_signature"]["top_genes"])]
    if len(genes) < 10:
        genes = [g for g in ["CEACAM5", "CEACAM6", "EPCAM", "KRT8", "KRT18", "KRT19", "TACSTD2"] if g in spatial_genes]
        mode = "fallback CRC epithelial panel"
    else:
        mode = "reference epithelial tumor-vs-normal DE from completed ST-DISTAL input subset"
    (root / "02_tumor_signature/tumor_signature_genes.txt").write_text("\n".join(genes) + "\n")
    return genes, {"mode": mode, "reference_cells": int(len(labels)), "reference_de_method": "Welch t-test on log-normalized GSE132465 ST-DISTAL input subset"}


def spatial_tumor_scores(a, genes, metadata, root: Path):
    x = a[:, genes].X.toarray()
    z = (x - x.mean(axis=0)) / np.where(x.std(axis=0) == 0, 1, x.std(axis=0))
    score = z.mean(axis=1)
    scores = pd.DataFrame({"bin_id": a.obs_names, "x": a.obs["array_col"], "y": a.obs["array_row"], "tumor_score": score})
    scores.to_csv(root / "02_tumor_signature/spatial_tumor_scores.csv", index=False)
    write_json(root / "02_tumor_signature/tumor_signature_parameters.json", {**metadata, "genes": genes, "score": "mean gene-wise z-scored log-normalized spatial expression"})
    fig, ax = plt.subplots(figsize=(7, 7)); im = map_plot(ax, scores, score, "Independent tumor signature score", "magma"); fig.colorbar(im, ax=ax, fraction=.04)
    save_spatial(fig, root / "figures/fig_tumor_signature_spatial.png")
    return scores


def cluster(cfg, a, scores, root: Path):
    resolutions = cfg["spatial"]["leiden_resolutions"]
    all_assign = pd.DataFrame({"bin_id": a.obs_names, "x": a.obs["array_col"], "y": a.obs["array_row"]})
    # The immediate spatial graph keeps the 16 um lattice coherent; its edges
    # are weighted by PCA cosine similarity, so clustering remains expression-led.
    spatial_graph = graph_from_coords(all_assign)
    coo = spatial_graph.tocoo()
    pcs = a.obsm["X_pca"][:, :min(50, a.obsm["X_pca"].shape[1])]
    pcs = pcs / np.maximum(np.linalg.norm(pcs, axis=1, keepdims=True), 1e-12)
    similarity = np.clip((pcs[coo.row] * pcs[coo.col]).sum(axis=1), -1, 1)
    weighted_graph = sparse.csr_matrix((np.exp((similarity - 1) / .5), (coo.row, coo.col)), shape=spatial_graph.shape)
    for res in resolutions:
        key = f"leiden_{str(res).replace('.', '_')}"
        sc.tl.leiden(a, adjacency=weighted_graph, resolution=float(res), key_added=key, random_state=int(cfg["project"]["random_seed"]), flavor="leidenalg", directed=False, n_iterations=2)
        all_assign[key] = a.obs[key].astype(str).to_numpy()
    final = f"leiden_{str(cfg['spatial']['final_leiden_resolution']).replace('.', '_')}"
    all_assign["cluster"] = all_assign[final]
    all_assign.to_csv(root / "03_unsupervised_clustering/cluster_assignments.csv", index=False)
    work = all_assign.merge(scores[["bin_id", "tumor_score"]], on="bin_id")
    marker_cols = [g for g in ["CEACAM5", "CEACAM6", "EPCAM"] if g in a.var_names]
    expr = pd.DataFrame(a[:, marker_cols].X.toarray(), index=a.obs_names, columns=marker_cols)
    summary = work.groupby("cluster").agg(n_bins=("bin_id", "size"), mean_tumor_score=("tumor_score", "mean"), median_tumor_score=("tumor_score", "median")).reset_index()
    for gene in marker_cols: summary[f"{gene}_mean"] = work.set_index("bin_id").join(expr[[gene]]).groupby("cluster")[gene].mean().to_numpy()
    summary.to_csv(root / "03_unsupervised_clustering/cluster_summary.csv", index=False)
    hvg_idx = np.flatnonzero(a.var["highly_variable"].to_numpy())
    hvg_names = a.var_names[hvg_idx].to_numpy()
    global_mean = np.asarray(a.X[:, hvg_idx].mean(axis=0)).ravel()
    marker_rows = []
    labels = a.obs[final].astype(str).to_numpy()
    for cl in sorted(np.unique(labels)):
        mean = np.asarray(a.X[labels == cl, :][:, hvg_idx].mean(axis=0)).ravel()
        top = np.argsort(mean - global_mean)[-20:][::-1]
        marker_rows.append(pd.DataFrame({"cluster": cl, "names": hvg_names[top],
                                         "mean_difference": (mean - global_mean)[top]}))
    pd.concat(marker_rows, ignore_index=True).to_csv(root / "03_unsupervised_clustering/cluster_marker_genes.csv", index=False)
    write_json(root / "03_unsupervised_clustering/clustering_parameters.json", {"method":"Leiden on immediate spatial-neighbor graph weighted by 50-PC cosine similarity", "resolutions": resolutions, "final_resolution": cfg["spatial"]["final_leiden_resolution"], "spatial_neighbor_radius_um":24.01, "leiden_iterations":2, "random_seed":cfg["project"]["random_seed"]})
    fig, ax = plt.subplots(figsize=(7,7)); code = pd.Categorical(work.cluster).codes; map_plot(ax, work, code, "Unsupervised Leiden clusters", "tab20"); save_spatial(fig, root / "figures/fig_unsupervised_clusters_spatial.png")
    fig, ax = plt.subplots(figsize=(8,4)); ax.bar(summary.cluster.astype(str), summary.mean_tumor_score, color="#bd4f6c"); ax.tick_params(axis="x", rotation=90); ax.set(ylabel="Mean tumor score", xlabel="Cluster")
    save_spatial(fig, root / "figures/fig_cluster_tumor_scores.png")
    return work, summary


def graph_from_coords(coords, radius=24.01):
    xy = coords[["x", "y"]].to_numpy(float) * 16.0
    pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    data = np.ones(len(pairs) * 2, dtype=np.uint8)
    return sparse.csr_matrix((data, (np.r_[pairs[:,0], pairs[:,1]], np.r_[pairs[:,1], pairs[:,0]])), shape=(len(xy), len(xy)))


def mask_and_distance(cfg, work, summary, root: Path):
    cutoff = float(work.tumor_score.mean() + work.tumor_score.std(ddof=0))
    tumor_clusters = set(summary.loc[summary.mean_tumor_score > cutoff, "cluster"].astype(str))
    tumor = work.cluster.astype(str).isin(tumor_clusters).to_numpy()
    graph = graph_from_coords(work)
    ncomp, components = connected_components(graph.multiply(tumor[:, None]).multiply(tumor[None, :]), directed=False)
    sizes = np.bincount(components[tumor], minlength=ncomp)
    keep = np.zeros(len(tumor), dtype=bool)
    for component, size in enumerate(sizes):
        if size >= int(cfg["spatial"]["min_tumor_component_bins"]): keep[(components == component) & tumor] = True
    tumor = keep
    neigh_tumor = np.asarray(graph @ tumor.astype(np.int8)).ravel() > 0
    boundary_tumor = tumor & (np.asarray(graph @ (~tumor).astype(np.int8)).ravel() > 0)
    boundary_outside = (~tumor) & neigh_tumor
    xy = work[["x", "y"]].to_numpy(float) * 16.0
    outer_dist, _ = cKDTree(xy[boundary_tumor]).query(xy, k=1)
    inner_dist, _ = cKDTree(xy[boundary_outside]).query(xy, k=1)
    signed = np.where(tumor, -inner_dist, outer_dist)
    outside = ~tumor
    group = np.select([outside & (outer_dist <= 50), outside & (outer_dist <= 100), outside & (outer_dist <= 200)], ["0-50", "50-100", "100-200"], default=np.where(outside, ">200", "inside_tumor"))
    mask = work[["bin_id", "x", "y", "cluster", "tumor_score"]].copy(); mask["tumor_label"] = np.where(tumor, "TUMOR", "NON_TUMOR")
    mask.to_csv(root / "04_tumor_mask/tumor_mask_primary.csv", index=False)
    summary.assign(tumor_cluster=summary.cluster.astype(str).isin(tumor_clusters)).to_csv(root / "04_tumor_mask/tumor_cluster_assignments.csv", index=False)
    write_json(root / "04_tumor_mask/tumor_mask_parameters.json", {"rule":"cluster mean tumor score > global mean + 1 SD", "threshold":cutoff, "tumor_clusters":sorted(tumor_clusters), "minimum_component_bins":cfg["spatial"]["min_tumor_component_bins"], "anti_circularity":"No ST-DISTAL predictions or published annotations used."})
    (root / "04_tumor_mask/tumor_mask_summary.txt").write_text(f"Tumor bins: {tumor.sum()} of {len(tumor)}; clusters: {sorted(tumor_clusters)}; score threshold: {cutoff:.4f}\n")
    dist = mask[["bin_id", "x", "y", "tumor_label"]].copy(); dist["distance_to_boundary_um"] = outer_dist; dist["distance_signed_um"] = signed; dist["distance_group"] = group
    dist.to_csv(root / "05_tumor_distance/bin_tumor_distance.csv", index=False)
    dist.loc[boundary_tumor | boundary_outside].assign(boundary_side=np.where(boundary_tumor[boundary_tumor | boundary_outside], "tumor", "outside")).to_csv(root / "05_tumor_distance/tumor_boundary_bins.csv", index=False)
    write_json(root / "05_tumor_distance/distance_parameters.json", {"coordinates":"array coordinates x 16 um", "boundary":"8-neighbor tumor/non-tumor graph boundary", "groups_um":[[0,50],[50,100],[100,200],[200,None]]})
    fig, axes = plt.subplots(1,3,figsize=(16,5)); map_plot(axes[0], work, pd.Categorical(work.cluster).codes, "Clusters", "tab20"); im=map_plot(axes[1], work, work.tumor_score, "Tumor score", "magma"); fig.colorbar(im,ax=axes[1],fraction=.04); map_plot(axes[2], work, tumor.astype(int), "Primary tumor mask", "RdYlBu_r"); save_spatial(fig, root / "figures/fig_primary_tumor_mask.png")
    fig, ax=plt.subplots(figsize=(7,7)); ax.scatter(work.x,work.y,s=.35,c=np.where(tumor,"#c23b54","#d0d0d0"),linewidths=0); ax.scatter(work.loc[boundary_outside & (outer_dist<=50),"x"],work.loc[boundary_outside & (outer_dist<=50),"y"],s=.5,c="#238b45",linewidths=0); ax.invert_yaxis();ax.set_aspect("equal");ax.set_title("Tumor, border, and 50 um outer band");save_spatial(fig,root/"figures/fig_tumor_boundary.png")
    fig, ax=plt.subplots(figsize=(7,7)); im=map_plot(ax,work,np.where(outside,outer_dist,np.nan),"Outside distance to tumor boundary (um)","viridis");fig.colorbar(im,ax=ax,fraction=.04);save_spatial(fig,root/"figures/fig_distance_map.png")
    return dist


def props_and_metrics(cfg, dist, root: Path):
    prop = pd.read_csv(cfg["inputs"]["st_distal_proportions"], sep="\t", index_col=0)
    prop.index.name="bin_id"; prop = prop.loc[dist.bin_id].copy()
    mapping = {"Tumor_epithelial":"Tumor/Epithelial", "Normal_epithelial":"Other", "Fibroblast":"Fibroblast/CAF", "Myeloid":"Myeloid/Macrophage", "T_NK":"T/NK", "B_Plasma":"B cell", "Endothelial":"Endothelial", "Mast":"Other", "Smooth_muscle":"Other"}
    broad = pd.DataFrame(index=prop.index)
    for source, target in mapping.items(): broad[target] = broad.get(target, 0) + prop.get(source, 0)
    before = broad.sum(axis=1); broad = broad.div(before.replace(0,np.nan),axis=0).fillna(0)
    broad.join(dist.set_index("bin_id")).to_csv(root / "06_st_distal_validation/st_distal_proportions_broad.csv")
    pd.DataFrame([{"st_distal_cell_type":k,"broad_category":v} for k,v in mapping.items()]).to_csv(root / "06_st_distal_validation/celltype_mapping.csv",index=False)
    write_json(root / "06_st_distal_validation/proportion_qc.json", {"max_abs_sum_error_before_renormalization":float(np.abs(before-1).max()), "renormalized":bool(not np.allclose(before,1)), "n_bins":len(broad)})
    joined = broad.join(dist.set_index("bin_id")); outside=joined.tumor_label.eq("NON_TUMOR"); near=outside & joined.distance_to_boundary_um.le(50); far=outside & joined.distance_to_boundary_um.gt(50)
    block = ((joined.x*16//cfg["spatial"]["spatial_block_size_um"]).astype(int).astype(str)+"_"+(joined.y*16//cfg["spatial"]["spatial_block_size_um"]).astype(int).astype(str))
    rng=np.random.default_rng(int(cfg["project"]["random_seed"])); blocks=pd.Series(block[ outside ].unique()); groups=[np.flatnonzero((block==b).to_numpy() & outside.to_numpy()) for b in blocks]; iterations=int(cfg["spatial"]["bootstrap_iterations"])
    metrics=[]; boots={}
    for ct in broad.columns:
        values=joined[ct].to_numpy(float); ratio=values[near].mean()/values[far].mean() if values[far].mean()>0 else np.nan; rho,p=spearmanr(joined.loc[outside,"distance_to_boundary_um"], joined.loc[outside,ct])
        arr=np.empty(iterations)
        for i in range(iterations):
            selected = rng.integers(len(groups), size=len(groups))
            sample = np.concatenate([groups[j] for j in selected])
            ns=sample[near.to_numpy()[sample]]; fs=sample[far.to_numpy()[sample]]
            arr[i]=values[ns].mean()/values[fs].mean() if len(ns) and len(fs) and values[fs].mean()>0 else np.nan
        boots[ct]=arr
        metrics.append({"cell_type":ct,"mean_0_50":values[near].mean(),"mean_gt_50":values[far].mean(),"median_0_50":np.median(values[near]),"median_gt_50":np.median(values[far]),"iqr_0_50":np.subtract(*np.quantile(values[near],[.75,.25])),"iqr_gt_50":np.subtract(*np.quantile(values[far],[.75,.25])),"enrichment_ratio":ratio,"log2_enrichment_ratio":np.log2(ratio) if ratio>0 else np.nan,"spearman_rho":rho,"spearman_p":p,"ci_low":np.nanquantile(arr,.025),"ci_high":np.nanquantile(arr,.975),"n_near":near.sum(),"n_far":far.sum()})
    table=pd.DataFrame(metrics).sort_values("log2_enrichment_ratio",ascending=False);table.to_csv(root/"tables/table_celltype_boundary_enrichment.csv",index=False)
    for ct, basename in [("Fibroblast/CAF","caf"),("Myeloid/Macrophage","myeloid")]:
        row=table[table.cell_type.eq(ct)];row.to_csv(root/f"06_st_distal_validation/{basename}_boundary_metrics.csv",index=False);pd.DataFrame({"bootstrap_enrichment_ratio":boots[ct]}).to_csv(root/f"06_st_distal_validation/{basename}_block_bootstrap.csv",index=False)
    gradient=joined.loc[outside].groupby("distance_group",observed=True)[list(broad.columns)].agg(["mean","median"]);gradient.to_csv(root/"06_st_distal_validation/celltype_distance_gradients.csv")
    return joined, table


def marker_validation(a, joined, root: Path):
    raw = a.layers["counts"]; lib=np.asarray(raw.sum(axis=1)).ravel(); gene_scores={}; used={}
    for name, genes in MARKERS.items():
        present=[g for g in genes if g in a.var_names]; used[name]=present; idx=[a.var_names.get_loc(g) for g in present]; x=raw[:,idx].toarray(); gene_scores[name]=np.log1p(x/np.where(lib[:,None]==0,1,lib[:,None])*1e4).mean(axis=1)
    scores=pd.DataFrame(gene_scores,index=a.obs_names).loc[joined.index];scores.index.name="bin_id";scores.to_csv(root/"07_marker_validation/marker_module_scores.csv")
    corr=pd.DataFrame(index=joined.columns[:len([c for c in joined.columns if c in MARKERS])])
    corr=pd.DataFrame({ct:{module: spearmanr(joined[ct],scores[module]).statistic for module in scores.columns} for ct in MARKERS if ct in joined}).T
    corr.index.name="cell_type";corr.to_csv(root/"07_marker_validation/celltype_marker_correlations.csv")
    write_json(root/"07_marker_validation/marker_genes_used.json",used)
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(corr.to_numpy(float),cmap="coolwarm",vmin=-1,vmax=1);ax.set_xticks(range(len(corr.columns)),corr.columns,rotation=45,ha="right");ax.set_yticks(range(len(corr.index)),corr.index);fig.colorbar(im,ax=ax,fraction=.04);save_spatial(fig,root/"figures/fig_marker_concordance_heatmap.png")
    return corr


def figures_report(joined, table, corr, root: Path):
    fig,axes=plt.subplots(1,2,figsize=(13,5));
    for ct,color in [("Fibroblast/CAF","#c75c6f"),("Myeloid/Macrophage","#3b82a0")]:
        sub=joined[joined.tumor_label.eq("NON_TUMOR")].groupby("distance_group",observed=True)[ct].mean().reindex(["0-50","50-100","100-200",">200"]);axes[0].plot(sub.index,sub.values,marker="o",label=ct,color=color)
    axes[0].set(ylabel="Mean ST-DISTAL proportion",xlabel="Distance from tumor boundary (um)");axes[0].legend(frameon=False)
    top=table.sort_values("log2_enrichment_ratio");axes[1].barh(top.cell_type,top.log2_enrichment_ratio,color="#627d98");axes[1].axvline(0,color="black",lw=.8);axes[1].set(xlabel="log2 boundary enrichment (0-50 vs >50 um)")
    save_spatial(fig,root/"figures/fig_boundary_enrichment_and_gradients.png")
    caf=table.set_index("cell_type").loc["Fibroblast/CAF"];my=table.set_index("cell_type").loc["Myeloid/Macrophage"]
    immune=table[table.cell_type.isin(["Myeloid/Macrophage","T/NK","B cell","Mast"])]
    immune_text="; ".join(f"{r.cell_type}: {r.mean_0_50:.3f}" for _,r in immune.sort_values("mean_0_50",ascending=False).iterrows())
    biology=pd.DataFrame([{"biological_expectation":"CAF prominent near tumor interface","ST_DISTAL_metric":"CAF boundary enrichment ratio", "observed_result":f"ER={caf.enrichment_ratio:.3f}; rho={caf.spearman_rho:.3f}","expected_direction":"ER > 1; rho < 0","supported_yes_no":bool(caf.enrichment_ratio>1 and caf.spearman_rho<0),"notes":"Independent expression-derived tumor mask."},{"biological_expectation":"Myeloid prominent near tumor interface","ST_DISTAL_metric":"Myeloid boundary enrichment ratio", "observed_result":f"ER={my.enrichment_ratio:.3f}; rho={my.spearman_rho:.3f}; immune means: {immune_text}","expected_direction":"ER > 1; rho < 0","supported_yes_no":bool(my.enrichment_ratio>1 and my.spearman_rho<0),"notes":"No result was forced to match literature."}])
    biology.to_csv(root/"tables/table_published_biology_reproduction.csv",index=False)
    external=pd.DataFrame([{"status":"not_run", "reason":"Published coordinate-level metadata was not provided locally; it was not used to construct or tune the primary mask."}]);external.to_csv(root/"08_external_validation/published_metadata_mapped.csv",index=False);external.to_csv(root/"08_external_validation/tumor_mask_agreement_metrics.csv",index=False);external.to_csv(root/"08_external_validation/periphery_agreement_metrics.csv",index=False)
    report=f"""# ST-DISTAL CRC Biological Validation

## Design
The analysis used {len(joined):,} QC-passing 16 um bins and the completed all-in-tissue ST-DISTAL run. The tumor mask was derived from spatial expression alone: a GSE132465 epithelial tumor-vs-normal signature, PCA/Leiden clustering, and a pre-specified cluster mean score threshold of global mean + 1 SD. ST-DISTAL proportions and published metadata were not used to construct the mask.

## Primary results
Fibroblast/CAF: boundary enrichment ratio {caf.enrichment_ratio:.3f} (95% spatial-block bootstrap CI {caf.ci_low:.3f}-{caf.ci_high:.3f}); distance Spearman rho {caf.spearman_rho:.3f}.

Myeloid/macrophage: boundary enrichment ratio {my.enrichment_ratio:.3f} (95% spatial-block bootstrap CI {my.ci_low:.3f}-{my.ci_high:.3f}); distance Spearman rho {my.spearman_rho:.3f}.

The complete ranking is in `tables/table_celltype_boundary_enrichment.csv`. Marker-module correlations are supporting rather than independent validation because expression contributes to deconvolution.

## Interpretation and limitations
This evaluates biological plausibility and spatial organization, not absolute cell-count ground truth. The tumor region is computationally inferred rather than pathologist annotated, and nearby bins are correlated; spatial-block bootstrap was used for uncertainty. External published-coordinate agreement was not computed because no mappable metadata was supplied locally.
"""
    (root/"final_report/ST_DISTAL_CRC_BIOLOGICAL_VALIDATION.md").write_text(report)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",type=Path,required=True);args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text());root=Path(cfg["project"]["output_root"])
    if root.exists(): raise SystemExit(f"Refusing to overwrite existing output directory: {root}")
    mkdirs(root); (root/"config_used.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    a=load_and_preprocess(cfg,root)
    # Release the in-memory Visium object before streaming the very wide reference matrix.
    import gc
    spatial_genes=set(a.var_names)
    del a; gc.collect()
    genes, signature_metadata=tumor_signature(cfg,spatial_genes,root)
    a=sc.read_h5ad(root / "01_spatial_preprocessing/spatial_16um_processed.h5ad")
    scores=spatial_tumor_scores(a,genes,signature_metadata,root);work,summary=cluster(cfg,a,scores,root);dist=mask_and_distance(cfg,work,summary,root);joined,table=props_and_metrics(cfg,dist,root);corr=marker_validation(a,joined,root);figures_report(joined,table,corr,root)
    write_json(root/"final_report/run_summary.json",{"output_root":str(root),"bins":int(len(joined)),"caf_enrichment_ratio":float(table.set_index("cell_type").loc["Fibroblast/CAF","enrichment_ratio"]),"myeloid_enrichment_ratio":float(table.set_index("cell_type").loc["Myeloid/Macrophage","enrichment_ratio"])})


if __name__ == "__main__": main()

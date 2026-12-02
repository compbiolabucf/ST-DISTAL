#!/usr/bin/env python
"""Per-major-tumor-region CRC interface analysis using completed M0 outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


ROOT = Path("/data2/alif/ST-DISTAL/st_distal_crc_cci/results/crc_biological_validation")
TABLES, FIGURES, REPORT = ROOT / "tables", ROOT / "figures", ROOT / "final_report"
TYPES = ["Myeloid/Macrophage", "T/NK", "Fibroblast/CAF", "B cell", "Endothelial"]
PLOT_TYPES = ["Myeloid/Macrophage", "T/NK", "Fibroblast/CAF"]
COLORS = {"Myeloid/Macrophage":"#2878B5", "T/NK":"#5AAE61", "Fibroblast/CAF":"#C75B61"}
# Figure styling: adjust these values to tune the tissue-layout map.
TISSUE_COLOR = "#999999"
TUMOR_COLOR = "#f44336"
NEIGHBORHOOD_COLOR = "#8fce00"
LEGEND_FONT_SIZE = 10
SEED, BLOCK_UM, N_BOOT, MIN_REGION_BINS = 42, 128, 1000, 100


def grid_adjacency(coords):
    xy = coords[["x", "y"]].to_numpy(float) * 16
    pairs = cKDTree(xy).query_pairs(24.01, output_type="ndarray")
    return sparse.csr_matrix((np.ones(len(pairs) * 2, dtype=np.uint8),
                             (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                             shape=(len(coords), len(coords)))


def crop(ax, coords):
    x, y = coords.x.to_numpy(), coords.y.to_numpy()
    px, py = (x.max()-x.min())*.015, (y.max()-y.min())*.015
    ax.set(xlim=(x.min()-px,x.max()+px),ylim=(y.max()+py,y.min()-py),aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines: ax.spines[side].set_visible(False)


def save(fig, name):
    fig.tight_layout(pad=.15)
    for ext, dpi in [("png",600),("pdf",None),("svg",None)]:
        kw={"bbox_inches":"tight","pad_inches":.025}
        if dpi: kw["dpi"]=dpi
        fig.savefig(FIGURES/f"{name}.{ext}",**kw)
    plt.close(fig)


def bootstrap(frame, near, reference, ct, seed):
    d = frame.loc[near | reference, ["x","y",ct]].copy()
    d["near"] = near.loc[d.index].to_numpy()
    d["reference"] = reference.loc[d.index].to_numpy()
    d["block"] = (d.x * 16 // BLOCK_UM).astype(int).astype(str) + "_" + (d.y * 16 // BLOCK_UM).astype(int).astype(str)
    rows=[]
    for _, sub in d.groupby("block", sort=False):
        rows.append({"near_n":sub.near.sum(),"ref_n":sub.reference.sum(),
                     "near_sum":sub.loc[sub.near,ct].sum(),"ref_sum":sub.loc[sub.reference,ct].sum()})
    b=pd.DataFrame(rows)
    rng=np.random.default_rng(seed); out=np.empty(N_BOOT)
    for i in range(N_BOOT):
        take=rng.integers(len(b),size=len(b)); near_mean=b.near_sum.iloc[take].sum()/b.near_n.iloc[take].sum()
        ref_mean=b.ref_sum.iloc[take].sum()/b.ref_n.iloc[take].sum()
        out[i]=near_mean/ref_mean if ref_mean else np.nan
    return np.nanquantile(out,[.025,.975])


def main():
    mask=pd.read_csv(ROOT/"04_tumor_mask/tumor_mask_primary.csv")
    prop=pd.read_csv(ROOT/"06_st_distal_validation/st_distal_proportions_broad.csv",index_col=0).reset_index(names="bin_id")
    data=mask[["bin_id","x","y","tumor_label"]].merge(prop[["bin_id"] + TYPES],on="bin_id",validate="one_to_one")
    adj=grid_adjacency(data)
    tumor=data.tumor_label.eq("TUMOR").to_numpy()
    tumor_adj=adj.multiply(tumor[:,None]).multiply(tumor[None,:])
    # Sparse multiplication can retain explicit zero entries; remove them so
    # disconnected tumor islands are not interpreted as graph edges.
    tumor_adj.eliminate_zeros()
    n_comp, comp=connected_components(tumor_adj,directed=False)
    sizes=np.bincount(comp[tumor],minlength=n_comp)
    candidate=[(c,int(sizes[c])) for c in np.unique(comp[tumor]) if sizes[c]>=MIN_REGION_BINS]
    candidate=sorted(candidate,key=lambda item:item[1],reverse=True)
    regions={f"T{i+1}":c for i,(c,_) in enumerate(candidate)}
    region_sizes={f"T{i+1}": size for i,(_,size) in enumerate(candidate)}
    if not regions: raise RuntimeError("No tumor components met the major-region threshold.")
    region_label=np.full(len(data),"",dtype=object)
    for name,c in regions.items(): region_label[(comp==c)&tumor]=name
    # Boundary distances for each independent tumor component.
    all_dist=np.full((len(data),len(regions)),np.inf)
    for j,(name,c) in enumerate(regions.items()):
        in_region=(comp==c)&tumor
        boundary=in_region & (np.asarray(adj @ (~tumor).astype(np.int8)).ravel()>0)
        all_dist[:,j]=cKDTree(data.loc[boundary,["x","y"]].to_numpy(float)*16).query(data[["x","y"]].to_numpy(float)*16)[0]
    nearest_idx=all_dist.argmin(axis=1)
    nearest_dist=all_dist.min(axis=1)
    nearest_name=np.array(list(regions))[nearest_idx]
    any_band=(~tumor)&(nearest_dist<=50)
    boundary_rows=[]
    region_rows=[]
    for name,c in regions.items():
        member=(comp==c)&tumor
        sub=data.loc[member]
        region_rows.append({"tumor_region":name,"tumor_bin_count":int(member.sum()),"tumor_area_um2":float(member.sum()*16*16),
                            "centroid_x":sub.x.mean(),"centroid_y":sub.y.mean()})
        local=(~tumor)&(nearest_name==name)&(nearest_dist<=50)
        for idx in np.flatnonzero(local):
            boundary_rows.append({"bin_id":data.bin_id.iloc[idx],"x":data.x.iloc[idx],"y":data.y.iloc[idx],
                                  "tumor_region":name,"distance_to_region_um":nearest_dist[idx],"boundary_0_50":True})
    regions_df=pd.DataFrame(region_rows)
    regions_df.to_csv(TABLES/"table_tumor_regions.csv",index=False)
    bands=pd.DataFrame(boundary_rows)
    bands.to_csv(TABLES/"table_tumor_region_boundary_bins.csv",index=False)

    metric_rows=[]
    for ri,(name,c) in enumerate(regions.items()):
        local=(~tumor)&(nearest_name==name)&(nearest_dist<=50)
        # Exclude every retained-region interface from the reference, then require >50 um from this region.
        ref=(~tumor)&(all_dist[:,ri]>50)&(~any_band)
        for ci,ct in enumerate(TYPES):
            lm,rm=data.loc[local,ct].mean(),data.loc[ref,ct].mean()
            er=lm/rm if rm else np.nan; low,high=bootstrap(data,pd.Series(local,index=data.index),pd.Series(ref,index=data.index),ct,SEED+ri*100+ci)
            metric_rows.append({"tumor_region":name,"cell_type":ct,"tumor_bin_count":region_sizes[name],
                                "boundary_bin_count":int(local.sum()),"local_mean":lm,"reference_mean":rm,
                                "enrichment_ratio":er,"log2_enrichment_ratio":np.log2(er) if er>0 else np.nan,
                                "ci_low":low,"ci_high":high})
    metrics=pd.DataFrame(metric_rows)
    metrics.to_csv(TABLES/"table_per_tumor_region_enrichment.csv",index=False)
    (TABLES/"per_tumor_region_parameters.json").write_text(json.dumps({"mask":"M0 primary mask","connectivity":"8-neighbor 16 um grid","minimum_major_region_bins":MIN_REGION_BINS,"bootstrap_iterations":N_BOOT,"block_size_um":BLOCK_UM,"reference":"non-tumor >50 um from target and outside all retained-region 0-50 um neighborhoods"},indent=2)+"\n")

    # Plot 1.
    fig,ax=plt.subplots(figsize=(6.0,5.0))
    ax.scatter(data.x,data.y,s=.48,c=TISSUE_COLOR,linewidths=0,rasterized=True)
    for i,(name,c) in enumerate(regions.items()):
        color=TUMOR_COLOR
        local=(~tumor)&(nearest_name==name)&(nearest_dist<=50)
        member=(comp==c)&tumor
        edge=member&(np.asarray(adj @ (~tumor).astype(np.int8)).ravel()>0)
        ax.scatter(data.loc[local,"x"],data.loc[local,"y"],s=.45,c=NEIGHBORHOOD_COLOR,alpha=.55,linewidths=0,rasterized=True)
        ax.scatter(data.loc[member,"x"],data.loc[member,"y"],s=.5,c=color,linewidths=0,rasterized=True)
        ax.scatter(data.loc[edge,"x"],data.loc[edge,"y"],s=.55,c="#3D3030",linewidths=0,rasterized=True)
        row=regions_df[regions_df.tumor_region.eq(name)].iloc[0]
        ax.text(row.centroid_x,row.centroid_y,name,ha="center",va="center",fontsize=7,fontweight="bold",color="white",
                bbox={"boxstyle":"round,pad=.12","fc":"#333333","ec":"none","alpha":.72})
    crop(ax,data); ax.legend(handles=[Line2D([],[],marker="o",linestyle="",color=TISSUE_COLOR,label="Other tissue",markersize=4),
                                      Line2D([],[],marker="o",linestyle="",color=TUMOR_COLOR,label="Tumor",markersize=4),
                                      Line2D([],[],marker="o",linestyle="",color=NEIGHBORHOOD_COLOR,label="0–50 µm neighborhood",markersize=4)],
                           loc="lower left",fontsize=LEGEND_FONT_SIZE,frameon=False,handletextpad=.3,labelspacing=.2)
    save(fig,"fig_tumor_region_layout")

    # Plot 2.
    fig,ax=plt.subplots(figsize=(5.8,3.7));names=list(regions);x=np.arange(len(names));offsets=[-.22,0,.22]
    for off,ct in zip(offsets,PLOT_TYPES):
        d=metrics[metrics.cell_type.eq(ct)].set_index("tumor_region").loc[names]
        ax.errorbar(x+off,d.enrichment_ratio,yerr=[d.enrichment_ratio-d.ci_low,d.ci_high-d.enrichment_ratio],
                    fmt="o",ms=4.5,lw=1.1,capsize=2,color=COLORS[ct],label={"Myeloid/Macrophage":"Myeloid","Fibroblast/CAF":"CAF"}.get(ct,ct))
    labels=[f"{name}\nn={int(regions_df.set_index('tumor_region').loc[name,'tumor_bin_count']):,}" for name in names]
    ax.axhline(1,color="#555",ls="--",lw=.8);ax.set(xticks=x,xticklabels=labels,xlabel="Tumor region",ylabel="Enrichment ratio",
                                                    title="Per-tumor-region interface enrichment")
    ax.legend(loc="upper right",fontsize=6.5,frameon=False);ax.tick_params(labelsize=7);ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
    save(fig,"fig_per_tumor_region_enrichment")

    primary=metrics[metrics.cell_type.isin(PLOT_TYPES)].pivot(index="tumor_region",columns="cell_type",values=["enrichment_ratio","ci_low","ci_high"]).loc[names]
    my=metrics[metrics.cell_type.eq("Myeloid/Macrophage")].set_index("tumor_region").loc[names]
    count=int((my.enrichment_ratio>1).sum())
    lines=["# Per-Tumor-Region Spatial Analysis","",f"Major M0 tumor regions: {len(names)} (minimum component size {MIN_REGION_BINS} bins).",
           "", "## Region Sizes"]
    for _, row in regions_df.iterrows():
        lines.append(f"- {row.tumor_region}: {int(row.tumor_bin_count):,} bins; {row.tumor_area_um2:,.0f} um2.")
    lines += ["", "## Enrichment"]
    for name in names:
        lines.append(f"- {name}: Myeloid ER={my.loc[name,'enrichment_ratio']:.3f} (95% CI {my.loc[name,'ci_low']:.3f}–{my.loc[name,'ci_high']:.3f}); "
                     f"T/NK ER={primary.loc[name,('enrichment_ratio','T/NK')]:.3f}; CAF ER={primary.loc[name,('enrichment_ratio','Fibroblast/CAF')]:.3f}.")
    if len(names) >= 2 and count==len(names):
        lines += ["",f"Myeloid/macrophage enrichment was observed around {count} of {len(names)} major tumor regions, indicating that the global tumor-interface signal was reproduced across spatially distinct tumor foci."]
    elif len(names) == 1:
        lines += ["", "The M0 mask forms one connected major tumor component under the pre-specified 8-neighbor, 100-bin rule. Therefore, this analysis confirms the local enrichment for that component but cannot independently test replication across multiple disconnected major tumor foci."]
    else:
        lines += ["",f"Myeloid/macrophage enrichment was observed around {count} of {len(names)} major tumor regions; the regional estimates show spatial heterogeneity and should not be attributed uniformly to every tumor focus."]
    (REPORT/"PER_TUMOR_REGION_ANALYSIS.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()

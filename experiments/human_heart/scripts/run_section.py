#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from common import Tee, load_config, params, resolve_section, set_seed, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ST-DISTAL on one heart section")
    parser.add_argument("--section", required=True, help="Section number (1-19) or full section name")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/default.yaml")
    parser.add_argument("--device", help="Override device, e.g. cuda:0 or CPU")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-pseudo-cache", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg["st_distal"]["device"] = args.device
    record = resolve_section(cfg, args.section)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    output = Path(cfg["project"]["output_root"]) / record.section
    if output.exists():
        if args.overwrite:
            shutil.rmtree(output)
        else:
            raise SystemExit(f"Output exists: {output}. Use --overwrite to replace it.")
    for sub in ["deconvolution", "figures", "logs"]:
        (output / sub).mkdir(parents=True, exist_ok=True)
    (output / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    inputs = Path(cfg["data"]["prepared_input_root"])
    sc_path = inputs / "shared" / "sc_data"
    st_path = Path(record.input_dir)
    deconv = output / "deconvolution"
    cache = Path(cfg["data"]["prepared_input_root"]) / "shared" / "pseudo_ST.pkl"
    use_cache = cfg["st_distal"].get("reuse_pseudo_spots", True) and not args.no_pseudo_cache
    generate_pseudo = True
    if use_cache and cache.exists():
        try:
            os.link(cache, deconv / "pseudo_ST.pkl")
        except OSError:
            shutil.copy2(cache, deconv / "pseudo_ST.pkl")
        generate_pseudo = False

    code_root = Path(cfg["data"]["st_distal_code_root"])
    sys.path.insert(0, str(code_root))
    old_cwd = Path.cwd()
    os.chdir(code_root)
    from STDISTAL.STDISTAL import run_STDISTAL
    if not hasattr(pd.DataFrame, "append"):
        pd.DataFrame.append = lambda self, other, **kwargs: pd.concat([self, other], **kwargs)

    paths = {"sc_path": str(sc_path), "ST_path": str(st_path), "output_path": str(deconv)}
    log_path = output / "logs" / "st_distal.log"
    terminal_out, terminal_err = sys.stdout, sys.stderr
    try:
        with log_path.open("w") as log, \
                contextlib.redirect_stdout(Tee(terminal_out, log)), \
                contextlib.redirect_stderr(Tee(terminal_err, log)):
            result = run_STDISTAL(
                paths,
                load_test_groundtruth=False,
                use_marker_genes=True,
                external_genes=True,
                generate_new_pseudo_spots=generate_pseudo,
                fraction_pie_plot=False,
                cell_type_distribution_plot=False,
                n_jobs=cfg["st_distal"]["n_jobs"],
                GCN_device=cfg["st_distal"]["device"],
                **params(cfg),
            )
            result.write_h5ad(deconv / "results.h5ad")
    finally:
        os.chdir(old_cwd)

    if use_cache and generate_pseudo and not cache.exists():
        temporary = cache.with_suffix(".tmp")
        shutil.copy2(deconv / "pseudo_ST.pkl", temporary)
        temporary.replace(cache)

    prediction = pd.read_csv(deconv / "predict_result.csv", index_col=0)
    proportions = prediction.div(prediction.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    proportions.to_csv(deconv / "proportions.tsv.gz", sep="\t", compression="gzip")
    prediction.to_csv(deconv / "abundance_raw.tsv.gz", sep="\t", compression="gzip")
    coords = pd.read_csv(st_path / "coordinates.csv", index_col=0).loc[proportions.index]
    dominant = pd.DataFrame({
        "dominant_cell_type": proportions.idxmax(axis=1),
        "dominant_probability": proportions.max(axis=1),
    }, index=proportions.index).join(coords)
    dominant.to_csv(deconv / "dominant_labels.tsv", sep="\t")

    fig, ax = plt.subplots(figsize=(8, 7))
    categories = pd.Categorical(dominant.dominant_cell_type)
    palette = plt.get_cmap("tab20", max(1, len(categories.categories)))
    ax.scatter(dominant.x, dominant.y, c=categories.codes, cmap=palette, s=55,
               edgecolors="#333333", linewidths=0.2)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=palette(i),
                          markeredgecolor="#333333", label=label)
               for i, label in enumerate(categories.categories)]
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"ST-DISTAL dominant cell type: {record.section}")
    fig.tight_layout(); fig.savefig(output / "figures" / "dominant_cell_types.png", dpi=220); plt.close(fig)

    summary = {
        "status": "complete", "section_number": int(record.section_number),
        "section": record.section, "developmental_stage": record.developmental_stage,
        "spots": int(len(proportions)), "cell_types": proportions.columns.tolist(),
        "marker_genes": sum(1 for _ in (sc_path / "marker_genes.tsv").open()),
        "pseudo_spots": cfg["st_distal"]["pseudo_spots"],
        "pseudo_spots_reused": not generate_pseudo,
        "device": cfg["st_distal"]["device"],
        "output": str(output),
    }
    write_json(output / "run_summary.json", summary)
    (output / "COMPLETE").write_text("ST-DISTAL run completed successfully.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

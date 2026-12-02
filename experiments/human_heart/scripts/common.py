from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


WORKSPACE = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    return cfg


def section_table(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["data"]["prepared_input_root"]) / "section_manifest.tsv"
    if not path.exists():
        raise SystemExit(f"Prepared inputs not found: {path}. Run scripts/prepare_inputs.py first.")
    return pd.read_csv(path, sep="\t")


def resolve_section(cfg: dict, value: str) -> pd.Series:
    table = section_table(cfg)
    text = str(value)
    if text.isdigit():
        found = table[table.section_number == int(text)]
    else:
        found = table[table.section == text]
    if len(found) != 1:
        choices = ", ".join(f"{r.section_number}:{r.section}" for r in table.itertuples())
        raise SystemExit(f"Unknown section {value!r}. Choices: {choices}")
    return found.iloc[0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def params(cfg: dict) -> dict:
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


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


class Tee:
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

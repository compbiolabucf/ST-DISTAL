# File contents

- `config/run_crc.yaml` — ST-DISTAL CRC run name, data paths, sampling settings, model parameters, and marker genes.
- `config/crc_biological_validation.yaml` — inputs, output path, tumor-signature and clustering settings, and bootstrap parameters for the primary validation analysis.
- `config/crc_tumor_mask_sensitivity.yaml` — input/output paths and settings for M0–M3 tumor-mask sensitivity analysis.
- `scripts/run_crc_config.py` — prepares the CRC single-cell and spatial inputs, runs ST-DISTAL, and writes cell-proportion predictions and run metrics.
- `scripts/run_crc_biological_validation.py` — derives the tumor signature and mask, calculates boundary enrichment and distance profiles, and calculates marker concordance.
- `scripts/run_crc_tumor_mask_sensitivity.py` — recalculates enrichment and distance profiles across four tumor masks (M0–M3).
- `scripts/run_crc_per_tumor_region_analysis.py` — calculates enrichment and bootstrap confidence intervals for the T1–T3 tumor-region interfaces.

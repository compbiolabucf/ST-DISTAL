# File contents

- `config/default.yaml` — model settings, random seed, and data and output paths.
- `requirements-lock.txt` — pinned Python package versions.
- `scripts/common.py` — shared configuration, parameter, and random-seed helpers.
- `scripts/prepare_inputs.py` — prepares the single-cell reference and spatial sections for ST-DISTAL.
- `scripts/run_section.py` — runs ST-DISTAL for one section and saves its predictions.
- `scripts/run_all.py` — runs the section-level prediction script across selected sections.
- `scripts/analyze_predictions.py` — calculates anatomical, developmental, and marker-concordance statistics from the predictions. It also produces diagnostic plots.

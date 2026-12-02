#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import load_config, section_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 19 heart sections sequentially")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/default.yaml")
    parser.add_argument("--device", help="Override device, e.g. cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--sections", help="Optional comma-separated section numbers")
    args = parser.parse_args()
    cfg = load_config(args.config)
    table = section_table(cfg)
    if args.sections:
        wanted = {int(x) for x in args.sections.split(",")}
        table = table[table.section_number.isin(wanted)]
    failures = []
    runner = Path(__file__).resolve().parent / "run_section.py"
    for record in table.itertuples(index=False):
        command = [sys.executable, str(runner), "--config", str(args.config),
                   "--section", str(record.section_number)]
        if args.device:
            command.extend(["--device", args.device])
        if args.overwrite:
            command.append("--overwrite")
        print(f"\n===== Running {record.section} =====", flush=True)
        result = subprocess.run(command)
        if result.returncode:
            failures.append(record.section)
            if not args.continue_on_error:
                raise SystemExit(result.returncode)
    if failures:
        raise SystemExit(f"Failed sections: {', '.join(failures)}")
    print(f"Completed {len(table)} section(s).", flush=True)


if __name__ == "__main__":
    main()

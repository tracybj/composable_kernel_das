"""Print the active provider schedules from chronological GPU3 qualification tables."""
import csv
from pathlib import Path
import re
import sys


def qualified_entries(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        seen = set()
        for row in csv.DictReader(stream):
            if row["decision"] != "adopted":
                continue
            if (row["arch"], row["dtype"], row["layout"]) != ("gfx936", "bf16", "NN"):
                raise ValueError(f"Unexpected target in {path}")
            key = tuple(int(row[field]) for field in ("provider", "G", "M", "N", "K"))
            name = row["schedule"]
            if min(key) < 1 or key in seen or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError(f"Invalid tuning entry {key}, {name}")
            if (int(row["full_repeats"]) < 3 or int(row["full_failed"]) != 0 or
                    row["boundary"] != "PASS" or float(row["R_frozen_max"]) < 1.01):
                raise ValueError(f"Incomplete qualification for {key}")
            seen.add(key)
            yield key, name


def main():
    here = Path(__file__).resolve().parent
    tables = [Path(arg) for arg in sys.argv[1:]] or [
        here / "results.csv",
        here.parent / "bf16_nn_gpu3_target102_20261204" / "results.csv",
        here.parent / "bf16_nn_gpu3_1126_cycle_20261204" / "adopted.csv",
    ]
    active = {}
    for table in tables:
        active.update(qualified_entries(table))
    print("// Generated from qualified BF16 NN benchmark results by emit_bf16_nn_schedules.py.")
    for key, name in active.items():
        print("        {" + ", ".join(map(str, key)) + ", Schedule::" + name + "},")


if __name__ == "__main__":
    main()

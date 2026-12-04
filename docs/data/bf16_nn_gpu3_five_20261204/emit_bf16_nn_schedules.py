"""Print the example provider's compiled tuning entries from this GPU3 qualification."""
import csv
from pathlib import Path
import re


def main():
    results = Path(__file__).with_name("results.csv")
    entries = []
    keys = set()
    with results.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["decision"] != "adopted":
                continue
            if (row["arch"], row["dtype"], row["layout"]) != ("gfx936", "bf16", "NN"):
                raise ValueError("Unexpected target")
            key = tuple(int(row[field]) for field in ("provider", "G", "M", "N", "K"))
            name = row["schedule"]
            if min(key) < 1 or key in keys or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError(f"Invalid tuning entry {key}, {name}")
            if (int(row["full_repeats"]) != 3 or int(row["full_failed"]) != 0 or
                    row["boundary"] != "PASS" or float(row["R_frozen_max"]) < 1.01):
                raise ValueError(f"Incomplete qualification for {key}")
            keys.add(key)
            entries.append("        {" + ", ".join(map(str, key)) + ", Schedule::" + name + "},")
    print("// Generated from qualified BF16 NN benchmark results by emit_bf16_nn_schedules.py.")
    for entry in entries:
        print(entry)


if __name__ == "__main__":
    main()

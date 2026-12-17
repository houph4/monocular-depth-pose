"""Build the explorer's paired observations from the published score archive."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def observations():
    rows = defaultdict(dict)
    with gzip.open(ROOT / "results/shared_prior.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            rows[(row["target"], row["condition"])][row["method"]] = row

    panels = defaultdict(list)
    for (target, condition), methods in sorted(rows.items()):
        pair = [methods["priorda"], methods["adapter"]]
        if not all(r["mae_mm"] and r["evaluated"] == "1" for r in pair):
            continue
        assert pair[0]["reference_pixels"] == pair[1]["reference_pixels"]
        full = all(
            int(float(r["reference_pixels"])) > 0
            and float(r["reference_pixels"]) == float(r["valid_pixels"])
            for r in pair
        )
        metrics = [float(r[k]) for r in pair for k in ("mae_mm", "ar")]
        ds, scene, frame, obj = target.split("_")
        panels[ds + "_" + condition].append(
            [[int(scene), int(frame), int(obj)], *metrics, int(full)]
        )
    return panels


if __name__ == "__main__":
    panels = observations()
    for key, entries in panels.items():
        print(key, len(entries), "paired,", sum(r[-1] for r in entries), "full")
    payload = json.dumps(panels, separators=(",", ":"), allow_nan=False)
    path = ROOT / "docs/explorer/pairs.js"
    path.write_text("window.pairs = " + payload + ";\n", encoding="utf8")

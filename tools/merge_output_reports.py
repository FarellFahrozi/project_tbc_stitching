"""
Merge every per-sample `*_classification_report.csv` found UNDER
output/hasil_deteksi/ into a single combined report CSV.

Source layout (4 levels, same as runs/clinical):
    output/hasil_deteksi/<Kategori>/<overlapXX>/<sample>/<file>_classification_report.csv

Output schema (9 columns, matching the requested format):
    Total Field of view, total boxes, total FoVs(+), total FoVs(-),
    Av AFB/FoVs(+), Classification Result   <- 6 columns copied verbatim
    Kategori        - top-level category folder (negatif, scanty, tb1+, ...)
    File_Source     - the report's filename
    Relative_Path   - path relative to output/hasil_deteksi/<Kategori>/ using
                      "\\" separators, e.g. overlap30\\<sample>\\<file>.csv

The already-combined `gabungan_hasil_deteksi.csv` and any non-report CSV are
ignored (the glob only matches *_classification_report.csv). Rows are sorted by
(Kategori, overlap, sample).
"""
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "output" / "hasil_deteksi"
OUT = SRC / "laporan_gabungan_hasil_deteksi.csv"

HEADER_6 = [
    "Total Field of view",
    "total boxes",
    "total FoVs(+)",
    "total FoVs(-)",
    "Av AFB/FoVs(+)",
    "Classification Result",
]
HEADER = HEADER_6 + ["Kategori", "File_Source", "Relative_Path"]


def overlap_sort_key(overlap_dir: str) -> int:
    """overlap20 -> 20, falls back to a large number for odd names."""
    digits = "".join(ch for ch in overlap_dir if ch.isdigit())
    return int(digits) if digits else 10**9


def main() -> int:
    reports = sorted(SRC.rglob("*_classification_report.csv"))
    if not reports:
        print(f"No reports found under {SRC}", file=sys.stderr)
        return 1

    rows = []
    skipped = []
    for rep in reports:
        rel = rep.relative_to(SRC)
        parts = rel.parts  # (Kategori, overlapXX, sample, filename)
        if len(parts) != 4:
            skipped.append((str(rel), f"unexpected depth {len(parts)}"))
            continue
        kategori, overlap_dir, sample, filename = parts

        with open(rep, "r", newline="", encoding="utf-8") as f:
            data = list(csv.reader(f))
        # Expect a header line + exactly one data line.
        data_rows = [r for r in data[1:] if r and any(c.strip() for c in r)]
        if not data_rows:
            skipped.append((str(rel), "no data row"))
            continue
        values = data_rows[0]
        if len(values) < 6:
            skipped.append((str(rel), f"only {len(values)} columns"))
            continue
        values = values[:6]

        relative_path = "\\".join([overlap_dir, sample, filename])
        rows.append({
            "values": values,
            "kategori": kategori,
            "file_source": filename,
            "relative_path": relative_path,
            "_sort": (kategori, overlap_sort_key(overlap_dir), sample),
        })

    rows.sort(key=lambda r: r["_sort"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for r in rows:
            w.writerow(r["values"] + [r["kategori"], r["file_source"], r["relative_path"]])

    per_cat = Counter(r["kategori"] for r in rows)
    print(f"Wrote {len(rows)} rows -> {OUT}")
    for cat in sorted(per_cat):
        print(f"  {cat:8} : {per_cat[cat]} rows")
    if skipped:
        print("SKIPPED:")
        for path, why in skipped:
            print(f"  {path} ({why})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

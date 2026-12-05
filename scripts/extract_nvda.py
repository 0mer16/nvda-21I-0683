"""Reproducibly extract the NVDA development dataset from the instructor-supplied multi-ticker CSV.

Usage: python scripts/extract_nvda.py <all_stocks_5yr.csv> data/nvda.csv [--through YYYY-MM-DD]

Output columns exactly: date,open,high,low,close,volume (ascending, validated). The --through option
produces the earlier DVC snapshot (v1); without it the full history is written (v2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nvda.data import FIELDS, file_sha256, load_csv_bars  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("dest")
    ap.add_argument("--through", default=None)
    a = ap.parse_args()
    bars, rep = load_csv_bars(a.source)
    if rep.invalid:
        print(f"WARNING: dropped {len(rep.invalid)} invalid NVDA rows: {rep.invalid[:5]}", file=sys.stderr)
    if a.through:
        bars = [b for b in bars if b["date"] <= a.through]
    dest = Path(a.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(FIELDS) + "\n")
        for b in bars:
            fh.write(f"{b['date']},{b['open']!r},{b['high']!r},{b['low']!r},{b['close']!r},{b['volume']}\n")
    print(json.dumps({"rows": len(bars), "first": bars[0]["date"], "last": bars[-1]["date"],
                      "sha256": file_sha256(dest), "source_sha256": file_sha256(Path(a.source))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

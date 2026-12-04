#!/usr/bin/env python3
"""How much of Steam meets a hardware floor, month by month.

Reads the Steam Hardware & Software Survey as jdegene/steamHWsurvey
collects it (one CSV, every month since 2008) and reports, for each month
in a window, the share of surveyed machines with at least the given system
RAM and VRAM, and a lower bound on the share with both.

    python3 survey.py                     # the floor game-rag targets: 16 GB RAM, 8 GB VRAM, last 12 months
    python3 survey.py --ram 32 --vram 12  # another floor
    python3 survey.py --months 36 --format csv > floor.csv
    python3 survey.py --refresh           # fetch the CSV again

Standard library only, so it runs on any Python 3.10+ with nothing installed.

The CSV is downloaded, cached beside this script in `.cache/` and never
committed: its repository carries no licence, and the figures are Valve's.
What we commit is what we derive from it, with the source credited (README.md).

Why "at least" for both: the survey publishes RAM and VRAM as separate
distributions, never jointly, so the share of machines meeting both cannot
be read off. It is bounded below by max(0, P(RAM) + P(VRAM) - 1) (the
Fréchet bound) and above by min(P(RAM), P(VRAM)); both are reported.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import statistics
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/jdegene/steamHWsurvey/master/shs.csv"
CACHE = Path(__file__).resolve().parent / ".cache" / "shs.csv"
EXPECTED_HEADER = ["date", "category", "name", "change", "percentage"]

# A month whose shares sum further than this from 1 is reported as suspect:
# a scrape that lost rows would otherwise look like a real shift.
SUM_TOLERANCE = 0.01

Month = dict[str, float]  # bucket name -> share of surveyed machines (0..1)


def fetch(refresh: bool) -> Path:
    if refresh or not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetching {SOURCE}", file=sys.stderr)
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            data = response.read()
        tmp = CACHE.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(CACHE)
    return CACHE


def load(path: Path, categories: set[str]) -> dict[str, dict[str, Month]]:
    """category -> date -> bucket -> share, for the categories asked for."""
    text = path.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header != EXPECTED_HEADER:
        sys.exit(f"{path}: expected columns {EXPECTED_HEADER}, found {header}")
    out: dict[str, dict[str, Month]] = {c: defaultdict(dict) for c in categories}
    for line, row in enumerate(reader, start=2):
        if len(row) != len(EXPECTED_HEADER):
            sys.exit(f"{path}:{line}: expected {len(EXPECTED_HEADER)} fields, found {len(row)}")
        date, category, name, _change, share = row
        if category in categories:
            out[category][date][name] = float(share)
    return out


def size_gb(bucket: str) -> float | None:
    """A bucket's size in GB, or None for one with no size ("Other").

    "Less than 4 GB" counts as below any floor of interest and "More than
    64 GB" as above it; that is all the comparison needs.
    """
    bucket = bucket.strip()
    if bucket.lower().startswith("less than"):
        return 0.0
    if bucket.lower().startswith("more than"):
        return float("inf")
    m = re.fullmatch(r"([\d.]+)\s*(MB|GB)", bucket, flags=re.IGNORECASE)
    if not m:
        return None
    value = float(m[1])
    return value / 1024 if m[2].upper() == "MB" else value


def at_least(month: Month, floor_gb: float) -> float:
    """Share of machines at or above the floor. Unsized buckets count as not
    meeting it, so the figure is conservative by at most their share."""
    return sum(p for name, p in month.items() if (gb := size_gb(name)) is not None and gb >= floor_gb)


def report(args: argparse.Namespace) -> list[dict[str, object]]:
    data = load(fetch(args.refresh), {"System RAM", "VRAM"})
    ram, vram = data["System RAM"], data["VRAM"]
    months = sorted(set(ram) & set(vram))[-args.months :]
    rows = []
    for date in months:
        r, v = at_least(ram[date], args.ram), at_least(vram[date], args.vram)
        sums = (sum(ram[date].values()), sum(vram[date].values()))
        rows.append(
            {
                "month": date[:7],
                "ram": r,
                "vram": v,
                "both_min": max(0.0, r + v - 1),
                "both_max": min(r, v),
                "suspect": any(abs(s - 1) > SUM_TOLERANCE for s in sums),
            }
        )
    return rows


def print_markdown(rows: list[dict[str, object]], args: argparse.Namespace) -> None:
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    print(f"Floor: system RAM >= {args.ram:g} GB, VRAM >= {args.vram:g} GB\n")
    print(f"| month | RAM >= {args.ram:g} GB | VRAM >= {args.vram:g} GB | both, at least | both, at most |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows:
        flag = " ⚠" if row["suspect"] else ""
        print(f"| {row['month']}{flag} | {pct(row['ram'])} | {pct(row['vram'])} | {pct(row['both_min'])} | {pct(row['both_max'])} |")
    if len(rows) > 1:
        for key, label in (("ram", "RAM"), ("vram", "VRAM"), ("both_min", "both, at least")):
            values = [float(r[key]) for r in rows]  # type: ignore[arg-type]
            print(
                f"\n{label}: mean {pct(statistics.mean(values))}, "
                f"sd {pct(statistics.pstdev(values))}, "
                f"change {100 * (values[-1] - values[0]):+.1f} points over {len(values)} months",
                end="",
            )
        print()
    if any(r["suspect"] for r in rows):
        print(f"\n⚠ the month's shares do not sum to 100% within {SUM_TOLERANCE:.0%}: the scrape may be incomplete.")


def print_csv(rows: list[dict[str, object]]) -> None:
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ram", type=float, default=16, help="system RAM floor in GB (default 16)")
    parser.add_argument("--vram", type=float, default=8, help="VRAM floor in GB (default 8)")
    parser.add_argument("--months", type=int, default=12, help="how many recent months (default 12)")
    parser.add_argument("--format", choices=["markdown", "csv"], default="markdown")
    parser.add_argument("--refresh", action="store_true", help="download the CSV again")
    args = parser.parse_args()
    rows = report(args)
    if not rows:
        sys.exit("no month has both RAM and VRAM data")
    print_csv(rows) if args.format == "csv" else print_markdown(rows, args)


if __name__ == "__main__":
    main()

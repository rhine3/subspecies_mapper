"""Find subspecies names that may have covered more birds in the past than they do now.

    python3 find_broad_names.py DATA_DIR [--species "A b|C d"]

Compares the counts in DATA_DIR/cells with eBird's. A name is listed when many of its GBIF
reports come from hexagons where eBird users report other subspecies and never this one. That
is what "brooksi" looks like for Evening Grosbeak. It can also mean migrants, or a database's
mistakes, so this only makes a list for a person to check: DATA_DIR/review/broad_names.csv.
Confirmed ones go in BROAD_NAMES in names.py. Nothing is reassigned by location.
"""
import argparse
import csv
from pathlib import Path

import pandas as pd

from count_cells import EBIRD_CELLS
from count_downloads import species_with_ebird_counts
from names import EBIRD
from overlay import Overlay, short

MIN_REPORTS = 10   # GBIF reports of the name in hexagons where eBird names any subspecies
MIN_SHARE = 0.3    # share of those where eBird has only other subspecies


def check(data, species, resolution=3):
    gbif = Overlay(data / "cells", species, resolution)
    paths = list(EBIRD_CELLS.glob(f"{species.replace(' ', '-')}_status-*_resolution{resolution}.csv"))
    if gbif.counts is None or not paths:
        return []
    ebird = pd.concat([pd.read_csv(p, index_col=0) for p in paths]).groupby(level=0).sum()
    ebird.columns = [short(species, c) for c in ebird.columns]
    intergrades = {short(species, n) for n in EBIRD[species]["infraspecies"].get("intergrade", {})}
    ebird = ebird[[c for c in ebird.columns if c != species and c not in intergrades]]
    ebird = ebird[ebird.sum(axis=1) > 0]
    found = []
    for epithet, parent in gbif.parent.items():
        reports = gbif.counts[epithet].reindex(ebird.index).fillna(0)
        reports = reports[reports > 0]
        if reports.sum() < MIN_REPORTS:
            continue
        there = ebird.loc[reports.index]
        same = there[parent] if parent in there else 0
        others = there.drop(columns=parent, errors="ignore")
        elsewhere = reports[(others.sum(axis=1) > 0) & (same == 0)]
        share = elsewhere.sum() / reports.sum()
        if share >= MIN_SHARE:
            main = others.loc[elsewhere.index].idxmax(axis=1)
            by_other = elsewhere.groupby(main).sum().sort_values(ascending=False)
            found.append([species, epithet, parent if parent != epithet else "", int(reports.sum()), round(100 * share),
                          "; ".join(f"{o} {int(n)}" for o, n in by_other.items()),
                          "" if parent in ebird else "eBird has no such name"])
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--species")
    args = p.parse_args()
    wanted = args.species.split("|") if args.species else sorted(species_with_ebird_counts())
    rows = sorted((r for s in wanted for r in check(args.data, s)), key=lambda r: -r[3] * r[4])
    (args.data / "review").mkdir(exist_ok=True)
    with open(args.data / "review" / "broad_names.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ebird_species", "subspecies", "shown_under", "gbif_reports", "percent_where_ebird_has_only_others",
                    "what_ebird_has_there", "note"])
        w.writerows(rows)
    print(len(rows), "names to check")

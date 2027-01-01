"""Find out how GBIF's taxonomies group each eBird species.

    python3 lump_and_split.py OUT.json

Saves, for every eBird species, its species in GBIF's new taxonomy (Catalogue of Life) and in
its old one. Two eBird species with the same answer are one species to GBIF, so a record that
gives only the shared name could be either. Rerun this when the eBird taxonomy changes.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from fetch_pilot import COL, get
from names import EBIRD, RESOURCES

OLD_NAMES = RESOURCES / "ebird_gbif_taxonomy_translation_FIXED.csv"  # matched by hand


def in_col(species):
    m = get("v2/species/match", scientificName=species, checklistKey=COL, **{"class": "Aves"})
    if (m.get("diagnostics") or {}).get("matchType") in (None, "NONE", "HIGHERRANK"):
        return species, None, None
    found = next((c for c in m.get("classification", []) if c["rank"] == "SPECIES"), None)
    return (species, found["key"], found["name"]) if found else (species, None, None)


if __name__ == "__main__":
    table = pd.read_csv(OLD_NAMES).dropna(subset=["GBIF_name"]).drop_duplicates("eBird_name")
    old = {e: " ".join(n.split()[:2]) for e, n in zip(table["eBird_name"], table["GBIF_name"])}
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(in_col, EBIRD))
    result = {s: {"col_key": key, "col_name": name, "old_name": old.get(s)} for s, key, name in rows}
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=0)
    print(len(result), "species;", sum(1 for r in result.values() if not r["col_key"]), "not found in the new taxonomy")

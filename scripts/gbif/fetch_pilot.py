"""Collect GBIF records for a few species through GBIF's search service.

    python3 fetch_pilot.py OUT_DIR "Junco hyemalis" ["Colaptes rivolii" ...]

For the pilot only: search is limited, so big species are capped (caps are saved with the
records). The full run will use GBIF downloads instead.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

COL = "7ddf754f-d193-4cc9-b351-99906754a03b"   # Catalogue of Life, GBIF's current taxonomy
OLD = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"   # GBIF's previous taxonomy
EXCLUDED_DATASETS = {
    "4fa7b334-ce0d-4e88-aaae-2e0c138d049e": "eBird",
    "82cb293c-f762-11e1-a439-00145eb45e9a": "Great Backyard Bird Count (located by postal code)",
    "721a99a4-71f4-4466-b346-83c367889238": "USGS banding, located at US state centers",
}
CAP_PER_SUBSPECIES, CAP_SPECIMENS, CAP_OTHER = 3000, 3000, 3000
KEEP = ["key", "datasetKey", "basisOfRecord", "decimalLatitude", "decimalLongitude",
        "coordinateUncertaintyInMeters", "distanceFromCentroidInMeters", "year", "eventDate",
        "institutionCode", "catalogNumber", "recordedBy", "identifiedBy",
        # for spotting captive birds and wrong places
        "countryCode", "stateProvince", "county", "higherGeography", "locality",
        "verbatimLocality", "establishmentMeans", "degreeOfEstablishment", "occurrenceRemarks",
        "fieldNotes", "habitat", "georeferenceRemarks", "issues"]
session = requests.Session()
session.headers["User-Agent"] = "subspecies-mapper"


def get(path, **params):
    for attempt in range(8):
        time.sleep(0.1)
        try:
            r = session.get("https://api.gbif.org/" + path, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(5)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(4 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"GBIF kept refusing {path}")


def records(cap, **params):
    """All matching records, up to cap. Returns (records, number that exist)."""
    found, offset = [], 0
    while True:
        page = get("v1/occurrence/search", limit=300, offset=offset, **params)
        found += page["results"]
        offset += 300
        if page["endOfRecords"] or offset >= cap:
            return found, page["count"]


def slim(record):
    out = {k: record.get(k) for k in KEEP}
    names = []
    for taxonomy in (COL, OLD):
        c = record.get("classifications", {}).get(taxonomy, {})
        for usage in ("usage", "acceptedUsage"):
            name = c.get(usage, {}).get("name")
            if name and name not in names:
                names.append(name)
    out["names"] = names
    return out


def fetch(species):
    m = get("v2/species/match", scientificName=species, checklistKey=COL)
    usage = m.get("acceptedUsage") or m.get("usage") or {}
    if usage.get("rank") != "SPECIES":  # a loose match could mean "all animals"
        raise ValueError(f"{species} matched {usage.get('name')} ({usage.get('rank')})")
    common = dict(checklistKey=COL, hasCoordinate="true", hasGeospatialIssue="false",
                  occurrenceStatus="PRESENT")
    above = {c["key"] for c in m["classification"]} | {usage["key"]}
    facets = get("v1/occurrence/search", taxonKey=usage["key"], limit=0, facetLimit=1000,
                 facet=["taxonKey", "datasetKey"], **common)["facets"]
    counts = {f["field"]: {c["name"]: c["count"] for c in f["counts"]} for f in facets}
    kept, caps = {}, {}

    def add(label, cap, **params):
        found, total = records(cap, **params, **common)
        if total > len(found):
            caps[label] = [len(found), total]
        for r in found:
            if r["datasetKey"] not in EXCLUDED_DATASETS:
                kept.setdefault(r["key"], slim(r))

    for key in counts["TAXON_KEY"]:
        if key not in above:
            add(key, CAP_PER_SUBSPECIES, taxonKey=key)
    add("specimens", CAP_SPECIMENS, taxonKey=usage["key"], basisOfRecord="PRESERVED_SPECIMEN")
    datasets = [d for d in counts["DATASET_KEY"] if d not in EXCLUDED_DATASETS]
    for i in range(0, len(datasets), 40):  # GBIF rejects requests that list many more
        add(f"all types, datasets {i}+", CAP_OTHER if i == 0 else 900,
            taxonKey=usage["key"], datasetKey=datasets[i:i + 40])
    return {"species": species, "gbif_name": usage["name"], "capped": caps, "records": list(kept.values())}


def save_titles(out):
    """Look up the title of every dataset used; count_cells.py spots banding data by title."""
    path = out / "dataset_titles.json"
    titles = json.loads(path.read_text()) if path.exists() else {}
    used = {r["datasetKey"] for p in out.glob("*-*.json") for r in json.loads(p.read_text())["records"]}
    for key in used - set(titles):
        titles[key] = get(f"v1/dataset/{key}")["title"]
    path.write_text(json.dumps(titles, indent=1))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    def run(species):
        path = out / f"{species.replace(' ', '-')}.json"
        if path.exists():
            return
        try:
            result = fetch(species)
        except Exception as e:
            print("FAILED", species, str(e)[:200], flush=True)
            return
        path.write_text(json.dumps(result))
        print(species, "->", result["gbif_name"], len(result["records"]), "capped:", len(result["capped"]), flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, sys.argv[2:]))
    save_titles(out)

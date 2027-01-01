"""Turn the GBIF downloads into hexagon counts for the maps.

    python3 count_downloads.py DATA_DIR [names|split|count] [--species "A b|C d"]

DATA_DIR holds the files from make_requests.py (named.zip, places.zip, sources.zip) and
ebird_species_in_gbif.json from lump_and_split.py. With no step named, runs all three:

  names  looks up every name in GBIF's new taxonomy (slow the first time, then saved)
  split  sorts the records by eBird species into DATA_DIR/by_species
  count  counts each species' records into DATA_DIR/cells, for 2_make_maps.py

and writes lists for a person to check into DATA_DIR/review:

  names_without_species.csv  names that lead to no eBird species, so their records are unused
  names.csv      names that don't match a subspecies in Clements
  locations.csv  records far from anywhere the species is known; left off the maps unless
                 your_decision says "keep"
  sources.csv    databases that name a subspecies for nearly every bird; with your_decision
                 "gray", their records fill hexagons but their subspecies are ignored

To use your decisions, fill in your_decision and run the count step again. They are kept
when the lists are rewritten. By default only species with eBird counts, and EXTRA_SPECIES, are included.
"""
import argparse
import collections
import csv
import io
import json
import multiprocessing
import re
import shutil
import time
import zipfile
from pathlib import Path

import count_cells
import filters
from fetch_pilot import get
from match_names import Resolver, look_up, written_name

csv.field_size_limit(10_000_000)
PLACE = ["ebird_species", "subspecies", "type", "latitude", "longitude"]
# Species that eBird hides, so it has no counts for them, but that should have a map anyway
EXTRA_SPECIES = {"Ketupa blakistoni", "Strix occidentalis"}
LISTS = {
    "names": (["ebird_species", "gbif_name", "issue"], ["records"]),
    "locations": (PLACE, ["records", "km_from_known_range", "country", "place", "first_year", "last_year",
                          "database", "example"]),
    "sources": (["database_key", "ebird_species"], ["database", "records", "with_subspecies", "subspecies_named"]),
}
# column in the download -> name used in count_cells.py and filters.py
FIELDS = {
    "gbifid": "key", "datasetkey": "datasetKey", "basisofrecord": "basisOfRecord",
    "decimallatitude": "decimalLatitude", "decimallongitude": "decimalLongitude",
    "coordinateuncertaintyinmeters": "coordinateUncertaintyInMeters",
    "distancefromcentroidinmeters": "distanceFromCentroidInMeters", "year": "year",
    "eventdate": "eventDate", "institutioncode": "institutionCode", "catalognumber": "catalogNumber",
    "recordedby": "recordedBy", "countrycode": "countryCode", "stateprovince": "stateProvince",
    "county": "county", "highergeography": "higherGeography", "locality": "locality",
    "verbatimlocality": "verbatimLocality", "habitat": "habitat", "occurrenceremarks": "occurrenceRemarks",
    "fieldnotes": "fieldNotes", "establishmentmeans": "establishmentMeans",
    "degreeofestablishment": "degreeOfEstablishment",
}
NUMBERS = {"decimallatitude", "decimallongitude", "coordinateuncertaintyinmeters", "distancefromcentroidinmeters"}


def rows(data, name):
    """Rows of a download as dicts, reading the zip directly."""
    with zipfile.ZipFile(data / f"{name}.zip") as z:
        tables = [n for n in z.namelist() if n.endswith((".csv", ".tsv", ".txt")) and "citation" not in n and "rights" not in n]
        if len(tables) != 1:
            raise ValueError(f"{name}.zip should hold one table, but has {z.namelist()}")
        with z.open(tables[0]) as raw:
            text = (line.replace("\0", "") for line in io.TextIOWrapper(raw, "utf-8", errors="replace", newline="\n"))
            reader = csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = [h.lower() for h in next(reader)]
            broken = 0
            for row in reader:
                if len(row) != len(header):
                    broken += 1
                    continue
                yield {h: "" if v in ("\\N", "NULL") else v for h, v in zip(header, row)}
    if broken:
        print(f"{name}: skipped {broken} broken lines", flush=True)


def name_parts(row):
    return tuple(row.get(c, "") for c in ("v_scientificname", "v_genus", "v_specificepithet",
                                          "v_infraspecificepithet", "scientificname", "acceptedscientificname"))


class Names:
    """Remembers what each combination of names means."""

    def __init__(self, data):
        self.resolver = Resolver(data / "ebird_species_in_gbif.json")
        self.answers = look_up([], data / "name_lookups.jsonl")
        self.resolver.learn_genera(self.answers)
        self.known = {}

    def __call__(self, row):
        parts = name_parts(row)
        if parts not in self.known:
            written = written_name(*parts[:4])
            if written is None:
                self.known[parts] = [], [], ""
            else:
                name = written or " ".join(parts[4].split()[:2])
                species, names = self.resolver.species(written, self.answers.get(name), parts[4], parts[5])
                self.known[parts] = species, names, written or name
        return self.known[parts]


def names_step(data):
    wanted = set()
    for table in ("sources", "named", "places"):
        for row in rows(data, table):
            parts = name_parts(row)
            wanted.add(parts)
    names = set()
    for parts in wanted:
        written = written_name(*parts[:4])
        if written is not None:
            names.add(written or " ".join(parts[4].split()[:2]))
    print(len(names), "different names", flush=True)
    look_up(names, data / "name_lookups.jsonl")


class Buckets:
    """One file per species, without keeping hundreds of files open."""

    def __init__(self, folder):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        self.folder, self.waiting, self.size = folder, collections.defaultdict(list), 0

    def add(self, species, item):
        self.waiting[species].append(json.dumps(item, separators=(",", ":")))
        self.size += 1
        if self.size >= 500_000:
            self.flush()

    def flush(self):
        for species, lines in self.waiting.items():
            with open(self.folder / f"{species.replace(' ', '-')}.jsonl", "a") as f:
                f.write("\n".join(lines) + "\n")
        self.waiting.clear()
        self.size = 0


def split_step(data, wanted):
    names, log = Names(data), collections.Counter()
    homeless = collections.Counter()  # names that lead to no eBird species -> records
    records = Buckets(data / "by_species" / "records")
    for row in rows(data, "named"):
        species, given, written = names(row)
        log["named: " + ("used" if wanted & set(species) else "other species or no match")] += 1
        if not species:
            homeless[written or name_parts(row)[0]] += 1
        for s in species:
            if s in wanted:
                item = {new: row.get(old) or None for old, new in FIELDS.items()}
                for old in NUMBERS:
                    item[FIELDS[old]] = float(row[old]) if row[old] else None
                item["year"] = int(row["year"]) if row["year"] else None
                item["names"], item["written"] = given, written
                records.add(s, item)
    records.flush()
    places = Buckets(data / "by_species" / "places")
    for row in rows(data, "places"):
        species, given, written = names(row)
        n = int(row["records"])
        log["places: " + ("used" if wanted & set(species) else "other species or no match")] += n
        if not species:
            homeless[written or name_parts(row)[0]] += n
        for s in species:
            if s in wanted:
                places.add(s, {"lat_step": int(float(row["lat_step"])), "lon_step": int(float(row["lon_step"])),
                               "finest_resolution": int(row["finest_resolution"]), "records": n,
                               "first_year": row["first_year"], "last_year": row["last_year"],
                               "key": row["example"], "names": given, "written": written})
    places.flush()
    (data / "review").mkdir(exist_ok=True)
    with open(data / "review" / "names_without_species.csv", "w", newline="") as f:
        csv.writer(f).writerows([("name", "records"), *homeless.most_common()])

    sources = collections.defaultdict(collections.Counter)
    for row in rows(data, "sources"):
        species, given, _ = names(row)
        if len(species) == 1 and species[0] in wanted:
            status, listed, epithet = count_cells.match_once(species[0], tuple(given))
            named = (epithet or listed) if status in ("exact", "spelling", "former-species") else None
            sources[row["datasetkey"], species[0]][named] += int(row["records"])
    (data / "by_species" / "sources.json").write_text(json.dumps(
        [[*k, list(c.items())] for k, c in sources.items()]))
    print(dict(log), flush=True)


class Lines:
    """A species' records, read from disk each time they are gone through."""

    def __init__(self, path):
        self.path = path

    def __iter__(self):
        if self.path.exists():
            with open(self.path) as f:
                yield from map(json.loads, f)


def decisions(path, key):
    """{values of the key columns: your_decision} from an earlier run's list"""
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {tuple(row[k] for k in key): row["your_decision"].strip() for row in csv.DictReader(f)
                if row["your_decision"].strip()}


def count_one(job):
    data, species, titles, rivals, keep, gray = job
    stem = species.replace(" ", "-") + ".jsonl"
    folder = data / "by_species"
    columns, totals, specimens, log, review, far = count_cells.count(
        species, Lines(folder / "records" / stem), Lines(folder / "places" / stem), titles, rivals, keep, gray)
    count_cells.write(species, data / "cells", columns, totals, specimens)
    by_place = collections.defaultdict(list)
    for place, km, r in far:
        by_place[place].append((km, r))
    locations = []
    for place, found in by_place.items():
        km, r = found[0]
        years = [int(y) for _, x in found for y in (x.get("year"), x.get("first_year"), x.get("last_year")) if y]
        locations.append((*place, sum(x.get("records", 1) for _, x in found), km, r.get("countryCode") or "",
                          (r.get("locality") or r.get("higherGeography") or "")[:150],
                          min(years, default=""), max(years, default=""), titles.get(r.get("datasetKey"), ""),
                          f"https://www.gbif.org/occurrence/{r['key']}"))
    return species, dict(log), [(species, *what, n) for what, n in review.items()], locations


def dataset_titles(data):
    path = data / "dataset_titles.json"
    titles = json.loads(path.read_text()) if path.exists() else {}
    used = {row[0] for row in json.loads((data / "by_species" / "sources.json").read_text())}
    for i, key in enumerate(sorted(used - set(titles)), 1):
        titles[key] = get(f"v1/dataset/{key}")["title"]
        if i % 200 == 0:
            path.write_text(json.dumps(titles, indent=1))
    path.write_text(json.dumps(titles, indent=1))
    return titles


def count_step(data, wanted, workers):
    titles = dataset_titles(data)
    shutil.rmtree(data / "cells", ignore_errors=True)
    (data / "cells").mkdir()
    (data / "review").mkdir(exist_ok=True)
    decided = {name: decisions(data / "review" / f"{name}.csv", key) for name, (key, _) in LISTS.items()}
    keep = frozenset(k for k, d in decided["locations"].items() if d.lower() == "keep")
    gray = frozenset(k for k, d in decided["sources"].items() if d.lower() == "gray")
    resolver = Resolver(data / "ebird_species_in_gbif.json")

    def size(species):
        return sum(p.stat().st_size for p in (data / "by_species").glob(f"*/{species.replace(' ', '-')}.jsonl"))

    jobs = [(data, s, titles, resolver.rivals(s), frozenset(k for k in keep if k[0] == s),
             frozenset(k for k in gray if k[1] == s)) for s in sorted(wanted, key=size, reverse=True) if size(s)]
    found, log = {"names": [], "locations": [], "sources": []}, collections.Counter()
    with multiprocessing.Pool(workers) as pool, open(data / "count_log.jsonl", "w") as f:
        for i, (species, counts, names, locations) in enumerate(pool.imap_unordered(count_one, jobs), 1):
            f.write(json.dumps([species, counts]) + "\n")
            log.update(counts)
            found["names"] += names
            found["locations"] += locations
            if i % 100 == 0:
                print(f"{i} of {len(jobs)} species counted", flush=True)
    for key, species, names in json.loads((data / "by_species" / "sources.json").read_text()):
        labels = filters.label_everything({key: dict(names)}).get(key)
        if labels:
            total, named, epithets = labels
            found["sources"].append((key, species, titles.get(key, ""), total, named,
                                     "; ".join(f"{e} {n}" for e, n in epithets.items())))
    order = {"names": lambda x: -x[3], "sources": lambda x: -x[3],
             "locations": lambda x: (not x[1], x[0], -x[5])}  # those naming a subspecies first
    for name, (key, rest) in LISTS.items():
        with open(data / "review" / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([*key, *rest, "your_decision"])
            for row in sorted(found[name], key=order[name]):
                w.writerow([*row, decided[name].get(tuple(map(str, row[:len(key)])), "")])
    print(dict(log))
    print({k: len(v) for k, v in found.items()}, "rows to review", flush=True)


def species_with_ebird_counts():
    return {re.sub("-", " ", p.name.split("_")[0], count=1) for p in count_cells.EBIRD_CELLS.glob("*.csv")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("step", nargs="?", choices=["names", "split", "count"])
    p.add_argument("--species", help='only these, such as "Junco hyemalis|Loxia curvirostra"')
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    wanted = set(args.species.split("|")) if args.species else species_with_ebird_counts() | EXTRA_SPECIES
    for step in [args.step] if args.step else ["names", "split", "count"]:
        start = time.time()
        if step == "names":
            names_step(args.data)
        elif step == "split":
            split_step(args.data, wanted)
        else:
            count_step(args.data, wanted, args.workers)
        print(f"{step} finished in {(time.time() - start) / 60:.1f} minutes", flush=True)

"""Count GBIF records per hexagon, in the same layout as the eBird counts.

count_downloads.py runs this for every species. For each species and resolution it writes:
  <Species>_type-<specimen|banding|observation>_resolution<N>.csv
      reports per hexagon: the species, then every subspecies Clements lists (group members
      stay separate), then names reported only as a group
  <Species>_specimens_resolution<N>.csv
      number of specimens and their years, per hexagon and subspecies
"""
import collections
import csv
import re
from functools import lru_cache

import h3
import pandas as pd

import filters
from names import RESOURCES, clements_members, match, outside_wild_area, split_name

EBIRD_CELLS = RESOURCES / "sp_cell_dfs"
# Roughly the distance from the center of a hexagon to its corner, in meters. A record is
# used only where its stated accuracy is at least this good.
MAX_UNCERTAINTY = {2: 170_000, 3: 65_000, 4: 25_000}
# With fewer hexagons than this on file, and GBIF having this many times more, eBird is
# probably hiding the species
FEW_HEXAGONS, HIDDEN_RATIO = 15, 10
CENTROID_DISTANCE = 2000  # closer than this to a country or state center: likely a placeholder
SPECIMEN = {"PRESERVED_SPECIMEN", "MATERIAL_SAMPLE", "MATERIAL_CITATION"}
BANDING = re.compile(r"\b(band|ring|anilla|bagu|beringung|vogeltrek|ringm)", re.I)
GRID = 20  # places come in steps of 1/20 of a degree; see make_requests.py
match_once = lru_cache(200_000)(lambda species, names: match(species, names))
captive_once = lru_cache(200_000)(lambda items: filters.captive(dict(items)))
cells_once = lru_cache(500_000)(lambda lat, lon: {res: h3.latlng_to_cell(lat, lon, res) for res in MAX_UNCERTAINTY})
CHECKED = (*filters.CAPTIVE_FIELDS, "occurrenceRemarks", "fieldNotes", "establishmentMeans",
           "degreeOfEstablishment", "basisOfRecord")


def ebird_area(species):
    """Low-resolution hexagons where eBird has the species, plus their neighbors."""
    cells = set()
    for path in EBIRD_CELLS.glob(f"{species.replace(' ', '-')}_status-*_resolution2.csv"):
        cells |= set(pd.read_csv(path, usecols=[0]).iloc[:, 0])
    return {n for c in cells for n in h3.grid_disk(c, 1)}


def known_range(species, records, places=(), rivals=()):
    """Mid-resolution hexagons where the species is known: eBird's, or if eBird has none on
    file, those with at least two GBIF observations.

    eBird hides some sensitive species, such as Great Gray Owl, and has only a stray report or
    two on file. Then GBIF's hexagons are added, unless the name is shared with other species."""
    cells = set()
    for path in EBIRD_CELLS.glob(f"{species.replace(' ', '-')}_status-*_resolution3.csv"):
        cells |= set(pd.read_csv(path, usecols=[0]).iloc[:, 0])
    if len(cells) < FEW_HEXAGONS and not (cells and rivals):
        seen = collections.Counter(
            h3.latlng_to_cell(r["decimalLatitude"], r["decimalLongitude"], 3) for r in records
            if r["basisOfRecord"] not in SPECIMEN and not filters.captive(r))
        for p in places:
            seen[h3.latlng_to_cell((p["lat_step"] + 0.5) / GRID, (p["lon_step"] + 0.5) / GRID, 3)] += p["records"]
        found = {c for c, n in seen.items() if n >= 2}
        if len(found) > HIDDEN_RATIO * len(cells):
            cells |= found
    return filters.points(sorted(cells)) if cells else None


def record_type(record, titles):
    if record["basisOfRecord"] in SPECIMEN:
        return "specimen"
    return "banding" if BANDING.search(titles.get(record["datasetKey"], "")) else "observation"


def far_place(species, epithet, kind, lat, lon):
    return species, epithet or "", kind, f"{lat:.1f}", f"{lon:.1f}"


def count(species, records, places, titles, rivals=(), keep=frozenset(), gray=frozenset()):
    """Count one species.

    records: specimens and records that name a subspecies, with "names" for names.match and
      "written", the name the database used
    places: totals for other records: lat_step, lon_step, finest_resolution, records, ...
    rivals: species that GBIF may file under the same name as this one
    keep, gray: decisions from the review lists
    """
    members = clements_members()[species]
    columns = [f"{species} {e}" for e in members]
    columns += [n for n in dict.fromkeys(members.values()) if n not in columns]  # groups
    log, review = collections.Counter(), collections.Counter()
    known, far, distances = known_range(species, records, places, rivals), [], {}
    home = ebird_area(species) if rivals else set()
    elsewhere = set().union(*[ebird_area(s) for s in rivals])

    def placed_elsewhere(written, cell):
        """Whether a record without a usable subspecies could be, or is, a similar species"""
        if not rivals:
            return False
        named_as_this = split_name(written)[0] == species
        return cell in elsewhere or (not named_as_this and cell not in home)

    def too_far(lat, lon):
        if known is None:
            return None
        spot = (round(lat, 2), round(lon, 2))
        if spot not in distances:
            distances[spot] = filters.km_to_nearest(*spot, known)
        return round(distances[spot]) if distances[spot] > filters.FAR_KM else None

    reports = collections.defaultdict(set)     # (type, resolution, cell, column) -> events
    specimens = collections.defaultdict(dict)  # (resolution, cell, column) -> {specimen: year}
    for r in records:
        lat, lon = r["decimalLatitude"], r["decimalLongitude"]
        if (r["distanceFromCentroidInMeters"] or 1e9) < CENTROID_DISTANCE or (lat == 0 and lon == 0):
            log["dropped: country or state center"] += 1
            continue
        if captive_once(tuple((f, r.get(f)) for f in CHECKED)):
            log["dropped: captive or escaped"] += 1
            continue
        if filters.vague(r):
            log["dropped: no real place given"] += 1
            continue
        status, listed, epithet = match_once(species, tuple(r["names"]))
        if status == "other-species":
            log["dropped: named as another species"] += 1
            continue
        if status == "unmatched":
            review[epithet, "not in Clements for this species"] += 1
        if status == "former-species":
            review[" ".join(r["names"][0].split()[:2]), f"former species, counted as {listed}"] += 1
        cells = cells_once(lat, lon)
        if status in ("none", "unmatched") and placed_elsewhere(r["written"], cells[2]):
            log["dropped: could be, or is, a similar species"] += 1
            continue
        kind = record_type(r, titles)
        km = too_far(lat, lon)
        if km:
            far.append((far_place(species, epithet, kind, lat, lon), km, r))
            if far[-1][0] not in keep:
                log["held back: far from known range"] += 1
                continue
        log[f"kept: {status}"] += 1
        if kind != "specimen" and (r["datasetKey"], species) in gray:
            status = "none"
        if outside_wild_area(species, epithet, lat, lon):
            log["subspecies ignored: outside its wild area"] += 1
            status = "none"
        # Birds taken or seen by the same people, place and day count as one report, much as an
        # eBird checklist does. Without a date there is no way to tell, so each one counts.
        date = r["eventDate"]
        event = (date, round(lat, 3), round(lon, 3), r["recordedBy"]) if date else r["key"]
        specimen = (r["institutionCode"], r["catalogNumber"]) if r["catalogNumber"] else r["key"]
        for resolution, limit in MAX_UNCERTAINTY.items():
            if (r["coordinateUncertaintyInMeters"] or 0) > limit:
                log[f"too imprecise at resolution {resolution}"] += 1
                continue
            cell = cells[resolution]
            reports[kind, resolution, cell, species].add(event)
            if status in ("exact", "spelling", "former-species"):
                name = f"{species} {epithet}" if epithet else listed
                reports[kind, resolution, cell, name].add(event)
                if kind == "specimen":
                    specimens[resolution, cell, name][specimen] = r["year"]
    totals = collections.Counter({k: len(events) for k, events in reports.items()})

    for p in places:
        lat, lon = (p["lat_step"] + 0.5) / GRID, (p["lon_step"] + 0.5) / GRID
        cells, n = cells_once(lat, lon), p["records"]
        # Few of these name a subspecies, but many use the name of a species that is now one
        status, listed, epithet = match_once(species, tuple(p["names"]))
        if outside_wild_area(species, epithet, lat, lon):
            status, epithet = "none", None
        named = status in ("exact", "spelling", "former-species")
        if status == "former-species":
            review[" ".join(p["names"][0].split()[:2]), f"former species, counted as {listed}"] += n
        elif not named and placed_elsewhere(p["written"], cells[2]):
            log["dropped: could be, or is, a similar species"] += n
            continue
        km = too_far(lat, lon)
        if km:
            far.append((far_place(species, epithet, "observation", lat, lon), km, p))
            if far[-1][0] not in keep:
                log["held back: far from known range"] += n
                continue
        log[f"kept: {status}" if named else "kept: none"] += n
        for resolution in MAX_UNCERTAINTY:
            if resolution <= p["finest_resolution"]:
                totals["observation", resolution, cells[resolution], species] += n
                if named:
                    name = f"{species} {epithet}" if epithet else listed
                    totals["observation", resolution, cells[resolution], name] += n
    return columns, totals, specimens, log, review, far


def write(species, out, columns, totals, specimens):
    stem = species.replace(" ", "-")
    tables = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (kind, resolution, cell, name), n in totals.items():
        tables[kind, resolution][cell][name] = n
    for (kind, resolution), rows in tables.items():
        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.reindex(columns=[species] + columns).fillna(0).astype(int).sort_index()
        df.index.name = "cell_id"
        df.to_csv(out / f"{stem}_type-{kind}_resolution{resolution}.csv")
    for resolution in MAX_UNCERTAINTY:
        with open(out / f"{stem}_specimens_resolution{resolution}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cell_id", "name", "specimens", "first_year", "last_year"])
            for (res, cell, name), found in sorted(specimens.items()):
                if res == resolution:
                    years = [y for y in found.values() if y]
                    w.writerow([cell, name, len(found), min(years, default=""), max(years, default="")])

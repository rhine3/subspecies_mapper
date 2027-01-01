"""Write the GBIF download requests, after asking GBIF to check them.

    python3 make_requests.py OUT_DIR

Submit each query yourself while logged in at https://www.gbif.org/occurrence/download/sql
(paste the .sql file). They cover all birds, not just species with maps, so adding species
later doesn't need new downloads. eBird is left out.

  named    every specimen, and every record that names a subspecies, with its details
  places   all other records, totaled by species name and place; these only turn hexagons gray
  sources  how many records each database has under each name

Each asks for the name as the database wrote it, plus the names GBIF's old taxonomy gives it.
(Plain columns such as scientificname come from GBIF's new taxonomy; the ones that start with
gbif_classification come from the old one.) match_names.py turns those into eBird species.
"""
import json
import sys
from pathlib import Path

import requests

from fetch_pilot import EXCLUDED_DATASETS

SPECIMENS = "('PRESERVED_SPECIMEN', 'MATERIAL_SAMPLE', 'MATERIAL_CITATION')"
# "Junco hyemalis thurberi", "Junco (Junco) hyemalis subsp. thurberi"; not "Junco hyemalis Linnaeus"
# (brackets instead of backslashes, which SQL strings would swallow)
TRINOMIAL = "^[A-Z][a-z]+ ([(][A-Z][a-z]+[)] )?[a-z-]+ ((subsp|ssp|var)[.]? )?[a-z-]{3,}"
# GBIF renamed PRESENT to DETECTED in its SQL data at the end of December 2026
BIRDS = f"""(occurrence."class" = 'Aves' OR occurrence.gbif_classification.class = 'Aves' OR LOWER(v_class) = 'aves')
  AND occurrencestatus IN ('PRESENT', 'DETECTED')
  AND hasgeospatialissues = FALSE
  AND decimallatitude IS NOT NULL AND decimallongitude IS NOT NULL
  AND NOT (decimallatitude = 0 AND decimallongitude = 0)
  AND datasetkey NOT IN ({', '.join(f"'{k}'" for k in EXCLUDED_DATASETS)})"""
NAMED = f"""(basisofrecord IN {SPECIMENS}
    OR infraspecificepithet IS NOT NULL
    OR occurrence.gbif_classification.infraspecificepithet IS NOT NULL
    OR COALESCE(v_infraspecificepithet, '') <> ''
    OR COALESCE(v_scientificname, '') RLIKE '{TRINOMIAL}')"""
# 1/20 of a degree is at most 4 km off, small next to a High hexagon (about 45 km across)
GRID = 20
ACCURACY = """CASE WHEN COALESCE(coordinateuncertaintyinmeters, 0) <= 25000 THEN 4
    WHEN coordinateuncertaintyinmeters <= 65000 THEN 3
    WHEN coordinateuncertaintyinmeters <= 170000 THEN 2 ELSE 0 END"""
NAMES = "v_scientificname, occurrence.gbif_classification.scientificname, occurrence.gbif_classification.acceptedscientificname"
NAMES_AS = """v_scientificname, occurrence.gbif_classification.scientificname AS scientificname,
  occurrence.gbif_classification.acceptedscientificname AS acceptedscientificname"""

QUERIES = {
    "named": f"""SELECT gbifid, datasetkey, basisofrecord, decimallatitude, decimallongitude,
  coordinateuncertaintyinmeters, distancefromcentroidinmeters, "year", eventdate,
  institutioncode, catalognumber, CONCAT_WS('|', recordedby) AS recordedby, countrycode,
  stateprovince, county, CONCAT_WS('|', highergeography) AS highergeography, locality,
  verbatimlocality, habitat, occurrenceremarks, fieldnotes,
  occurrence.establishmentmeans.concept AS establishmentmeans,
  occurrence.degreeofestablishment.concept AS degreeofestablishment,
  v_genus, v_specificepithet, v_infraspecificepithet, {NAMES_AS}
FROM occurrence
WHERE {BIRDS}
  AND {NAMED}""",
    "places": f"""SELECT {NAMES_AS},
  FLOOR(decimallatitude * {GRID}) AS lat_step, FLOOR(decimallongitude * {GRID}) AS lon_step,
  {ACCURACY} AS finest_resolution,
  COUNT(*) AS records, MIN("year") AS first_year, MAX("year") AS last_year, MIN(gbifid) AS example
FROM occurrence
WHERE {BIRDS}
  AND NOT {NAMED}
  AND COALESCE(distancefromcentroidinmeters, 1000000) >= 2000
  AND COALESCE(coordinateuncertaintyinmeters, 0) <= 170000
  AND LOWER(COALESCE(occurrence.degreeofestablishment.concept, '')) <> 'captive'
GROUP BY {NAMES},
  FLOOR(decimallatitude * {GRID}), FLOOR(decimallongitude * {GRID}),
  {ACCURACY}""",
    "sources": f"""SELECT datasetkey, {NAMES_AS}, v_infraspecificepithet, COUNT(*) AS records
FROM occurrence
WHERE {BIRDS}
  AND basisofrecord NOT IN {SPECIMENS}
GROUP BY datasetkey, {NAMES}, v_infraspecificepithet""",
}


def check(sql):
    """GBIF's own check; it doesn't need a login and doesn't start a download."""
    r = requests.post("https://api.gbif.org/v1/occurrence/download/request/validate", timeout=60,
                      headers={"User-Agent": "subspecies-mapper"},
                      json={"sendNotification": False, "format": "SQL_TSV_ZIP", "sql": sql})
    return None if r.ok else r.text


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, sql in QUERIES.items():
        problem = check(sql)
        if problem:
            print(name, "REJECTED:", problem[:600])
            continue
        (out / f"{name}.sql").write_text(sql + "\n")
        (out / f"{name}.json").write_text(json.dumps(
            {"sendNotification": True, "format": "SQL_TSV_ZIP", "sql": sql}, indent=1))
        print(name, "ok")

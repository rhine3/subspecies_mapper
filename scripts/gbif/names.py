"""Match GBIF subspecies names to the names used on the maps.

Each eBird species gets a table of the subspecies Clements lists for it. Every subspecies
points to the name eBird lets people report, which is either the subspecies itself or a
group such as "Junco hyemalis [oreganus Group]". Most subspecies can't be reported on eBird
at all; those are included too, so their species can have maps.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

RESOURCES = Path(__file__).resolve().parents[2] / "resources"
CLEMENTS = RESOURCES / "eBird-Clements-v2024-integrated-checklist-October-2024-rev.csv"

with open(RESOURCES / "infraspecies_ebird.json") as f:
    EBIRD = json.load(f)

# Domestic birds that get their own row: {species: {name in GBIF: eBird's name for them}}.
# eBird files these apart from forms and has no counts for them here, so the row holds GBIF
# records only.
DOMESTIC = {"Columba livia": {"domestica": "(Feral Pigeon)"}}
for _species, _names in DOMESTIC.items():
    for _name in _names.values():
        EBIRD[_species]["infraspecies"].setdefault("form", {}).setdefault(f"{_species} {_name}", {})


def normalize(epithet):
    """Ignore spelling differences that come from Latin gender endings or a doubled i."""
    e = epithet.lower().replace("-", "")
    e = re.sub(r"ii$", "i", e)
    return re.sub(r"(us|um|a|is|e|er|ra|rum)$", "", e) if len(e) > 5 else e


# Subspecies that are the same birds as a form on eBird, so they share its row on the map.
# Confirmed by a person; see "Rules for particular species" in METHODS.md.
SAME_AS_FORM = {
    "Coccothraustes vespertinus": {
        # brooksi is not here: see BROAD_NAMES
        "californica": "(type 2)", "vespertinus": "(type 3)", "warreni": "(type 4)", "montanus": "(type 5)",
    },
}
# Common misspellings that normalize() doesn't catch: {name in GBIF: name in Clements}
MISSPELLED = {
    "Phylloscopus collybita": {"collyba": "collybita"},
    "Pyrrhula pyrrhula": {"europaea": "europoea"},
}
# Subspecies that Clements merges into another, but that belong under a form on the map
INCLUDED = {"Numenius phaeopus": {"islandicus": "[phaeopus Group]"}}  # White-rumped
# Where a name can mean wild birds: {(species, subspecies): (south, north, west, east)}. Elsewhere
# the name is ignored and the record counts for the species only. Many databases call every Rock
# Pigeon livia, but outside this area they are all feral.
WILD_AREA = {("Columba livia", "livia"): (-10, 90, -32, 90)}


def outside_wild_area(species, epithet, lat, lon):
    south, north, west, east = WILD_AREA.get((species, epithet), (-90, 90, -180, 180))
    return not (south <= lat <= north and west <= lon <= east)


# Subspecies whose older records also cover other forms: {name: {form: what it's called now}}.
# Clements now uses brooksi for type 1 only, but 2024 used it for types 1, 2 and 4. A record
# that says only "brooksi" could be any of them, so the legend has a "brooksi (obsolete grouping)"
# heading with the three types and a "brooksi, type not given" row for those records.
BROAD_NAMES = {
    "Coccothraustes vespertinus": {
        "brooksi": {"(type 1)": "brooksi", "(type 2)": "californica", "(type 4)": "warreni"},
    },
}


@lru_cache(None)
def clements_members():
    """{species: {epithet: name used on the map}} for every species in Clements."""
    rows = pd.read_csv(CLEMENTS, encoding="utf-8-sig", low_memory=False)
    members, species, group = {}, None, None
    for category, name in zip(rows["category"], rows["scientific name"]):
        if category == "species":
            species, group = name, None
            members[species] = {}
        elif species is None or not str(name).startswith(species + " "):
            continue
        elif category == "group (polytypic)":
            group = name
        elif category == "group (monotypic)":
            group = None
            members[species][name.split()[-1]] = name
        elif category == "subspecies":
            members[species][name.split()[-1]] = group or name
        else:  # forms, intergrades, hybrids and slashes end a group
            group = None
    for species, same in [*SAME_AS_FORM.items(), *DOMESTIC.items(), *INCLUDED.items()]:
        members[species].update({e: f"{species} {form}" for e, form in same.items()})
    return members


def unreportable(species):
    """Names used on the map that eBird doesn't let people report."""
    listed = {n for kind in EBIRD[species]["infraspecies"].values() for n in kind}
    return [n for n in dict.fromkeys(clements_members()[species].values()) if n not in listed]


def split_name(scientific_name):
    """'Junco hyemalis thurberi Anthony, 1890' -> ('Junco hyemalis', 'thurberi' or None)"""
    words = re.sub(r"\([A-Z][a-z]+\)\s*", "", scientific_name or "")
    words = re.sub(r"\b(subsp|ssp|var)\.?\s+", "", words).split()
    if len(words) < 2:
        return None, None
    third = words[2] if len(words) > 2 and re.fullmatch(r"[a-z][a-z-]{2,}", words[2]) else None
    return " ".join(words[:2]), third


# Former species names that covered the whole species, so they say nothing about subspecies
WHOLE_SPECIES = {"Buteo borealis"}


def match(species, names):
    """Find which subspecies of `species` a GBIF record belongs to.

    names: the names GBIF gives the record. The first is the one closest to the original;
      the rest are what GBIF's taxonomies turn it into.
    Returns (status, name on the map, subspecies epithet), where status is
      exact / spelling   matched to a subspecies
      former-species     named as a species that is now a subspecies or group of this one, so
                         the subspecies within a group is unknown (epithet is None)
      other-species      the name belongs to a different eBird species
      unmatched          names a subspecies that Clements doesn't list for this species
      none               no subspecies given
    """
    members = clements_members()
    own = members[species]
    by_spelling = {}
    for epithet in own:
        by_spelling.setdefault(normalize(epithet), []).append(epithet)
    for wrong, right in MISSPELLED.get(species, {}).items():
        by_spelling.setdefault(normalize(wrong), []).append(right)
    first, first_epithet = split_name(names[0]) if names else (None, None)
    if not first:
        return "none", None, None
    if not first_epithet:
        # GBIF can turn a plain species name into a subspecies: "Gallinula galeata" becomes
        # "Gallinula chloropus galeata" in its old taxonomy. That is not a subspecies record.
        same = normalize(first.split()[1]) == normalize(species.split()[1])
        if same or first in members or first in WHOLE_SPECIES:
            return "none", None, None
        for name in names[1:]:
            epithet = split_name(name)[1]
            close = [epithet] if epithet in own else by_spelling.get(normalize(epithet or ""), [])
            if len(close) == 1:
                name = own[close[0]]
                return "former-species", name, close[0] if name.split()[-1] == close[0] else None
        return "none", None, None
    unmatched = None
    for name in names:
        binomial, epithet = split_name(name)
        if not epithet:
            continue
        if binomial != species and epithet in members.get(binomial, {}):
            return "other-species", binomial, epithet
        if epithet in own:
            return "exact", own[epithet], epithet
        close = by_spelling.get(normalize(epithet), [])
        if len(close) == 1:
            return "spelling", own[close[0]], close[0]
        unmatched = unmatched or epithet
    return ("unmatched", None, unmatched) if unmatched else ("none", None, None)

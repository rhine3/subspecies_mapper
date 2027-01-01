"""Spot GBIF records whose location says nothing about where the bird lives in the wild."""
import re

import h3
import numpy as np

# Words that mean the bird was captive, in the languages GBIF museums mostly use. Checked only
# against the fields that describe the place or the bird's status.
CAPTIVE = re.compile(
    r"\b(captiv\w*|zoos?(?! (lake|road|rd|creek|hill))|zoologi(cal|co|que|sk|sche[rn]?) (gardens?|park|society gardens?|have|garten)"
    r"|jardin zoologique|jard[ií]n zool[oó]gico|jardim zool[oó]gico|jardin d.acclimatation"
    r"|tiergarten|tierpark|dierentuin|dierenpark|artis|aviar(y|ies)|voli[eè]re|cage ?birds?|caged"
    r"|bird ?farm|game farm|pet ?(shop|store|trade)|bird dealer|aviculturist|cautiv\w+|cativeiro"
    r"|gefangenschaft|gevangenschap|fangenskab|f[åa]ngenskap|escaped|escapee|sea ?world|busch gardens"
    r"|san diego wild animal park|wildlife park)\b", re.I)
CAPTIVE_FIELDS = ("locality", "verbatimLocality", "higherGeography", "county", "habitat")
STATUS = re.compile(r"captive|captivity|escaped|escapee", re.I)
# Wild birds caught at a real place and kept for a while, such as crossbills taped by
# researchers. Their location is where they were caught, so they stay.
CAUGHT_WILD = re.compile(r"captured|wild[ -]caught|trapped|netted|calls? taped|(died|dead|death) in captivity"
                         r"|held in captivity|kept in captivity|\b(not|non|never)[ -]captiv", re.I)
VAGUE = re.compile(r"no (specific|precise|further|exact)? ?locality|locality (unknown|not recorded)"
                   r"|unknown locality|^\W*(unknown|no data|not stated|unspecified)\W*$", re.I)

FAR_KM = 1000  # farther than this from everywhere the species is known: hold for a person to check


def captive(record):
    place = " | ".join(str(record.get(f) or "") for f in CAPTIVE_FIELDS)
    notes = " | ".join(str(record.get(f) or "") for f in ("occurrenceRemarks", "fieldNotes"))
    if CAUGHT_WILD.search(place + " | " + notes):
        return False
    status = f"{record.get('establishmentMeans')} {record.get('degreeOfEstablishment')}"
    # People also report wild birds on zoo grounds, so a place name counts only for specimens
    observed = record["basisOfRecord"] in ("HUMAN_OBSERVATION", "MACHINE_OBSERVATION", "OBSERVATION")
    return bool(STATUS.search(status) or (CAPTIVE.search(place) and not observed))


def vague(record):
    """The collector gave no real place, so any coordinates were made up later."""
    return any(VAGUE.search(str(record.get(f) or "")) for f in ("locality", "verbatimLocality"))


def points(cells):
    return np.radians([h3.cell_to_latlng(c) for c in cells]).reshape(-1, 2)


def km_to_nearest(lat, lon, known):
    """Distance from a point to the nearest of `known` (output of points())."""
    lat, lon = np.radians([lat, lon])
    a = (np.sin((known[:, 0] - lat) / 2) ** 2
         + np.cos(lat) * np.cos(known[:, 0]) * np.sin((known[:, 1] - lon) / 2) ** 2)
    return float(6371 * 2 * np.arcsin(np.sqrt(a.min())))


def label_everything(sources, min_records=50, share=0.9):
    """Databases that name a subspecies for nearly every bird of a species.

    sources: {database: {subspecies or None: observations}}
    Returns {database: (observations, those naming a subspecies, {subspecies: observations})}
    """
    found = {}
    for database, names in sources.items():
        total, named = sum(names.values()), sum(n for e, n in names.items() if e)
        if total >= min_records and named >= share * total:
            ranked = sorted(names.items(), key=lambda x: -x[1])
            found[database] = (total, named, {e: n for e, n in ranked if e})
    return found

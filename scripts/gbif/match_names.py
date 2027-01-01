"""Work out which eBird species, and which of its subspecies, each GBIF name means."""
import collections
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_pilot import COL, get
from names import clements_members, normalize, split_name

# Split from another species but listed separately in both GBIF taxonomies
SPLIT_FROM = {"Dendrocincla turdina": "Dendrocincla fuliginosa"}
BINOMIAL = re.compile(r"[A-Z][a-z]+ (\([A-Z][a-z]+\) )?[a-z-]{2,}")


def written_name(scientific, genus="", epithet="", subspecies=""):
    """The name as the database wrote it, without authors.

    '' if it isn't usable, None if it's a hybrid or intergrade.
    """
    if re.search(r"\s[x\u00d7]\s|\u00d7", f"{scientific or ''} {epithet or ''} {subspecies or ''}"):
        return None
    if re.fullmatch(r"[A-Z]{3,}( [A-Z-]{3,}){1,3}", scientific or ""):  # all capitals
        scientific = scientific.capitalize()
    scientific = re.sub(r"(?<=[a-z]),", "", scientific or "", count=1)
    genus, epithet, subspecies = ((x or "").strip() for x in (genus, epithet, subspecies))
    if genus.isupper():
        genus, epithet = genus.capitalize(), epithet.lower()
    if not BINOMIAL.match(scientific or ""):
        scientific = f"{genus} {epithet}" if genus and epithet else ""
        if not BINOMIAL.match(scientific):
            return ""
    species, third = split_name(scientific)
    if re.fullmatch(r"(sp|spp|ssp|cf|aff|x)\.?", species.split()[1]):
        return ""
    third = third or (subspecies or "").strip().lower()
    third = re.sub(r"^(subsp|ssp|var)\.?\s+", "", third)
    return f"{species} {third}" if re.fullmatch(r"[a-z][a-z-]{2,}", third) else species


def look_up(names, cache_path):
    """{name: [key of its species, name matched, accepted name]} in GBIF's new taxonomy.

    Answers are saved as they arrive, so this can be stopped and restarted.
    """
    cache_path = Path(cache_path)
    cache = {}
    if cache_path.exists():
        with open(cache_path) as f:
            cache = {name: answer for name, *answer in map(json.loads, f)}

    def one(name):
        m = get("v2/species/match", scientificName=name, checklistKey=COL, **{"class": "Aves"})
        usage = m.get("usage") or {}
        kind = (m.get("diagnostics") or {}).get("matchType")
        found = next((c["key"] for c in m.get("classification", []) if c["rank"] == "SPECIES"), None)
        if kind in (None, "NONE") or not found:
            return name, None, None, None
        return name, found, usage.get("name"), (m.get("acceptedUsage") or usage).get("name")

    todo = sorted(set(names) - set(cache) - {""})
    with open(cache_path, "a") as f, ThreadPoolExecutor(6) as pool:
        for i, answer in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(answer) + "\n")
            cache[answer[0]] = list(answer[1:])
            if i % 5000 == 0:
                print(f"looked up {i} of {len(todo)} names", flush=True)
    return cache


class Resolver:
    def __init__(self, groupings):
        """groupings: the file lump_and_split.py wrote"""
        with open(groupings) as f:
            self.groupings = json.load(f)
        self.by_key = collections.defaultdict(list)
        family = collections.defaultdict(set)  # name GBIF uses -> eBird species it covers
        for species, g in self.groupings.items():
            if g["col_key"]:
                self.by_key[g["col_key"]].append(species)
                family[" ".join(g["col_name"].split()[:2])].add(species)
            if g["old_name"]:
                family[g["old_name"]].add(species)
        for new, old in SPLIT_FROM.items():
            family[old] |= {old, new}
        for name, covered in family.items():
            if name in self.groupings:
                covered.add(name)
        self.family = {name: sorted(covered) for name, covered in family.items() if len(covered) > 1}
        self.members = clements_members()
        self.by_epithet = collections.defaultdict(set)  # (genus, epithet) -> species
        for species, own in self.members.items():
            genus, epithet = species.split()[:2]
            for e in {*own, epithet}:
                self.by_epithet[genus, normalize(e)].add(species)

        self.current_genus = {}

    def learn_genera(self, answers):
        """Note where GBIF now puts old genera, such as Dendroica, from the names looked up."""
        moved = collections.defaultdict(collections.Counter)
        for name, (_, _, accepted) in answers.items():
            if accepted:
                moved[name.split()[0]][accepted.split()[0]] += 1
        self.current_genus = {old: c.most_common(1)[0][0] for old, c in moved.items()}

    def _part_of(self, binomials):
        """(eBird species, subspecies) for a species name that eBird treats as a subspecies

        GBIF splits some species eBird doesn't: "Setophaga auduboni" is Audubon's Warbler.
        """
        for name in binomials:
            genus, epithet = name.split()[:2]
            for g in dict.fromkeys((genus, self.current_genus.get(genus, genus))):
                owners = {s for s in self.by_epithet.get((g, normalize(epithet)), ()) if self._has(s, epithet)}
                if len(owners) == 1:
                    return owners.pop(), epithet
        return None, None

    def rivals(self, species):
        """Other species that records with a shared name could be."""
        return {s for covered in self.family.values() if species in covered for s in covered} - {species}

    def _has(self, species, epithet):
        return normalize(epithet) in {normalize(e) for e in self.members.get(species, {})}

    def species(self, written, looked_up, old_name, old_accepted):
        """(species the record could be, names to give names.match)

        More than one species means that only its location can tell.
        """
        key, col_name, col_accepted = looked_up or (None, None, None)
        names = list(dict.fromkeys(n for n in (col_name, col_accepted, old_name, old_accepted) if n))
        if not names:
            names = [written] if written else []
        elif not key and written:
            names.insert(0, written)
        binomial, epithet = split_name(written or (names[0] if names else ""))
        candidates = [binomial] if binomial in self.groupings else []
        candidates += self.by_key.get(key, [])
        if not candidates:
            candidates = [b for n in names for b in [split_name(n)[0]] if b in self.groupings]
        candidates = list(dict.fromkeys(candidates))
        if not candidates:
            binomials = [b for n in [col_accepted, *names, written] if n for b in [split_name(n)[0]] if b]
            owner, part = self._part_of(dict.fromkeys(binomials))
            if owner:
                if epithet and self._has(owner, epithet):
                    return [owner], [f"{owner} {epithet}", *names]
                return [owner], [f"{owner.split()[0]} {part}", f"{owner} {part}"]
        if epithet:
            fits = [s for s in candidates if self._has(s, epithet)]
            if not fits:  # named under a species it has since been split from
                for genus in dict.fromkeys(s.split()[0] for s in candidates + [binomial or ""] if s):
                    fits = sorted(self.by_epithet.get((genus, normalize(epithet)), ()))
                    if len(fits) == 1:
                        break
                    fits = []
            if fits:
                # GBIF may know only the species part of the name, as with "Colaptes cafer collaris"
                given = {normalize(e) for n in names for e in [split_name(n)[1]] if e}
                if self._has(fits[0], epithet) and normalize(epithet) not in given:
                    names = [f"{fits[0]} {epithet}", *names]
                return fits[:1], names
        elif binomial in self.family:
            return self.family[binomial], names
        return candidates[:1], names

"""Decide how a species' forms and intergrades are laid out and colored in the legend.

The rules come from Tessa's review of every species that has them:
- A form with one name ("Common") that covers whole subspecies or groups is a heading, with
  those nested under it. A name with a slash ("Common/Hoary") means one or the other, so it goes
  in "Other forms". So does a form that covers only part of a group on the map.
- Forms made of other rows get the average of their colors. Colors are changed when an average
  would be gray or brown, or too close to another row's.
"""
import colorsys
import math
import random
import re

from names import clements_members

# Forms whose type can't be told from their name
TYPES = {
    ("Columba livia", "(Feral Pigeon)"): "domestic",
    ("Columba livia", "(Wild type)"): "domestic",
    # Slashes in these names join the parts of a real group
    ("Thalurania colombica", "(Violet-crowned Woodnymph)"): "group",
    ("Thalurania colombica", "(Green-crowned Woodnymph)"): "group",
}
# Groups whose scientific name doesn't list what is in them, from their place and English names
# in the Clements checklist, or from Tessa (Whimbrel)
MADE_OF = {
    ("Thalurania colombica", "(Violet-crowned Woodnymph)"): ["venusta", "colombica"],
    ("Thalurania colombica", "(Green-crowned Woodnymph)"): ["fannyae Group", "hypochlora"],
    ("Motacilla flava", "[cinereocapilla Group]"): ["iberiae", "cinereocapilla", "pygmaea"],
    ("Numenius phaeopus", "[phaeopus Group]"): ["phaeopus", "alboaxillaris", "variegatus"],
}
# type -> section of the legend. Groups, and forms that are one subspecies, go in the first one.
SECTIONS = {"either": "Other forms", "part": "Other forms", "call type": "Call types", "look": "Forms",
            "undescribed": "Undescribed forms", "domestic": "Wild and feral", "intergrade": "Intergrades"}


def words(key):
    """The subspecies and groups named in a key: 'a/[b Group]' -> ['a', 'b Group']"""
    return [w.strip(" []") for w in key.split("/")]


def classify(species, key, name):
    """What kind of thing a form is. name: its English name, if it has one"""
    if (species, key) in TYPES:
        return TYPES[species, key]
    if re.search(r"\btype \w+", key):
        return "call type"
    if re.search(r"undescribed|\bform\b", key):
        return "undescribed"
    if key.startswith("("):
        return "look"
    if re.fullmatch(r"\[\w+ Group\]", key):
        return "group"
    if "/" not in key:
        return "same"
    return "group" if name and name != key and "/" not in name else "either"


class Forms:
    """How the rows of one species' legend relate to each other.

    english: {key: English name}. Keys are names without the species.
    """

    def __init__(self, species, issfs, forms, intergrades, english):
        members = {}
        for epithet, parent in clements_members()[species].items():
            members.setdefault(parent.replace(species + " ", ""), set()).add(epithet)
        self.type = {k: "subspecies" for k in issfs}
        self.type.update({k: classify(species, k, english.get(k)) for k in forms})
        self.type.update({k: "intergrade" for k in intergrades})
        self.covers = {k: members.get(k) or set(words(k)) for k, t in self.type.items() if t in ("subspecies", "same")}
        self.of = {}      # form -> rows it is made of
        self.parents = {} # intergrade -> [rows on one side, rows on the other]

        self.groups = {}
        for key in [k for k, t in self.type.items() if t == "group"]:
            parts = MADE_OF.get((species, key)) or words(key)
            self.of[key] = self.find(parts)
            # Not a natural group if it names only part of something on the map
            named = {p for p in parts if " Group" not in p}
            whole = (species, key) in MADE_OF or all(self.covers[k] <= named for k in self.of[key])
            if whole and self.of[key]:
                self.groups[key] = set().union(*[self.covers[k] for k in self.of[key]])
            else:
                self.type[key] = "part"
        for key, kind in self.type.items():
            if kind == "either":
                self.of[key] = self.find(words(key))
            elif kind == "intergrade":
                sides = re.split(r"\s+x\s+", key.strip("[]"))
                sides = [self.find(words(s)) for s in sides] if len(sides) == 2 else []
                self.parents[key] = sides if all(sides) else []

    def find(self, parts):
        """Rows that the parts of a name refer to"""
        found = []
        for part in parts:
            epithet = part.replace(" Group", "")
            rows = [k for k in self.covers if k.strip("[]") == part]
            if not rows and part.endswith(" Group"):
                rows = [k for k, c in self.groups.items() if epithet in c]
            rows = rows or [k for k, c in self.covers.items() if epithet in c]
            found += [r for r in rows if r not in found]
        return found

    def sections(self, order):
        """[(heading, [(key, depth), ...]), ...], with rows in the given order"""
        nested = {k for g in self.groups for k in self.of[g]}
        first = []
        for g in [k for k in order if k in self.groups]:
            first += [(g, 0)] + [(k, 1) for k in order if k in self.of[g]]
        first += [(k, 0) for k in order if k in self.covers and k not in nested]
        found = [("Forms and subspecies" if self.groups else "Subspecies", first)]
        for title in dict.fromkeys(SECTIONS.values()):
            found.append((title, [(k, 0) for k in order if SECTIONS.get(self.type[k]) == title]))
        return [(title, rows) for title, rows in found if rows]

    def blend(self, colors):
        """Give every row made of others the average of their colors"""
        colors = dict(colors)
        for key in [*self.groups, *[k for k in self.of if k not in self.groups], *self.parents]:
            sides = self.parents.get(key) or [[k] for k in self.of.get(key, [])]
            if sides:
                colors[key] = average([average([colors[k] for k in side]) for side in sides])
        return colors

    def problems(self, colors, reports):
        """How bad the blended colors are; 0 if there is nothing to fix"""
        total, bad = sum(reports.values()) or 1, 0
        labs = {k: lab(c) for k, c in colors.items()}
        derived = {k: set(self.of.get(k, [])) | {r for side in self.parents.get(k, []) for r in side}
                   for k in [*self.of, *self.parents]}
        for key, parts in derived.items():
            share = reports.get(key, 0) / total
            if not parts or key not in self.groups and share < 0.01: # too rare to matter
                continue
            strength = math.hypot(*labs[key][1:])
            bad += max(0, (40 if key in self.groups else 27) - strength) / 10
            if key in self.groups:
                hue, _, _ = hls(colors[key])
                if 15 <= hue <= 100 and max(rgb(colors[key])) < 204: # brown or olive
                    bad += 2
            for other in colors:
                if other != key and other not in parts and reports.get(other, 0) / total >= 0.001 and not (
                        key in self.groups and other in derived and key in derived[other]):
                    bad += max(0, 40 - math.dist(labs[key], labs[other])) / 10
        return bad

    def color(self, colors, reports):
        """Colors for every row, given a starting color for each. reports: {key: count}"""
        best = self.blend(colors)
        if not self.problems(best, reports):
            return best
        # Move the hues of the rows that others are made of, as little as will fix it
        free = [k for k in self.type if k not in self.of and not self.parents.get(k)]
        start = {k: hls(colors[k])[0] for k in free}

        def cost(hues):
            tried = self.blend({**colors, **{k: vivid(h) for k, h in hues.items()}})
            labs = [lab(tried[k]) for k in free]
            goal = min(35, 250 / len(free)) # many rows can't all be far apart
            close = sum(max(0, goal - math.dist(a, b)) for i, a in enumerate(labs) for b in labs[:i])
            moved = sum(abs(turn(hues[k] - start[k])) for k in free) / 180
            # Keep a group's own subspecies within about a quarter of the color wheel
            inside = [[hues[k] for k in self.of[g] if k in hues] for g in self.groups]
            spread = sum(max(0, abs(turn(a - b)) - 90) for g in inside for i, a in enumerate(g) for b in g[:i])
            return 10 * self.problems(tried, reports) + close / 3 + spread / 5 + 0.3 * moved

        chance, hues = random.Random(0), dict(start)
        lowest, answer = cost(hues), dict(hues)
        for attempt in range(6):
            hues = dict(start)
            if attempt: # start again from the same hues in another order
                order = list(start.values())
                chance.shuffle(order)
                hues = dict(zip(free, order))
            now = cost(hues)
            for step in (60, 30, 15, 8, 4) * 2:
                for key in free:
                    for change in (step, -step):
                        trial = {**hues, key: (hues[key] + change) % 360}
                        if (c := cost(trial)) < now - 1e-9:
                            hues, now = trial, c
            if now < lowest - 1e-9:
                lowest, answer = now, hues
        return self.blend({**colors, **{k: vivid(h) for k, h in answer.items()}})


def turn(degrees):
    return (degrees + 180) % 360 - 180


def rgb(color):
    return [int(color[i:i + 2], 16) for i in (1, 3, 5)]


def hls(color):
    h, l, s = colorsys.rgb_to_hls(*[v / 255 for v in rgb(color)])
    return h * 360, l, s


def vivid(hue):
    return "#%02x%02x%02x" % tuple(int(255 * v) for v in colorsys.hls_to_rgb(hue / 360, 0.5, 0.8))


def average(colors):
    return "#%02x%02x%02x" % tuple(round(sum(c) / len(colors)) for c in zip(*map(rgb, colors)))


def lab(color):
    """A color in CIELAB, where distances match how different colors look"""
    r, g, b = [v / 3294.6 if v <= 10.31 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in rgb(color)]
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    x, y, z = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)

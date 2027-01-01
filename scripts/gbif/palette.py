"""Colors that stay distinct for colorblind viewers, for maps with four or more colors.

    python palette.py <folder of inputs> [species ...]

Writes palette.json, {species: {row: color}}, which 2_make_maps.py reads. Species already in the
file keep their colors unless they are named. Inputs are made by running 2_make_maps.py with
PALETTE_INPUTS set to a folder; nothing is drawn then.

The search starts from a map's usual colors and moves them as little as it can so that:
- every two colors differ, in typical vision and in simulated red-, green- and blue-blindness
- there are no very dark colors, browns or bright pinks
- subspecies that share hexagons don't mix to gray, and their mix differs from both of them
"""
import colorsys
import functools
import itertools
import json
import math
import pickle
import random
import sys
from pathlib import Path

import h3

FILE = Path(__file__).with_name("palette.json")
MIN_COLORS = 4
CLEAR = 15 # colors closer than this are hard to tell apart on a map
GRAY, PAPER = "#bbbbbb", "#f2f2f2" # "no subspecies reported", and the basemap

# Machado et al. 2009, complete color blindness, for linear RGB
VISION = {
    "typical": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "red-blind": ((.152286, 1.052583, -.204868), (.114503, .786281, .099216), (-.003882, -.048116, 1.051998)),
    "green-blind": ((.367322, .860646, -.227968), (.280085, .672501, .047413), (-.011820, .042940, .968881)),
    "blue-blind": ((1.255528, -.076749, -.178779), (-.078411, .930809, .147602), (.004733, .691367, .303900)),
}


def rgb(color):
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def to_hex(channels):
    return "#%02x%02x%02x" % tuple(round(255 * c) for c in channels)


def from_hls(hue, lightness, saturation):
    return to_hex(colorsys.hls_to_rgb(hue / 360, lightness, saturation))


def hue(color):
    return colorsys.rgb_to_hls(*rgb(color))[0] * 360


def turn(degrees):
    return (degrees + 180) % 360 - 180


def mix(a, b):
    return to_hex([(x + y) / 2 for x, y in zip(rgb(a), rgb(b))])


def lab(channels, vision="typical"):
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    r, g, b = [min(1, max(0, sum(m * c for m, c in zip(row, linear)))) for row in VISION[vision]]
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    x, y, z = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


@functools.lru_cache(200_000)
def on_map(color):
    """How a hexagon of this color (60% opaque) looks to each kind of vision"""
    seen = [0.95 * 0.4 + 0.6 * c for c in rgb(color)]
    return [lab(seen, v) for v in VISION]


@functools.lru_cache(1_000_000)
def distance(a, b):
    """(typical, red- or green-blind, blue-blind)"""
    d = [math.dist(x, y) for x, y in zip(on_map(a), on_map(b))]
    return d[0], min(d[1:3]), d[3]


@functools.lru_cache(200_000)
def strength(color):
    return math.hypot(*lab(rgb(color))[1:])


@functools.lru_cache(200_000)
def ugly(color):
    """How far a color is into very dark, brown and olive, or bright pink"""
    h = hue(color)
    dark = max(0, (30 if 225 <= h <= 285 else 40) - lab(rgb(color))[0]) # vivid blues are dark, but fine
    brown = max(0, 0.84 - max(rgb(color))) * 100 if 12 <= h <= 75 else 0
    pink = max(0, max(rgb(color)) - 0.8) * 150 if 292 <= h <= 335 else 0 # bright pink; plum is fine
    return dark + brown + pink


CHOICES = [c for h in range(0, 360, 10) for l in (.38, .45, .5, .56, .63, .7, .76) for s in (.8, .95)
           for c in [from_hls(h, l, s)]
           if ugly(c) == 0 and min(distance(c, PAPER)) >= 17 and min(distance(c, GRAY)) >= 14]


class Problem:
    """One species' rows, and how good a set of colors for them is"""

    def __init__(self, colors, df, relations=None):
        self.start, self.relations = colors, relations
        self.keys = keys = [k for k in colors if k in df.columns and (df[k] > 0).any()]
        cells = {k: set(df.index[df[k] > 0]) for k in keys}
        near = {k: set().union(*[h3.grid_disk(c, 1) for c in v]) for k, v in cells.items()}
        total, largest = df[keys].sum().sum(), max(map(len, cells.values()))
        share = {k: df[k].sum() / total for k in keys}
        parts = {}
        self.groups = []
        if relations:
            parts = {k: set(relations.of.get(k, [])) | {r for side in relations.parents.get(k, []) for r in side}
                     for k in keys}
        self.free = [k for k in (relations.type if relations else colors) if k in colors
                     and not (relations and (relations.of.get(k) or relations.parents.get(k)))]
        if relations:
            self.groups = [[k for k in relations.of[g] if k in self.free] for g in relations.groups]
        self.pairs = []
        for a, b in itertools.combinations(keys, 2):
            touch = max(len(cells[a] & near[b]) / len(cells[a]), len(cells[b] & near[a]) / len(cells[b]))
            shared = len(cells[a] & cells[b]) / min(len(cells[a]), len(cells[b]))
            weight = 0.5 + 0.5 * min(1, 2 * touch)
            if a in parts.get(b, ()) or b in parts.get(a, ()): # a blend looks like what it is made of
                weight *= 0.3
            for k in (a, b):
                if k not in self.free and share[k] < 0.01:
                    weight *= 0.3
            both_free = a in self.free and b in self.free
            # How much of the map the two mix on
            area = shared * math.sqrt(min(len(cells[a]), len(cells[b])) / largest) if both_free else 0
            self.pairs.append((a, b, weight, area, shared * both_free))
        self.blended = [k for k in keys if k not in self.free]
        self.spread = {k: 1 + 2 * math.sqrt(len(cells.get(k, ())) / largest) for k in self.free}

    def blend(self, colors):
        return self.relations.blend(colors) if self.relations else dict(colors)

    def cost(self, colors, apart):
        c, cost = self.blend(colors), 0
        for a, b, weight, area, shared in self.pairs:
            typical, red_green, blue = distance(c[a], c[b])
            goal = 34 + apart * min(1, 2 * shared)
            cost += weight * (max(0, goal - typical) ** 2 + 3 * max(0, 21 - red_green) ** 2 + 2 * max(0, 19 - blue) ** 2)
            if area > 0.03:
                both = mix(c[a], c[b])
                cost += 1.5 * area * max(0, 34 - strength(both)) ** 2
                for one in (c[a], c[b]): # hexagons with both must differ from hexagons with one
                    typical, red_green, blue = distance(one, both)
                    cost += 2 * area * (max(0, 20 - typical) ** 2 + 2 * max(0, 12 - min(red_green, blue)) ** 2)
        for group in self.groups: # subspecies in a group have related hues
            for a, b in itertools.combinations(group, 2):
                cost += 4 * max(0, abs(turn(hue(c[a]) - hue(c[b]))) - 90)
        for k in self.blended: # intergrades and groups must not look gray, however rare
            cost += 2 * max(0, 36 - strength(c[k])) ** 2 + 2 * ugly(c[k]) ** 1.5
        for k in self.free:
            if ugly(c[k]) >= 1:
                cost += 4 * ugly(c[k]) ** 1.5
            cost += 2 * self.spread[k] * distance(c[k], self.start[k])[0]
        return cost

    def unclear(self, colors):
        return sum(min(distance(colors[a], colors[b])) < CLEAR for a, b, *_ in self.pairs)

    def search(self, apart):
        chance, best = random.Random(0), None
        for attempt in range(4):
            colors = dict(self.start)
            if attempt == 1:
                order = [colors[k] for k in self.free]
                chance.shuffle(order)
                colors.update(zip(self.free, order))
            elif attempt:
                colors.update({k: chance.choice(CHOICES) for k in self.free})
            now = self.cost(colors, apart)
            while True:
                before = now
                for k in chance.sample(self.free, len(self.free)):
                    for choice in [*CHOICES, self.start[k]]:
                        trial = {**colors, k: choice}
                        if (cost := self.cost(trial, apart)) < now - 1e-9:
                            colors, now = trial, cost
                for a, b in itertools.combinations(self.free, 2):
                    trial = {**colors, a: colors[b], b: colors[a]}
                    if (cost := self.cost(trial, apart)) < now - 1e-9:
                        colors, now = trial, cost
                if before - now < 0.5:
                    break
            if best is None or now < best[0]:
                best = now, colors
        return self.blend(best[1])


def choose(job):
    """Extra contrast between overlapping subspecies, unless that makes other pairs unclear"""
    path, apart = job
    problem = Problem(*pickle.loads(path.read_bytes()))
    colors = problem.search(apart)
    return path.stem.replace("-", " ", 1), (problem.unclear(colors), -apart), colors


def main():
    from multiprocessing import Pool
    folder, named = Path(sys.argv[1]), sys.argv[2:]
    done = json.loads(FILE.read_text()) if FILE.exists() else {}
    paths = sorted(folder.glob("*.pkl"), key=lambda p: -p.stat().st_size)
    paths = [p for p in paths if (s := p.stem.replace("-", " ", 1)) in named or not named and s not in done]
    found = {}
    with Pool(9) as pool:
        for species, score, colors in pool.imap_unordered(choose, [(p, a) for p in paths for a in (12, 0)]):
            if species not in found or score < found[species][0]:
                found[species] = score, colors
    done.update({s: colors for s, (_, colors) in found.items()})
    FILE.write_text(json.dumps(dict(sorted(done.items())), indent=1, ensure_ascii=False))
    print(len(found), "species;", sum(score[0] > 0 for score, _ in found.values()), "still have a pair closer than", CLEAR)


if __name__ == "__main__":
    main()

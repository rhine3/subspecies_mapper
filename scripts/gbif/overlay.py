"""Add GBIF's hexagon counts to eBird's, for 2_make_maps.py."""
import colorsys
from pathlib import Path

import pandas as pd

from names import BROAD_NAMES, DOMESTIC, EBIRD, SAME_AS_FORM, clements_members, unreportable

KINDS = ("specimen", "banding", "observation")


def short(species, name):
    return name.replace(species + " ", "")


class Overlay:
    """GBIF counts for one species and resolution."""

    def __init__(self, cells_dir, species, resolution):
        stem = Path(cells_dir) / species.replace(" ", "-")
        self.species = species
        # epithet -> name on the map, without the species
        self.parent = {e: short(species, n) for e, n in clements_members()[species].items()}
        # {name on the map: subspecies that is the same bird}
        self.also_called = {form: e for e, form in SAME_AS_FORM.get(species, {}).items()}
        self.nested = {e for e, p in self.parent.items()
                       if p != e and p not in self.also_called and e not in DOMESTIC.get(species, {})}
        # {broad name: [forms it can mean]}, for names with records here
        self.broad = {}
        # groups that records can name without saying which member
        self.group_only = [p for p in dict.fromkeys(self.parent.values()) if p not in self.parent]
        self.by_kind = {}
        for kind in KINDS:
            path = Path(f"{stem}_type-{kind}_resolution{resolution}.csv")
            if path.exists():
                df = pd.read_csv(path, index_col=0)
                df.columns = [short(species, c) for c in df.columns]
                self.by_kind[kind] = df
        path = Path(f"{stem}_specimens_resolution{resolution}.csv")
        self.specimens = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["cell_id", "name"])
        self.specimens = {c: d for c, d in self.specimens.groupby("cell_id")}
        frames = list(self.by_kind.values())
        self.counts = sum((f.reindex(self._cells(frames)).fillna(0) for f in frames[1:]),
                          frames[0].reindex(self._cells(frames)).fillna(0)) if frames else None

        for name, forms in BROAD_NAMES.get(species, {}).items():
            self.also_called.update(forms)
            if self.counts is not None and (self.counts[name] > 0).any():
                self.broad[name] = list(forms)

    @staticmethod
    def _cells(frames):
        return sorted(set().union(*[f.index for f in frames]))

    def add_to(self, ebird):
        """Pool with eBird's counts (None if eBird has none), adding members into their group."""
        species = self.species
        if self.counts is None:
            return ebird
        columns = [species] + [short(species, n) for c in ("issf", "form", "intergrade")
                               for n in EBIRD[species]["infraspecies"].get(c, {})]
        columns += [short(species, n) for n in unreportable(species)]
        if ebird is not None:
            columns = list(ebird.columns) + [c for c in columns if c not in ebird.columns]
        pooled = pd.DataFrame(0.0, index=self.counts.index, columns=columns)
        pooled[species] = self.counts[species]
        for epithet, parent in self.parent.items():
            pooled[parent] += self.counts[epithet]
        for group in self.group_only:
            pooled[group] += self.counts[group]
        if ebird is None:
            return pooled
        return ebird.reindex(columns=columns, fill_value=0).add(pooled, fill_value=0)

    def groups(self):
        """{group on the map: [members with GBIF records, most widespread first]}"""
        groups = {}
        if self.counts is not None:
            for epithet, parent in self.parent.items():
                if epithet in self.nested and (self.counts[epithet] > 0).any():
                    groups.setdefault(parent, []).append(epithet)
        return {p: sorted(m, key=lambda e: -(self.counts[e] > 0).sum()) for p, m in groups.items()}

    def member_counts(self, cell):
        """{epithet: reports} in one hexagon, for subspecies that sit inside a group"""
        if self.counts is None or cell not in self.counts.index:
            return {}
        row = self.counts.loc[cell]
        return {e: row[e] for e in self.parent if e in self.nested and row[e] > 0}

    def total(self, cell):
        """GBIF reports in one hexagon that name a subspecies"""
        if self.counts is None or cell not in self.counts.index:
            return 0
        return self.counts.loc[cell, list(self.parent) + self.group_only].sum()

    def specimen_lines(self, cell):
        """[(epithet, name on the map, 'thurberi: 3 (1901-1934)')]"""
        lines = []
        for row in self.specimens.get(cell, pd.DataFrame()).itertuples():
            epithet = short(self.species, row.name)
            years = ""
            if row.first_year == row.first_year:  # not NaN
                first, last = int(row.first_year), int(row.last_year)
                years = f" ({first})" if first == last else f" ({first}\u2013{last})"
            lines.append((epithet, self.parent.get(epithet, epithet), f"{epithet}: {row.specimens}{years}"))
        return lines


def family(hue, n):
    """Colors for a broad name: its heading, its own records (pale), then n vivid ones for
    the forms it can mean. All are related to the hue (in degrees), but easy to tell apart."""
    def color(offset, lightness, saturation):
        rgb = colorsys.hls_to_rgb((hue + offset) % 360 / 360, lightness, saturation)
        return "#%02x%02x%02x" % tuple(round(255 * c) for c in rgb)
    offsets = [100 * i / (n - 1) - 50 for i in range(n)] if n > 1 else [0] * n
    return [color(0, 0.6, 0.3), color(0, 0.74, 0.6)] + [color(o, 0.45, 0.8) for o in offsets]


def tints(hex_color, n):
    """n shades of a color, dark to light, all recognizably that color.

    Small groups stay close to the color; big ones spread wider and lean a little to either
    side of its hue. Nothing gets too light to see on the map. The color itself is skipped,
    since it stands for records that name only the group.
    """
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    hue, lightness, saturation = colorsys.rgb_to_hls(r, g, b)
    darker = (n + 1) // 2
    offsets = [i - darker for i in range(darker)] + [i + 1 for i in range(n - darker)]
    down = min(0.13, max(lightness - 0.22, 0.1) / darker)
    up = min(0.13, max(0.68 - lightness, 0.1) / max(n - darker, 1))
    lean = 0.012 if n > 2 else 0
    shades = []
    for o in offsets:
        rgb = colorsys.hls_to_rgb((hue + o * lean) % 1, lightness + o * (up if o > 0 else down), saturation)
        shades.append("#%02x%02x%02x" % tuple(round(255 * c) for c in rgb))
    return shades

"""List every species that has forms or intergrades, for form_explorer.py.

Reads the legends of the finished maps, and writes gbif_data/form_explorer/data.json.
"""
import csv
import html
import json
import re
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from forms import Forms
from names import EBIRD, clements_members, unreportable

ROOT = Path(__file__).resolve().parents[2]
MAPS = ROOT / "gbif_data" / "maps"
CELLS = ROOT / "gbif_data" / "cells"
EBIRD_CELLS = ROOT / "resources" / "sp_cell_dfs"
OUT = ROOT / "gbif_data" / "form_explorer"


def common_names():
    """{'Acanthis flammea hornemanni/exilipes': 'Hoary'}, only where eBird gives a name in English"""
    names = {}
    with open(ROOT / "resources" / "eBird_taxonomy_v2024.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if "(" in r["PRIMARY_COM_NAME"]:
                names[r["SCI_NAME"]] = r["PRIMARY_COM_NAME"].split("(")[-1].split(")")[0]
    return names


NAMES = common_names()


def read_legend(path):
    """(common name, [[section, [row, ...]], ...]) from a map's HTML"""
    text = path.read_text()
    start = text.find('<div style="font-size: 12px;"><strong>')
    text = text[start:text.find("<script", start)]
    common, sections = re.search("<strong>(.*?)</strong>", text)[1], []
    row = (r'<div style="margin-top:10px;"><b>(.*?)</b></div>|<div data-(subspecies|member|group)="(.*?)"([^>]*)>'
           r'\s*<span[^>]*background-color: (#\w+)[^>]*></span>(.*?)</div>')
    for m in re.finditer(row, text, re.S):
        if m[1]:
            sections.append([m[1], []])
            continue
        indent = re.search(r"margin-left: (\d+)px", m[4])
        sections[-1][1].append({"kind": m[2], "key": html.unescape(m[3]), "color": m[5],
                                "label": html.unescape(re.sub("<.*?>", "", m[6])).strip(),
                                "depth": int(indent[1]) // 12 if indent else 0})
    return common, sections


def counts(species):
    """{key: [eBird reports, GBIF reports, hexagons at Low]}"""
    stem, out, cells = species.replace(" ", "-"), {}, {}
    parent = {e: p.replace(species + " ", "") for e, p in clements_members()[species].items()}
    for source, paths in ((0, EBIRD_CELLS.glob(f"{stem}_status-*_resolution2.csv")),
                          (1, CELLS.glob(f"{stem}_type-*_resolution2.csv"))):
        for path in paths:
            table = pd.read_csv(path, index_col=0)
            for column in table.columns:
                key = "" if column == species else column.replace(species + " ", "")
                seen = table.index[table[column] > 0]
                for k in {key, parent.get(key, key)} if source else {key}:
                    out.setdefault(k, [0, 0, 0])[source] += int(table[column].sum())
                    cells.setdefault(k, set()).update(seen)
    for k in out:
        out[k][2] = len(cells[k])
    return out


def load(species):
    short = lambda names: [n.replace(species + " ", "") for n in names]
    listed = EBIRD[species]["infraspecies"]
    english = {k.replace(species + " ", ""): v for k, v in NAMES.items() if k.startswith(species + " ")}
    forms = Forms(species, short([*listed.get("issf", {}), *unreportable(species)]), short(listed.get("form", {})),
                  short(listed.get("intergrade", {})), english)
    stem = species.replace(" ", "-")
    common, sections = read_legend(MAPS / f"{stem}_2.html")
    totals = counts(species)
    for _, rows in sections:
        for r in rows:
            r["type"] = forms.type.get(r["key"], "") if r["kind"] == "subspecies" else ""
            r["counts"] = totals.get(r["key"].replace("all:", ""), [0, 0, 0]) if r["kind"] != "group" else None
    return {"stem": stem, "species": species, "common": common, "sections": sections,
            "types": sorted({t for t in forms.type.values() if t != "subspecies"})}


if __name__ == "__main__":
    chosen = [s for s, info in EBIRD.items() if (info["infraspecies"].get("form") or info["infraspecies"].get("intergrade"))
              and (MAPS / f"{s.replace(' ', '-')}_2.html").exists()]
    with Pool(9) as pool:
        found = sorted(pool.map(load, chosen), key=lambda s: s["common"])
    OUT.mkdir(exist_ok=True)
    (OUT / "data.json").write_text(json.dumps(found))
    print(len(found), "species")

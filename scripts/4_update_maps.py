"""Update already-generated maps without re-running the eBird pipeline.

Switches CARTO tiles to faded OpenStreetMap tiles, and adds the clickable legend.

Reads every map in SRC and writes a patched copy to DEST. SRC is never modified.

Usage: python 4_update_maps.py SRC DEST [--only FILENAME ...]
"""
import argparse
import re
import shutil
from pathlib import Path

# Keep these in sync with 2_make_maps.py
OSM_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_ATTR = (r'\u0026copy; \u003ca target=\"_blank\" href=\"https://www.openstreetmap.org/copyright\"'
            r'\u003eOpenStreetMap\u003c/a\u003e contributors')
BASEMAP_STYLE = ("<style>body .leaflet-container {background: #fff;} "
                 ".leaflet-tile-pane {filter: grayscale(1) opacity(0.45);}</style>")
LEGEND_SCRIPT = '<script src="legend_filter.js" defer></script>'
LEGEND_FILE = Path(__file__).parent / "map_assets" / "legend_filter.js"

# The CARTO URL, then the attribution string (which contains escaped quotes)
CARTO_LAYER = re.compile(
    r'"https://cartodb-basemaps-\{s\}\.global\.ssl\.fastly\.net/light_all/\{z\}/\{x\}/\{y\}\.png"'
    r'(,\s*\{"attribution": )"(?:[^"\\]|\\.)*"'
)


def update_map(html):
    html, n = CARTO_LAYER.subn(lambda m: f'"{OSM_TILES}"{m[1]}"{OSM_ATTR}"', html)
    if n != 1 or html.count("</head>") != 1:
        raise ValueError(f"expected 1 CARTO layer and 1 </head>, found {n} and {html.count('</head>')}")
    return html.replace("</head>", BASEMAP_STYLE + "\n" + LEGEND_SCRIPT + "\n</head>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--only", nargs="+", help="patch just these files, for testing")
    args = parser.parse_args()
    if args.src.resolve() == args.dest.resolve():
        parser.error("DEST must be different from SRC")

    args.dest.mkdir(parents=True, exist_ok=True)
    files = [args.src / name for name in args.only] if args.only else sorted(args.src.glob("*.html"))
    shutil.copy(LEGEND_FILE, args.dest / LEGEND_FILE.name)
    failed = []
    for file in files:
        try:
            patched = update_map(file.read_bytes().decode("utf-8"))
        except ValueError as e:
            failed.append(f"{file.name}: {e}")
            continue
        (args.dest / file.name).write_bytes(patched.encode("utf-8"))
    print(f"Patched {len(files) - len(failed)} of {len(files)} maps into {args.dest}")
    if failed:
        raise SystemExit("Not patched:\n" + "\n".join(failed))

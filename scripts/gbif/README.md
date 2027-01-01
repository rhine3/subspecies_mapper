# Adding GBIF records to the maps

This covers how to run the scripts. [METHODS.md](../../METHODS.md) explains what they do and why.

Run everything here from `scripts/gbif`, with Python from the `opso-dev` environment. Data goes in `gbif_data/`, which git ignores.

## 1. Request the data

    python lump_and_split.py ../../gbif_data/ebird_species_in_gbif.json
    python make_requests.py ../../gbif_data/requests

The second command writes three queries and has GBIF check them. Log in at gbif.org, open <https://www.gbif.org/occurrence/download/sql>, paste in each `.sql` file and submit it. When GBIF emails you, save the files as `gbif_data/named.zip`, `gbif_data/places.zip` and `gbif_data/sources.zip`, and note each download's DOI for the citation.

Before counting, compare the total records with GBIF's website (about 573 million for `sources` in December 2026). GBIF's check doesn't notice a filter that matches nothing.

The queries cover all birds, so species without maps can be added later without a new download.

## 2. Count

    python count_downloads.py ../../gbif_data

This matches names, sorts the records by species and counts them per hexagon. Name lookups are slow the first time; they are saved, so it can be stopped and restarted.

## 3. Check

Fill in `your_decision` in the lists in `gbif_data/review/`, then run `python count_downloads.py ../../gbif_data count`. Nothing has to be checked before making maps: far-away records stay off until marked `keep`. Decisions are kept when the lists are rewritten.

- `locations.csv`: `keep` puts the records on the map.
- `sources.csv`: `gray` ignores the subspecies that database gives.
- `names.csv`: tell whoever maintains `names.py` what the name should be.

Then look for outdated names that used to cover more birds, as *brooksi* did for Evening Grosbeak:

    python find_broad_names.py ../../gbif_data

This writes `review/broad_names.csv`. Add confirmed ones to `BROAD_NAMES` in `names.py`.

## 4. Draw the maps

    cd .. && python 2_make_maps.py

This draws every species into `docs/maps`, using the counts in `gbif_data/cells`. Settings for other uses:

- `MAPS_DIR`: the folder for the maps.
- `ONLY_SPECIES`: the species to draw, such as `"Junco hyemalis|Colaptes rivolii"`.
- `SLURM_ARRAY_TASK_ID`: on a cluster, a job number from 0 to 69. Each job draws 20 species.
- `GBIF_CELLS`: the folder of GBIF counts, or `none` to draw eBird records alone.

## When the eBird data or taxonomy changes

1. Rebuild the counts in `resources/sp_cell_dfs` with the fixed `0_make_batches_onerun.py`.
2. Update the taxonomy files in `resources/` and the Clements file name in `names.py`.
3. Check `SAME_AS_FORM` and `BROAD_NAMES` in `names.py` against the new names, and the lists under "Outdated names that covered more birds" in `gbif_plan.md`.
4. Repeat step 1's first command, then steps 2 to 4. No new GBIF download is needed.

## Forms and intergrades

`forms.py` decides how a species' forms and intergrades are nested, grouped into sections and colored in the legend; its docstring lists the rules. To review those species:

```
python scripts/gbif/form_cases.py      # after drawing maps
python scripts/gbif/form_explorer.py   # then open http://localhost:8769
```

Review notes are saved in `gbif_data/form_explorer/notes.json`.

## Colors on maps with four or more colors

`palette.json` holds the colors for every map with four or more colors, and `2_make_maps.py` reads
them from there. `palette.py` chooses them so that they stay distinct for colorblind viewers, avoid
very dark colors, browns and bright pinks, and don't hide a subspecies inside one it overlaps with.
Maps with three or fewer colors don't need it, since the usual colors already work. The exception is
*Epinecrophylla haematonota*, set by hand so that its intergrade is purple, not olive. Neither do
species with a broad name (such as Evening Grosbeak), which have their own scheme.

When new data or species arrive, save the inputs, then choose colors for species not in the file:

    cd scripts
    mkdir -p /tmp/inputs
    MAPS_DIR=../gbif_data/maps PALETTE_INPUTS=/tmp/inputs ONLY_SPECIES="..." python 2_make_maps.py
    python gbif/palette.py /tmp/inputs

To choose again for a species already in the file, name it: `python gbif/palette.py /tmp/inputs "Junco hyemalis"`.
These were reviewed by eye, so don't redo them without looking: Red-tailed Hawk, Dark-eyed Junco, Song
Sparrow, Brown Creeper, Merlin, Fox Sparrow, Steller's Jay, Great Egret, and White-crowned Sparrow,
whose colors were set by hand.
Yellow-rumped Warbler and Blue Rock-Thrush were also set by hand, to avoid bright pink and gray intergrades.

## Names that are ignored or moved

`names.py` holds two more rules. `WILD_AREA`: *Columba livia livia* is ignored outside
its native area, where Rock Pigeons are feral, and those records count as plain Rock Pigeon. (The Flanders
breeding bird atlas, which calls every Rock Pigeon livia, is marked "gray" in `review/sources.csv`.)
`INCLUDED`: *islandicus* counts under White-rumped Whimbrel.

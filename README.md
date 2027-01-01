# Subspecies Plotter

This project seeks to create maps of the subspecies, identifiable forms, and intergrades for all species on eBird with *listable* subspecies (~1300).

**[METHODS.md](METHODS.md) describes how the maps are made**, including the rules for particular species.

### Scripts

Testing entire pipeline:

* For individual-species datasets: `get_geogrids.ipynb`
* For entire eBird dataset:`get_geogrids_fullebd.ipynb`

Scripts for individual steps in the pipeline, applied to entire eBird dataset (WIP):

* `0_make_batches_onerun.py` - count checklists/cell for species in EBD in batches
* `1_aggregate_batches.py` - aggregate (add) cell counts across batches
* `2_make_maps.py` - create the maps!
* `3_populate_map_csv.py` - list the maps for the website
* `4_update_maps.py` - change the background and legend of maps that are already made
* `gbif/` - add records from GBIF ([instructions](scripts/gbif/README.md))


### Data used

```
eBird Basic Dataset. Version: EBD_relOct-2024. Cornell Lab of Ornithology, Ithaca, New York. Oct 2024.
GBIF.org (30 December 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.3nm3rs
GBIF.org (30 December 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.z7tr5k
GBIF.org (30 December 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.brw44w
```

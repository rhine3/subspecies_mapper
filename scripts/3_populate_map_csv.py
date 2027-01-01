import os
import pandas as pd
from pathlib import Path

# Set MAPS_DIR and GBIF_CELLS to the same folders used for 2_make_maps.py
maps_dir = Path(os.environ.get("MAPS_DIR", "../docs/maps"))
gbif_cells = os.environ.get("GBIF_CELLS", "../gbif_data/cells")
if gbif_cells == "none":
    gbif_cells = None
elif not any(Path(gbif_cells).glob("*_type-*.csv")):
    raise SystemExit(f"No GBIF counts in '{gbif_cells}'. Set GBIF_CELLS to their folder, or to 'none' if the maps don't use them.")

# Load eBird taxonomy
taxonomy = pd.read_csv("../resources/eBird_taxonomy_v2024.csv")

## Create a CSV of map URLs for the website
df = pd.DataFrame(columns=["common_name", "scientific_name", "resolution", "map_url"])


def has_subspecies_record(species):
    """Whether any eBird or GBIF record names a subspecies (or group, form, or intergrade)"""
    files = list(Path("../resources/sp_cell_dfs").glob(f"{species}_status-*.csv"))
    if gbif_cells:
        files += Path(gbif_cells).glob(f"{species}_type-*.csv")
    # The first count column is reports without a subspecies
    return any(pd.read_csv(f, index_col=0).iloc[:, 1:].to_numpy().sum() > 0 for f in files)


# Sort maps taxonomically
# Only list species with at least one record that names a subspecies
maps_list = list(maps_dir.glob("*_[234].html"))
listed = {s for s in {p.name.split('_')[0] for p in maps_list} if has_subspecies_record(s)}
print("Left out, no subspecies records:", sorted({p.name.split('_')[0] for p in maps_list} - listed))
maps_list = [p for p in maps_list if p.name.split('_')[0] in listed]
total_spp = len(listed)
ordering = taxonomy[['SCI_NAME', 'TAXON_ORDER']].set_index("SCI_NAME").to_dict()['TAXON_ORDER']
maps_list = sorted(maps_list, key=lambda x: (ordering[x.name.split('_')[0].replace('-', ' ')], x.name))

# Create table of common name, species, resolution, and map URL
# This is used by the website
for idx, file in enumerate(maps_list):
    resolution = file.stem.split("_")[-1]
    species = file.stem.replace(f"_{resolution}", "")
    common_name = taxonomy[taxonomy['SCI_NAME'] == species.replace('-', ' ')].PRIMARY_COM_NAME.values[0]
    #map_url = Path(Path(file).parent.stem).joinpath(Path(file).name)
    map_url = 'https://subspeciesmapper.netlify.app/' + str(file.relative_to(maps_dir))
    print(map_url)
    df.loc[idx] = [common_name, species, resolution, map_url]
df.to_csv("../docs/data/map_data.csv", index=False)

print("Number of species mapped:", total_spp)

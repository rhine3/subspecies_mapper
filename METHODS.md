# How the maps are made

This document describes how [Subspecies Mapper](https://rhine3.github.io/subspecies_mapper/) turns bird records into maps, including every rule that applies only to particular species. It describes the maps drawn in December 2026.

- [Summary](#summary)
- [1. Sources](#1-sources)
- [2. Hexagons](#2-hexagons)
- [3. Counting eBird reports](#3-counting-ebird-reports)
- [4. Counting GBIF records](#4-counting-gbif-records)
- [5. Matching names](#5-matching-names)
- [6. Combining eBird and GBIF](#6-combining-ebird-and-gbif)
- [7. Drawing the maps](#7-drawing-the-maps)
- [8. The legend](#8-the-legend)
- [9. Colors](#9-colors)
- [10. Rules for particular species](#10-rules-for-particular-species)
- [11. Known problems and limits](#11-known-problems-and-limits)
- [12. Running it](#12-running-it)

## Summary

1. The world is divided into hexagons at three sizes.
2. For each species, we count the eBird reports in each hexagon, and how many name each subspecies, form or intergrade.
3. We do the same with GBIF records, after matching their names to the Clements checklist and removing records with unusable locations.
4. The two sets of counts are added together.
5. Each hexagon is colored by mixing the subspecies' colors in proportion to their reports. It is gray if nobody named a subspecies there.

Two principles apply throughout:

- **A subspecies is never assigned from a location.** A record counts toward a subspecies only if the record names it. Location is used only to leave records out, to ignore a doubtful subspecies name, or to decide which *species* an outdated name could mean.
- **Removing a doubtful subspecies does not remove the bird.** The record still counts for the species, and can turn a hexagon gray.

"Subspecies" below usually includes the groups, forms and intergrades that eBird lists.

## 1. Sources

| Source | Version | Used for |
|---|---|---|
| eBird Basic Dataset | EBD_relOct-2024 | Reports |
| GBIF, "named" download | 30 December 2026, [10.15468/dl.z7tr5k](https://doi.org/10.15468/dl.z7tr5k), 30.6 million rows | Every specimen, and every record that names a subspecies, in full detail |
| GBIF, "places" download | 30 December 2026, [10.15468/dl.brw44w](https://doi.org/10.15468/dl.brw44w), 33.7 million rows | All other records, totaled by name and place |
| GBIF, "sources" download | 30 December 2026, [10.15468/dl.3nm3rs](https://doi.org/10.15468/dl.3nm3rs), 0.9 million rows | How often each database names each subspecies |
| eBird taxonomy | 2024 | Species, and the subspecies, forms and intergrades that can be reported |
| eBird/Clements integrated checklist | October 2024, revised | All subspecies, and which group each is in |

The site lists 1,380 species. A species is listed if at least one eBird or GBIF record names a subspecies of it. Species with no subspecies, groups or forms that can be reported on eBird are not mapped yet, even if Clements lists subspecies for them.

At Mid resolution, the maps hold about 142 million eBird reports and 212 million from GBIF. Adding GBIF raised the number of hexagons with a named subspecies from about 124,000 to 233,000.

## 2. Hexagons

Hexagons come from Uber's [H3](https://h3geo.org) grid.

| On the site | H3 resolution | Average area | Center to corner, about |
|---|---|---|---|
| Low | 2 | 86,800 km² | 158 km |
| Mid | 3 | 12,400 km² | 60 km |
| High | 4 | 1,770 km² | 23 km |

## 3. Counting eBird reports

Code: [`0_make_batches_onerun.py`](scripts/0_make_batches_onerun.py), [`1_aggregate_batches.py`](scripts/1_aggregate_batches.py). Results: [`resources/sp_cell_dfs`](resources/sp_cell_dfs).

1. **Status.** Only approved reports are used. They are counted in two sets: those eBird's filters never flagged ("unflagged"), and those flagged and then confirmed by a reviewer ("flagged-approved"). The maps add the two together. Unconfirmed reports are left out.
2. **Shared checklists.** A checklist shared by several people should count once. Among the copies, one that is approved and names a subspecies is preferred.
3. **Counting.** For each hexagon, we count the checklists reporting the species, and the reports naming each subspecies, form or intergrade.

> **The current eBird counts are incomplete.** They were made with an earlier version of step 2 that treated every *unshared* checklist as a copy of the same one, and so dropped most of them. Compared with GBIF's copy of eBird, the counts hold between 17% and 56% of the reports for the 14 species checked. The code is fixed, but the counts have to be rebuilt from a new eBird download. Until then, eBird's share of each hexagon is too low and some hexagons are missing.

## 4. Counting GBIF records

Code: [`scripts/gbif`](scripts/gbif). The steps for running it are in [its README](scripts/gbif/README.md).

### What is requested

[`make_requests.py`](scripts/gbif/make_requests.py) asks for bird records marked as present that have coordinates and that GBIF hasn't flagged for a location problem. Three datasets are left out:

| Dataset | Why |
|---|---|
| eBird (`4fa7b334-ce0d-4e88-aaae-2e0c138d049e`) | Already counted from eBird itself |
| Great Backyard Bird Count (`82cb293c-f762-11e1-a439-00145eb45e9a`) | Located only by postal code or town |
| USGS banding records (`721a99a4-71f4-4466-b346-83c367889238`) | Placed at the centers of US states |

Every other record type is used: museum specimens, banding records, iNaturalist, regional atlases and so on. Records of any age are used.

Records that name no subspecies are totaled on a grid of 1/20 of a degree (under 4 km from the center), which is small beside even a High hexagon.

### What is removed

[`filters.py`](scripts/gbif/filters.py) and [`count_cells.py`](scripts/gbif/count_cells.py) apply these rules:

| Rule | Details |
|---|---|
| Country and state centers | Dropped if within 2 km of a known center point. |
| Captive or escaped birds | Dropped if the record's status says so. Specimens are also dropped if the place is a zoo, aviary, game farm or similar. Birds caught in the wild and then kept stay, since their place is where they were caught. |
| No real place | Dropped if the place says something like "no locality" or "unknown". |
| Accuracy | Used only at sizes that the stated accuracy supports: 170 km at Low, 65 km at Mid, 25 km at High. Records with no stated accuracy are used at every size. |
| Far from the known range | Held back if more than 1,000 km from any Mid hexagon where the species is known. A person can approve them. None have been approved so far, so about 446,000 records are held back, 7,400 of which name a subspecies. |

The captive and "no real place" rules need the full details, so they can't be applied to the totaled "places" records. For those, GBIF itself removes the ones marked captive.

**Known range** means the hexagons where eBird has the species. If eBird has fewer than 15, it may be hiding the species. In that case, hexagons with at least two GBIF observations are added, provided there are more than 10 times as many of them as eBird has.

### Databases that name a subspecies for nearly every bird

Some databases seem to fill in the subspecies automatically, probably from the location. [`count_downloads.py`](scripts/gbif/count_downloads.py) lists each one that names a subspecies for at least 90% of its 50 or more observations of a species. A person then decides which to ignore. The subspecies names from these are ignored:

- **BirdLife Australia's Birdata**, for the 53 species [listed below](#species-where-a-databases-subspecies-names-are-ignored)
- **Victorian Biodiversity Atlas**, for four species
- **Atlas of the breeding birds in Flanders 2000–2002**, for Rock Pigeon

Their records still count for the species. Specimens are not affected. Other databases on the list have not been ignored.

### What counts as one report

- **Specimens, and records that name a subspecies:** birds recorded by the same people, on the same date, at the same place (to about 100 m) count as one report, much like an eBird checklist. Records with no date each count separately.
- **All other records:** each counts as one report, because the download holds only totals.

Specimens are also tallied one by one, with their years, for the list in each hexagon's pop-up.

## 5. Matching names

Code: [`names.py`](scripts/gbif/names.py), [`match_names.py`](scripts/gbif/match_names.py).

### Finding the species

We start from the name as the database wrote it, because GBIF drops some subspecies it doesn't recognize. That name is looked up in GBIF's current taxonomy (Catalogue of Life). The names from GBIF's older taxonomy are also used.

- A subspecies named under a species it has since been split from goes to the species that now holds it.
- Hybrids and intergrades in GBIF are not used.
- **One name, several species.** Some names cover species that eBird treats separately. If such a record names no subspecies, it is left out wherever eBird has one of the other species in that Low hexagon or the ones around it. If the name isn't the one eBird uses for this species, it is also left out unless eBird has this species there. This affects 56 mapped species, such as Northern House Wren and Hair-crested Drongo, and leaves out about 16.6 million records.

### Finding the subspecies

The name is compared with the subspecies that Clements lists for the species:

| Result | What happens |
|---|---|
| Exact match | Counted. |
| Spelling differs only in a Latin ending, a hyphen or a doubled *i* | Counted, if only one subspecies fits. |
| Named as a former species that is now a subspecies or group, such as "Setophaga auduboni" | Counted as that subspecies or group. |
| Not in Clements | Counted for the species only. |
| Belongs to a different species | Left out. |

GBIF's older taxonomy turns some plain species names into subspecies: "Gallinula galeata" becomes "Gallinula chloropus galeata". A record like that is not counted as naming a subspecies.

### Groups

On eBird, many subspecies can only be reported as part of a group. For example, *thurberi* is part of Oregon Junco. GBIF records that name such a subspecies count toward the group, and the subspecies is also shown beneath it in the legend.

Subspecies that Clements lists but eBird has no entry for get their own row, filled only by GBIF.

## 6. Combining eBird and GBIF

Code: [`overlay.py`](scripts/gbif/overlay.py).

The counts are added together, and one report counts the same whichever source it came from. The pop-up says how many came from each. A bird entered in both eBird and another site, such as iNaturalist, counts twice, because there is no reliable way to find these.

## 7. Drawing the maps

Code: [`2_make_maps.py`](scripts/2_make_maps.py). Each species gets one map per hexagon size.

- **Percentages** are shares of the reports that name a subspecies, not of all reports. If 1,000 birds were reported and 10 were identified as one subspecies, that subspecies is at 100%.
- **Hexagon color** is the average of the subspecies' colors, weighted by those percentages. Hexagons are 60% opaque.
- **Small shares** are kept. Anything up to 0.5% is shown as "<1%", and the hexagon still appears when you highlight that subspecies.
- **Gray** hexagons have reports of the species, but none that name a subspecies.
- **The Pacific.** If a range crosses the date line, the map is cut at the widest gap in the range instead, so that the range stays in one piece. This is done only if it makes the map at least 10% narrower.
- **Background** is OpenStreetMap, faded.

## 8. The legend

Code: [`forms.py`](scripts/gbif/forms.py), [`legend_filter.js`](scripts/map_assets/legend_filter.js).

Pointing at a row shows only the hexagons where that subspecies was reported, shaded by its share. Clicking keeps that view.

Seventy species have forms or intergrades, and these rules decide how they are arranged. They came from a review of those species, one by one.

- **Natural groups are headings.** A form with one name that covers whole subspecies or groups is a heading, with those nested beneath it.
- **"One or the other" goes in "Other forms."** This is for names with a slash, such as *calurus/abieticola*, and for forms that cover only part of a group.
- **Call types, plumage forms, undescribed forms, wild and feral birds, and intergrades** each get their own section.
- Sections can be collapsed or hidden from the map. Hiding one recolors the hexagons using what is left.
- If the legend is too tall for the window, sections start collapsed, beginning with the last.

Rows are ordered by how many hexagons they cover, except that call types are in numerical order.

## 9. Colors

All three sizes of a map use the same colors, chosen from the Mid map.

**One to three colors.** Hues are spread evenly around the color wheel, and given out starting with the subspecies that overlaps least. With three, that makes the two that overlap most green and blue, which are easier to tell apart than red and green, especially for colorblind viewers. Evening Grosbeak goes in the opposite order, because that is clearer for its call types (`MOST_OVERLAP_FIRST`). Maps with two use red and blue, because the earlier red and cyan mixed to gray.

**Forms and intergrades** get the average color of the subspecies they are made of. The starting colors are adjusted if that average would be gray or brown, or too close to another row.

**Four or more colors.** [`palette.py`](scripts/gbif/palette.py) searches for colors that:

- stay distinct in typical vision and in simulated red-, green- and blue-blindness
- are not very dark, brown or bright pink
- don't mix to gray where subspecies overlap, and leave the mix distinct from both
- stay related within a group
- stay close to the colors the map would otherwise have

The results are saved in [`palette.json`](scripts/gbif/palette.json), which covers 211 species. Of these, 19 still have at least one pair of colors that would be hard to tell apart for some viewers, usually because they have so many rows.

**Subspecies within an eBird group** get lighter and darker tints of the group's color.

## 10. Rules for particular species

Everything here is an exception to the rules above. Most are in [`names.py`](scripts/gbif/names.py).

### Rock Pigeon (*Columba livia*)

- **Feral birds have their own row.** eBird files Feral Pigeon as a domestic bird, apart from its forms, so our eBird counts don't include it. The row holds GBIF records named *domestica*. It is in a "Wild and feral" section with eBird's "Wild type".
- ***livia* is ignored outside its native area.** Many databases call every Rock Pigeon *livia*, the wild subspecies. North of 10° S and between 32° W and 90° E, the name is accepted. Everywhere else (the Americas, Australia, southern Africa, East Asia) the birds are descended from domestic ones, so the name is ignored. This applies to specimens too. (`WILD_AREA`)
- **The Flanders breeding bird atlas is ignored for subspecies.** It calls all 2,189 of its Rock Pigeons *livia*.
- These records count as Rock Pigeon with no subspecies. They are **not** counted as feral, because the records don't say so. The two rules reduced *livia* from 3,267 reports to 754 at Mid.
- The area is a simple box. It includes parts of Europe, Asia and Africa where most pigeons are feral, so some *livia* reports there are probably wrong too. Other wild subspecies are not checked this way.

### Evening Grosbeak (*Coccothraustes vespertinus*)

- **Call types and subspecies are the same birds**, so they share rows: type 1 = *brooksi*, type 2 = *californica*, type 3 = *vespertinus*, type 4 = *warreni*, type 5 = *montanus*. (`SAME_AS_FORM`)
- ***brooksi* used to mean more.** Clements 2024 used it for types 1, 2 and 4, and the 2026 version uses it only for type 1. A record that says only "brooksi" could be any of the three. Those records have their own pale row, "brooksi, type not given", with an asterisk and a note in the legend. They are not assigned to a type by location. (`BROAD_NAMES`)
- That pale color is used only in hexagons where none of types 1, 2 and 4 was reported. The pop-up and the legend show the records everywhere.
- This species has its own color scheme, not one from `palette.json`.

### Whimbrel (*Numenius phaeopus*)

- ***islandicus* counts under White-rumped.** Clements merges it into *phaeopus*, but it is listed separately here, beneath the White-rumped heading. (`INCLUDED`)
- White-rumped is a heading that covers European (*phaeopus*), Steppe (*alboaxillaris*) and Siberian (*variegatus/rogachevae*).

### Yellow Warbler (*Setophaga petechia*)

The 2026 taxonomy splits this into two species, and GBIF's already does. It stays one map here, to match the 2024 eBird counts. Records named "Setophaga aestiva" count as the Northern group (*aestiva* Group). Records that say only "Setophaga petechia" count for the species only.

### Species that eBird hides

eBird withholds the locations of some sensitive species.

- **Blakiston's Fish-Owl** (*Ketupa blakistoni*) and **Spotted Owl** (*Strix occidentalis*) have no eBird counts, so their maps come entirely from GBIF. (`EXTRA_SPECIES`)
- **Great Gray Owl** (*Strix nebulosa*) has eBird reports in only one Mid hexagon. Its map and known range come almost entirely from GBIF.

These maps use locations that are already public on GBIF.

### Species with special legend rules

| Species | Rule |
|---|---|
| Crowned Woodnymph (*Thalurania colombica*) | Violet-crowned and Green-crowned are treated as groups. Their eBird names don't list their subspecies, so we list them: *venusta/townsendi* and *colombica/rostrifera* in the first, the *fannyae* Group and *hypochlora* in the second. |
| Western Yellow Wagtail (*Motacilla flava*) | The *cinereocapilla* Group is a heading over *iberiae*, *cinereocapilla* and *pygmaea*. |
| Whimbrel, Rock Pigeon, Evening Grosbeak | See above. |

### Names corrected by hand

| Species | Rule |
|---|---|
| Common Chiffchaff (*Phylloscopus collybita*) | "collyba" is read as *collybita*. |
| Eurasian Bullfinch (*Pyrrhula pyrrhula*) | "europaea" is read as *europoea*. |
| Red-tailed Hawk (*Buteo jamaicensis*) | "Buteo borealis" is an old name for the whole species, so it doesn't count as the subspecies *borealis*. |
| Plain-winged and Plain-brown Woodcreeper (*Dendrocincla turdina*, *D. fuliginosa*) | Records named only *D. fuliginosa* could be either, so location decides between them, as described in [section 5](#finding-the-species). |

### Colors set by hand

| Species | Rule |
|---|---|
| Northern Flicker (*Colaptes auratus*) | Red-shafted is red and Yellow-shafted is yellow, to match the birds. |
| Yellow-rumped Warbler (*Setophaga coronata*) | Audubon's is red and Myrtle is blue, so that their intergrade is purple. |
| Blue Rock-Thrush (*Monticola solitarius*) | *philippensis* is red and *pandoo* is blue, for the same reason. |
| Rufous-backed Stipplethroat (*Epinecrophylla haematonota*) | Set so that the intergrade is purple. It is the only species in `palette.json` with fewer than four colors on its map. |
| White-crowned Sparrow (*Zonotrichia leucophrys*) | Set so that *oriantha* stays visible where it overlaps with Gambel's. |
| Brown Creeper, Dark-eyed Junco, Fox Sparrow, Great Egret, Merlin, Red-tailed Hawk, Song Sparrow, Steller's Jay | Chosen by the same method, then reviewed by eye and kept. |

### Species left off the site

**Gray-eyed Greenlet** (*Hylophilus amaurocephalus*) was on the site before, but no eBird or GBIF record names a subspecies or form of it.

### Considered, but not changed

- **Red Crossbill** (*Loxia curvirostra*): call types and subspecies are kept apart, because most don't match up clearly.
- **Imperial Cormorant** (*Leucocarbo atriceps*): *atriceps* and *albiventer* may be the same birds as the Blue-eyed and King forms, but they are not merged. The 2026 taxonomy changes this species.
- **Subspecies missing from eBird's own maps**, such as Sutton's Red-tailed Hawk, are to be checked when the eBird counts are rebuilt.

### Species where a database's subspecies names are ignored

**BirdLife Australia, Birdata:** Australasian Figbird (*Sphecotheres vieilloti*), Australian Boobook (*Ninox boobook*), Australian Brushturkey (*Alectura lathami*), Australian Magpie (*Gymnorhina tibicen*), Australian Ringneck (*Barnardius zonarius*), Black-chinned Honeyeater (*Melithreptus gularis*), Black-faced Woodswallow (*Artamus cinereus*), Black-tailed Whistler (*Pachycephala melanura*), Black-throated Finch (*Poephila cincta*), Blue-faced Honeyeater (*Entomyzon cyanotis*), Common Tern (*Sterna hirundo*), Crimson Finch (*Neochmia phaeton*), Double-eyed Fig-Parrot (*Cyclopsitta diophthalma*), Fairy Gerygone (*Gerygone palpebrosa*), Golden Whistler (*Pachycephala pectoralis*), Gray Currawong (*Strepera versicolor*), Gray Fantail (*Rhipidura albiscapa*), Gray Whistler (*Pachycephala simplex*), Helmeted Friarbird (*Philemon buceroides*), Lemon-bellied Flyrobin (*Microeca flavigaster*), Little Bronze-Cuckoo (*Chalcites minutillus*), Little Shearwater (*Puffinus assimilis*), Marbled Frogmouth (*Podargus ocellatus*), Masked Finch (*Poephila personata*), Masked Lapwing (*Vanellus miles*), Northern Fantail (*Rhipidura rufiventris*), Osprey (*Pandion haliaetus*), Pacific Koel (*Eudynamys orientalis*), Partridge Pigeon (*Geophaps smithii*), Peregrine Falcon (*Falco peregrinus*), Pheasant Coucal (*Centropus phasianinus*), Pintado Petrel (*Daption capense*), Sacred Kingfisher (*Todiramphus sanctus*), Scarlet Robin (*Petroica boodang*), Shining Bronze-Cuckoo (*Chalcites lucidus*), Silver Gull (*Chroicocephalus novaehollandiae*), Singing Bushlark (*Mirafra javanica*), Spangled Drongo (*Dicrurus bracteatus*), Spinifex Pigeon (*Geophaps plumifera*), Splendid Fairywren (*Malurus splendens*), Spotted Dove (*Spilopelia chinensis*), Spotted Pardalote (*Pardalotus punctatus*), Striated Heron (*Butorides striata*), Striated Pardalote (*Pardalotus striatus*), Varied Sittella (*Daphoenositta chrysoptera*), Western Grasswren (*Amytornis textilis*), Western Whipbird (*Psophodes nigrogularis*), White-browed Scrubwren (*Sericornis frontalis*), White-tailed Tropicbird (*Phaethon lepturus*), White-throated Treecreeper (*Cormobates leucophaea*), White-winged Fairywren (*Malurus leucopterus*), Yellow-tufted Honeyeater (*Lichenostomus melanops*), Zitting Cisticola (*Cisticola juncidis*).

**Victorian Biodiversity Atlas:** Australian Ringneck (*Barnardius zonarius*), Great Egret (*Ardea alba*), Osprey (*Pandion haliaetus*), Shining Bronze-Cuckoo (*Chalcites lucidus*).

**Atlas of the breeding birds in Flanders 2000–2002:** Rock Pigeon (*Columba livia*).

## 11. Known problems and limits

- **The eBird counts are incomplete.** See [section 3](#3-counting-ebird-reports).
- **Many subspecies are identified by where the bird was**, not by how it looked. The maps can't tell the difference, so they may make ranges look tidier than they are.
- **A wrong label inside a species' range is not caught**, unless one of the rules above covers it.
- **Outdated names.** Other names may have covered more birds in the past, as *brooksi* did. [`find_broad_names.py`](scripts/gbif/find_broad_names.py) lists 212 candidates, which have not been reviewed.
- **Unreviewed lists.** Records held back for distance, and about 84,000 whose subspecies isn't in Clements, have not been checked one by one.
- **Museum errors.** Specimens can be mislabeled or misplaced. Those within 1,000 km of the known range are not caught.
- **The number of reports reflects the number of observers**, not the number of birds.
- **Taxonomy** is from 2024. Moving to 2026 is planned for when the eBird counts are rebuilt.

## 12. Running it

| Step | Command or file |
|---|---|
| Count eBird reports | `0_make_batches_onerun.py`, then `1_aggregate_batches.py` |
| Request, count and check GBIF records | [`scripts/gbif/README.md`](scripts/gbif/README.md) |
| Draw the maps | from `scripts`: `MAPS_DIR=<folder> python 2_make_maps.py` |
| Choose colors | `scripts/gbif/palette.py`, for new species with four or more colors |
| List the maps for the site | `3_populate_map_csv.py`, with the same `MAPS_DIR` (and `GBIF_CELLS`, if set) |

Both scripts read the GBIF counts from `gbif_data/cells`, and stop if there are none. To use another folder, set `GBIF_CELLS`. With `GBIF_CELLS=none`, `2_make_maps.py` draws maps from eBird alone, and most of the rules in sections 8 to 10 don't apply. `4_update_maps.py` was used once, to change the background of maps that were already drawn.

`2_make_maps.py` draws every species, unless `ONLY_SPECIES` lists some. On a cluster, `SLURM_ARRAY_TASK_ID` (0 to 69) splits the work into jobs of 20 species.

The GBIF downloads and counts are too large to keep in this repository. The downloads can be fetched again from the DOIs in [section 1](#1-sources).

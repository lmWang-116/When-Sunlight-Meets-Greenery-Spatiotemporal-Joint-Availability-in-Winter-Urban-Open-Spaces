# When-Sunlight-Meets-Greenery-Spatiotemporal-Joint-Availability-in-Winter-Urban-Open-Spaces
Sunlight-Greenery Joint Availability in Beijing Urban Core

This repository contains the code used to process spatial datasets and quantify winter sunlight–greenery exposure in urban open spaces. The workflow integrates open-space masks, building and terrain data, canopy height, Sentinel-2 NDVI, LCZ/land-cover classes, and population grids to derive sunlight exposure, visible greenery, co-exposure, mismatch, inequality, and population-weighted exposure metrics.

The code is organized as Jupyter notebooks and is intended to support reproducible spatial analysis. Input datasets are not included in this repository because of file size, licensing restrictions, and data privacy considerations.

## Repository structure

```text
.
├── preprocessing/
│   ├── generate_dem_from_fabdem.ipynb
│   ├── resample_building_height_and_generate_dsm.ipynb
│   ├── generate_dynamic_effective_dsm.ipynb
│   ├── generate_daily_ndvi.ipynb
│   ├── extract_sentinel2_dormancy.ipynb
│   ├── classify_evergreen_deciduous_vegetation.ipynb
│   ├── extract_open_area_lcz_esa.ipynb
│   ├── align_lcz_esa_rasters.ipynb
│   ├── calculate_lcz_area_percentage.ipynb
│   └── resample_population_grid.ipynb
│
├── metrics/
│   ├── calculate_sunlight_shadow_ratio.ipynb
│   ├── calculate_visible_green_fraction.ipynb
│   ├── calculate_mismatch_index_d.ipynb
│   └── prepare_lcz_example_maps.ipynb
│
├── analysis/
│   ├── lcz_daily_exposure_time_series.ipynb
│   ├── lcz_group_comparison_analysis.ipynb
│   ├── monthly_limitation_type_analysis.ipynb
│   ├── temporal_coexposure_mismatch_heatmaps.ipynb
│   ├── hotspot_coldspot_limitation_analysis.ipynb
│   ├── lcz_lorenz_inequality_analysis.ipynb
│   └── population_exposure_relationship.ipynb
│
└── README.md
```

The folder names above are suggested. If the notebooks are kept in a single folder, the workflow can still be followed using the order described below.

## Workflow overview

The analysis consists of three main stages.

### 1. Data preprocessing

The preprocessing notebooks prepare the spatial inputs on a common grid and coordinate system.

Main tasks include:

* generating a 2 m DEM from FABDEM tiles;
* resampling building height data and generating a building DSM;
* generating dynamic effective DSM layers that account for seasonal vegetation states;
* processing Sentinel-2 imagery and deriving daily NDVI;
* identifying vegetation dormancy and separating evergreen/deciduous vegetation;
* extracting the final open-space mask;
* aligning LCZ and ESA WorldCover products to the analysis grid;
* preparing population grids for exposure analysis.

### 2. Exposure metric calculation

The metric notebooks calculate the main exposure variables.

The core metrics are:

* **Sunlight ratio**: daily sunlit hours divided by daylight hours.
* **Visible Green Fraction (VGF)**: mean NDVI within the local visible/nearby green context.
* **Co-exposure**: the product of sunlight ratio and VGF.
* **Mismatch index D**: directional mismatch between greenery exposure and sunlight exposure.

In the current workflow, co-exposure is calculated as:

```text
C = S × G
```

where `S` is sunlight ratio and `G` is VGF.

The mismatch index is calculated as:

```text
D = G − S
```

or, in standardized analyses:

```text
D = z(G) − z(S)
```

depending on the specific notebook.

### 3. Statistical analysis and visualization

The analysis notebooks summarize exposure patterns across LCZ/land-cover classes, time periods, spatial clusters, and population distributions.

Main analyses include:

* daily LCZ/ESA time-series statistics;
* winter mean exposure maps;
* LCZ group comparisons;
* monthly limitation type classification;
* co-exposure and mismatch heatmaps;
* hotspot/coldspot analysis;
* Lorenz curves and Gini coefficients;
* population-weighted exposure assessment.

## Required input data

The workflow requires the following spatial datasets or equivalent alternatives:

* urban open-space raster;
* urban green-space raster;
* building height or building DSM data;
* DEM data;
* canopy height raster;
* Sentinel-2 Level-2A imagery;
* LCZ raster;
* ESA WorldCover raster;
* study-area boundary;
* population raster.

Users should download and prepare these datasets according to their own study area and data licenses.

## Path configuration

Local absolute paths have been removed from the notebooks. Before running the code, replace placeholder paths such as:

```python
r"PUT_YOUR_INPUT_RASTER_PATH_HERE"
r"PUT_YOUR_OUTPUT_DIRECTORY_HERE"
r"PUT_YOUR_STUDY_AREA_VECTOR_PATH_HERE"
```

with paths on your own computer.

For example:

```python
from pathlib import Path

project_dir = Path(r"PUT_YOUR_PROJECT_DIRECTORY_HERE")
data_dir = project_dir / "data"
result_dir = project_dir / "results"
result_dir.mkdir(parents=True, exist_ok=True)
```

It is recommended to keep input data, intermediate results, and final outputs in separate folders.

## Main outputs

Depending on the notebooks used, the workflow generates:

* daily sunlight rasters;
* daily VGF rasters;
* winter mean sunlight, greenery, and co-exposure rasters;
* mismatch index rasters;
* LCZ/ESA class summary tables;
* monthly limitation type maps;
* hotspot/coldspot maps;
* Lorenz curves and Gini summary tables;
* population-exposure summary tables;
* publication-ready figures in PDF and PNG formats.

## Software requirements

The notebooks were developed in Python. Commonly used packages include:

```text
numpy
pandas
geopandas
rasterio
shapely
scipy
matplotlib
tqdm
pvlib
```

Additional geospatial libraries may be required depending on the processing step.

A typical environment can be created with conda:

```bash
conda create -n sunlight_greenery python=3.10
conda activate sunlight_greenery
conda install -c conda-forge numpy pandas geopandas rasterio shapely scipy matplotlib tqdm pvlib jupyter
```

## Notes on reproducibility

Large raster datasets and intermediate outputs are not included in this repository. To reproduce the workflow, users need to provide equivalent input datasets and update all path placeholders.

Some notebooks are designed to reuse outputs from earlier steps. For example, the LCZ time-series analysis uses daily sunlight rasters, daily VGF rasters, and daylight-hour tables generated in previous notebooks.

A recommended running order is:

```text
1. Preprocess DEM, DSM, canopy height, NDVI, dormancy, open-space mask, LCZ/ESA, and population data.
2. Calculate daily sunlight and VGF.
3. Calculate winter mean sunlight, greenery, co-exposure, and mismatch metrics.
4. Run LCZ, limitation type, inequality, hotspot/coldspot, and population analyses.
```

## Data privacy

This repository contains code only. Local file paths, private data directories, and unpublished datasets should not be committed to the repository. Before uploading to GitHub, check that notebooks do not contain sensitive paths, access tokens, credentials, or private research data.

## Citation

If this code is useful for your work, please cite the related paper once available.

```text
Citation information will be added after publication.
```


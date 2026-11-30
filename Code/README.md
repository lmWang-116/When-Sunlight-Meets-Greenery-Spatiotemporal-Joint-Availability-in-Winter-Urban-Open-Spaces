# When Sunlight Meets Greenery: Spatiotemporal Joint Availability in Winter Urban Open Spaces

## Sunlight–greenness joint availability in Beijing's urban core

This repository contains Python notebooks, Python scripts, and R scripts for quantifying winter sunlight and greenness availability in urban open spaces. The workflow combines terrain, buildings, canopy height, vegetation phenology, Sentinel-2 imagery, and LCZ/land-cover classes to characterize sunlight availability, greenness, co-availability, and directional mismatch.

The analysis covers spatial dependence, differences among land-cover classes, inequality, sunlight–greenness quadrants, temporal-pattern clustering, and associations with urban morphology and vegetation characteristics.

For the purpose of each file, its inputs and outputs, and the detailed execution order, see the [code and workflow guide](WORKFLOW.md).

## Repository structure

```text
.
├── Openspace/                     # Spatial preprocessing and open-space delineation
├── Metrics/                       # Vegetation inputs and daily sunlight–greenness metrics
├── Spatial dependence_bootstrap/  # Temporal means, variograms, bootstrap, and Lorenz curves
├── Quadrant/                      # Four-quadrant analysis
├── PCA_XGboost/                    # Shared samples, PCA, clustering, XGBoost, and figures
├── README.md                      # Research and repository overview
└── WORKFLOW.md                    # File-by-file guide and execution order
```

## Core metrics

The four metrics describe complementary aspects of sunlight–greenness availability:

| Metric | Definition | Interpretation |
|---|---|---|
| **Sunlight availability (S)** | Daily equivalent sunlight hours divided by the number of hourly samples with positive apparent solar elevation. | Ground-level sunlight availability relative to the day's potential sunlight hours. |
| **Greenness (G)** | Area-weighted mean EVI within a neighborhood around each open-space pixel. | Nearby vegetation greenness; the main analysis uses a 20 m radius. |
| **Co-availability (C)** | `C = sqrt(S × G)` | Joint availability of sunlight and greenness. |
| **Mismatch (M; named D or D_z in parts of the code)** | `M = z(G) − z(S)` | Positive values indicate relative sunlight limitation; negative values indicate relative greenness limitation. |

Mismatch standardization uses the mean and standard deviation across jointly valid open-space pixel-days over the study period. It is not recalculated separately for each day or class.

Daily EVI is reconstructed from Sentinel-2 Level-2A imagery. NDVI is used in vegetation classification and phenology processing; the greenness availability metric itself is based on EVI. The buffer notebook supports 20, 30, and 50 m radii and sets valid negative EVI values to zero before neighborhood aggregation.

The co-availability notebook also exports an arithmetic-mean alternative, `(S + G) / 2`. In filenames, `coexposure_multiply` denotes the geometric-mean product `sqrt(S × G)` used in the main workflow.

## Workflow overview

### 1. Spatial preprocessing and open-space delineation

The `Openspace` folder prepares the spatial framework:

- define the shared 2 m grid and study-area buffer;
- rasterize building heights and prepare canopy-height and DEM rasters;
- generate internal-road and pedestrian-road polygons;
- delineate open space using green-space, open-space, building, and road inputs;
- combine native LCZ labels with selected ESA WorldCover classes and assign them to the open-space grid.

The 2 m class raster carries the contextual LCZ/land-cover labels used for aggregation. Resampling the labels does not create new land-cover observations at 2 m resolution.

### 2. Vegetation inputs and daily metrics

The `Metrics` folder contains two preparation branches:

```text
Sentinel-2 EVI processing → daily neighborhood greenness
Vegetation classification → phenology → daily sunlight simulation
```

Daily sunlight simulation uses terrain, buildings, canopy height, vegetation type, and phenology-dependent canopy transmission. Daily sunlight and greenness then feed the co-availability and mismatch calculations.

The study period is 1 November 2020 to 31 March 2021. Set the date parameters in each calculation notebook to the period being processed; consult the workflow guide for the current saved configurations.

### 3. Spatial dependence, class comparisons, and inequality

The `Spatial dependence_bootstrap` folder provides:

- period-mean metric rasters;
- empirical and fitted semivariograms for raw values and within-class residuals;
- spatial block bootstrap confidence intervals for class means;
- centered global and pairwise bootstrap tests with Holm-adjusted pairwise p-values;
- Lorenz curves and Gini coefficients for sunlight, greenness, and co-availability.

The principal class summaries cover LCZ 1–6 and 8, tree cover, and grassland. Bootstrap block sizes are configurable.

### 4. Sunlight–greenness quadrants

The `Quadrant` folder uses standardized sunlight and greenness to identify four states:

- high sunlight / high greenness;
- low sunlight / high greenness;
- high sunlight / low greenness;
- low sunlight / low greenness.

Outputs include daily class proportions, pixel-level occurrence frequencies, and classifications based on period-mean standardized values. The saved standardization parameters and daily input inventory are also used by the PCA feature calculation.

### 5. PCA, clustering, and XGBoost

The `PCA_XGboost` folder builds shared samples for each 200 m grid cell × LCZ/land-cover class combination. Samples represent the common valid open-space support and are weighted by their represented area.

The workflow includes:

- pixel-level temporal features for the four metrics and sunlight–greenness correlation;
- local morphology and phenology predictors;
- area-weighted standardization, PCA, and Ward clustering;
- correlation and iterative VIF screening;
- XGBoost regression for the four continuous responses;
- XGBoost classification of cluster membership;
- spatial holdout validation and training-set spatial cross-validation;
- SHAP summaries and dependence plots;
- cluster morphology histograms and LCZ–quadrant–cluster Sankey diagrams.

A separate script provides fixed-hyperparameter predictor ablation using saved model settings and spatial splits. It is optional relative to the core model-fitting sequence.

## Recommended execution order

```text
1. Configure the grid and prepare spatial inputs in Openspace.
2. Prepare daily EVI, vegetation classes, and phenology in Metrics.
3. Calculate daily sunlight, neighborhood greenness, co-availability, and mismatch.
4. Calculate temporal means and spatial statistics.
5. Complete the quadrant analysis.
6. Run PCA_XGboost: 01 → 02 → 03 → 03b.
7. Run regression (04) and cluster classification (06).
8. Generate additional figures (07, 08, 10); run ablation (09) when required.
```

Steps 4 and 5 are independent branches once their daily inputs are available. PCA step 01 requires completed quadrant outputs. Step 02 additionally requires the four period-mean response rasters. Steps 04 and 06 are independent modeling branches. Some figure scripts need clustering results only; see [WORKFLOW.md](WORKFLOW.md) for their exact prerequisites.

## Input data

Prepare the following datasets for the study area:

- study-area boundary;
- urban open-space and urban green-space rasters;
- building footprints with height attributes;
- DEM tiles and canopy-height rasters;
- Sentinel-2 Level-2A imagery;
- labeled evergreen/deciduous samples;
- LCZ and ESA WorldCover rasters;
- internal-road and pedestrian-road vectors with the attributes used by the selection rules.

The input data are supplied separately from this code. Dataset access and reuse follow the terms of the respective providers.

## Path and parameter configuration

User-specific input and output locations are configured with empty strings, for example:

```python
EVI_DIR = ""
OPENSPACE_PATH = ""
OUTPUT_DIR = ""
```

Fill these values with your own paths. Set dates, class codes, neighborhood radii, bootstrap block sizes, and model settings in the relevant configuration cells or script sections. Keep the daily inputs and study period consistent across the metric, quadrant, and PCA stages.

`Openspace/unified_grid.py` reads `grid_config.json` from the same directory. The supplied configuration defines the original study grid; adapt it for another study area.

The detailed guide describes a shared result layout for connecting PCA, predictor screening, model fitting, and plotting.

## Main outputs

- aligned spatial inputs and classified open-space masks;
- evergreen/deciduous vegetation and phenology rasters;
- daily sunlight, neighborhood EVI, and co-availability rasters;
- period-mean metric and mismatch rasters;
- variogram estimates, fitted parameters, and figures;
- class summaries, bootstrap intervals, and adjusted comparison tests;
- Lorenz curves and Gini tables;
- quadrant proportions, frequencies, and mean-state maps;
- shared block-class samples, PCA scores, and cluster assignments;
- XGBoost models, held-out predictions, validation summaries, and SHAP outputs;
- publication figures in PDF and PNG formats.

## Software

The spatial and PCA workflow uses Python; model fitting and several plotting steps use R.

Main Python packages include `numpy`, `pandas`, `geopandas`, `rasterio`, `shapely`, `scipy`, `matplotlib`, `pyproj`, `pvlib`, `numba`, `joblib`, `psutil`, and `scikit-learn`, with Jupyter/IPython for notebooks. Sentinel-2 JP2 reading requires a GDAL build with JPEG2000 support.

R scripts use `xgboost`, `dplyr`, `tidyr`, `readr`, `ggplot2`, `mgcv`, `patchwork`, `doParallel`, and `foreach`, with additional packages used by individual raster or graphics functions. The cluster-classification script requires `xgboost >= 3.0.0`. The plotting configurations use Arial.

## Citation

If you use this code, please cite the associated study. Bibliographic details will be added when available.

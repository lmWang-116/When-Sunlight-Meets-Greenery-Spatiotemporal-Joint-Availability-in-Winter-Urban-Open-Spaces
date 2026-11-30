# Sunlight–Greenness Analysis: Code Guide

This repository contains preprocessing, sunlight–greenness metric calculation, spatial statistics, quadrant analysis, PCA, clustering, and XGBoost modeling. The tables below describe the current files and their dependencies.

## 1. Overall execution order

1. **Prepare spatial inputs (`Openspace`)**: configure the shared grid, create the study-area buffer, prepare building/canopy heights and DEM, buffer pedestrian roads, and delineate open space.
2. **Prepare vegetation inputs (`Metrics`)**: classify evergreen/deciduous vegetation and derive phenology; separately generate daily Sentinel-2 EVI and neighborhood EVI.
3. **Calculate metrics (`Metrics`)**: simulate daily sunlight, then calculate co-availability and globally standardized mismatch.
4. **Create period-mean rasters and spatial statistics (`Spatial dependence_bootstrap`)**: calculate temporal means and variograms, then run class-comparison bootstrap and Lorenz/Gini analyses.
5. **Run quadrant analysis (`Quadrant`)** using the daily sunlight and EVI products. This can run independently of step 4, after step 3 inputs are available.
6. **Run PCA and modeling (`PCA_XGboost`)**: `01 → 02 → 03 → 03b → 04 / 06`. Step 01 requires the completed quadrant results; step 02 also requires the four period-mean response rasters.
7. **Create additional figures**: run 07 after clustering, 08 after model fitting, and 10 after clustering and quadrant analysis. Run 09 only when including the ablation analysis.

### Configuration

Fill the empty input/output paths in each file before running. Execute notebook configuration and function cells before calculation cells. Later plotting cells can reuse saved results.

Use one study boundary, consistent class codes, and aligned grids throughout. `unified_grid.py` reads `grid_config.json` from its own directory; set its `BUFFER` path to the study-area buffer. The supplied grid is the original study grid; update it when using a different study area.

Set the study dates and analysis parameters explicitly. The current sunlight and neighborhood-EVI configurations select **2020-11-01 only**, while several downstream stages expect **2020-11-01 through 2021-03-31 (151 days)**. 

## 2. `Openspace`: spatial preprocessing and open-space delineation

| File | Task | Run after / main inputs |
|---|---|---|
| `grid_config.json` | Defines the reference CRS, transform, width, and height. | Configure before raster preprocessing; not an executable script. |
| `unified_grid.py` | Supplies core/buffered grids, alignment checks, and core-window offsets. | Reads `grid_config.json` and the buffer boundary; imported by notebooks rather than run directly. |
| `Study_area_buffer.ipynb` | Creates a 3000 m study-area buffer. | Original study boundary. |
| `Building_height_rasterization.ipynb` | Clips building footprints and rasterizes their Height values to 2 m. | Shared-grid configuration, buffer, and building vectors. |
| `Canopy_height_preprocessing.ipynb` | Mosaics canopy-height inputs and prepares aligned height rasters. | Canopy tiles, study/buffer boundaries, and shared grid. Configure the relevant output cells for the required extent. |
| `DEM_preprocessing.ipynb` | Reprojects and mosaics DEM tiles onto the shared buffered grid. | DEM tiles, study-area buffer, and shared grid. |
| `OSM_internal_roads_pedestrian_buffers.ipynb` | Converts selected road lines to width-based polygons. | Road vectors, study boundary, and width rules. |
| `Open_space_delineation_native_classes_2m.ipynb` | Combines open-space, green-space, building, road, LCZ, and ESA inputs; exports masks and classified open space. | Building raster, pedestrian polygons, and source land-cover layers. |

Suggested order: **buffer and grid configuration → building/canopy/DEM/road preparation → open-space delineation**. Height, terrain, and road preparation are separate branches.

Key downstream products are `open_area_final.tif` and `lcz_esa_openarea_2m_final.tif`, together with aligned height/terrain rasters. The original OSM input uses the Chinese road-type values in its `type` field; these are data categories used for filtering.

## 3. `Metrics`: vegetation inputs and four exposure metrics

| File | Task and main output | Prerequisites |
|---|---|---|
| `Sentinel2_EVI_smoothdaily.ipynb` | Reads Sentinel-2 L2A scenes, applies reflectance corrections, composites same-day bands, calculates EVI, and reconstructs daily EVI rasters (`EVI_YYYYMMDD.tif`). | Sentinel-2 archives and processing boundary. |
| `Daily_EVI_open_space_buffers.ipynb` | Calculates area-weighted neighborhood EVI around 2 m centers. Writes `EVI_buffers_YYYYMMDD.tif`, with bands in `RADII_M` order. | Daily EVI and the open-space reference grid. |
| `Evergreen_deciduous_NDVI_modal_threshold.ipynb` | Calibrates seasonal NDVI-ratio thresholds across spatial holdouts, selects the modal threshold, and exports vegetation and canopy classifications. | Summer/winter Sentinel-2 scenes, labeled samples, boundary, and canopy height. |
| `Sentinel2_phenology.ipynb` | Fits autumn–winter trajectories and exports EOS rasters; later cells map/fill phenology for deciduous canopy on the 2 m grid. Current `METRIC_NAMES` selects NDVI and EVI EOS. | Sentinel-2 scenes and the vegetation/canopy classification. |
| `Ground_sunlight_buffered_obstructions.ipynb` | Simulates daily ground-level sunlight with terrain, buildings, and seasonally varying canopy transmission. Writes `sunlight_hours_YYYYMMDD.tif`. | DEM, building and canopy heights, open-space mask, vegetation classes, and EOS. |
| `Daily_sunlight_greenness_coavailability.ipynb` | Combines daily sunlight fractions and greenness. Writes geometric-mean (`coexposure_multiply_YYYYMMDD.tif`) and arithmetic-mean (`coexposure_add_YYYYMMDD.tif`) products. | Daily sunlight and neighborhood EVI; a consistent solar reference grid. |
| `Daily_mismatch_global_standardization.ipynb` | Computes mismatch as globally standardized greenness minus globally standardized sunlight; exports `mismatch_D_mean.tif` and tabular summaries. | Daily sunlight, neighborhood EVI, open-space mask, and classes. |

The two input branches are:

```text
Sentinel-2 EVI reconstruction → neighborhood EVI (G)
Vegetation classification → phenology → sunlight simulation (S)
                                      S + G → co-availability (C)
                                      S + G → mismatch (M / D)
```

The main geometric-mean co-availability is `sqrt(S * G)`; the `multiply` filename refers to this product. Select the same metric in its temporal-mean, bootstrap, and Gini notebooks. The main workflow uses the 20 m EVI neighborhood, which is band 1 with the current radius order. EVI buffers are stored as Int16 with scale 0.0001.

## 4. `Spatial dependence_bootstrap`: temporal means, dependence, and inequality

For each metric, first run its temporal-mean/variogram notebook. Bootstrap and Gini notebooks then read its saved period-mean raster. Mismatch already has a mean raster from `Metrics`, so its variogram notebook reads that raster directly.

| File | Task | Required metric input |
|---|---|---|
| `Sunlight_Temporal_mean_variogram_2m.ipynb` | Converts daily sunlight hours to fractions, computes the period mean, and analyzes raw/residual variograms. | Daily sunlight hours and the solar reference configuration. |
| `Sunlight_Spatial_block_bootstrap_2m.ipynb` | Class means, confidence intervals, global and pairwise comparisons with spatial block bootstrap. | `temporal_mean_sunlight_ratio.tif`. |
| `Sunlight_Gini_Lorenz_2m.ipynb` | Class-wise sunlight inequality and Lorenz curves. | `temporal_mean_sunlight_ratio.tif`. |
| `EVI_Temporal_mean_variogram_2m.ipynb` | Computes period-mean neighborhood EVI and raw/residual variograms. | Daily neighborhood EVI. |
| `EVI_Spatial_block_bootstrap_2m.ipynb` | Spatial block bootstrap comparisons of class means. | `temporal_mean_evi.tif`. |
| `EVI_Gini_Lorenz_2m.ipynb` | Class-wise greenness inequality and Lorenz curves. | `temporal_mean_evi.tif`. |
| `Coavailability_Temporal_mean_variogram_2m.ipynb` | Computes the selected co-availability mean and raw/residual variograms. | Daily co-availability; select `metric`. |
| `Coavailability_Spatial_block_bootstrap_2m.ipynb` | Spatial block bootstrap comparisons of class means. | `temporal_mean_coexposure.tif` for the selected metric. |
| `Coavailability_Gini_Lorenz_2m.ipynb` | Class-wise co-availability inequality and Lorenz curves. | The same selected co-availability mean. |
| `Mismatch_Temporal_mean_variogram_2m.ipynb` | Analyzes the saved mismatch mean and within-class residuals. | `mismatch_D_mean.tif` from `Metrics`. |
| `Mismatch_Spatial_block_bootstrap_2m.ipynb` | Spatial block bootstrap comparisons of signed mismatch means. | `mismatch_D_mean.tif`. |

For sunlight, EVI, and co-availability, the temporal-mean notebooks expose separate temporal-mean, residual, and diagnostic cells. Run these in order on the first pass. Bootstrap and Gini require the mean, not the fitted variogram output; variograms help inform the block-size choice. Set `mean_path` and output paths explicitly in downstream notebooks.

## 5. `Quadrant`: sunlight–greenness states

| File | Task | Prerequisites |
|---|---|---|
| `Sunlight_greenness_quadrants_2m.ipynb` | Calculates space-time standardization, daily quadrant shares, pixel frequencies, period-mean quadrant states, and figures. | Daily sunlight, neighborhood EVI, open-space mask, and class raster. |

Retain the result directory, including `run_config.json`, `daily_inputs.csv`, `mean_z_sun_green.tif`, and `mean_state_quadrant.tif`. **PCA step 01 reads the quadrant run metadata and daily input inventory**, so complete this stage before PCA.

## 6. `PCA_XGboost`: shared samples, clustering, and predictive models

| File | Task | Run after |
|---|---|---|
| `01_PCA_pixel_features.ipynb` | Calculates pixel-level temporal features and writes feature rasters plus `RASTERS_COMPLETE.json`. | Completed quadrant analysis and the same daily sunlight/EVI inputs. Set `reference_dir` to the quadrant result directory. |
| `02_build_shared_200m.py` | Calculates local morphology and aggregates common valid pixels into 200 m block × class samples. Writes `shared_samples.csv` and `method_configuration.json`. | Step 01, spatial input rasters, EOS, and all four period-mean response rasters. |
| `03_PCA_weighted_clusters.ipynb` | Performs area-weighted PCA/Ward clustering and class-centroid analyses. Writes `sample_cluster_membership.csv`, diagnostics, figures, and `COMPLETE.json`. | Step 02 shared table. |
| `03b_correlation_iterative_VIF.ipynb` | Screens morphology predictors using correlations and iterative VIF; writes `selected_features.csv`. | Step 03 membership table. |
| `04_XGBoost_global_200m.R` | Fits global continuous-response models for S, G, C, and mismatch; exports spatial validation, predictions, models, and SHAP results. | Steps 03 and 03b. |
| `06_XGBoost_cluster_classification.R` | Predicts cluster membership from morphology/phenology; exports classification validation and class-score SHAP results. | Steps 03 and 03b; independent of step 04. |
| `07_plot_cluster_morphology_histograms.R` | Plots area-weighted morphology/phenology distributions by cluster. | Step 03; model training is not required. |
| `08_replot_SHAP_true_cluster_colors.R` | Replots saved regression/classification SHAP outputs and combined panels. | Steps 04 and 06 for the corresponding panels. |
| `09_XGBoost_ablation_200m.R` | Runs fixed-hyperparameter predictor ablations using saved spatial splits and model settings. | Steps 04 and 06. Optional supplementary analysis. |
| `10_LCZ_quadrant_cluster_sankey.ipynb` | Cross-tabulates LCZ/land cover, winter quadrant states, and clusters on common 2 m support; plots Sankey diagrams. | Quadrant results and steps 01–03, including step 02 configuration/cache. Model fitting is not required. |

There is no step 05 in this selection. Steps 04 and 06 are separate modeling branches, not consecutive requirements. Current 07/08/10 plotting settings use two cluster IDs; match these settings to the cluster solution used for the figures.


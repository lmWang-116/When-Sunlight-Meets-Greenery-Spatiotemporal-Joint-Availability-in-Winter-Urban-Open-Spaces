"""Shared 2 m grids. Configuration freezes the original open-area pixel lattice."""
import json
import math
from pathlib import Path

import geopandas as gpd
import rasterio
from affine import Affine
from rasterio.windows import Window

CONFIG = Path(__file__).with_name("grid_config.json")
BUFFER = Path("")


def get_grid(buffered=True):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    transform = Affine(*config["transform"])
    crs = rasterio.crs.CRS.from_string(config["crs"])
    width, height = config["width"], config["height"]
    if buffered:
        study = gpd.read_file(BUFFER)
        if study.crs is None or study.empty:
            raise ValueError('Buffer is empty or has no CRS.')
        xmin, ymin, xmax, ymax = study.to_crs(crs).total_bounds
        col0 = min(0, math.floor((xmin - transform.c) / transform.a))
        row0 = min(0, math.floor((transform.f - ymax) / -transform.e))
        col1 = max(width, math.ceil((xmax - transform.c) / transform.a))
        row1 = max(height, math.ceil((transform.f - ymin) / -transform.e))
        width, height = col1 - col0, row1 - row0
        transform = transform * Affine.translation(col0, row0)
    return {"crs": crs, "transform": transform, "width": width, "height": height}


def assert_grid(dataset, buffered=True):
    grid = get_grid(buffered)
    if (dataset.crs != grid["crs"]
            or dataset.width != grid["width"]
            or dataset.height != grid["height"]
            or not dataset.transform.almost_equals(grid["transform"], precision=1e-8)):
        raise ValueError(f'Grid mismatch:{dataset.name}')


def core_window():
    core, outer = get_grid(False), get_grid(True)
    col, row = ~outer["transform"] * (core["transform"].c, core["transform"].f)
    if abs(col-round(col)) > 1e-7 or abs(row-round(row)) > 1e-7:
        raise ValueError('Core grid is not an integer window of the buffered grid.')
    return Window(round(col), round(row), core["width"], core["height"])

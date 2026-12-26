"""Build the cached cubes used by the sensitivity study. Optional; they are built on demand otherwise."""
import sys

from src.common import load_config
from src.features.build import get_cube

VARIANTS = {
    "ref": ({}, None), "deg1": ({"grid__deg": 1.0}, None), "deg5": ({"grid__deg": 5.0}, None),
    "equal_area": ({"grid__equal_area": True}, None), "july": ({"window__anchor_month": 7}, 2025),
    "hist1990": ({"catalog__history_start": 1990}, None),
}

if __name__ == "__main__":
    for name in sys.argv[1:] or VARIANTS:
        over, last = VARIANTS[name]
        print(name, get_cube(load_config(**over), last).grid.n, flush=True)

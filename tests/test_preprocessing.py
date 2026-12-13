from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import assign_spatial_splits, compute_spectral_indices, scale_landsat_sr


def test_scale_landsat_sr_bounds_and_formula() -> None:
    dn = np.array([0, 7273, 10000, 43636, 65535], dtype=np.uint16)
    sr = scale_landsat_sr(dn)
    assert sr.dtype == np.float32
    assert float(sr.min()) >= 0.0
    assert float(sr.max()) <= 1.0
    # Verify exact Collection 2 L2SP linear scaling in valid interior
    expected = 10000 * 0.0000275 - 0.2
    assert np.isclose(sr[2], expected, atol=1e-6)


def test_compute_spectral_indices_physical_signatures() -> None:
    # Pixel 0: vegetation (high NIR, low Red/Green)
    # Pixel 1: water (higher Green, very low NIR)
    # Pixel 2: impervious built-up (moderate Green/Red/NIR)
    b3 = np.array([0.05, 0.12, 0.14], dtype=np.float32)
    b4 = np.array([0.04, 0.08, 0.15], dtype=np.float32)
    b5 = np.array([0.40, 0.03, 0.16], dtype=np.float32)

    ndvi, ndwi = compute_spectral_indices(b3, b4, b5)
    assert np.all((ndvi >= -1.0) & (ndvi <= 1.0))
    assert np.all((ndwi >= -1.0) & (ndwi <= 1.0))
    assert ndvi[0] > 0.70  # vegetation
    assert ndwi[1] > 0.50  # water
    assert abs(ndvi[2]) < 0.15 and ndwi[2] < 0.0  # built-up


def test_assign_spatial_splits_leak_free() -> None:
    rows = []
    rng = np.random.default_rng(7)
    for r in range(12):
        for c in range(12):
            rows.append(
                {
                    "tile_id": f"r{r:02d}_c{c:02d}",
                    "tile_row": r,
                    "tile_col": c,
                    "mean_ntl": float(rng.exponential(30.0)),
                }
            )
    df = pd.DataFrame(rows)
    cfg = {
        "project": {"seed": 42},
        "grid": {
            "macro_block_tiles": 2,
            "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        },
    }
    split_df = assign_spatial_splits(df, cfg)
    assert set(split_df["split"].unique()) == {"train", "val", "test"}

    # Strict leak-free guarantee: zero macro-block overlap across splits
    train_blocks = set(split_df.loc[split_df["split"] == "train", "macro_block"])
    val_blocks = set(split_df.loc[split_df["split"] == "val", "macro_block"])
    test_blocks = set(split_df.loc[split_df["split"] == "test", "macro_block"])
    assert train_blocks.isdisjoint(val_blocks)
    assert train_blocks.isdisjoint(test_blocks)
    assert val_blocks.isdisjoint(test_blocks)

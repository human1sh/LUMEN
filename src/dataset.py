from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset


class NightscapeTileDataset(Dataset):
    """
    Leak-free tile dataset for 30 m HD-NTL training and evaluation.
    Loads pre-extracted 256x256 (30m) optical + 16x16 (480m) VIIRS tiles.
    """

    def __init__(self, df: pd.DataFrame, augment: bool = False) -> None:
        self.records = df.reset_index(drop=True)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        row = self.records.iloc[idx]
        data = np.load(row["path"])
        optical = data["optical"].astype(np.float32)          # (5, 256, 256)
        ntl_lr = data["ntl_lr"].astype(np.float32)[None, ...] # (1, 16, 16)
        valid = data["valid"].astype(np.float32)[None, ...]   # (1, 256, 256)

        if self.augment:
            # Exact dihedral symmetries (flips + 90 deg rotations) preserve block alignment
            k = int(np.random.randint(0, 4))
            if k > 0:
                optical = np.rot90(optical, k, axes=(1, 2)).copy()
                ntl_lr = np.rot90(ntl_lr, k, axes=(1, 2)).copy()
                valid = np.rot90(valid, k, axes=(1, 2)).copy()
            if np.random.rand() < 0.5:
                optical = np.flip(optical, axis=2).copy()
                ntl_lr = np.flip(ntl_lr, axis=2).copy()
                valid = np.flip(valid, axis=2).copy()
            if np.random.rand() < 0.5:
                optical = np.flip(optical, axis=1).copy()
                ntl_lr = np.flip(ntl_lr, axis=1).copy()
                valid = np.flip(valid, axis=1).copy()

        return {
            "optical": torch.from_numpy(optical),
            "ntl_lr": torch.from_numpy(ntl_lr),
            "valid": torch.from_numpy(valid),
            "tile_id": str(row["tile_id"]),
        }


class WaldScaleDataset(Dataset):
    """
    Wald's Protocol cross-scale dataset:
      - Ground truth HR: true 480 m VIIRS NTL (64x64 patches)
      - Input LR: degraded 1.92 km (4x block-averaged) VIIRS NTL (16x16)
      - Input Optical: 480 m optical priors [B3, B4, B5, NDVI, NDWI] (64x64)
    Strictly respects the same leak-free macro-block spatial splits via split_map_480m.tif.
    """

    def __init__(
        self,
        viirs_480m_path: str,
        optical_480m_path: str,
        split_map_path: str,
        split: str,
        degrade_factor: int = 4,
        tile_size_hr: int = 64,
        stride_hr: int = 32,
        augment: bool = False,
    ) -> None:
        self.degrade_factor = degrade_factor
        self.augment = augment
        split_code = {"train": 1, "val": 2, "test": 3}[split]

        with rasterio.open(viirs_480m_path) as vs:
            viirs = vs.read(1).astype(np.float32)
        with rasterio.open(optical_480m_path) as os_:
            opt_all = os_.read().astype(np.float32)  # (6, H, W)
        with rasterio.open(split_map_path) as sm:
            smap = sm.read(1)

        opt = opt_all[:5]
        valid_frac = opt_all[5]
        h, w = viirs.shape

        self.samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for r0 in range(0, h - tile_size_hr + 1, stride_hr):
            for c0 in range(0, w - tile_size_hr + 1, stride_hr):
                patch_smap = smap[r0 : r0 + tile_size_hr, c0 : c0 + tile_size_hr]
                patch_vfrac = valid_frac[r0 : r0 + tile_size_hr, c0 : c0 + tile_size_hr]
                # Strict leak-free check: require >=85% of patch in target split and 0% in other splits for val/test
                in_target = (patch_smap == split_code).mean()
                other_splits = ((patch_smap > 0) & (patch_smap != split_code)).mean()
                if split == "train":
                    if in_target < 0.70 or other_splits > 0.0:
                        continue
                else:
                    if in_target < 0.70 or other_splits > 0.0:
                        continue
                if (patch_vfrac >= 0.90).mean() < 0.90:
                    continue

                p_opt = opt[:, r0 : r0 + tile_size_hr, c0 : c0 + tile_size_hr].copy()
                p_hr = np.maximum(viirs[r0 : r0 + tile_size_hr, c0 : c0 + tile_size_hr], 0.0).copy()
                lr_h = tile_size_hr // degrade_factor
                p_lr = p_hr.reshape(lr_h, degrade_factor, lr_h, degrade_factor).mean(axis=(1, 3)).copy()
                p_val = (patch_vfrac >= 0.90).astype(np.float32).copy()
                self.samples.append((p_opt, p_lr, p_hr, p_val))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        p_opt, p_lr, p_hr, p_val = self.samples[idx]
        p_opt = p_opt.copy()
        p_lr = p_lr[None, ...].copy()
        p_hr = p_hr[None, ...].copy()
        p_val = p_val[None, ...].copy()

        if self.augment:
            k = int(np.random.randint(0, 4))
            if k > 0:
                p_opt = np.rot90(p_opt, k, axes=(1, 2)).copy()
                p_lr = np.rot90(p_lr, k, axes=(1, 2)).copy()
                p_hr = np.rot90(p_hr, k, axes=(1, 2)).copy()
                p_val = np.rot90(p_val, k, axes=(1, 2)).copy()
            if np.random.rand() < 0.5:
                p_opt = np.flip(p_opt, axis=2).copy()
                p_lr = np.flip(p_lr, axis=2).copy()
                p_hr = np.flip(p_hr, axis=2).copy()
                p_val = np.flip(p_val, axis=2).copy()

        return {
            "optical": torch.from_numpy(p_opt),
            "ntl_lr": torch.from_numpy(p_lr),
            "ntl_hr_gt": torch.from_numpy(p_hr),
            "valid": torch.from_numpy(p_val),
        }

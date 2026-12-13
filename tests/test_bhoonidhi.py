from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.bhoonidhi import (
    compute_mndwi,
    extract_isro_optical_bands,
    resolve_bhoonidhi_credentials,
    scale_isro_optical_sr,
)


def test_resolve_bhoonidhi_credentials_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BHOONIDHI_USER_ID", raising=False)
    monkeypatch.delenv("BHOONIDHI_PASSWORD", raising=False)

    # 1. Missing raises helpful ValueError
    with pytest.raises(ValueError, match="Bhoonidhi credentials required"):
        resolve_bhoonidhi_credentials(project_root=tmp_path)

    # 2. Loads from .env file
    (tmp_path / ".env").write_text("BHOONIDHI_USER_ID=isro_user\nBHOONIDHI_PASSWORD=secret123\n")
    uid, pwd = resolve_bhoonidhi_credentials(project_root=tmp_path)
    assert uid == "isro_user" and pwd == "secret123"

    # 3. Explicit CLI args override .env
    uid2, pwd2 = resolve_bhoonidhi_credentials(user_id="cli_user", password="cli_pwd", project_root=tmp_path)
    assert uid2 == "cli_user" and pwd2 == "cli_pwd"


def test_extract_isro_optical_bands_from_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "R2A_LISS3_Delhi.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("BAND2.tif", b"dummy_green")
        zf.writestr("BAND3.tif", b"dummy_red")
        zf.writestr("BAND4.tif", b"dummy_nir")
        zf.writestr("BAND5.tif", b"dummy_swir")

    bands = extract_isro_optical_bands(zip_path)
    assert set(bands.keys()) == {"green", "red", "nir", "swir"}
    assert bands["green"].endswith("BAND2.tif")
    assert bands["swir"].endswith("BAND5.tif")


def test_scale_isro_optical_sr_and_mndwi() -> None:
    # 10-bit LISS-3 L2 DN
    dn_10bit = np.array([0, 256, 512, 1023], dtype=np.uint16)
    sr = scale_isro_optical_sr(dn_10bit)
    assert sr.min() >= 0.0 and sr.max() <= 1.0
    assert np.isclose(sr[-1], 1.0, atol=1e-5)

    # 16-bit ISRO ResourceSat-2A LISS-3 BOA Surface Reflectance (scaled by 10000)
    dn_boa = np.array([0, 1500, 5000, 10000], dtype=np.uint16)
    sr_boa = scale_isro_optical_sr(dn_boa)
    assert np.isclose(sr_boa[1], 0.15, atol=1e-5)
    assert np.isclose(sr_boa[-1], 1.0, atol=1e-5)

    # MNDWI cleanly separates water (low SWIR) from dark asphalt (moderate SWIR)
    green = np.array([0.10, 0.09], dtype=np.float32)
    swir = np.array([0.02, 0.14], dtype=np.float32)  # [water, asphalt]
    mndwi = compute_mndwi(green, swir)
    assert mndwi[0] > 0.50   # water > 0
    assert mndwi[1] < -0.10  # dark asphalt < 0

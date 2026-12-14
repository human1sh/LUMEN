from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.bhoonidhi import load_dotenv_file

CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
DEFAULT_H5_DATASET = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/AllAngle_Composite_Snow_Free"


def resolve_earthdata_token(
    token: Optional[str] = None,
    project_root: Optional[Path] = None,
) -> str:
    """Resolve NASA Earthdata Bearer token from explicit arg, env var, or local .env."""
    dotenv = load_dotenv_file((project_root or Path.cwd()) / ".env")
    tok = token or os.environ.get("NASA_EARTHDATA_TOKEN") or dotenv.get("NASA_EARTHDATA_TOKEN")
    if not tok:
        raise ValueError(
            "NASA_EARTHDATA_TOKEN is required to download NASA Black Marble tiles.\n"
            "Generate a free token at https://urs.earthdata.nasa.gov and save NASA_EARTHDATA_TOKEN=... in .env."
        )
    return tok.strip()


def search_blackmarble_granules(
    lat: float,
    lon: float,
    *,
    product: str = "VNP46A4",
    start_date: str = "2018-01-01",
    end_date: str = "2026-12-31",
    page_size: int = 50,
) -> List[Dict[str, str]]:
    """
    Query NASA CMR for Black Marble Collection 002 granules (`VNP46A4` annual or `VNP46A3` monthly)
    covering a WGS84 (lat, lon) coordinate.
    """
    params = urllib.parse.urlencode(
        {
            "short_name": product,
            "point": f"{lon:.4f},{lat:.4f}",
            "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
            "page_size": page_size,
            "sort_key": "start_date",
        }
    )
    url = f"{CMR_GRANULES_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "LUMEN-EO/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8")).get("feed", {}).get("entry", [])

    granules: List[Dict[str, str]] = []
    for e in entries:
        hrefs = [
            lnk["href"]
            for lnk in e.get("links", [])
            if lnk.get("href", "").endswith(".h5") and lnk.get("href", "").startswith("https://")
        ]
        if not hrefs:
            continue
        start_str = e.get("time_start", "")[:10]
        granules.append(
            {
                "product": product,
                "date": start_str,
                "year": start_str[:4],
                "month": start_str[5:7],
                "title": e.get("title", ""),
                "url": hrefs[0],
            }
        )
    return granules


def download_h5_granule(
    url: str,
    out_h5_path: Path,
    token: str,
    *,
    timeout_s: int = 60,
    max_retries: int = 3,
) -> Path:
    """Download a NASA Black Marble HDF5 granule atomically with Bearer auth and retries."""
    if out_h5_path.exists() and out_h5_path.stat().st_size > 1_000_000:
        return out_h5_path

    out_h5_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_h5_path.with_suffix(".h5.part")
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        headers = {"Authorization": f"Bearer {token}", "User-Agent": "LUMEN-EO/1.0"}
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                with open(part_path, mode) as f:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        f.write(chunk)
            # Quick HDF5 integrity check
            with h5py.File(part_path, "r") as hf:
                assert DEFAULT_H5_DATASET in hf
            part_path.replace(out_h5_path)
            return out_h5_path
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(2 * attempt)
            else:
                part_path.unlink(missing_ok=True)
                raise RuntimeError(f"Failed downloading {url} after {max_retries} attempts: {last_err}") from last_err
    return out_h5_path


def extract_blackmarble_geotiff(
    h5_path: Path,
    out_tif_path: Path,
    *,
    bbox_wgs84: Optional[Tuple[float, float, float, float]] = None,
    dataset_path: str = DEFAULT_H5_DATASET,
    scale_to_lumen_dn: float = 10.0,
) -> Path:
    """
    Extract `AllAngle_Composite_Snow_Free` from a NASA Black Marble Collection 002 HDF5 tile
    into an EPSG:4326 GeoTIFF (optionally cropped to `bbox_wgs84` with 0.1 deg padding).

    Note: Collection 002 stores physical radiance in nW/(cm^2 sr) (float32).
    Multiplying by `scale_to_lumen_dn=10.0` aligns it identically with LUMEN's training
    radiometric scale (0.1 nW/(cm^2 sr) per unit, matching VNP46A4 uint16 mosaics).
    """
    with h5py.File(h5_path, "r") as hf:
        west = float(hf.attrs["WestBoundingCoord"])
        north = float(hf.attrs["NorthBoundingCoord"])
        ds = hf[dataset_path]
        arr = ds[:].astype(np.float32)
        fill_val = float(ds.attrs.get("_FillValue", [-999.9])[0])

    h, w = arr.shape
    step = 10.0 / float(w)  # exact 1/240 deg = 15 arc-sec per pixel
    valid = np.isfinite(arr) & (arr >= 0.0) & (np.abs(arr - fill_val) > 1e-3)
    arr_out = np.where(valid, arr * scale_to_lumen_dn, 0.0).astype(np.float32)

    if bbox_wgs84 is not None:
        pad = 0.15
        min_lon, min_lat, max_lon, max_lat = bbox_wgs84
        c0 = max(0, int(np.floor((min_lon - pad - west) / step)))
        c1 = min(w, int(np.ceil((max_lon + pad - west) / step)))
        r0 = max(0, int(np.floor((north - (max_lat + pad)) / step)))
        r1 = min(h, int(np.ceil((north - (min_lat - pad)) / step)))
        arr_out = arr_out[r0:r1, c0:c1]
        tf = from_origin(west + c0 * step, north - r0 * step, step, step)
    else:
        tf = from_origin(west, north, step, step)

    out_tif_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_tif_path,
        "w",
        driver="GTiff",
        height=arr_out.shape[0],
        width=arr_out.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=tf,
        compress="deflate",
        nodata=-9999.0,
    ) as dst:
        dst.write(arr_out, 1)
    return out_tif_path


def fetch_city_blackmarble_stack(
    bbox_wgs84: Tuple[float, float, float, float],
    out_dir: Path,
    *,
    years: Tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025),
    include_latest_monthly_2026: bool = True,
    token: Optional[str] = None,
    project_root: Optional[Path] = None,
    max_workers: int = 4,
    keep_raw_h5: bool = False,
) -> Dict[str, Any]:
    """
    Download a pure, single-source NASA Black Marble Collection 002 stack for a city AOI:
      - Annual `VNP46A4` composites for every requested year (2018-2025)
      - Optional latest `VNP46A3` monthly composite for 2026 (Phase-2 monthly monitoring anchor)
    Saves cropped EPSG:4326 GeoTIFFs to `out_dir`.
    """
    tok = resolve_earthdata_token(token=token, project_root=project_root)
    cx = 0.5 * (bbox_wgs84[0] + bbox_wgs84[2])
    cy = 0.5 * (bbox_wgs84[1] + bbox_wgs84[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    annual_granules = search_blackmarble_granules(
        cy, cx, product="VNP46A4", start_date=f"{min(years)}-01-01", end_date=f"{max(years)}-12-31"
    )
    by_year: Dict[int, Dict[str, str]] = {}
    for g in annual_granules:
        yr = int(g["year"])
        if yr in years:
            by_year[yr] = g

    jobs: List[Tuple[str, str, Path, Path]] = []
    for yr in sorted(by_year.keys()):
        g = by_year[yr]
        h5_p = out_dir / f"VNP46A4_{yr}.h5"
        tif_p = out_dir / f"VNP46A4_{yr}.tif"
        jobs.append((f"VNP46A4_{yr}", g["url"], h5_p, tif_p))

    latest_monthly_meta: Optional[Dict[str, str]] = None
    if include_latest_monthly_2026:
        monthly_granules = search_blackmarble_granules(
            cy, cx, product="VNP46A3", start_date="2026-01-01", end_date="2026-12-31"
        )
        if monthly_granules:
            latest_monthly_meta = monthly_granules[-1]
            ym = f"{latest_monthly_meta['year']}_{latest_monthly_meta['month']}"
            jobs.append(
                (
                    f"VNP46A3_{ym}",
                    latest_monthly_meta["url"],
                    out_dir / f"VNP46A3_{ym}.h5",
                    out_dir / f"VNP46A3_{ym}.tif",
                )
            )

    def _run_job(label: str, url: str, h5_p: Path, tif_p: Path) -> Tuple[str, str]:
        if tif_p.exists():
            return label, str(tif_p)
        print(f"  [BlackMarble] Fetching {label}...")
        download_h5_granule(url, h5_p, tok)
        extract_blackmarble_geotiff(h5_p, tif_p, bbox_wgs84=bbox_wgs84)
        if not keep_raw_h5 and h5_p.exists():
            h5_p.unlink(missing_ok=True)
        print(f"  [BlackMarble] Ready: {tif_p.name}")
        return label, str(tif_p)

    results: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_job, *j) for j in jobs]
        for fut in as_completed(futs):
            lbl, path_s = fut.result()
            results[lbl] = path_s

    return {
        "source": "NASA_BlackMarble_Collection_002",
        "annual_years": sorted(by_year.keys()),
        "latest_monthly": latest_monthly_meta["date"] if latest_monthly_meta else None,
        "geotiffs": dict(sorted(results.items())),
    }

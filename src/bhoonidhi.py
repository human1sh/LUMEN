from __future__ import annotations

import getpass
import json
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


BHOONIDHI_BASE_URL = "https://bhoonidhi-api.nrsc.gov.in"

ISRO_COLLECTIONS = {
    "liss3": "ResourceSat-2A_LISS3_BOA",
    "liss3_r2": "ResourceSat-2_LISS3_BOA",
    "liss4": "ResourceSat-2A_LISS4-MX70_L2",
    "liss4_r2": "ResourceSat-2_LISS4-MX70_L2",
    "eos04": "EOS-04_SAR-FRS1_L2A",
}


def load_dotenv_file(env_path: Path) -> Dict[str, str]:
    """Minimal zero-dependency .env parser for local BHOONIDHI_* credentials."""
    vals: Dict[str, str] = {}
    if not env_path.exists():
        return vals
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def resolve_bhoonidhi_credentials(
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
    project_root: Optional[Path] = None,
) -> Tuple[str, str]:
    """
    Resolve ISRO Bhoonidhi login credentials securely in priority order:
      1. Explicit CLI arguments (--bhoonidhi-user / --bhoonidhi-password)
      2. Environment variables (BHOONIDHI_USER_ID / BHOONIDHI_PASSWORD)
      3. Local .env file in project root (ignored by .gitignore)
      4. Interactive prompt via getpass (when --bhoonidhi-prompt is set)
    """
    dotenv = load_dotenv_file((project_root or Path.cwd()) / ".env")
    uid = user_id or os.environ.get("BHOONIDHI_USER_ID") or dotenv.get("BHOONIDHI_USER_ID")
    pwd = password or os.environ.get("BHOONIDHI_PASSWORD") or dotenv.get("BHOONIDHI_PASSWORD")

    if prompt or not uid:
        if prompt:
            uid = uid or input("ISRO Bhoonidhi User ID: ").strip()
            pwd = pwd or getpass.getpass("ISRO Bhoonidhi Password: ").strip()

    if not uid or not pwd:
        raise ValueError(
            "ISRO Bhoonidhi credentials required. Provide via:\n"
            "  1) --bhoonidhi-user <ID> --bhoonidhi-password <PWD>\n"
            "  2) --bhoonidhi-prompt (interactive hidden password input)\n"
            "  3) BHOONIDHI_USER_ID & BHOONIDHI_PASSWORD in environment or .env file\n"
            "  (Or pass local Bhoonidhi files via --liss3-zip / --b3 --b4 --b5.)"
        )
    return uid, pwd


class BhoonidhiClient:
    """Lightweight stdlib client for ISRO NRSC Bhoonidhi REST/STAC API."""

    def __init__(self, user_id: str, password: str, base_url: str = BHOONIDHI_BASE_URL) -> None:
        self.user_id = user_id
        self.password = password
        self.base_url = base_url.rstrip("/")
        self._token: Optional[str] = None

    def authenticate(self) -> str:
        """Authenticate against /auth/token and cache the session JWT token."""
        if self._token:
            return self._token
        url = f"{self.base_url}/auth/token"
        payload = json.dumps(
            {"userId": self.user_id, "password": self.password, "grant_type": "password"}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "LUMEN-ISRO-EO/0.1"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Bhoonidhi authentication failed (HTTP {e.code}): {body}") from e

        token = data.get("access_token") or data.get("accessToken") or data.get("token")
        if not token:
            raise RuntimeError(f"Bhoonidhi auth succeeded but no token returned: {list(data.keys())}")
        self._token = token
        return token

    def search_scenes(
        self,
        bbox: Tuple[float, float, float, float],
        sensor: str = "liss3",
        date_range: str = "2022-01-01T00:00:00Z/2026-12-31T23:59:59Z",
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Query Bhoonidhi STAC catalog (/data/search) for ISRO scenes covering WGS84 bbox."""
        token = self.authenticate()
        collection = ISRO_COLLECTIONS.get(sensor.lower(), sensor)
        payload = json.dumps(
            {
                "collections": [collection],
                "bbox": list(bbox),
                "limit": limit,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/data/search",
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "*/*",
                "User-Agent": "LUMEN-ISRO-EO/0.1",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        feats = data.get("features") or []
        for f in feats:
            f.setdefault("collection", collection)
        return feats

    @staticmethod
    def pick_clearest_scene(
        scenes: List[Dict[str, Any]],
        bbox: Tuple[float, float, float, float],
        max_check: int = 12,
    ) -> Dict[str, Any]:
        """
        Select the clearest ISRO scene covering `bbox` by screening quicklook thumbnails
        for bright white cloud cover (since Bhoonidhi STAC often omits eo:cloud_cover).
        """
        from PIL import Image
        import io

        best_scene = scenes[0]
        best_score = (1, 1.0)  # (not_full_cover, cloud_frac)

        for feat in scenes[:max_check]:
            fb = feat.get("bbox")
            full_cover = 0
            if fb and len(fb) == 4:
                minx, maxx = min(fb[0], fb[2]), max(fb[0], fb[2])
                miny, maxy = min(fb[1], fb[3]), max(fb[1], fb[3])
                full_cover = int(minx <= bbox[0] and maxx >= bbox[2] and miny <= bbox[1] and maxy >= bbox[3])

            cloud_frac = 0.5
            thumb_href = feat.get("assets", {}).get("thumbnail", {}).get("href")
            if thumb_href:
                try:
                    req = urllib.request.Request(thumb_href, headers={"User-Agent": "LUMEN-ISRO-EO/0.1"})
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        img = np.asarray(Image.open(io.BytesIO(resp.read())).convert("RGB"))
                    # Non-black valid swath pixels
                    valid_px = (img.max(axis=-1) > 15)
                    if valid_px.any():
                        bright_white = (img[..., 0] > 215) & (img[..., 1] > 215) & (img[..., 2] > 215)
                        cloud_frac = float((bright_white & valid_px).sum() / valid_px.sum())
                except Exception:
                    pass

            score = (1 - full_cover, cloud_frac)
            if score < best_score:
                best_score = score
                best_scene = feat
                if full_cover == 1 and cloud_frac < 0.03:
                    break

        return best_scene

    def download_product(
        self,
        product_id: str,
        out_zip_path: Path,
        collection: str = "ResourceSat-2A_LISS3_BOA",
        max_retries: int = 3,
    ) -> Path:
        """Download an ISRO product ZIP via GET /download?id=<id>&collection=<collection>
        with atomic .part staging, HTTP Range resume (if supported), and automatic retries.
        """
        import time
        import urllib.parse

        out_zip_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = out_zip_path.with_suffix(out_zip_path.suffix + ".part")
        qs = urllib.parse.urlencode({"id": product_id, "collection": collection})
        url = f"{self.base_url}/download?{qs}"

        last_err: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            token = self.authenticate()
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "*/*",
                "User-Agent": "LUMEN-ISRO-EO/0.1",
            }
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    with open(part_path, mode) as f:
                        while True:
                            chunk = resp.read(262144)
                            if not chunk:
                                break
                            f.write(chunk)
                # Verify ZIP integrity before promoting .part -> final .zip
                with zipfile.ZipFile(part_path, "r") as zf:
                    if not zf.namelist():
                        raise RuntimeError("Downloaded ZIP archive is empty.")
                part_path.replace(out_zip_path)
                return out_zip_path
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    print(f"  [Bhoonidhi retry {attempt}/{max_retries}] Download interrupted ({e}); retrying...")
                    time.sleep(2 * attempt)
                else:
                    if part_path.exists():
                        part_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Bhoonidhi download failed after {max_retries} attempts for {product_id}: {last_err}"
                    ) from last_err
        return out_zip_path


def extract_isro_optical_bands(zip_or_dir: Path, extract_dir: Optional[Path] = None) -> Dict[str, str]:
    """
    Locate Resourcesat-2/2A LISS-3 or LISS-4 GeoTIFF bands inside a Bhoonidhi ZIP or folder.
    ISRO LISS-3/LISS-4 band mapping:
      - BAND2 / B2 -> Green (maps to model Green channel)
      - BAND3 / B3 -> Red   (maps to model Red channel)
      - BAND4 / B4 -> NIR   (maps to model NIR channel)
      - BAND5 / B5 -> SWIR  (optional, LISS-3 only — enables MNDWI water-vs-asphalt index)
    """
    src = Path(zip_or_dir)
    if src.is_file() and src.suffix.lower() == ".zip":
        target = extract_dir or (src.parent / src.stem)
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            zf.extractall(target)
        search_root = target
    else:
        search_root = src

    tifs = list(search_root.rglob("*.tif")) + list(search_root.rglob("*.TIF"))
    found: Dict[str, str] = {}
    patterns = {
        "green": ("band2", "_b2.", "_b2_", "b2.tif"),
        "red": ("band3", "_b3.", "_b3_", "b3.tif"),
        "nir": ("band4", "_b4.", "_b4_", "b4.tif"),
        "swir": ("band5", "_b5.", "_b5_", "b5.tif"),
    }
    for tif in sorted(tifs):
        low = tif.name.lower()
        for role, keys in patterns.items():
            if role not in found and any(k in low for k in keys):
                found[role] = str(tif)

    missing = [r for r in ("green", "red", "nir") if r not in found]
    if missing:
        raise FileNotFoundError(
            f"Could not locate ISRO LISS-3/4 bands {missing} in {search_root}. "
            f"Found GeoTIFFs: {[p.name for p in tifs]}"
        )
    return found


def scale_isro_optical_sr(dn: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Normalize ISRO Resourcesat-2/2A LISS-3/LISS-4 DN to [0, 1] surface reflectance.
      - Reflectance float in [0, 1]: clipped directly
      - Standard 10-bit LISS-3/4 L2 (max <= 1024): DN / 1023.0
      - Standard ISRO BOA Surface Reflectance uint16 (max <= 10000): DN / 10000.0
      - Higher-range 16-bit products: robust 99.5th-percentile normalization
    """
    arr = dn.astype(np.float32)
    vals = arr[valid_mask] if (valid_mask is not None and valid_mask.any()) else arr[arr > 0]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    vmax = float(vals.max())
    if vmax <= 1.05:
        return np.clip(arr, 0.0, 1.0)
    if vmax <= 1024.0:
        return np.clip(arr / 1023.0, 0.0, 1.0)
    if vmax <= 10050.0:
        return np.clip(arr / 10000.0, 0.0, 1.0)
    p995 = max(float(np.percentile(vals, 99.5)), 1.0)
    return np.clip(arr / p995, 0.0, 1.0)


def compute_mndwi(green: np.ndarray, swir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Modified NDWI = (Green - SWIR) / (Green + SWIR) using ISRO LISS-3 Band 5 (SWIR)."""
    return np.clip((green - swir) / (green + swir + eps), -1.0, 1.0)

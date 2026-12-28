# SPDX-License-Identifier: AGPL-3.0-or-later
"""Readers, co-registration warpers, and multi-frequency SAR observable builders for NISAR-TESSERA.

Handles planet-scale multi-frequency SAR ingestion with verified physical constants:
- ESA Sentinel-1 C-SAR (inside TESSERA): 5.405 GHz (5.5466 cm wavelength)
- ISRO NRSC Bhoonidhi ``NISAR_S4_PR_VSSM`` & ``NISAR_SSAR_GCOV``: 3.200 GHz (9.3685 cm wavelength)
- NASA Earthdata / ASF DAAC ``NISAR_L3_PR_SME2`` (200 m EASE-Grid 2.0 ``EPSG:6933``):
  - Top-level ``science/LSAR/SME2/grids/soilMoisture`` and 4-bit ``retrievalQualityFlag``
    (``bit 0 == 0`` recommended; ``bit 1 = PMI``; ``bit 2 = TSR``; ``bit 3 = DSG``)
- NASA ``NISAR_L2_PR_GCOV`` (dual-pol ``HHHH``, ``HVHV`` geocoded backscatter covariance
  in bandwidth modes ``4005`` [40 MHz frequencyA + 5 MHz frequencyB, nominal 10 m] and
  ``2005`` [20 MHz frequencyA + 5 MHz frequencyB, nominal 20 m], streamed via bounded
  HTTP byte-range slicing).
"""

from __future__ import annotations

import concurrent.futures
import io
import math
import os
import re
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import Affine, from_bounds, from_origin
from rasterio.warp import Resampling, reproject
from requests.adapters import HTTPAdapter
from scipy.ndimage import uniform_filter

from .constants import (
    NISAR_LSAR_FREQA_WAVELENGTH_CM,
    NISAR_SSAR_WAVELENGTH_CM,
)
from .cost_ledger import register_redirect_provider

CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
KIUL_BASIN_BBOX_WGS84: tuple[float, float, float, float] = (85.85, 24.35, 86.35, 24.95)
TISRI_MOSAIC_BBOX_WGS84: tuple[float, float, float, float] = (85.90, 24.50, 86.10, 24.70)
DEFAULT_PASS_DOY_WAVELENGTH: tuple[tuple[float, float], ...] = (
    (231.0, NISAR_LSAR_FREQA_WAVELENGTH_CM),
    (279.0, NISAR_LSAR_FREQA_WAVELENGTH_CM),
    (351.0, NISAR_LSAR_FREQA_WAVELENGTH_CM),
)


@dataclass(frozen=True)
class NisarObservationPass:
    """Metadata and warped arrays for a single NISAR orbital pass."""

    pass_id: str
    date_iso: str
    doy: float
    band: str
    wavelength_cm: float
    native_resolution_m: float
    moisture_m3m3: np.ndarray
    uncertainty_m3m3: np.ndarray
    sigma0_co_linear: np.ndarray | None = None
    sigma0_cross_linear: np.ndarray | None = None
    local_incidence_deg: np.ndarray | None = None
    nesz_snr_db: np.ndarray | None = None
    aux_biophysical: np.ndarray | None = None


@dataclass
class NisarPhysicalFeatures:
    """Packed model-ready tensors and interpretable physical radar observables."""

    nisar_seq: np.ndarray  # (N, T, 8) float32
    doy_wavelength: np.ndarray  # (N, T, 2) float32
    sar_phys: np.ndarray  # (N, 18) float32
    retention_coarse_ratio: np.ndarray  # (N,) float32
    dtheta_dt_ssar_per_day: np.ndarray  # (N,) float32
    dtheta_dt_lsar_per_day: np.ndarray  # (N,) float32
    vertical_gradient_aug_m3m3: np.ndarray  # (N,) float32
    vertical_gradient_oct_m3m3: np.ndarray  # (N,) float32
    rvi_lband: np.ndarray  # (N,) float32
    sec_incidence: np.ndarray  # (N,) float32


def prepare_bilinear_footprint_grid(
    src_crs: str | CRS,
    src_transform: Affine,
    src_shape: tuple[int, int],
    dst_crs: str | CRS,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Precompute exact source coordinate arrays for strict 4-neighbor bilinear validity checks."""
    dst_h, dst_w = dst_shape
    src_h, src_w = src_shape
    rows_g, cols_g = np.meshgrid(
        np.arange(dst_h, dtype=np.float64) + 0.5,
        np.arange(dst_w, dtype=np.float64) + 0.5,
        indexing="ij",
    )
    dx_g = dst_transform.a * cols_g + dst_transform.b * rows_g + dst_transform.c
    dy_g = dst_transform.d * cols_g + dst_transform.e * rows_g + dst_transform.f
    if CRS.from_user_input(dst_crs) == CRS.from_user_input(src_crs):
        sx_g, sy_g = dx_g, dy_g
    else:
        tr = Transformer.from_crs(dst_crs, src_crs, always_xy=True)
        sx_g, sy_g = tr.transform(dx_g, dy_g)
    inv_src = ~src_transform
    scol_f = inv_src.a * sx_g + inv_src.b * sy_g + inv_src.c
    srow_f = inv_src.d * sx_g + inv_src.e * sy_g + inv_src.f

    # Center-based fractional source coordinates (pixel (i, j) center is at (i+0.5, j+0.5)).
    # Snap float64 roundoff at exact grid lines so aligned centers check only their 1x1 cell
    # rather than inflating into a 3x3 neighborhood with zero-weight diagonals.
    u = scol_f - 0.5
    v = srow_f - 0.5
    u_s = np.where(np.abs(u - np.rint(u)) <= 1e-12, np.rint(u), u)
    v_s = np.where(np.abs(v - np.rint(v)) <= 1e-12, np.rint(v), v)
    c_lo = np.floor(u_s).astype(np.int32)
    c_hi = np.ceil(u_s).astype(np.int32)
    r_lo = np.floor(v_s).astype(np.int32)
    r_hi = np.ceil(v_s).astype(np.int32)
    in_4n = (r_lo >= 0) & (r_hi < src_h) & (c_lo >= 0) & (c_hi < src_w)

    return {
        "scol_f": scol_f,
        "srow_f": srow_f,
        "r_lo": np.clip(r_lo, 0, max(0, src_h - 1)),
        "r_hi": np.clip(r_hi, 0, max(0, src_h - 1)),
        "c_lo": np.clip(c_lo, 0, max(0, src_w - 1)),
        "c_hi": np.clip(c_hi, 0, max(0, src_w - 1)),
        "in_4n": in_4n,
        "src_h": np.array(src_h, dtype=np.int32),
        "src_w": np.array(src_w, dtype=np.int32),
    }


def exact_four_neighbor_valid_mask(
    valid_src: np.ndarray,
    src_crs: str | CRS,
    src_transform: Affine,
    dst_crs: str | CRS,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    footprint: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Return True ONLY where every source neighbor with positive bilinear weight is valid.

    Intersects the exact analytical <= 2x2 bilinear footprint ([floor(u), ceil(u)] x [floor(v), ceil(v)])
    with a direct GDAL Resampling.bilinear zero-invalid-weight check over a 1-pixel invalid-ring padded
    source mask, guaranteeing aligned centers ignore zero-weight diagonals while any positive-weight
    invalid corner (even under cross-CRS coordinate rounding) is strictly rejected.
    """
    vsrc = np.asarray(valid_src, dtype=bool)
    fp = (
        footprint
        if footprint is not None
        else prepare_bilinear_footprint_grid(src_crs, src_transform, vsrc.shape, dst_crs, dst_transform, dst_shape)
    )
    r_lo, r_hi = fp["r_lo"], fp["r_hi"]
    c_lo, c_hi = fp["c_lo"], fp["c_hi"]
    analytic_ok = (
        fp["in_4n"]
        & vsrc[r_lo, c_lo]
        & vsrc[r_lo, c_hi]
        & vsrc[r_hi, c_lo]
        & vsrc[r_hi, c_hi]
    )

    src_h, src_w = vsrc.shape
    inv_pad = np.ones((src_h + 2, src_w + 2), dtype=np.float32)
    inv_pad[1:-1, 1:-1] = (~vsrc).astype(np.float32)
    pad_tr = src_transform @ Affine.translation(-1.0, -1.0)
    dst_inv = np.ones(dst_shape, dtype=np.float32)
    reproject(
        source=inv_pad,
        destination=dst_inv,
        src_transform=pad_tr,
        src_crs=src_crs,
        src_nodata=None,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=1.0,
        resampling=Resampling.bilinear,
    )
    return analytic_ok & (dst_inv == 0.0)


def warp_array_to_grid(
    src_arr: np.ndarray,
    src_crs: str | CRS,
    src_transform: Affine,
    dst_crs: str | CRS,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float = np.nan,
) -> np.ndarray:
    """Reproject a 2-D float32 array onto an exact target CRS, transform, and ``(H, W)`` shape."""
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=np.ascontiguousarray(src_arr, dtype=np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


def valid_masked_spatial_anomaly_2d(
    db_2d: np.ndarray,
    valid_2d: np.ndarray,
    kernel_px: int = 21,
    scale_db: float = 5.0,
) -> np.ndarray:
    """Compute local spatial backscatter contrast strictly over valid (non-imputed) neighbors.

    Uses normalized valid-only convolution with ``mode='constant', cval=0.0`` so no filled or
    nearest-neighbor imputed values ever bleed into observed pixels.
    """
    arr = np.asarray(db_2d, dtype=np.float32)
    mask = np.asarray(valid_2d, dtype=bool) & np.isfinite(arr)
    safe_arr = np.where(mask, arr, 0.0).astype(np.float32)
    num = uniform_filter(safe_arr, size=kernel_px, mode="constant", cval=0.0)
    den = uniform_filter(mask.astype(np.float32), size=kernel_px, mode="constant", cval=0.0)
    local_mean = np.where(den > 0.25, num / np.maximum(den, 1e-6), safe_arr)
    anom = np.clip((safe_arr - local_mean) / float(scale_db), -2.0, 2.0)
    return np.where(mask, anom, 0.0).astype(np.float32)


def find_sme2_path(nisar_cache: Path, date_tag: str) -> Path:
    """Locate a local NASA ``NISAR_L3_PR_SME2`` HDF5 file matching ``date_tag`` (e.g. ``dec17``)."""
    matches = sorted(nisar_cache.glob(f"nisar_l3_sme2_{date_tag}_*.h5"))
    if not matches:
        raise FileNotFoundError(f"Missing SME2 HDF5 for {date_tag} in {nisar_cache}")
    return matches[0]


def preload_sme2_hdf5(h5_path: Path) -> dict[str, Any]:
    """Preload native 200 m NASA ``NISAR_L3_PR_SME2`` HDF5 grids strictly without gap-filling."""
    with h5py.File(Path(h5_path), "r") as h5:
        grids = h5["science/LSAR/SME2/grids"]
        x = grids["xCoordinates"][:].astype(np.float64)
        y = grids["yCoordinates"][:].astype(np.float64)
        epsg = int(grids["projection"][()])
        dx, dy = abs(float(x[1] - x[0])), abs(float(y[1] - y[0]))
        tr = from_origin(float(x[0]) - 0.5 * dx, float(y[0]) + 0.5 * dy, dx, dy)
        crs = f"EPSG:{epsg}"

        sm_raw = grids["soilMoisture"][:].astype(np.float32)
        rqf = grids["retrievalQualityFlag"][:].astype(np.int32)
        unc = grids["soilMoistureUncertainty"][:].astype(np.float32)

        fa = grids["radarData/frequencyA"]
        hh = fa["sigma0HH"][:].astype(np.float32)
        hv = fa["sigma0HV"][:].astype(np.float32)
        nesz_hh = fa["noiseEquivalentBackscatterHH"][:].astype(np.float32)
        hh_b = grids["radarData/frequencyB/sigma0HH"][:].astype(np.float32)
        lia = grids["ancillaryData/localIncidenceAngle"][:].astype(np.float32)

    clear_rec = (rqf >= 0) & ((rqf & 1) == 0)
    sm_rqf0 = np.where(
        clear_rec & np.isfinite(sm_raw) & (sm_raw > 0.002) & (sm_raw < 0.90), sm_raw, np.nan
    ).astype(np.float32)

    return {
        "path": str(h5_path),
        "crs": crs,
        "tr": tr,
        "shape_hw": (int(sm_raw.shape[0]), int(sm_raw.shape[1])),
        "rqf": rqf,
        "sm_rqf0": sm_rqf0,
        "unc": np.where(np.isfinite(unc) & (unc > 0.001) & (unc < 0.50), unc, np.nan).astype(np.float32),
        "hh": np.where(np.isfinite(hh) & (hh > 1e-5) & (hh < 10.0), hh, np.nan).astype(np.float32),
        "hv": np.where(np.isfinite(hv) & (hv > 1e-5) & (hv < 10.0), hv, np.nan).astype(np.float32),
        "hh_b": np.where(np.isfinite(hh_b) & (hh_b > 1e-5) & (hh_b < 10.0), hh_b, np.nan).astype(np.float32),
        # noiseEquivalentBackscatterHH is stored in decibels (units=b'decibel', ~-47 to -22 dB)
        "nesz_hh_db": np.where(np.isfinite(nesz_hh) & (nesz_hh > -65.0) & (nesz_hh < -5.0), nesz_hh, np.nan).astype(
            np.float32
        ),
        "lia": np.where(np.isfinite(lia) & (lia > 5.0) & (lia < 88.0), lia, np.nan).astype(np.float32),
    }


def warp_preloaded_sme2_strict(
    pre: dict[str, Any],
    dst_crs: Any,
    dst_tr: Affine,
    dst_shape: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Warp preloaded NASA SME2 arrays strictly without nearest-neighbor filling or hole smoothing.

    Every continuous warped field is marked valid ONLY where ALL enclosing bilinear source
    neighbors are strictly finite/in-range (exact inverse-affine 4-neighbor footprint check with
    float32 boundary guard, zero positive-weight invalid neighbor tolerance). Soil moisture
    targets are additionally restricted to ``(retrievalQualityFlag & 1) == 0`` (NASA 4-bit
    recommended quality mask).
    """
    src_h, src_w = pre["shape_hw"]
    fp = prepare_bilinear_footprint_grid(pre["crs"], pre["tr"], (src_h, src_w), dst_crs, dst_tr, dst_shape)

    def _w_strict(arr: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        valid_src = np.isfinite(arr) & (arr > lo) & (arr < hi)
        clean_src = np.where(valid_src, arr, np.nan).astype(np.float32)
        out = warp_array_to_grid(clean_src, pre["crs"], pre["tr"], dst_crs, dst_tr, dst_shape, Resampling.bilinear)
        valid_4n = exact_four_neighbor_valid_mask(
            valid_src, pre["crs"], pre["tr"], dst_crs, dst_tr, dst_shape, footprint=fp
        )
        strict_mask = np.isfinite(out) & (out > lo) & (out < hi) & valid_4n
        return np.where(strict_mask, out, np.nan).astype(np.float32), strict_mask

    sm_interp, sm_rqf0_bilin_ok = _w_strict(pre["sm_rqf0"], 0.002, 0.90)
    unc, unc_ok = _w_strict(pre["unc"], 0.001, 0.50)
    hh, hh_ok = _w_strict(pre["hh"], 1e-5, 10.0)
    hv, hv_ok = _w_strict(pre["hv"], 1e-5, 10.0)
    hh_b, hhb_ok = _w_strict(pre["hh_b"], 1e-5, 10.0)
    nesz_hh_db, nesz_ok = _w_strict(pre["nesz_hh_db"], -65.0, -5.0)
    lia, lia_ok = _w_strict(pre["lia"], 5.0, 88.0)

    # Exact native 200 m HDF5 cell lookup & exact PMI retrievalQualityFlag on destination grid
    scol_f = fp["scol_f"]
    srow_f = fp["srow_f"]
    srow_i = np.floor(srow_f).astype(np.int32)
    scol_i = np.floor(scol_f).astype(np.int32)
    in_src = (srow_i >= 0) & (srow_i < src_h) & (scol_i >= 0) & (scol_i < src_w)

    rqf_10m = np.full(dst_shape, -9999, dtype=np.int32)
    rqf_10m[in_src] = pre["rqf"][srow_i[in_src], scol_i[in_src]]
    bit3_mask = (rqf_10m >= 0) & ((rqf_10m & 8) != 0)

    native_sm = np.full(dst_shape, np.nan, dtype=np.float32)
    native_sm[in_src] = pre["sm_rqf0"][srow_i[in_src], scol_i[in_src]]
    strict_clear_rqf0 = (
        sm_rqf0_bilin_ok
        & in_src
        & (rqf_10m >= 0)
        & ((rqf_10m & 1) == 0)
        & np.isfinite(native_sm)
        & (native_sm > 0.002)
        & (native_sm < 0.90)
    )
    cell_id = np.where(strict_clear_rqf0, srow_i * src_w + scol_i, -1).astype(np.int32)
    native_sm_clean = np.where(strict_clear_rqf0, native_sm, np.nan).astype(np.float32)
    target_10m_interp = np.where(strict_clear_rqf0, sm_interp, np.nan).astype(np.float32)
    target_10m_unc = np.where(strict_clear_rqf0 & unc_ok, unc, np.nan).astype(np.float32)

    snr_ok = hh_ok & nesz_ok
    snr_db = np.where(
        snr_ok,
        np.clip(10.0 * np.log10(np.clip(hh, 1e-5, 10.0)) - nesz_hh_db, -5.0, 55.0),
        np.nan,
    ).astype(np.float32)

    split_ok = hh_ok & hhb_ok
    split_delta_db = np.where(
        split_ok,
        np.clip(10.0 * np.log10(np.clip(hh, 1e-5, 10.0) / np.clip(hh_b, 1e-5, 10.0)), -8.0, 8.0),
        np.nan,
    ).astype(np.float32)

    return {
        "sigma0_hh_linear": hh,
        "sigma0_hv_linear": hv,
        "nesz_snr_db": snr_db,
        "split_spectrum_delta_db": split_delta_db,
        "local_incidence_deg": lia,
        "hh_valid_mask": hh_ok,
        "hv_valid_mask": hv_ok,
        "lia_valid_mask": lia_ok,
        "nesz_valid_mask": snr_ok,
        "hhb_valid_mask": split_ok,
        "strict_clear_rqf0_10m": strict_clear_rqf0,
        "rqf_10m_nearest": rqf_10m,
        "bit3_flagged_10m": bit3_mask,
        "sme2_cell_id": cell_id,
        "sme2_native_200m_sm": native_sm_clean,
        "target_10m_interp_sm": target_10m_interp,
        "target_10m_unc": target_10m_unc,
    }


def preload_gcov_geotiff(gcov_path: Path) -> dict[str, Any]:
    """Preload dual-pol ``NISAR_L2_PR_GCOV`` GeoTIFF strictly without nearest-neighbor filling."""
    with rasterio.open(Path(gcov_path)) as ds:
        hh = ds.read(1).astype(np.float32)
        hv = ds.read(2).astype(np.float32)
        crs, tr = ds.crs, ds.transform
        posting_m = round(abs(float(tr.a)), 3)
    return {
        "path": str(gcov_path),
        "crs": crs,
        "tr": tr,
        "source_posting_m": posting_m,
        "hh": np.where(np.isfinite(hh) & (hh > 1e-6) & (hh < 20.0), hh, np.nan).astype(np.float32),
        "hv": np.where(np.isfinite(hv) & (hv > 1e-6) & (hv < 20.0), hv, np.nan).astype(np.float32),
    }


def warp_preloaded_gcov_strict(
    pre: dict[str, Any],
    dst_crs: Any,
    dst_tr: Affine,
    dst_shape: tuple[int, int],
) -> dict[str, Any]:
    """Warp dual-pol ``NISAR_L2_PR_GCOV`` onto target grid strictly without gap-filling (exact 4-neighbor check)."""
    valid_src = np.isfinite(pre["hh"]) & (pre["hh"] > 1e-6) & np.isfinite(pre["hv"]) & (pre["hv"] > 1e-6)
    whh = warp_array_to_grid(pre["hh"], pre["crs"], pre["tr"], dst_crs, dst_tr, dst_shape, Resampling.bilinear)
    whv = warp_array_to_grid(pre["hv"], pre["crs"], pre["tr"], dst_crs, dst_tr, dst_shape, Resampling.bilinear)
    valid_4n = exact_four_neighbor_valid_mask(valid_src, pre["crs"], pre["tr"], dst_crs, dst_tr, dst_shape)
    vm = np.isfinite(whh) & (whh > 1e-6) & np.isfinite(whv) & (whv > 1e-6) & valid_4n
    return {
        "hhhh_linear": np.where(vm, whh, np.nan).astype(np.float32),
        "hvhv_linear": np.where(vm, whv, np.nan).astype(np.float32),
        "valid_mask": vm,
        "source_posting_m": float(pre.get("source_posting_m", 20.0)),
    }


class _EarthdataRedirectSession(requests.Session):
    """Requests session preserving NASA Earthdata URS Basic Auth across OAuth redirects."""

    def __init__(self, username: str, password: str) -> None:
        super().__init__()
        self.auth = (username, password)

    def rebuild_auth(self, prepared_request: Any, response: Any) -> None:
        headers = prepared_request.headers
        url = prepared_request.url
        if "Authorization" in headers:
            if not any(h in url for h in ("urs.earthdata.nasa.gov", "asf.alaska.edu", "earthdatacloud.nasa.gov")):
                del headers["Authorization"]
        elif "urs.earthdata.nasa.gov" in url:
            prepared_request.prepare_auth(self.auth)


def slice_remote_nisar_l2_gcov(
    granule_id: str,
    out_tif_path: str | Path,
    nasa_user: str,
    nasa_pass: str,
    bbox_wgs84: tuple[float, float, float, float],
    downsample: int = 1,
    max_workers: int = 16,
    timeout_sec: float = 90.0,
) -> Path:
    """Slice exact ``bbox_wgs84`` from remote ``NISAR_L2_PR_GCOV`` HDF5 via parallel HTTP byte-range chunk reads."""
    import concurrent.futures
    import time
    import zlib
    import fsspec

    if downsample < 1:
        raise ValueError("downsample must be >= 1")

    t0 = time.monotonic()
    url = f"https://nisar.asf.earthdatacloud.nasa.gov/NISAR/NISAR_L2_GCOV_V1/{granule_id}/{granule_id}.h5"
    sess = _EarthdataRedirectSession(nasa_user, nasa_pass)
    probe = sess.get(url, headers={"Range": "bytes=0-1023"}, allow_redirects=True, timeout=min(20.0, timeout_sec))
    if probe.status_code not in (200, 206):
        raise RuntimeError(f"Earthdata range probe returned HTTP {probe.status_code}")

    cookie_hdr = "; ".join(f"{k}={v}" for k, v in sess.cookies.get_dict().items())
    target_url = probe.url
    register_redirect_provider(url, target_url)
    hdrs = (
        {}
        if ("Signature=" in target_url or "X-Amz-Signature=" in target_url)
        else ({"Cookie": cookie_hdr} if cookie_hdr else {})
    )
    fs = fsspec.filesystem("https", client_kwargs={"headers": hdrs}, block_size=1024 * 1024)
    out_p = Path(out_tif_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    with fs.open(target_url, "rb") as rfp:
        with h5py.File(rfp, "r") as h5:
            g = h5["science/LSAR/GCOV/grids/frequencyA"]
            x = g["xCoordinates"][:]
            y = g["yCoordinates"][:]
            epsg = int(g["projection"][()])
            dx = float(x[1] - x[0])
            dy = float(y[1] - y[0])
            ds_hh = g["HHHH"]
            ds_hv = g["HVHV"]
            ch_r, ch_c = ds_hh.chunks
            use_shuffle = bool(ds_hh.shuffle)
            comp = ds_hh.compression

            lon_min, lat_min, lon_max, lat_max = bbox_wgs84
            tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
            xs_c, ys_c = tr.transform(
                [lon_min - 0.01, lon_max + 0.01, lon_min - 0.01, lon_max + 0.01],
                [lat_min - 0.01, lat_min - 0.01, lat_max + 0.01, lat_max + 0.01],
            )
            cols = np.where((x >= min(xs_c)) & (x <= max(xs_c)))[0]
            rows = np.where((y >= min(ys_c)) & (y <= max(ys_c)))[0]
            c0, c1 = int(cols[0]), int(cols[-1]) + 1
            r0, r1 = int(rows[0]), int(rows[-1]) + 1

            cr0, cr1 = (r0 // ch_r) * ch_r, ((r1 + ch_r - 1) // ch_r) * ch_r
            cc0, cc1 = (c0 // ch_c) * ch_c, ((c1 + ch_c - 1) // ch_c) * ch_c

            tasks: list[tuple[int, int, int, int, int, int]] = []
            for pol_idx, dset in enumerate((ds_hh, ds_hv)):
                for rr in range(cr0, cr1, ch_r):
                    for cc in range(cc0, cc1, ch_c):
                        info = dset.id.get_chunk_info_by_coord((rr, cc))
                        if info.byte_offset is not None and info.size > 0 and info.byte_offset < 10**15:
                            tasks.append(
                                (pol_idx, rr, cc, int(info.byte_offset), int(info.size), int(info.filter_mask))
                            )

    if time.monotonic() - t0 > timeout_sec:
        raise TimeoutError("Exceeded bounded timeout during HDF5 chunk index discovery")

    out_h = (cr1 - cr0) // downsample
    out_w = (cc1 - cc0) // downsample
    out_arr = np.full((2, out_h, out_w), np.nan, dtype=np.float32)

    def _fetch_chunk(item: tuple[int, int, int, int, int, int]) -> tuple[int, int, int, np.ndarray]:
        pol_idx, rr, cc, off, sz, fmask = item
        resp = requests.get(target_url, headers={**hdrs, "Range": f"bytes={off}-{off + sz - 1}"}, timeout=25)
        resp.raise_for_status()
        buf = resp.content
        if comp == "gzip" and fmask == 0:
            buf = zlib.decompress(buf)
        if use_shuffle and fmask == 0:
            u8 = np.frombuffer(buf, dtype=np.uint8).reshape(4, -1).T.copy()
            block = u8.view(np.float32).reshape(ch_r, ch_c)
        else:
            block = np.frombuffer(buf, dtype=np.float32).reshape(ch_r, ch_c)
        return pol_idx, rr, cc, block

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for pol_idx, rr, cc, block in pool.map(_fetch_chunk, tasks):
            r_rel, c_rel = rr - cr0, cc - cc0
            h_eff = min(ch_r, cr1 - rr)
            w_eff = min(ch_c, cc1 - cc)
            sub = block[:h_eff, :w_eff]
            if downsample == 1:
                out_arr[pol_idx, r_rel : r_rel + h_eff, c_rel : c_rel + w_eff] = sub
            else:
                hd = h_eff // downsample
                wd = w_eff // downsample
                if hd > 0 and wd > 0:
                    trimmed = sub[: hd * downsample, : wd * downsample]
                    pooled = trimmed.reshape(hd, downsample, wd, downsample).mean(axis=(1, 3))
                    out_arr[
                        pol_idx,
                        r_rel // downsample : r_rel // downsample + hd,
                        c_rel // downsample : c_rel // downsample + wd,
                    ] = pooled

    transform = from_origin(
        float(x[cc0]) - abs(dx) * 0.5,
        float(y[cr0]) + abs(dy) * 0.5,
        abs(dx) * downsample,
        abs(dy) * downsample,
    )
    with rasterio.open(
        out_p,
        "w",
        driver="GTiff",
        height=out_arr.shape[1],
        width=out_arr.shape[2],
        count=2,
        dtype="float32",
        crs=f"EPSG:{epsg}",
        transform=transform,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(out_arr[0], 1)
        dst.set_band_description(1, "HHHH_gamma0_linear")
        dst.write(out_arr[1], 2)
        dst.set_band_description(2, "HVHV_gamma0_linear")
    return out_p


def dequantize_tessera_tile(
    npy_path: str | Path,
    scales_path: str | Path,
    tiff_path: str | Path,
    l2_norm: bool = True,
) -> tuple[np.ndarray, CRS, Affine, np.ndarray]:
    """Load and dequantize a 10 m TESSERA ``0.1 deg x 0.1 deg`` tile into float32 ``(H, W, D)``."""
    q = np.load(Path(npy_path), mmap_mode="r")
    s = np.load(Path(scales_path), mmap_mode="r")
    with rasterio.open(Path(tiff_path)) as ds:
        crs = ds.crs
        transform = ds.transform

    scales_f = np.asarray(s, dtype=np.float32)
    valid = np.isfinite(scales_f) & (scales_f > 0.0)
    emb = np.asarray(q, dtype=np.float32) * scales_f[..., None]
    if l2_norm:
        norms = np.linalg.norm(emb, axis=-1, keepdims=True)
        valid = valid & (norms[..., 0] > 1e-6)
        emb = emb / np.maximum(norms, 1e-6)
    return emb.astype(np.float32, copy=False), crs, transform, valid


def quantize_embeddings_int8(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 ``(..., D)`` embeddings to ``(int8, float16_scale)`` matching TESSERA convention."""
    emb = np.asarray(embeddings, dtype=np.float32)
    max_abs = np.max(np.abs(emb), axis=-1)
    scale = np.maximum(max_abs / 127.0, 1e-7)
    q = np.clip(np.rint(emb / scale[..., None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float16)


def build_wgs84_target_grid(
    bbox_wgs84: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[CRS, Affine, tuple[int, int]]:
    """Create a ``(CRS('EPSG:4326'), Affine, (height, width))`` target raster specification."""
    west, south, east, north = bbox_wgs84
    return CRS.from_epsg(4326), from_bounds(west, south, east, north, width, height), (height, width)


def load_earthdata_credentials(repo_root: str | Path | None = None) -> tuple[str, str]:
    """Load NASA Earthdata credentials from environment or local gitignored ``.env`` without logging values."""
    user = os.environ.get("NASA_USER", "").strip()
    pw = os.environ.get("NASA_PASS", "").strip()
    if user and pw:
        return user, pw
    candidates = []
    if repo_root is not None:
        candidates.append(Path(repo_root) / ".env")
    candidates.append(Path.cwd() / ".env")
    for env_p in candidates:
        if not env_p.is_file():
            continue
        for raw in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            if "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == "NASA_USER" and not user:
                user = v
            elif k == "NASA_PASS" and not pw:
                pw = v
        if user and pw:
            return user, pw
    raise RuntimeError("Missing NASA_USER / NASA_PASS credentials in environment or local .env file.")


def build_utm_10m_tile_grid(
    lon_center: float,
    lat_center: float,
    half_deg: float = 0.05,
    pixel_m: float = 10.0,
) -> tuple[CRS, Affine, tuple[int, int], tuple[float, float, float, float]]:
    """Construct a canonical snapped 10 m UTM grid covering ``[lon-half_deg, lon+half_deg] x [lat-half_deg, lat+half_deg]``."""
    bbox = (
        round(lon_center - half_deg, 5),
        round(lat_center - half_deg, 5),
        round(lon_center + half_deg, 5),
        round(lat_center + half_deg, 5),
    )
    zone = int(math.floor((lon_center + 180.0) / 6.0)) + 1
    epsg = (32600 if lat_center >= 0.0 else 32700) + zone
    crs = CRS.from_epsg(epsg)
    tr_to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = tr_to_utm.transform(
        [bbox[0], bbox[2], bbox[0], bbox[2]],
        [bbox[1], bbox[1], bbox[3], bbox[3]],
    )
    x0 = math.floor(min(xs) / pixel_m) * pixel_m
    x1 = math.ceil(max(xs) / pixel_m) * pixel_m
    y0 = math.floor(min(ys) / pixel_m) * pixel_m
    y1 = math.ceil(max(ys) / pixel_m) * pixel_m
    w = max(16, int(round((x1 - x0) / pixel_m)))
    h = max(16, int(round((y1 - y0) / pixel_m)))
    return crs, from_origin(x0, y1, pixel_m, pixel_m), (h, w), bbox


def redact_url_secrets(text: str) -> str:
    """Strip query strings (absolute, slash-prefixed, or path-relative URLs) and OAuth/signed params from logs."""
    s = re.sub(
        r"https?://[^\s'\"<>]+",
        lambda m: m.group(0).split("?", 1)[0] + ("?<redacted>" if "?" in m.group(0) else ""),
        str(text),
    )
    s = re.sub(
        r"[A-Za-z0-9._~:/%\[\]+@!$,;=-]+\?[^\s'\"<>]+",
        lambda m: m.group(0).split("?", 1)[0] + "?<redacted>",
        s,
    )
    s = re.sub(
        r"(?<![A-Za-z0-9_])(access_token|refresh_token|id_token|token|api_key|apikey|client_secret|code_verifier|code_challenge|password|passwd|secret|sig|signature|policy|key-pair-id|x-amz-signature|x-amz-credential|x-amz-security-token|x-amz-signedheaders|x-goog-signature|x-goog-credential|response_type|redirect_uri|client_id|state|code|a-userid|authorization|bearer)=[^\s'\"&<>]+",
        r"\1=<redacted>",
        s,
        flags=re.IGNORECASE,
    )
    return s


def parse_nisar_orbit_dir(granule_id: str) -> str:
    """Extract ascending ('A') or descending ('D') orbit direction from a NASA NISAR granule ID."""
    parts = str(granule_id).split("_")
    if len(parts) > 6 and parts[6] in ("A", "D"):
        return parts[6]
    if len(parts) > 5 and parts[5] in ("A", "D"):
        return parts[5]
    return "A"


def parse_nisar_cycle_track_dir_frame(granule_id: str) -> tuple[str, str, str, str] | None:
    """Parse exact ``(cycle, track, orbit_dir, frame)`` granule identity from a NASA NISAR ID."""
    parts = str(granule_id).split("_")
    if (
        len(parts) >= 8
        and parts[0] == "NISAR"
        and len(parts[4]) == 3
        and parts[4].isdigit()
        and len(parts[5]) == 3
        and parts[5].isdigit()
        and parts[6] in ("A", "D")
        and len(parts[7]) == 3
        and parts[7].isdigit()
    ):
        return (parts[4], parts[5], parts[6], parts[7])
    return None


_NISAR_TS_RE = re.compile(r"(20\d{6}T\d{6})")


def format_utc_iso_exact(dt: datetime) -> str:
    """Format a UTC datetime preserving fractional seconds (e.g. ``.5Z``) without truncation."""
    dt_u = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    if dt_u.microsecond:
        return dt_u.strftime("%Y-%m-%dT%H:%M:%S.%f").rstrip("0").rstrip(".") + "Z"
    return dt_u.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_nisar_gcov_mid_utc(granule_id: str, fallback_time_start: str = "") -> datetime | None:
    """Parse exact UTC midpoint acquisition timestamp from a NASA ``NISAR_L2_PR_GCOV`` granule ID."""
    ts = _NISAR_TS_RE.findall(str(granule_id))
    try:
        if len(ts) >= 2:
            t0 = datetime.strptime(ts[0], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            t1 = datetime.strptime(ts[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            return t0 + (t1 - t0) / 2
        if len(ts) == 1:
            return datetime.strptime(ts[0], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    except Exception:
        pass
    if fallback_time_start:
        try:
            s = str(fallback_time_start).strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(s)
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return None
    return None


def parse_nisar_gunw_pair_window(granule_id: str) -> dict[str, Any] | None:
    """Parse BOTH reference and secondary acquisition endpoints from an ASF ``NISAR_L2_PR_GUNW`` ID.

    Official ASF GUNW filenames carry four UTC timestamps in chronological order:
    ``<ref_start>_<ref_end>_<sec_start>_<sec_end>``. Rejects unparseable or reversed pairs.
    """
    ts = _NISAR_TS_RE.findall(str(granule_id))
    try:
        if len(ts) >= 4:
            r0 = datetime.strptime(ts[0], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            r1 = datetime.strptime(ts[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            s0 = datetime.strptime(ts[2], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            s1 = datetime.strptime(ts[3], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        elif len(ts) == 2:
            r0 = r1 = datetime.strptime(ts[0], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            s0 = s1 = datetime.strptime(ts[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        else:
            return None
    except Exception:
        return None
    if s0 < r0 or r1 < r0 or s1 < s0:
        return None
    ref_doys = (int(r0.timetuple().tm_yday), int(r1.timetuple().tm_yday))
    sec_doys = (int(s0.timetuple().tm_yday), int(s1.timetuple().tm_yday))
    return {
        "ref_start_utc": r0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ref_end_utc": r1.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sec_start_utc": s0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sec_end_utc": s1.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ref_date": r0.strftime("%Y-%m-%d"),
        "sec_date": s0.strftime("%Y-%m-%d"),
        "ref_year": int(r0.year),
        "ref_end_year": int(r1.year),
        "sec_year": int(s0.year),
        "sec_end_year": int(s1.year),
        "ref_doy": min(ref_doys),
        "ref_end_doy": max(ref_doys),
        "sec_start_doy": min(sec_doys),
        "sec_doy": max(sec_doys),
        "temporal_baseline_days": round((s0 - r0).total_seconds() / 86400.0, 2),
    }


def _make_pooled_session(pool_size: int = 16) -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


class FastHttpRangeFile(io.RawIOBase):
    """Seekable HTTP byte-range file with persistent in-memory block cache for non-contiguous HDF5 B-tree reads."""

    def __init__(
        self,
        url: str,
        headers: dict[str, str],
        session: requests.Session | None = None,
        block_size: int = 2 * 1024 * 1024,
        timeout_sec: float = 25.0,
        max_cached_blocks: int = 24,
    ) -> None:
        self.url = url
        self.headers = dict(headers)
        self._own_sess = session is None
        self.sess = session if session is not None else _make_pooled_session(8)
        self.block_size = int(block_size)
        self.timeout_sec = float(timeout_sec)
        self.max_cached_blocks = max(4, int(max_cached_blocks))
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        self.size = self._probe_size()

    def _probe_size(self) -> int:
        last_e: Exception | None = None
        for attempt in range(3):
            try:
                r = self.sess.get(self.url, headers={**self.headers, "Range": "bytes=0-0"}, timeout=self.timeout_sec)
                r.raise_for_status()
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr:
                        return int(cr.split("/")[-1])
                if "Content-Length" in r.headers:
                    return int(r.headers["Content-Length"])
                return len(r.content)
            except Exception as exc:
                last_e = exc
                time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Range size probe failed: {redact_url_secrets(str(last_e))}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = int(offset)
        elif whence == io.SEEK_CUR:
            self.pos += int(offset)
        elif whence == io.SEEK_END:
            self.pos = self.size + int(offset)
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _get_block(self, bidx: int) -> bytes:
        cached = self.cache.get(bidx)
        if cached is not None:
            return cached
        s = bidx * self.block_size
        e = min(self.size - 1, s + self.block_size - 1)
        last_e: Exception | None = None
        for attempt in range(3):
            try:
                r = self.sess.get(
                    self.url,
                    headers={**self.headers, "Range": f"bytes={s}-{e}"},
                    timeout=self.timeout_sec,
                )
                r.raise_for_status()
                data = r.content
                while len(self.cache) >= self.max_cached_blocks:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[bidx] = data
                return data
            except Exception as exc:
                last_e = exc
                time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Range block {bidx} failed: {redact_url_secrets(str(last_e))}")

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        if self.pos >= self.size:
            return 0
        want = min(len(b), self.size - self.pos)
        out_off = 0
        while out_off < want:
            bidx = self.pos // self.block_size
            boff = self.pos % self.block_size
            blk = self._get_block(bidx)
            take = min(want - out_off, len(blk) - boff)
            if take <= 0:
                break
            b[out_off : out_off + take] = blk[boff : boff + take]
            self.pos += take
            out_off += take
        return out_off

    def close(self) -> None:
        self.cache.clear()
        if self._own_sess:
            self.sess.close()
        super().close()


def search_cmr_nisar_granules_with_audit(
    short_name: str,
    bbox_wgs84: tuple[float, float, float, float],
    start_utc: str = "2026-01-01T00:00:00Z",
    end_utc: str = "2026-12-31T23:59:59Z",
    max_items: int = 80,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Query NASA CMR for real NISAR HDF5 granules and explicitly audit query bounds & prefiltered rejections."""
    lon0, lat0, lon1, lat1 = bbox_wgs84
    page_sz = min(100, max_items)
    params = {
        "short_name": short_name,
        "bounding_box": f"{lon0},{lat0},{lon1},{lat1}",
        "temporal": f"{start_utc},{end_utc}",
        "page_size": page_sz,
        "sort_key": "start_date",
    }
    last_exc: Exception | None = None
    entries: list[dict[str, Any]] = []
    for attempt in range(4):
        try:
            r = requests.get(CMR_GRANULES_URL, params=params, timeout=25)
            r.raise_for_status()
            entries = r.json().get("feed", {}).get("entry", [])
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    else:
        raise RuntimeError(f"CMR search failed for {short_name}: {last_exc}")

    query_audit = {
        "short_name": short_name,
        "requested_page_size": int(page_sz),
        "max_items_cap": int(max_items),
        "cmr_entries_returned": int(len(entries)),
        "page_cap_reached": bool(len(entries) >= page_sz),
        "truncated_by_max_items": int(max(0, len(entries) - max_items)),
    }

    out: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for ent in entries[:max_items]:
        title = str(ent.get("title") or "")
        links = ent.get("links") or []
        h5_url = next(
            (str(lk["href"]) for lk in links if str(lk.get("href", "")).startswith("https://") and str(lk["href"]).endswith(".h5")),
            None,
        )
        if not h5_url:
            rejected.append({"granule_id": title or "unknown", "reason": f"cmr_prefilter_no_h5_link:{short_name}"})
            continue
        t_start = str(ent.get("time_start") or "")
        date_str = t_start[:10]
        try:
            doy = int(datetime.strptime(date_str, "%Y-%m-%d").timetuple().tm_yday)
        except Exception:
            rejected.append({"granule_id": title or "unknown", "reason": f"cmr_prefilter_bad_time_start:{t_start}"})
            continue
        mid_dt = parse_nisar_gcov_mid_utc(title, fallback_time_start=t_start)
        parts = title.split("_")
        orbit_dir = parse_nisar_orbit_dir(title)
        pol_code = parts[9] if len(parts) > 9 else ""
        grade = "validated_v1" if short_name.endswith("_V1") and "PROVISIONAL" not in short_name and "BETA" not in short_name else "provisional_v1"
        out.append(
            {
                "granule_id": title,
                "short_name": short_name,
                "product_grade": grade,
                "time_start": t_start,
                "mid_utc_iso": format_utc_iso_exact(mid_dt) if mid_dt is not None else t_start,
                "date_str": date_str,
                "doy": doy,
                "orbit_dir": orbit_dir,
                "pol_code": pol_code,
                "h5_url": h5_url,
            }
        )
    return out, rejected, query_audit


def search_cmr_nisar_granules(
    short_name: str,
    bbox_wgs84: tuple[float, float, float, float],
    start_utc: str = "2026-01-01T00:00:00Z",
    end_utc: str = "2026-12-31T23:59:59Z",
    max_items: int = 80,
) -> list[dict[str, Any]]:
    """Query NASA CMR for real NISAR HDF5 granules intersecting ``bbox_wgs84``."""
    out, _, _ = search_cmr_nisar_granules_with_audit(short_name, bbox_wgs84, start_utc, end_utc, max_items)
    return out


def _resolve_earthdata_signed_url(
    h5_url: str,
    nasa_user: str,
    nasa_pass: str,
    timeout_sec: float = 25.0,
) -> tuple[str, dict[str, str]]:
    """Resolve NASA Earthdata OAuth redirect to a CloudFront/S3 presigned URL or cookie header."""
    sess = _EarthdataRedirectSession(nasa_user, nasa_pass)
    probe = sess.get(h5_url, headers={"Range": "bytes=0-1023"}, allow_redirects=True, timeout=timeout_sec)
    if probe.status_code not in (200, 206):
        raise RuntimeError(f"Earthdata range probe HTTP {probe.status_code}")
    target_url = probe.url
    register_redirect_provider(h5_url, target_url)
    cookie_hdr = "; ".join(f"{k}={v}" for k, v in sess.cookies.get_dict().items())
    hdrs = (
        {}
        if ("Signature=" in target_url or "X-Amz-Signature=" in target_url)
        else ({"Cookie": cookie_hdr} if cookie_hdr else {})
    )
    return target_url, hdrs


def _fetch_h5_dataset_window_parallel(
    dset: h5py.Dataset,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    target_url: str,
    hdrs: dict[str, str],
    session: requests.Session | None = None,
    max_workers: int = 8,
) -> np.ndarray:
    """Slice ``dset[r0:r1, c0:c1]`` from a remote HDF5 using pooled parallel byte-range chunk fetches."""
    if dset.chunks is None or dset.compression not in (None, "gzip"):
        return np.asarray(dset[r0:r1, c0:c1])
    ch_r, ch_c = dset.chunks
    dtype = dset.dtype
    itemsize = dtype.itemsize
    comp = dset.compression
    use_shuffle = bool(dset.shuffle)
    fill_v = np.nan if np.issubdtype(dtype, np.floating) else 0

    cr0 = (r0 // ch_r) * ch_r
    cr1 = ((r1 + ch_r - 1) // ch_r) * ch_r
    cc0 = (c0 // ch_c) * ch_c
    cc1 = ((c1 + ch_c - 1) // ch_c) * ch_c

    out = np.full((cr1 - cr0, cc1 - cc0), fill_v, dtype=dtype)
    tasks: list[tuple[int, int, int, int, int]] = []
    for rr in range(cr0, cr1, ch_r):
        for cc in range(cc0, cc1, ch_c):
            info = dset.id.get_chunk_info_by_coord((rr, cc))
            if info.byte_offset is not None and info.size > 0 and info.byte_offset < 10**15:
                tasks.append((rr, cc, int(info.byte_offset), int(info.size), int(info.filter_mask)))

    own_sess = session is None
    sess = session if session is not None else _make_pooled_session(max_workers * 2)

    def _get_chunk(it: tuple[int, int, int, int, int]) -> tuple[int, int, np.ndarray]:
        rr, cc, off, sz, fmask = it
        last_e: Exception | None = None
        for attempt in range(3):
            try:
                resp = sess.get(target_url, headers={**hdrs, "Range": f"bytes={off}-{off + sz - 1}"}, timeout=25)
                resp.raise_for_status()
                buf = resp.content
                if comp == "gzip" and fmask == 0:
                    buf = zlib.decompress(buf)
                if use_shuffle and fmask == 0 and itemsize > 1:
                    u8 = np.frombuffer(buf, dtype=np.uint8).reshape(itemsize, -1).T.copy()
                    blk = u8.view(dtype).reshape(ch_r, ch_c)
                else:
                    blk = np.frombuffer(buf, dtype=dtype).reshape(ch_r, ch_c)
                return rr, cc, blk
            except Exception as exc:
                last_e = exc
                time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Chunk fetch failed at ({rr},{cc}): {redact_url_secrets(str(last_e))}")

    try:
        if len(tasks) <= 1:
            for it in tasks:
                rr, cc, blk = _get_chunk(it)
                out[rr - cr0 : rr - cr0 + ch_r, cc - cc0 : cc - cc0 + ch_c] = blk
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                for rr, cc, blk in pool.map(_get_chunk, tasks):
                    out[rr - cr0 : rr - cr0 + ch_r, cc - cc0 : cc - cc0 + ch_c] = blk
    finally:
        if own_sess:
            sess.close()

    return out[r0 - cr0 : r1 - cr0, c0 - cc0 : c1 - cc0]


def _fetch_h5_1d_window_parallel(
    dset: h5py.Dataset,
    i0: int,
    i1: int,
    target_url: str,
    hdrs: dict[str, str],
    session: requests.Session | None = None,
    max_workers: int = 8,
) -> np.ndarray:
    """Slice 1-D ``dset[i0:i1]`` (e.g., GEDI L4A beam arrays) using pooled parallel byte-range chunk fetches."""
    n_total = int(dset.shape[0])
    i0 = max(0, min(int(i0), n_total))
    i1 = max(i0, min(int(i1), n_total))
    if i1 <= i0:
        return np.empty((0,), dtype=dset.dtype)
    if dset.chunks is None or dset.compression not in (None, "gzip"):
        return np.asarray(dset[i0:i1])

    ch_len = int(dset.chunks[0])
    dtype = dset.dtype
    itemsize = dtype.itemsize
    comp = dset.compression
    use_shuffle = bool(dset.shuffle)
    fill_v = np.nan if np.issubdtype(dtype, np.floating) else 0

    c0 = (i0 // ch_len) * ch_len
    c1 = min(n_total, ((i1 + ch_len - 1) // ch_len) * ch_len)
    out = np.full((c1 - c0,), fill_v, dtype=dtype)

    tasks: list[tuple[int, int, int, int, int]] = []
    for rr in range(c0, c1, ch_len):
        info = dset.id.get_chunk_info_by_coord((rr,))
        if info.byte_offset is not None and info.size > 0 and info.byte_offset < 10**15:
            tasks.append((rr, min(ch_len, n_total - rr), int(info.byte_offset), int(info.size), int(info.filter_mask)))

    own_sess = session is None
    sess = session if session is not None else _make_pooled_session(max_workers * 2)

    def _get_1d_chunk(it: tuple[int, int, int, int, int]) -> tuple[int, int, np.ndarray]:
        rr, cur_len, off, sz, fmask = it
        last_e: Exception | None = None
        for attempt in range(3):
            try:
                resp = sess.get(target_url, headers={**hdrs, "Range": f"bytes={off}-{off + sz - 1}"}, timeout=25)
                resp.raise_for_status()
                buf = resp.content
                if comp == "gzip" and fmask == 0:
                    buf = zlib.decompress(buf)
                n_el = len(buf) // itemsize
                if use_shuffle and fmask == 0 and itemsize > 1:
                    u8 = np.frombuffer(buf, dtype=np.uint8).reshape(itemsize, n_el).T.copy()
                    blk = u8.view(dtype)[:cur_len]
                else:
                    blk = np.frombuffer(buf, dtype=dtype)[:cur_len]
                return rr, cur_len, blk
            except Exception as exc:
                last_e = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"1-D chunk fetch failed at {rr}: {redact_url_secrets(str(last_e))}")

    try:
        if len(tasks) <= 1:
            for it in tasks:
                rr, cur_len, blk = _get_1d_chunk(it)
                out[rr - c0 : rr - c0 + cur_len] = blk
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                for rr, cur_len, blk in pool.map(_get_1d_chunk, tasks):
                    out[rr - c0 : rr - c0 + cur_len] = blk
    finally:
        if own_sess:
            sess.close()

    return out[i0 - c0 : i1 - c0]


def slice_remote_gcov_to_grid(
    h5_url: str,
    nasa_user: str,
    nasa_pass: str,
    dst_crs: Any,
    dst_tr: Affine,
    dst_shape: tuple[int, int],
    bbox_wgs84: tuple[float, float, float, float],
    pad_deg: float = 0.012,
) -> tuple[dict[str, Any] | None, str | None]:
    """Stream exact overlapping chunks of a real NASA ``NISAR_L2_PR_GCOV`` HDF5 onto ``dst_shape``."""
    dst_crs = CRS.from_user_input(dst_crs)
    sess = _make_pooled_session(16)
    try:
        target_url, hdrs = _resolve_earthdata_signed_url(h5_url, nasa_user, nasa_pass)
        with FastHttpRangeFile(target_url, hdrs, session=sess, block_size=2 * 1024 * 1024) as rfp:
            with h5py.File(rfp, "r", rdcc_nbytes=0) as h5:
                gA = h5["science/LSAR/GCOV/grids/frequencyA"]
                terms = [t.decode() if isinstance(t, bytes) else str(t) for t in gA["listOfCovarianceTerms"][:]]
                if "HHHH" in terms and "HVHV" in terms:
                    co_key, cross_key, is_h_pol = "HHHH", "HVHV", 1.0
                elif "VVVV" in terms and "VHVH" in terms:
                    co_key, cross_key, is_h_pol = "VVVV", "VHVH", 0.0
                else:
                    return None, f"single_pol_only:{','.join(terms)}"

                x = gA["xCoordinates"][:].astype(np.float64)
                y = gA["yCoordinates"][:].astype(np.float64)
                epsg = int(gA["projection"][()])
                dx = abs(float(x[1] - x[0]))
                dy = abs(float(y[1] - y[0]))
                src_crs = CRS.from_epsg(epsg)

                lon0, lat0, lon1, lat1 = bbox_wgs84
                tr_to_src = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
                xs_b, ys_b = tr_to_src.transform(
                    [lon0 - pad_deg, lon1 + pad_deg, lon0 - pad_deg, lon1 + pad_deg],
                    [lat0 - pad_deg, lat0 - pad_deg, lat1 + pad_deg, lat1 + pad_deg],
                )
                cols = np.where((x >= min(xs_b)) & (x <= max(xs_b)))[0]
                rows = np.where((y >= min(ys_b)) & (y <= max(ys_b)))[0]
                if len(cols) < 4 or len(rows) < 4:
                    return None, "outside_tilted_swath"
                c0, c1 = int(cols[0]), int(cols[-1]) + 1
                r0, r1 = int(rows[0]), int(rows[-1]) + 1

                if "rtcGammaToSigmaFactor" not in gA or "mask" not in gA:
                    return None, "missing_required_gcov_mask_or_rtc"
                co_raw = _fetch_h5_dataset_window_parallel(gA[co_key], r0, r1, c0, c1, target_url, hdrs, session=sess).astype(np.float32)
                cr_raw = _fetch_h5_dataset_window_parallel(gA[cross_key], r0, r1, c0, c1, target_url, hdrs, session=sess).astype(np.float32)
                rtc_raw = _fetch_h5_dataset_window_parallel(gA["rtcGammaToSigmaFactor"], r0, r1, c0, c1, target_url, hdrs, session=sess).astype(np.float32)
                mask_raw = _fetch_h5_dataset_window_parallel(gA["mask"], r0, r1, c0, c1, target_url, hdrs, session=sess).astype(np.uint8)

                # Optional frequencyB 5 MHz split-spectrum sub-band (fail-closed if frequencyB group exists without co-pol or mask!)
                split_db_dst = np.full(dst_shape, np.nan, dtype=np.float32)
                split_valid_dst = np.zeros(dst_shape, dtype=bool)
                fb_path = "science/LSAR/GCOV/grids/frequencyB"
                has_fb_grp = fb_path in h5
                has_fb_co = bool(has_fb_grp and co_key in h5[fb_path])
                has_fb_mask = bool(has_fb_grp and "mask" in h5[fb_path])
                if has_fb_grp and (not has_fb_co or not has_fb_mask):
                    return None, "missing_required_frequencyB_co_or_mask"
                if has_fb_grp:
                    gB = h5[fb_path]
                    xb = gB["xCoordinates"][:].astype(np.float64)
                    yb = gB["yCoordinates"][:].astype(np.float64)
                    dxb = abs(float(xb[1] - xb[0]))
                    dyb = abs(float(yb[1] - yb[0]))
                    cb = np.where((xb >= min(xs_b) - dxb) & (xb <= max(xs_b) + dxb))[0]
                    rb = np.where((yb >= min(ys_b) - dyb) & (yb <= max(ys_b) + dyb))[0]
                    if len(cb) >= 2 and len(rb) >= 2:
                        bc0, bc1 = int(cb[0]), int(cb[-1]) + 1
                        br0, br1 = int(rb[0]), int(rb[-1]) + 1
                        fb_co = _fetch_h5_dataset_window_parallel(gB[co_key], br0, br1, bc0, bc1, target_url, hdrs, session=sess).astype(np.float32)
                        fb_m = _fetch_h5_dataset_window_parallel(gB["mask"], br0, br1, bc0, bc1, target_url, hdrs, session=sess).astype(np.uint8)
                        fb_tr = from_origin(float(xb[bc0]) - 0.5 * dxb, float(yb[br0]) + 0.5 * dyb, dxb, dyb)
                        fb_vsrc = (fb_m > 0) & (fb_m < 255) & np.isfinite(fb_co) & (fb_co > 1e-5) & (fb_co < 20.0)
                        fb_w = warp_array_to_grid(np.where(fb_vsrc, fb_co, np.nan).astype(np.float32), src_crs, fb_tr, dst_crs, dst_tr, dst_shape, Resampling.bilinear)
                        fb_v4 = exact_four_neighbor_valid_mask(fb_vsrc, src_crs, fb_tr, dst_crs, dst_tr, dst_shape)
                        split_valid_dst = fb_v4 & np.isfinite(fb_w) & (fb_w > 1e-5)
                        split_db_dst = np.where(split_valid_dst, fb_w, np.nan).astype(np.float32)

        src_tr = from_origin(float(x[c0]) - 0.5 * dx, float(y[r0]) + 0.5 * dy, dx, dy)
        vsrc = (
            (mask_raw > 0)
            & (mask_raw < 255)
            & np.isfinite(co_raw)
            & (co_raw > 1e-5)
            & (co_raw < 20.0)
            & np.isfinite(cr_raw)
            & (cr_raw > 1e-5)
            & (cr_raw < 10.0)
            & np.isfinite(rtc_raw)
            & (rtc_raw > 0.05)
            & (rtc_raw < 5.0)
        )
        if int(vsrc.sum()) < 16:
            return None, "zero_valid_swath_pixels"

        fp = prepare_bilinear_footprint_grid(src_crs, src_tr, vsrc.shape, dst_crs, dst_tr, dst_shape)
        valid_dst = exact_four_neighbor_valid_mask(vsrc, src_crs, src_tr, dst_crs, dst_tr, dst_shape, footprint=fp)
        if int(valid_dst.sum()) < 16:
            return None, "zero_valid_destination_pixels"

        co_w = warp_array_to_grid(np.where(vsrc, co_raw, np.nan).astype(np.float32), src_crs, src_tr, dst_crs, dst_tr, dst_shape, Resampling.bilinear)
        cr_w = warp_array_to_grid(np.where(vsrc, cr_raw, np.nan).astype(np.float32), src_crs, src_tr, dst_crs, dst_tr, dst_shape, Resampling.bilinear)
        rtc_w = warp_array_to_grid(np.where(vsrc, rtc_raw, np.nan).astype(np.float32), src_crs, src_tr, dst_crs, dst_tr, dst_shape, Resampling.bilinear)
        valid_dst = valid_dst & np.isfinite(co_w) & (co_w > 1e-5) & np.isfinite(cr_w) & (cr_w > 1e-5) & np.isfinite(rtc_w)

        split_delta = np.where(
            valid_dst & split_valid_dst,
            np.clip(10.0 * np.log10(np.clip(co_w, 1e-5, 20.0) / np.clip(split_db_dst, 1e-5, 20.0)), -8.0, 8.0),
            0.0,
        ).astype(np.float32)

        return (
            {
                "co_linear": np.where(valid_dst, co_w, np.nan).astype(np.float32),
                "cross_linear": np.where(valid_dst, cr_w, np.nan).astype(np.float32),
                "rtc_factor": np.where(valid_dst, rtc_w, np.nan).astype(np.float32),
                "split_delta_db": split_delta,
                "split_valid_mask": valid_dst & split_valid_dst,
                "valid_mask": valid_dst,
                "is_h_pol": float(is_h_pol),
                "co_key": co_key,
                "cross_key": cross_key,
                "source_dx_m": round(dx, 2),
                "valid_fraction": round(float(valid_dst.mean()), 4),
                "hdf5_presence_receipt": {
                    "freqA_mask": True,
                    "freqA_rtc": True,
                    "freqB_group": bool(has_fb_grp),
                    "freqB_co": bool(has_fb_co),
                    "freqB_mask": bool(has_fb_mask),
                    "split_valid_fraction": round(float((valid_dst & split_valid_dst).mean()), 4),
                },
            },
            None,
        )
    except Exception as exc:
        return None, redact_url_secrets(f"gcov_error:{type(exc).__name__}:{exc}")
    finally:
        sess.close()


def slice_remote_gunw_coherence_to_grid(
    h5_url: str,
    nasa_user: str,
    nasa_pass: str,
    dst_crs: Any,
    dst_tr: Affine,
    dst_shape: tuple[int, int],
    bbox_wgs84: tuple[float, float, float, float],
    pad_deg: float = 0.015,
) -> tuple[dict[str, Any] | None, str | None]:
    """Stream exact overlapping chunks of 12-day ``NISAR_L2_PR_GUNW`` ``coherenceMagnitude`` onto ``dst_shape``."""
    dst_crs = CRS.from_user_input(dst_crs)
    sess = _make_pooled_session(16)
    try:
        target_url, hdrs = _resolve_earthdata_signed_url(h5_url, nasa_user, nasa_pass)
        with FastHttpRangeFile(target_url, hdrs, session=sess, block_size=2 * 1024 * 1024) as rfp:
            with h5py.File(rfp, "r", rdcc_nbytes=0) as h5:
                base_g = None
                for cand_g in (
                    "science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram",
                    "science/LSAR/GUNW/grids/frequencyA/wrappedInterferogram",
                ):
                    if cand_g in h5:
                        base_g = h5[cand_g]
                        break
                if base_g is None:
                    return None, "missing_gunw_interferogram_group"
                pol = next((p for p in ("HH", "VV", "HV", "VH") if p in base_g and "coherenceMagnitude" in base_g[p]), None)
                if pol is None:
                    return None, "missing_gunw_coherence_pol"

                x = base_g["xCoordinates"][:].astype(np.float64)
                y = base_g["yCoordinates"][:].astype(np.float64)
                epsg = int(base_g["projection"][()])
                dx = abs(float(x[1] - x[0]))
                dy = abs(float(y[1] - y[0]))
                src_crs = CRS.from_epsg(epsg)

                lon0, lat0, lon1, lat1 = bbox_wgs84
                tr_to_src = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
                xs_b, ys_b = tr_to_src.transform(
                    [lon0 - pad_deg, lon1 + pad_deg, lon0 - pad_deg, lon1 + pad_deg],
                    [lat0 - pad_deg, lat0 - pad_deg, lat1 + pad_deg, lat1 + pad_deg],
                )
                cols = np.where((x >= min(xs_b)) & (x <= max(xs_b)))[0]
                rows = np.where((y >= min(ys_b)) & (y <= max(ys_b)))[0]
                if len(cols) < 2 or len(rows) < 2:
                    return None, "outside_gunw_swath"
                c0, c1 = int(cols[0]), int(cols[-1]) + 1
                r0, r1 = int(rows[0]), int(rows[-1]) + 1

                coh_raw = _fetch_h5_dataset_window_parallel(base_g[pol]["coherenceMagnitude"], r0, r1, c0, c1, target_url, hdrs, session=sess).astype(np.float32)

        src_tr = from_origin(float(x[c0]) - 0.5 * dx, float(y[r0]) + 0.5 * dy, dx, dy)
        vsrc = np.isfinite(coh_raw) & (coh_raw >= 0.0) & (coh_raw <= 1.0)
        if int(vsrc.sum()) < 4:
            return None, "zero_valid_gunw_pixels"
        valid_dst = exact_four_neighbor_valid_mask(vsrc, src_crs, src_tr, dst_crs, dst_tr, dst_shape)
        if int(valid_dst.sum()) < 4:
            return None, "zero_valid_gunw_dst_pixels"
        coh_w = warp_array_to_grid(np.where(vsrc, coh_raw, np.nan).astype(np.float32), src_crs, src_tr, dst_crs, dst_tr, dst_shape, Resampling.bilinear)
        valid_dst = valid_dst & np.isfinite(coh_w) & (coh_w >= 0.0) & (coh_w <= 1.0)
        return (
            {
                "coherence": np.where(valid_dst, coh_w, np.nan).astype(np.float32),
                "valid_mask": valid_dst,
                "pol": pol,
                "source_dx_m": round(dx, 2),
                "valid_fraction": round(float(valid_dst.mean()), 4),
            },
            None,
        )
    except Exception as exc:
        return None, redact_url_secrets(f"gunw_error:{type(exc).__name__}:{exc}")
    finally:
        sess.close()


def slice_remote_sme2_point_value(
    h5_url: str,
    nasa_user: str,
    nasa_pass: str,
    lon: float,
    lat: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Read native 200 m ``NISAR_L3_PR_SME2`` soilMoisture and retrievalQualityFlag at a single station point."""
    sess = _make_pooled_session(8)
    try:
        target_url, hdrs = _resolve_earthdata_signed_url(h5_url, nasa_user, nasa_pass)
        with FastHttpRangeFile(target_url, hdrs, session=sess, block_size=131072) as rfp:
            with h5py.File(rfp, "r", rdcc_nbytes=0) as h5:
                grids = h5["science/LSAR/SME2/grids"]
                x = grids["xCoordinates"][:].astype(np.float64)
                y = grids["yCoordinates"][:].astype(np.float64)
                epsg = int(grids["projection"][()])
                tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
                px, py = tr.transform(lon, lat)
                dx = abs(float(x[1] - x[0]))
                dy = abs(float(y[1] - y[0]))
                ci = int(np.argmin(np.abs(x - px)))
                ri = int(np.argmin(np.abs(y - py)))
                if abs(x[ci] - px) > dx or abs(y[ri] - py) > dy:
                    return None, "station_outside_sme2_swath"
                # Strictly read the official top-level NISAR_L3_SME2 product layer (never candidate sub-algorithms).
                sm_v = float(grids["soilMoisture"][ri, ci])
                rqf_v = int(grids["retrievalQualityFlag"][ri, ci])
                unc_v = float(grids["soilMoistureUncertainty"][ri, ci])
        if not math.isfinite(sm_v) or not (0.002 < sm_v < 0.90):
            return None, f"invalid_sme2_val:{sm_v}"
        if not (0 <= rqf_v <= 15):
            return None, f"invalid_sme2_4bit_rqf:{rqf_v}"
        return {
            "soil_moisture_m3m3": sm_v,
            "rqf": rqf_v,
            "uncertainty_m3m3": unc_v if math.isfinite(unc_v) else None,
            "hdf5_layer": "science/LSAR/SME2/grids/soilMoisture",
            "rqf_layer": "science/LSAR/SME2/grids/retrievalQualityFlag",
        }, None
    except Exception as exc:
        return None, redact_url_secrets(f"sme2_error:{type(exc).__name__}:{exc}")
    finally:
        sess.close()


__all__ = [
    "DEFAULT_PASS_DOY_WAVELENGTH",
    "KIUL_BASIN_BBOX_WGS84",
    "TISRI_MOSAIC_BBOX_WGS84",
    "NISAR_LSAR_FREQA_WAVELENGTH_CM",
    "NISAR_SSAR_WAVELENGTH_CM",
    "NisarObservationPass",
    "NisarPhysicalFeatures",
    "load_earthdata_credentials",
    "FastHttpRangeFile",
    "redact_url_secrets",
    "parse_nisar_orbit_dir",
    "parse_nisar_cycle_track_dir_frame",
    "format_utc_iso_exact",
    "parse_nisar_gcov_mid_utc",
    "parse_nisar_gunw_pair_window",
    "build_utm_10m_tile_grid",
    "search_cmr_nisar_granules",
    "search_cmr_nisar_granules_with_audit",
    "slice_remote_gcov_to_grid",
    "slice_remote_gunw_coherence_to_grid",
    "slice_remote_sme2_point_value",
    "prepare_bilinear_footprint_grid",
    "exact_four_neighbor_valid_mask",
    "valid_masked_spatial_anomaly_2d",
    "find_sme2_path",
    "preload_sme2_hdf5",
    "warp_preloaded_sme2_strict",
    "preload_gcov_geotiff",
    "warp_preloaded_gcov_strict",
    "warp_array_to_grid",
    "slice_remote_nisar_l2_gcov",
    "dequantize_tessera_tile",
    "quantize_embeddings_int8",
    "build_wgs84_target_grid",
]

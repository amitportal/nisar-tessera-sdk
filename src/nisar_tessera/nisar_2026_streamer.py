# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unified Real-2026 NASA NISAR (`L2_GCOV` + `L2_GUNW` + `L3_SME2`), `GEDI L4A V3`, `NOAA USCRN 2026`,
and Contemporaneous `2026 TESSERA v2.0` Shard Builder (`0.4.0-nisar-sidecar-v3`).

Author: Amit Kumar <k.a.m.i.t@protonmail.com>
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from shapely.geometry import Polygon
from shapely.ops import transform as shp_transform

from .governor import AdaptiveHardwareGovernor
from .io_nisar import (
    CMR_GRANULES_URL,
    FastHttpRangeFile,
    _fetch_h5_1d_window_parallel,
    _make_pooled_session,
    _resolve_earthdata_signed_url,
    build_utm_10m_tile_grid,
    format_utc_iso_exact,
    parse_nisar_cycle_track_dir_frame,
    parse_nisar_gcov_mid_utc,
    parse_nisar_gunw_pair_window,
    redact_url_secrets,
    search_cmr_nisar_granules_with_audit,
    slice_remote_gcov_to_grid,
    slice_remote_gunw_coherence_to_grid,
    slice_remote_sme2_point_value,
    valid_masked_spatial_anomaly_2d,
)
from .sidecar import compute_nisar_summary_stats_12d
from .sidecar_catalog import IndiaSiteSpec, UscrnSiteSpec
from .tessera_v2_bridge import (
    EXPECTED_V2_STUDENT_SHA256,
    MONSOON_DOY_END,
    MONSOON_DOY_START,
    stream_2026_tessera_v2_for_pixels,
)

SCHEMA_VERSION_V040 = "0.4.0-nisar-sidecar-v3"
T_MAX_GCOV = 12
USCRN_HOURLY_2026_BASE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/2026"
JRC_GSW_VERSION = "v1_5_2024_1984_2024"
AFN_INDEX_SCHEMA = "label_tif_only_v4_sha256_bound"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

AGRIFIELDNET_CROP_NAMES: dict[int, str] = {
    1: "Wheat",
    2: "Mustard",
    3: "Lentil",
    4: "No Crop/Fallow",
    5: "Green Pea",
    6: "Sugarcane",
    8: "Garlic",
    9: "Maize",
    13: "Gram",
    14: "Coriander",
    15: "Potato",
    16: "Berseem",
    36: "Rice",
}


def worldcover_cog_url(lon: float, lat: float) -> str:
    lat_sw = int(math.floor(lat / 3.0) * 3)
    lon_sw = int(math.floor(lon / 3.0) * 3)
    ns = f"N{abs(lat_sw):02d}" if lat_sw >= 0 else f"S{abs(lat_sw):02d}"
    ew = f"E{abs(lon_sw):03d}" if lon_sw >= 0 else f"W{abs(lon_sw):03d}"
    return (
        f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
        f"ESA_WorldCover_10m_2021_v200_{ns}{ew}_Map.tif"
    )


def jrc_gsw_v15_cog_urls(lon: float, lat: float) -> tuple[str, str]:
    """Official corrected EC JRC Global Surface Water v1.5 (1984-2024) Occurrence COG URLs (GCS primary + CloudFerro mirror)."""
    lon_w = int(math.floor(lon / 10.0) * 10)
    lat_n = int(math.floor(lat / 10.0) * 10) + 10
    ew = f"{abs(lon_w)}E" if lon_w >= 0 else f"{abs(lon_w)}W"
    ns = f"{abs(lat_n)}N" if lat_n >= 0 else f"{abs(lat_n)}S"
    return (
        f"https://storage.googleapis.com/water-world/download2024/VER1-5/occurrence/occurrence_{ew}_{ns}_v1_5_2024.tif",
        f"https://s3.waw4-1.cloudferro.com/swift/v1/global-surface-water/download2024/Aggregated/VER1-5/occurrence/occurrence_{ew}_{ns}_v1_5_2024.tif",
    )


def beam_has_required_gedi_fields(grp: Any) -> tuple[bool, str | None, str | None]:
    """Strictly require GEDI L4A V3 (rel3) quality, degrade, uncertainty, and canopy-height fields (zero legacy aliases)."""
    l4k = "l4a_quality_flag_rel3" if "l4a_quality_flag_rel3" in grp else None
    l2k = "l2a_quality_flag_rel3" if "l2a_quality_flag_rel3" in grp else None
    req = ("lat_lowestmode", "lon_lowestmode", "agbd", "agbd_se", "degrade_flag", "elev_highestreturn", "elev_lowestmode")
    ok = (l4k is not None) and (l2k is not None) and all(k in grp for k in req)
    return ok, l4k, l2k


def validate_all_gedi_beams_strict_v3(h5_obj: Any) -> tuple[list[str], str | None]:
    """Validate EVERY non-empty BEAM* group against strict GEDI L4A V3 schema and matching 1-D lengths."""
    beams = sorted(k for k in h5_obj.keys() if str(k).startswith("BEAM"))
    if not beams:
        return [], "no_gedi_beams"
    valid_beams: list[str] = []
    for b in beams:
        grp = h5_obj[b]
        if len(grp.keys()) == 0:
            continue
        has_req, l4k, l2k = beam_has_required_gedi_fields(grp)
        if not has_req or l4k is None or l2k is None:
            return [], f"malformed_gedi_beam_missing_v3_fields:{b}"
        req_keys = (
            "lat_lowestmode",
            "lon_lowestmode",
            "agbd",
            "agbd_se",
            "degrade_flag",
            "elev_highestreturn",
            "elev_lowestmode",
            l4k,
            l2k,
        )
        lens: set[int] = set()
        for rk in req_keys:
            sh = getattr(grp[rk], "shape", None)
            if sh is None or len(sh) != 1:
                return [], f"malformed_gedi_beam_non_1d_field:{b}:{rk}"
            lens.add(int(sh[0]))
        if len(lens) != 1:
            return [], f"malformed_gedi_beam_length_mismatch:{b}"
        nb = next(iter(lens))
        if nb > 0:
            valid_beams.append(str(b))
    if not valid_beams:
        return [], "missing_required_gedi_quality_or_uncertainty_fields"
    return valid_beams, None


def _integer_aligned_window(
    ds: rasterio.DatasetReader, left: float, bottom: float, right: float, top: float
) -> Window | None:
    """Snap geographic/projected bounds strictly to integer source pixels (zero fractional sub-pixel shift)."""
    raw = ds.window(left, bottom, right, top)
    c0 = max(0, int(math.floor(raw.col_off)))
    r0 = max(0, int(math.floor(raw.row_off)))
    c1 = min(ds.width, int(math.ceil(raw.col_off + raw.width)))
    r1 = min(ds.height, int(math.ceil(raw.row_off + raw.height)))
    if c1 <= c0 or r1 <= r0:
        return None
    return Window(col_off=c0, row_off=r0, width=c1 - c0, height=r1 - r0)


def load_indiasat_manual_polygons(zip_path: Path) -> list[dict[str, Any]]:
    """Pure-Python parser for IndiaSAT 1,873 manual pan-India polygons (Polygon / PolygonZ SHP+DBF)."""
    if not zip_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        shp_name = next((n for n in zf.namelist() if n.lower().endswith(".shp")), None)
        dbf_name = next((n for n in zf.namelist() if n.lower().endswith(".dbf")), None)
        if not shp_name or not dbf_name:
            return []
        shp = zf.read(shp_name)
        dbf = zf.read(dbf_name)

    nrec, hdr_len, rec_len = struct.unpack("<IHH", dbf[4:12])
    fields: list[tuple[str, int]] = []
    pos = 32
    while pos < hdr_len and dbf[pos] != 0x0D:
        fname = dbf[pos : pos + 11].split(b"\x00")[0].decode("latin1")
        flen = dbf[pos + 16]
        fields.append((fname, flen))
        pos += 32

    attrs: list[dict[str, str]] = []
    for i in range(nrec):
        off = hdr_len + i * rec_len
        if off + rec_len > len(dbf):
            break
        row_off = off + 1
        rec: dict[str, str] = {}
        for fname, flen in fields:
            rec[fname] = dbf[row_off : row_off + flen].decode("latin1", errors="ignore").strip()
            row_off += flen
        attrs.append(rec)

    spos = 100
    idx = 0
    while spos + 8 <= len(shp) and idx < len(attrs):
        _, content_words = struct.unpack(">II", shp[spos : spos + 8])
        spos += 8
        cbytes = content_words * 2
        if spos + cbytes > len(shp):
            break
        buf = shp[spos : spos + cbytes]
        spos += cbytes
        attr = attrs[idx]
        idx += 1
        if len(buf) < 44:
            continue
        stype = struct.unpack("<I", buf[0:4])[0]
        if stype not in (5, 15, 25):
            continue
        xmin, ymin, xmax, ymax = struct.unpack("<4d", buf[4:36])
        nparts, npts = struct.unpack("<II", buf[36:44])
        if nparts == 0 or npts < 3:
            continue
        parts_end = 44 + 4 * nparts
        parts = list(struct.unpack(f"<{nparts}I", buf[44:parts_end]))
        pts_end = parts_end + 16 * npts
        if pts_end > len(buf):
            continue
        coords = [struct.unpack("<2d", buf[parts_end + 16 * k : parts_end + 16 * (k + 1)]) for k in range(npts)]
        end0 = parts[1] if nparts > 1 else npts
        ring = coords[parts[0] : end0]
        if len(ring) < 3:
            continue
        try:
            poly = Polygon(ring)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            cls_id = int(float(attr.get("class") or 0))
            if cls_id not in (1, 2, 3, 4):
                continue
            records.append({"bbox": (xmin, ymin, xmax, ymax), "class_id": cls_id, "geometry": poly})
        except Exception:
            continue
    return records


def _mp_fetch_gcov(
    args: tuple[dict[str, Any], str, str, str, Affine, tuple[int, int], tuple[float, float, float, float], float]
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    g, nasa_user, nasa_pass, crs_str, tr, shape_hw, bbox, pad_deg = args
    res, err = slice_remote_gcov_to_grid(g["h5_url"], nasa_user, nasa_pass, crs_str, tr, shape_hw, bbox, pad_deg=pad_deg)
    return g, res, err


def _mp_fetch_gunw(
    args: tuple[dict[str, Any], str, str, str, Affine, tuple[int, int], tuple[float, float, float, float], float]
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    g, nasa_user, nasa_pass, crs_str, tr, shape_hw, bbox, pad_deg = args
    res, err = slice_remote_gunw_coherence_to_grid(g["h5_url"], nasa_user, nasa_pass, crs_str, tr, shape_hw, bbox, pad_deg=pad_deg)
    return g, res, err


def gedi_shot_quality_mask(
    l4q: np.ndarray,
    l2q: np.ndarray,
    deg: np.ndarray,
    agbd: np.ndarray,
    agbd_se: np.ndarray,
    rh100: np.ndarray,
) -> np.ndarray:
    """Fail-closed GEDI L4A V3 shot quality filter requiring non-negative finite agbd_se and rel_se <= 0.75."""
    rel_se = agbd_se / np.maximum(agbd, 10.0)
    return (
        (l4q == 1)
        & (l2q == 1)
        & (deg == 0)
        & np.isfinite(agbd)
        & (agbd >= 0.0)
        & (agbd <= 600.0)
        & np.isfinite(agbd_se)
        & (agbd_se >= 0.0)
        & np.isfinite(rh100)
        & (rh100 >= 0.5)
        & (rh100 <= 65.0)
        & np.isfinite(rel_se)
        & (rel_se >= 0.0)
        & (rel_se <= 0.75)
    )


def parse_strict_s1_utc_epoch(s1_utc_s: str, scene_id: str = "") -> float:
    """Strictly parse a full timezone-aware ISO-8601 UTC timestamp for an accepted Sentinel-1 scene."""
    if not isinstance(s1_utc_s, str) or "T" not in s1_utc_s:
        raise ValueError(f"Non-datetime or date-only Sentinel-1 timestamp for {scene_id!r}: {s1_utc_s!r}")
    dt = datetime.fromisoformat(s1_utc_s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Timezone-naive Sentinel-1 timestamp for {scene_id!r}: {s1_utc_s!r}")
    return float(dt.astimezone(timezone.utc).timestamp())


def match_nearest_unfrozen_uscrn_5cm(
    hourly: list[dict[str, Any]],
    target_utc_epoch: float,
    max_tol_sec: float = 5400.0,
) -> tuple[dict[str, Any] | None, float]:
    """Match an overpass UTC epoch strictly against rows with finite unfrozen 5 cm USCRN soil moisture."""
    hr5 = [r for r in hourly if math.isfinite(float(r.get("sm5", float("nan"))))]
    if not hr5:
        return None, float("inf")
    ep5 = np.array([float(r["utc_epoch"]) for r in hr5], dtype=np.float64)
    pos = int(np.searchsorted(ep5, target_utc_epoch))
    best_hr: dict[str, Any] | None = None
    best_diff_s = float("inf")
    for cand_i in (pos - 1, pos):
        if 0 <= cand_i < len(hr5):
            ds = abs(float(hr5[cand_i]["utc_epoch"]) - target_utc_epoch)
            if ds < best_diff_s:
                best_diff_s = ds
                best_hr = hr5[cand_i]
    if best_hr is None or best_diff_s > max_tol_sec:
        return None, best_diff_s
    return best_hr, best_diff_s


def _mp_read_gedi(
    args: tuple[dict[str, Any], tuple[float, float, float, float], str, Affine, tuple[int, int], str, str]
) -> tuple[str, int | None, list[tuple[int, int, float, float]], str | None]:
    ent, bbox_wgs84, crs_str, dst_tr, dst_shape, nasa_user, nasa_pass = args
    lon0, lat0, lon1, lat1 = bbox_wgs84
    h, w = dst_shape
    title = str(ent.get("title") or "")
    yr = None
    try:
        yr = int(str(ent.get("time_start") or "")[:4])
    except Exception:
        pass
    h5_url = next(
        (str(lk["href"]) for lk in (ent.get("links") or []) if str(lk.get("href", "")).startswith("https://") and str(lk["href"]).endswith(".h5")),
        None,
    )
    if not h5_url:
        return title, yr, [], "no_h5_link"
    pts: list[tuple[int, int, float, float]] = []
    sess = _make_pooled_session(16)
    tr_to_tile = Transformer.from_crs("EPSG:4326", CRS.from_user_input(crs_str), always_xy=True)
    inv_tr = ~dst_tr
    try:
        target_url, hdrs = _resolve_earthdata_signed_url(h5_url, nasa_user, nasa_pass, timeout_sec=25.0)
        with FastHttpRangeFile(target_url, hdrs, session=sess, block_size=131072) as rfp:
            with h5py.File(rfp, "r", rdcc_nbytes=0) as h5:
                valid_beams, schema_err = validate_all_gedi_beams_strict_v3(h5)
                if schema_err is not None:
                    return title, yr, [], schema_err

                f0, f1 = 0.0, 1.0
                for b0 in valid_beams:
                    g0 = h5[b0]
                    n0 = int(g0["lon_lowestmode"].shape[0])
                    if n0 < 10:
                        continue
                    lon_ref = _fetch_h5_1d_window_parallel(g0["lon_lowestmode"], 0, n0, target_url, hdrs, session=sess, max_workers=8)
                    lat_ref = _fetch_h5_1d_window_parallel(g0["lat_lowestmode"], 0, n0, target_url, hdrs, session=sess, max_workers=8)
                    fin_l = np.isfinite(lon_ref) & np.isfinite(lat_ref)
                    if not np.any(fin_l):
                        continue
                    # 0.25 deg (~27.8 km) wide 2-D buffer safely encloses GEDI's 4.2 km 8-beam swath AFTER all beams passed strict V3 validation.
                    near = np.where(
                        fin_l
                        & (lon_ref >= lon0 - 0.25)
                        & (lon_ref <= lon1 + 0.25)
                        & (lat_ref >= lat0 - 0.25)
                        & (lat_ref <= lat1 + 0.25)
                    )[0]
                    if len(near) == 0:
                        return title, yr, [], None
                    f0 = max(0.0, float(near[0]) / float(n0) - 0.03)
                    f1 = min(1.0, float(near[-1] + 1) / float(n0) + 0.03)
                    break

                for b in valid_beams:
                    grp = h5[b]
                    nb = int(grp["lon_lowestmode"].shape[0])
                    _, l4k, l2k = beam_has_required_gedi_fields(grp)
                    assert l4k is not None and l2k is not None
                    i0 = max(0, int(math.floor(f0 * nb)))
                    i1 = min(nb, int(math.ceil(f1 * nb)))
                    if i1 <= i0:
                        continue
                    lon_v = _fetch_h5_1d_window_parallel(grp["lon_lowestmode"], i0, i1, target_url, hdrs, session=sess, max_workers=4)
                    lat_v = _fetch_h5_1d_window_parallel(grp["lat_lowestmode"], i0, i1, target_url, hdrs, session=sess, max_workers=4)
                    in_rel = np.where((lon_v >= lon0) & (lon_v <= lon1) & (lat_v >= lat0) & (lat_v <= lat1))[0]
                    if len(in_rel) == 0:
                        continue
                    s0, s1 = i0 + int(in_rel[0]), i0 + int(in_rel[-1]) + 1
                    loc_i = in_rel - int(in_rel[0])
                    agbd = _fetch_h5_1d_window_parallel(grp["agbd"], s0, s1, target_url, hdrs, session=sess, max_workers=4)[loc_i].astype(np.float32)
                    agbd_se = _fetch_h5_1d_window_parallel(grp["agbd_se"], s0, s1, target_url, hdrs, session=sess, max_workers=4)[loc_i].astype(np.float32)
                    l4q = _fetch_h5_1d_window_parallel(grp[l4k], s0, s1, target_url, hdrs, session=sess, max_workers=4)[loc_i]
                    l2q = _fetch_h5_1d_window_parallel(grp[l2k], s0, s1, target_url, hdrs, session=sess, max_workers=4)[loc_i]
                    deg = _fetch_h5_1d_window_parallel(grp["degrade_flag"], s0, s1, target_url, hdrs, session=sess, max_workers=4)[loc_i]
                    ehi = _fetch_h5_1d_window_parallel(grp["elev_highestreturn"], s0, s1, target_url, hdrs, session=sess, max_workers=4)[loc_i].astype(np.float32)
                    elo = _fetch_h5_1d_window_parallel(grp["elev_lowestmode"], s0, s1, target_url, hdrs, session=sess, max_workers=4)[loc_i].astype(np.float32)
                    rh100 = ehi - elo
                    ok = gedi_shot_quality_mask(l4q, l2q, deg, agbd, agbd_se, rh100)
                    if not np.any(ok):
                        continue
                    ux, uy = tr_to_tile.transform(lon_v[in_rel[ok]], lat_v[in_rel[ok]])
                    cf, rf = inv_tr * (ux, uy)
                    ci = np.floor(cf).astype(np.int32)
                    ri = np.floor(rf).astype(np.int32)
                    for r_v, c_v, a_v, h_v in zip(ri.tolist(), ci.tolist(), agbd[ok].tolist(), rh100[ok].tolist()):
                        if 0 <= r_v < h and 0 <= c_v < w:
                            pts.append((r_v, c_v, float(a_v), float(h_v)))
        return title, yr, pts, None
    except Exception as exc:
        return title, yr, [], redact_url_secrets(f"gedi_error:{type(exc).__name__}:{exc}")
    finally:
        sess.close()


def fetch_gedi_l4a_v3_shots_for_tile(
    bbox_wgs84: tuple[float, float, float, float],
    dst_crs: Any,
    dst_tr: Affine,
    dst_shape: tuple[int, int],
    nasa_user: str,
    nasa_pass: str,
    max_granules: int = 4,
    mp_workers: int = 4,
) -> dict[str, Any]:
    """Stream quality-filtered NASA ``GEDI_L4A_AGB_Density_V3_2508`` waveform LiDAR biomass & RH100 shots."""
    lon0, lat0, lon1, lat1 = bbox_wgs84
    agbd_grid = np.full(dst_shape, np.nan, dtype=np.float32)
    rh100_grid = np.full(dst_shape, np.nan, dtype=np.float32)

    r = requests.get(
        CMR_GRANULES_URL,
        params={
            "short_name": "GEDI_L4A_AGB_Density_V3_2508",
            "bounding_box": f"{lon0},{lat0},{lon1},{lat1}",
            "page_size": 25,
            "sort_key": "-start_date",
        },
        timeout=25,
    )
    r.raise_for_status()
    all_entries = r.json().get("feed", {}).get("entry", [])
    entries = all_entries[:max_granules]
    beyond_cap_ids = [str(e.get("title") or "") for e in all_entries[max_granules:]]

    pixel_shots: dict[tuple[int, int], list[tuple[float, float]]] = {}
    used_granules: list[str] = []
    zero_shot_granules: list[str] = []
    failed_granules: list[dict[str, str]] = []
    unprocessed_after_quota: list[str] = []
    years: list[int] = []
    granules_processed = 0

    if entries:
        crs_str = str(dst_crs)
        tasks = [(ent, bbox_wgs84, crs_str, dst_tr, dst_shape, nasa_user, nasa_pass) for ent in entries]
        batch_w = max(1, min(mp_workers, len(tasks)))
        next_idx = 0
        for st_i in range(0, len(tasks), batch_w):
            chunk_t = tasks[st_i : st_i + batch_w]
            next_idx = st_i + len(chunk_t)
            if len(chunk_t) == 1:
                results = [_mp_read_gedi(chunk_t[0])]
            else:
                with ThreadPoolExecutor(max_workers=len(chunk_t)) as pool:
                    results = list(pool.map(_mp_read_gedi, chunk_t))
            granules_processed += len(results)
            for title, yr, pts, err in results:
                if err is not None:
                    failed_granules.append({"granule_id": title, "reason": err})
                    continue
                if pts:
                    used_granules.append(title)
                    if yr is not None:
                        years.append(yr)
                    for r_v, c_v, a_v, h_v in pts:
                        pixel_shots.setdefault((r_v, c_v), []).append((a_v, h_v))
                else:
                    zero_shot_granules.append(title)
            if len(pixel_shots) >= 180:
                break
        if next_idx < len(tasks):
            unprocessed_after_quota = [str(t[0].get("title") or "") for t in tasks[next_idx:]]

    for (r_v, c_v), vals in pixel_shots.items():
        agbd_grid[r_v, c_v] = float(np.median([x[0] for x in vals]))
        rh100_grid[r_v, c_v] = float(np.median([x[1] for x in vals]))

    raw_fp_total = int(sum(len(vals) for vals in pixel_shots.values()))
    return {
        "agbd_mgha": agbd_grid,
        "rh100_m": rh100_grid,
        "meta": {
            "collection": "GEDI_L4A_AGB_Density_V3_2508",
            "quality_filter": "strict_non_permissive_fields_required: l4a_quality_flag_rel3==1 & l2a_quality_flag_rel3==1 & degrade_flag==0 & 0<=agbd<=600 & agbd_se>=0 & 0<=rel_se<=0.75",
            "height_definition": "elev_highestreturn_minus_elev_lowestmode",
            "footprint_support_m": 25.0,
            "cmr_page_size": 25,
            "cmr_entries_returned": len(all_entries),
            "cmr_page_cap_reached": bool(len(all_entries) >= 25),
            "candidate_slice_count": len(entries),
            "granules_processed": int(granules_processed),
            "granules_with_shots": len(used_granules),
            "used_granule_ids": used_granules,
            "zero_in_tile_shot_granules_count": len(zero_shot_granules),
            "zero_in_tile_shot_granule_ids": zero_shot_granules,
            "unprocessed_after_pixel_quota_count": len(unprocessed_after_quota),
            "unprocessed_after_pixel_quota_granule_ids": unprocessed_after_quota,
            "unselected_beyond_granule_cap_count": len(beyond_cap_ids),
            "unselected_beyond_granule_cap_granule_ids": beyond_cap_ids,
            "raw_quality_filtered_footprints": raw_fp_total,
            "unique_10m_pixels": len(pixel_shots),
            "orbit_year_min": min(years) if years else None,
            "orbit_year_max": max(years) if years else None,
            "failed_granules_count": len(failed_granules),
            "failed_granules": failed_granules,
        },
    }


def _parse_uscrn_yyyymmdd_hhmm(date_s: str, time_s: str) -> datetime | None:
    if len(date_s) != 8 or not date_s.isdigit() or len(time_s) != 4 or not time_s.isdigit():
        return None
    hh = int(time_s[:2])
    mm = int(time_s[2:])
    try:
        base = datetime.strptime(date_s, "%Y%m%d").replace(tzinfo=timezone.utc)
        if hh == 24 and mm == 0:
            return base + timedelta(days=1)
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return base.replace(hour=hh, minute=mm)
    except Exception:
        return None
    return None


def parse_noaa_uscrn_hourly_utc_text(raw_text: str, station_slug: str, url: str = "") -> dict[str, Any]:
    """Parse official NOAA USCRN 2026 ``hourly02`` (``CRNH0203``) UTC-timestamped 5/10/20 cm soil moisture.

    Enforces fail-closed file-wide station-identity invariance BEFORE measurement parsing: raises
    ``ValueError`` on any malformed identity field, short row, bad timestamp, non-numeric sensor value,
    or mismatched WBAN / ``(lon, lat)`` (``> 1e-6 deg``) anywhere in the file.
    """
    records: list[dict[str, Any]] = []
    first_wban: str | None = None
    first_lon: float | None = None
    first_lat: float | None = None
    nul_corrupted_records_skipped = 0
    nul_corrupted_line_numbers: list[int] = []
    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        if "\x00" in line:
            if not line.startswith("\x00"):
                raise ValueError(
                    f"Interior NUL byte corruption on NOAA CRNH0203 row {lineno} for {station_slug}"
                )
            stripped = line.lstrip("\x00")
            n_nuls = len(line) - len(stripped)
            if (
                "\x00" in stripped
                or (stripped and n_nuls % 244 != 0)
                or (not stripped and n_nuls % 243 != 0 and n_nuls % 244 != 0)
            ):
                raise ValueError(
                    f"Non-record-aligned NUL byte corruption ({n_nuls} bytes) on NOAA CRNH0203 row {lineno} for {station_slug}"
                )
            nul_corrupted_records_skipped += max(1, n_nuls // 244)
            nul_corrupted_line_numbers.append(int(lineno))
            if not stripped.strip():
                continue
            line = stripped
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 36:
            raise ValueError(
                f"Malformed NOAA CRNH0203 row {lineno} (<36 fields) for {station_slug}: {line[:80]!r}"
            )
        raw_wban = str(parts[0]).strip()
        if not raw_wban.isdigit() or not (1 <= len(raw_wban) <= 5):
            raise ValueError(
                f"Malformed WBAN identity on NOAA CRNH0203 row {lineno} for {station_slug}: {raw_wban!r}"
            )
        row_wban = raw_wban.zfill(5)
        try:
            row_lon, row_lat = float(parts[6]), float(parts[7])
        except Exception as exc:
            raise ValueError(
                f"Malformed coordinates on NOAA CRNH0203 row {lineno} for {station_slug}: ({parts[6]!r}, {parts[7]!r})"
            ) from exc
        if not (math.isfinite(row_lon) and math.isfinite(row_lat) and -180.0 <= row_lon <= 180.0 and -90.0 <= row_lat <= 90.0):
            raise ValueError(
                f"Out-of-range coordinates on NOAA CRNH0203 row {lineno} for {station_slug}: ({row_lon}, {row_lat})"
            )
        if first_wban is None:
            first_wban = row_wban
            first_lon = row_lon
            first_lat = row_lat
        else:
            assert first_lon is not None and first_lat is not None
            if row_wban != first_wban:
                raise ValueError(
                    f"Inconsistent WBAN inside NOAA CRNH0203 file for {station_slug} at row {lineno}: "
                    f"first={first_wban!r} vs row={row_wban!r}"
                )
            if abs(row_lon - first_lon) > 1e-6 or abs(row_lat - first_lat) > 1e-6:
                raise ValueError(
                    f"Inconsistent coordinates inside NOAA CRNH0203 file for {station_slug} at row {lineno}: "
                    f"first=({first_lon}, {first_lat}) vs row=({row_lon}, {row_lat})"
                )
        dt_utc = _parse_uscrn_yyyymmdd_hhmm(parts[1], parts[2])
        if dt_utc is None:
            raise ValueError(
                f"Malformed UTC timestamp on NOAA CRNH0203 row {lineno} for {station_slug}: {parts[1]!r} {parts[2]!r}"
            )
        dt_lst = _parse_uscrn_yyyymmdd_hhmm(parts[3], parts[4])
        try:
            sm5 = float(parts[28])
            sm10 = float(parts[29])
            sm20 = float(parts[30])
            st5 = float(parts[33])
            st10 = float(parts[34])
            st20 = float(parts[35])
        except Exception as exc:
            raise ValueError(
                f"Malformed soil measurement on NOAA CRNH0203 row {lineno} for {station_slug}: {exc}"
            ) from exc
        ok5 = (0.005 < sm5 < 0.75) and (st5 > 1.0)
        ok10 = (0.005 < sm10 < 0.75) and (st10 > 1.0)
        ok20 = (0.005 < sm20 < 0.75) and (st20 > 1.0)
        if ok5 or ok10:
            records.append(
                {
                    "utc_epoch": float(dt_utc.timestamp()),
                    "utc_iso": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "lst_iso": dt_lst.strftime("%Y-%m-%dT%H:%M") if dt_lst is not None else f"{parts[3]}T{parts[4]}",
                    "sm5": sm5 if ok5 else float("nan"),
                    "sm10": sm10 if ok10 else float("nan"),
                    "sm20": sm20 if ok20 else float("nan"),
                    "st5": st5,
                }
            )
    records.sort(key=lambda r: r["utc_epoch"])
    lon_out = first_lon if first_lon is not None else float("nan")
    lat_out = first_lat if first_lat is not None else float("nan")
    return {
        "station_slug": station_slug,
        "wban": first_wban or "",
        "lon": lon_out,
        "lat": lat_out,
        "crnh0203_rounded_lon": lon_out,
        "crnh0203_rounded_lat": lat_out,
        "nul_corrupted_records_skipped": nul_corrupted_records_skipped,
        "nul_corrupted_line_numbers": nul_corrupted_line_numbers,
        "hourly": records,
        "url": url,
    }


def fetch_noaa_uscrn_2026_hourly_utc(station_slug: str) -> dict[str, Any]:
    """Download and parse official NOAA USCRN 2026 ``hourly02`` (``CRNH0203``) exact-UTC calibrated soil moisture."""
    url = f"{USCRN_HOURLY_2026_BASE}/CRNH0203-2026-{station_slug}.txt"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return parse_noaa_uscrn_hourly_utc_text(r.text, station_slug=station_slug, url=url)


def ensure_uscrn_noaa_source_receipts(
    repo_root: Path,
    active_slugs: list[str] | None = None,
    force: bool = False,
) -> Path:
    """Persist verbatim NOAA HOMR, GHCND station-list, and matched CRNH0203 raw-line receipts for offline auditing."""
    from .sidecar_catalog import GLOBAL_12_USCRN_SITES

    campaign_dir = Path(repo_root) / ".local" / "india_campaign"
    uscrn_dir = campaign_dir / "uscrn_shards"
    out_p = campaign_dir / "uscrn_noaa_source_receipts.json"

    if active_slugs is None:
        active_slugs = sorted(p.stem for p in uscrn_dir.glob("*.json"))
    active_set = set(active_slugs)

    existing: dict[str, Any] = {}
    if not force and out_p.is_file():
        try:
            existing = json.loads(out_p.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    stations_out: dict[str, Any] = dict(existing.get("stations") or {})
    need_ghcnd = False
    for spec in GLOBAL_12_USCRN_SITES:
        rec = stations_out.get(spec.station_slug)
        if not rec or not rec.get("homr_location_excerpt") or not rec.get("ghcnd_stations_line"):
            need_ghcnd = True
            break

    ghcnd_lines_by_id: dict[str, str] = {}
    ghcnd_url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt"
    if need_ghcnd:
        r_gh = requests.get(ghcnd_url, timeout=45)
        r_gh.raise_for_status()
        wanted_ids = {s.ghcnd_id for s in GLOBAL_12_USCRN_SITES if s.ghcnd_id}
        for ln in r_gh.text.splitlines():
            if len(ln) >= 11:
                sid = ln[:11].strip()
                if sid in wanted_ids:
                    ghcnd_lines_by_id[sid] = ln

    changed = False
    for spec in GLOBAL_12_USCRN_SITES:
        rec = dict(stations_out.get(spec.station_slug) or {})
        if force or not rec.get("homr_location_excerpt") or not rec.get("ghcnd_stations_line"):
            homr_url = f"https://www.ncei.noaa.gov/access/homr/services/station/search?qid=WBAN:{spec.wban}"
            r_h = requests.get(homr_url, timeout=30)
            r_h.raise_for_status()
            raw_h = r_h.content
            h_doc = r_h.json()
            st_list = (h_doc.get("stationCollection") or {}).get("stations") or []
            if not st_list:
                raise RuntimeError(f"NOAA HOMR returned no station for WBAN:{spec.wban} ({spec.station_slug})")
            st0 = st_list[0]
            loc = st0.get("location") or {}
            hdr = st0.get("header") or {}
            rec.update(
                {
                    "station_slug": spec.station_slug,
                    "wban": spec.wban,
                    "ghcnd_id": spec.ghcnd_id,
                    "catalog_lon": float(spec.lon),
                    "catalog_lat": float(spec.lat),
                    "coord_source": spec.coord_source,
                    "homr_query_url": homr_url,
                    "homr_http_status": int(r_h.status_code),
                    "homr_raw_sha256": hashlib.sha256(raw_h).hexdigest(),
                    "homr_location_excerpt": {
                        "ncdcStnId": st0.get("ncdcStnId"),
                        "header": hdr,
                        "identifiers": st0.get("identifiers"),
                        "latLonPairs": loc.get("latLonPairs"),
                        "elevations": loc.get("elevations"),
                    },
                    "ghcnd_stations_line": ghcnd_lines_by_id.get(spec.ghcnd_id, rec.get("ghcnd_stations_line", "")),
                }
            )
            changed = True

        if spec.station_slug in active_set:
            meta_p = uscrn_dir / f"{spec.station_slug}.json"
            if meta_p.is_file():
                um = json.loads(meta_p.read_text(encoding="utf-8"))
                ov_utcs = list(um.get("overpass_uscrn_utc") or [])
                prev_rows = rec.get("matched_overpass_rows") or []
                prev_utcs = [str(x.get("utc_iso")) for x in prev_rows]
                if force or prev_utcs != ov_utcs or not rec.get("crnh0203_sha256"):
                    crnh_url = f"{USCRN_HOURLY_2026_BASE}/CRNH0203-2026-{spec.station_slug}.txt"
                    r_c = requests.get(crnh_url, timeout=45)
                    r_c.raise_for_status()
                    raw_bytes = r_c.content
                    raw_text = r_c.text
                    # Validate file-wide station identity invariance via hardened parser
                    parsed_crnh = parse_noaa_uscrn_hourly_utc_text(raw_text, station_slug=spec.station_slug, url=crnh_url)
                    lines = raw_text.splitlines()
                    by_utc: dict[str, tuple[int, str]] = {}
                    for idx_1, ln in enumerate(lines, start=1):
                        ln_clean = ln.lstrip("\x00") if ln.startswith("\x00") else ln
                        pts = ln_clean.split()
                        if len(pts) < 36:
                            continue
                        dt_u = _parse_uscrn_yyyymmdd_hhmm(pts[1], pts[2])
                        if dt_u is None:
                            continue
                        by_utc[dt_u.strftime("%Y-%m-%dT%H:%M:%SZ")] = (idx_1, ln_clean)
                    matched_rows: list[dict[str, Any]] = []
                    for oi, u_iso in enumerate(ov_utcs):
                        if u_iso not in by_utc:
                            raise RuntimeError(f"Matched UTC row {u_iso!r} not found in live {crnh_url}")
                        ln_no, raw_ln = by_utc[u_iso]
                        matched_rows.append(
                            {
                                "overpass_index": oi,
                                "line_number_1based": int(ln_no),
                                "utc_iso": u_iso,
                                "raw_line": raw_ln,
                            }
                        )
                    rec.update(
                        {
                            "crnh0203_url": crnh_url,
                            "crnh0203_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                            "crnh0203_byte_size": int(len(raw_bytes)),
                            "crnh0203_line_count": int(len(lines)),
                            "crnh0203_nul_corrupted_records_skipped": int(parsed_crnh["nul_corrupted_records_skipped"]),
                            "crnh0203_nul_corrupted_line_numbers": list(parsed_crnh["nul_corrupted_line_numbers"]),
                            "matched_overpass_rows": matched_rows,
                        }
                    )
                    changed = True

        stations_out[spec.station_slug] = rec

    if changed or not out_p.is_file():
        payload = {
            "schema": "uscrn_noaa_source_receipts_v1",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "homr_api_url_template": "https://www.ncei.noaa.gov/access/homr/services/station/search?qid=WBAN:{wban}",
            "ghcnd_stations_url": ghcnd_url,
            "crnh0203_base_url": USCRN_HOURLY_2026_BASE,
            "stations": stations_out,
        }
        tmp_p = out_p.with_suffix(".tmp.json")
        tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp_p.replace(out_p)
    return out_p


def _stream_mandatory_wc_jrc(
    bbox_wgs84: tuple[float, float, float, float],
    dst_crs: Any,
    dst_tr: Affine,
    dst_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, str]:
    lon0, lat0, lon1, lat1 = bbox_wgs84
    mid_lon, mid_lat = 0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_TIMEOUT": "25",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_MULTIRANGE": "YES",
    }
    pad = 0.015
    with rasterio.Env(**gdal_env):
        with rasterio.open(worldcover_cog_url(mid_lon, mid_lat)) as ds:
            win = _integer_aligned_window(ds, lon0 - pad, lat0 - pad, lon1 + pad, lat1 + pad)
            if win is None:
                raise RuntimeError(f"Empty WorldCover window for {bbox_wgs84}")
            src = ds.read(1, window=win).astype(np.uint8)
            wc = np.zeros(dst_shape, dtype=np.uint8)
            reproject(
                source=src, destination=wc, src_transform=ds.window_transform(win), src_crs=ds.crs,
                dst_transform=dst_tr, dst_crs=dst_crs, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0,
            )
        if int((wc > 0).sum()) == 0:
            raise RuntimeError(f"Mandatory WorldCover COG returned 0 valid pixels for {bbox_wgs84}")

        jrc_urls = jrc_gsw_v15_cog_urls(mid_lon, mid_lat)
        used_jrc_url = ""
        last_jrc_err: Exception | None = None
        jrc = np.full(dst_shape, 255, dtype=np.uint8)
        for cand_url in jrc_urls:
            try:
                with rasterio.open(cand_url) as ds:
                    win = _integer_aligned_window(ds, lon0 - pad, lat0 - pad, lon1 + pad, lat1 + pad)
                    if win is None:
                        raise RuntimeError(f"Empty JRC GSW v1.5 window for {bbox_wgs84}")
                    src = ds.read(1, window=win).astype(np.uint8)
                    jrc = np.full(dst_shape, 255, dtype=np.uint8)
                    reproject(
                        source=src, destination=jrc, src_transform=ds.window_transform(win), src_crs=ds.crs,
                        dst_transform=dst_tr, dst_crs=dst_crs, resampling=Resampling.nearest, src_nodata=255, dst_nodata=255,
                    )
                    jrc = np.where(jrc <= 100, jrc, 255).astype(np.uint8)
                used_jrc_url = cand_url
                break
            except Exception as exc:
                last_jrc_err = exc
        if not used_jrc_url:
            raise RuntimeError(f"Mandatory JRC GSW v1.5 COG failed on all mirrors for {bbox_wgs84}: {last_jrc_err}")
        if int((jrc <= 100).sum()) == 0:
            raise RuntimeError(f"Mandatory JRC GSW v1.5 COG returned 0 valid pixels for {bbox_wgs84}")
    return wc, jrc, used_jrc_url


class Nisar2026StudyStreamer:
    """Streams real 2026 NISAR + 2026 TESSERA v2.0 + GEDI L4A V3 + NOAA USCRN 2026 shards."""

    def __init__(
        self,
        repo_root: Path,
        nasa_user: str,
        nasa_pass: str,
        governor: AdaptiveHardwareGovernor | None = None,
        campaign_dir: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.nasa_user = nasa_user
        self.nasa_pass = nasa_pass
        self.governor = governor or AdaptiveHardwareGovernor()
        self.campaign_dir = (
            Path(campaign_dir)
            if campaign_dir is not None
            else (self.repo_root / ".local" / "india_campaign")
        )
        self.shards_dir = self.campaign_dir / "shards"
        self.uscrn_dir = self.campaign_dir / "uscrn_shards"
        self.gt_dir = self.repo_root / ".local" / "public_gt_cache"
        self.weights_dir = self.repo_root / ".local" / "upstream_tessera_weights"
        if campaign_dir is None:
            self.shards_dir.mkdir(parents=True, exist_ok=True)
            self.uscrn_dir.mkdir(parents=True, exist_ok=True)
        self.sas_cache: dict[str, tuple[float, str]] = {}

        self._indiasat_polys = load_indiasat_manual_polygons(self.gt_dir / "indiasat_traindata_14_may.zip")
        self._afn_index: dict[str, list[str]] | None = None

    def _ensure_afn_index(self) -> dict[str, list[str]]:
        zp = self.gt_dir / "agrifieldnet-india.zip"
        if not zp.is_file():
            raise FileNotFoundError(f"Mandatory AgriFieldNet archive missing: {zp}")
        archive_sha256 = _file_sha256(zp)
        with zipfile.ZipFile(zp, "r") as zf:
            # Strictly admit ONLY crop label rasters (label.tif), NEVER field_id.tif or s2.tif!
            archive_tifs = sorted(n for n in zf.namelist() if Path(n).name.lower() == "label.tif")
        archive_tif_set = set(archive_tifs)
        if self._afn_index is not None and getattr(self, "_afn_index_archive_sha256", None) == archive_sha256:
            return self._afn_index
        cache_p = self.campaign_dir / "afn_tile_index.json"
        if cache_p.is_file():
            try:
                raw_idx = json.loads(cache_p.read_text(encoding="utf-8"))
                by_tile_c = raw_idx.get("by_tile") if isinstance(raw_idx, dict) else None
                if (
                    isinstance(raw_idx, dict)
                    and raw_idx.get("_schema") == AFN_INDEX_SCHEMA
                    and raw_idx.get("archive_sha256") == archive_sha256
                    and isinstance(by_tile_c, dict)
                    and type(raw_idx.get("failed_chips_count")) is int
                    and raw_idx.get("failed_chips_count") == 0
                    and type(raw_idx.get("total_label_chips_indexed")) is int
                    and raw_idx.get("total_label_chips_indexed") == len(archive_tifs)
                    and raw_idx.get("all_archive_label_chips") == archive_tifs
                    and all(
                        isinstance(v, list) and all(isinstance(nm, str) and nm in archive_tif_set for nm in v)
                        for v in by_tile_c.values()
                    )
                ):
                    self._afn_index = by_tile_c
                    self._afn_index_archive_sha256 = archive_sha256
                    return self._afn_index
            except Exception:
                pass
        by_tile: dict[str, list[str]] = {}
        total_chips = len(archive_tifs)
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in archive_tifs:
                try:
                    with rasterio.io.MemoryFile(zf.read(nm)) as mem:
                        with mem.open() as ds:
                            cx = 0.5 * (ds.bounds.left + ds.bounds.right)
                            cy = 0.5 * (ds.bounds.bottom + ds.bounds.top)
                            lon, lat = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True).transform(cx, cy)
                            if 68.0 <= lon <= 97.5 and 6.5 <= lat <= 37.0:
                                glon = round(math.floor(lon * 10.0) / 10.0 + 0.05, 2)
                                glat = round(math.floor(lat * 10.0) / 10.0 + 0.05, 2)
                                by_tile.setdefault(f"grid_{glon:.2f}_{glat:.2f}", []).append(nm)
                except Exception as exc:
                    raise RuntimeError(f"Unreadable AgriFieldNet label.tif chip {nm!r}: {exc}") from exc
        tmp_idx = cache_p.with_suffix(".tmp.json")
        tmp_idx.write_text(
            json.dumps(
                {
                    "_schema": AFN_INDEX_SCHEMA,
                    "archive_sha256": archive_sha256,
                    "total_label_chips_indexed": total_chips,
                    "in_india_bounds_chips_count": sum(len(v) for v in by_tile.values()),
                    "failed_chips_count": 0,
                    "all_archive_label_chips": archive_tifs,
                    "by_tile": by_tile,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        tmp_idx.replace(cache_p)
        self._afn_index = by_tile
        self._afn_index_archive_sha256 = archive_sha256
        return by_tile

    def _rasterize_india_polygons(
        self, spec: IndiaSiteSpec, dst_crs: Any, dst_tr: Affine, dst_shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        lon0, lat0, lon1, lat1 = spec.bbox_wgs84
        tr_to_tile = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True).transform

        isat_r = np.zeros(dst_shape, dtype=np.uint8)
        ov_i = [p for p in self._indiasat_polys if p["bbox"][2] >= lon0 and p["bbox"][0] <= lon1 and p["bbox"][3] >= lat0 and p["bbox"][1] <= lat1]
        if ov_i:
            isat_r = rasterize([(shp_transform(tr_to_tile, p["geometry"]), int(p["class_id"])) for p in ov_i], out_shape=dst_shape, transform=dst_tr, fill=0, dtype=np.uint8)

        afn_r = np.zeros(dst_shape, dtype=np.uint8)
        zp = self.gt_dir / "agrifieldnet-india.zip"
        if not zp.is_file():
            raise FileNotFoundError(f"Mandatory AgriFieldNet archive missing: {zp}")
        chips = self._ensure_afn_index().get(spec.tile_name) or []
        if chips:
            valid_c = list(AGRIFIELDNET_CROP_NAMES.keys())
            with zipfile.ZipFile(zp, "r") as zf:
                for nm in chips:
                    try:
                        with rasterio.io.MemoryFile(zf.read(nm)) as mem:
                            with mem.open() as ds:
                                dst_c = np.zeros(dst_shape, dtype=np.int32)
                                reproject(
                                    source=ds.read(1).astype(np.int32), destination=dst_c,
                                    src_transform=ds.transform, src_crs=ds.crs,
                                    dst_transform=dst_tr, dst_crs=dst_crs, resampling=Resampling.nearest,
                                    src_nodata=0, dst_nodata=0,
                                )
                                ok_c = np.isin(dst_c, valid_c)
                                afn_r = np.where((afn_r == 0) & ok_c, dst_c.astype(np.uint8), afn_r)
                    except Exception as exc:
                        raise RuntimeError(f"Failed rasterizing AgriFieldNet chip {nm!r} for {spec.tile_name}: {exc}") from exc
        afn_audit = {
            "matched_label_chips": list(chips),
            "matched_label_chips_count": len(chips),
            "failed_chips_count": 0,
        }
        return afn_r, isat_r, afn_audit

    def _validate_india_cache(
        self,
        shard_p: Path,
        meta_p: Path,
        spec: IndiaSiteSpec | None = None,
    ) -> dict[str, Any] | None:
        if not (shard_p.is_file() and meta_p.is_file()):
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if (
                meta.get("schema_version") != SCHEMA_VERSION_V040
                or meta.get("tile_name") != shard_p.stem
                or meta.get("exact_bilinear_support_enforced") is not True
                or meta.get("jrc_gsw_version") != JRC_GSW_VERSION
                or not isinstance(meta.get("shard_npz_sha256"), str)
                or meta.get("shard_npz_sha256") != _file_sha256(shard_p)
            ):
                return None
            m_lon = float(meta.get("lon", float("nan")))
            m_lat = float(meta.get("lat", float("nan")))
            if not (math.isfinite(m_lon) and math.isfinite(m_lat)):
                return None
            if spec is not None:
                if (
                    meta.get("site_id") != spec.site_id
                    or meta.get("tile_name") != spec.tile_name
                    or meta.get("split") != spec.split
                    or meta.get("state") != spec.state
                    or meta.get("stratum") != spec.stratum
                    or abs(m_lon - float(spec.lon)) > 1e-6
                    or abs(m_lat - float(spec.lat)) > 1e-6
                ):
                    return None
            v2m = meta.get("tessera_v2_2026") or {}
            if (
                v2m.get("computed") is not True
                or v2m.get("s1_joint_pol_validity_enforced") is not True
                or v2m.get("scene_selection_label_blind") is not True
            ):
                return None
            for vk in ("v2_2B_S", "v2_2B_L"):
                if (v2m.get("checkpoint_sha256") or {}).get(vk) != EXPECTED_V2_STUDENT_SHA256[vk]:
                    return None
            n_exp = meta.get("sampled_pixels")
            if type(n_exp) is not int or n_exp < 400 or int((meta.get("nisar_gcov_2026") or {}).get("passes_accepted", 0)) < 5:
                return None
            req = [
                "gcov_seq", "gcov_meta", "gunw_feat", "gunw_feat_monsoon",
                "gunw_pair_coherence", "gunw_pair_doys", "nisar_stats_12d",
                "ssl_uniform_mask",
                "emb_v2_2B_S_full2026", "emb_v2_2B_L_full2026",
                "emb_v2_2B_L_monsoon_s1only", "emb_v2_2B_L_monsoon_le1s2", "emb_v2_2B_L_monsoon_natural",
                "v2_s2_clear_full", "v2_s1_obs_full", "v2_s2_clear_monsoon", "v2_s2_clear_monsoon_le1s2", "v2_s1_obs_monsoon",
                "worldcover", "jrc_occ", "gedi_agbd", "gedi_rh100", "afn_crop", "indiasat_cls",
            ]
            with np.load(shard_p) as zc:
                if not all(k in zc.files for k in req) or len(zc["emb_v2_2B_L_full2026"]) != n_exp:
                    return None
                if int((zc["ssl_uniform_mask"] > 0).sum()) < 5000:
                    return None
                seq_c = zc["gcov_seq"].astype(np.float32)
                if not np.isfinite(seq_c).all() or float(np.std(seq_c)) < 1e-3:
                    return None
                for ek in ("emb_v2_2B_S_full2026", "emb_v2_2B_L_full2026"):
                    ev = zc[ek].astype(np.float32)
                    norms = np.linalg.norm(ev, axis=-1)
                    if ev.shape != (n_exp, 128) or not np.isfinite(ev).all() or not np.all((norms > 0.95) & (norms < 1.05)):
                        return None
                if int((zc["worldcover"] > 0).sum()) != int(meta.get("worldcover_valid_px", -1)):
                    return None
                if int((zc["jrc_occ"] <= 100).sum()) != int(meta.get("jrc_valid_px", -1)):
                    return None
            return meta
        except Exception:
            return None

    def build_india_shard(
        self,
        spec: IndiaSiteSpec,
        max_pixels: int = 10_000,
        max_gcov_passes: int = 8,
        max_gunw_pairs: int = 4,
        force: bool = False,
        seed: int = 42,
        mp_workers: int = 4,
    ) -> dict[str, Any]:
        """Build one spatially separated Indian real-2026-NISAR + 2026-TESSERA-v2.0 + GEDI-L4A-V3 shard."""
        shard_p = self.shards_dir / f"{spec.tile_name}.npz"
        meta_p = self.shards_dir / f"{spec.tile_name}.json"
        if not force:
            cached = self._validate_india_cache(shard_p, meta_p, spec=spec)
            if cached is not None:
                return cached

        t0 = time.perf_counter()
        self.governor.wait_for_headroom(require_cuda=False, max_wait_sec=45.0)
        crs, tr, (h, w), bbox = build_utm_10m_tile_grid(spec.lon, spec.lat, half_deg=0.05, pixel_m=10.0)

        # 1. Real 2026 NASA NISAR_L2_GCOV_V1 + PROVISIONAL_V1 strictly filtered to DHDH/QPDH (HHHH + HVHV!)
        gcov_v1, rej_gcov_v1, qaud_gcov_v1 = search_cmr_nisar_granules_with_audit("NISAR_L2_GCOV_V1", bbox, max_items=80)
        gcov_pr, rej_gcov_pr, qaud_gcov_pr = search_cmr_nisar_granules_with_audit("NISAR_L2_GCOV_PROVISIONAL_V1", bbox, max_items=80)
        fail_gcov: list[dict[str, str]] = list(rej_gcov_v1) + list(rej_gcov_pr)
        dedup_gcov: list[dict[str, str]] = []
        by_date: dict[str, dict[str, Any]] = {}
        for g in gcov_pr + gcov_v1:
            if g["pol_code"] not in ("DHDH", "QPDH"):
                fail_gcov.append({"granule_id": g["granule_id"], "reason": f"prefilter_unsupported_pol:{g['pol_code']}"})
                continue
            if g["date_str"] in by_date:
                prev_g = by_date[g["date_str"]]
                dedup_gcov.append({"granule_id": prev_g["granule_id"], "reason": f"deduplicated_same_date_superseded_by:{g['granule_id']}"})
            by_date[g["date_str"]] = g  # V1 overrides provisional on identical date

        dts = sorted(by_date.keys())
        if len(dts) < 5:
            raise RuntimeError(f"Tile {spec.tile_name} has only {len(dts)} DHDH/QPDH 2026 NISAR dates (min 5)")
        pool_n = min(len(dts), max_gcov_passes + 6)
        cands = [by_date[dts[i]] for i in sorted(set(np.linspace(0, len(dts) - 1, pool_n).astype(int).tolist()))]
        if len(cands) > max_gcov_passes:
            p_set = set(np.linspace(0, len(cands) - 1, max_gcov_passes).astype(int).tolist())
            prim_g = [cands[i] for i in range(len(cands)) if i in p_set]
            back_g = [cands[i] for i in range(len(cands)) if i not in p_set]
        else:
            prim_g, back_g = cands, []

        crs_str = str(crs)
        acc_gcov: list[tuple[dict[str, Any], dict[str, Any]]] = []
        attempted_gcov_ids: set[str] = {g["granule_id"] for g in prim_g}
        prim_tasks = [(g, self.nasa_user, self.nasa_pass, crs_str, tr, (h, w), bbox, 0.012) for g in prim_g]
        with ThreadPoolExecutor(max_workers=min(max(1, mp_workers), max(1, len(prim_tasks)))) as pool:
            for g, res, err in pool.map(_mp_fetch_gcov, prim_tasks):
                if res is not None and res["valid_fraction"] >= 0.40:
                    acc_gcov.append((g, res))
                else:
                    fail_gcov.append({"granule_id": g["granule_id"], "reason": redact_url_secrets(err or f"low_cov_{res['valid_fraction'] if res else 0}")})
        for g in back_g:
            if len(acc_gcov) >= max_gcov_passes:
                break
            attempted_gcov_ids.add(g["granule_id"])
            _, res, err = _mp_fetch_gcov((g, self.nasa_user, self.nasa_pass, crs_str, tr, (h, w), bbox, 0.012))
            if res is not None and res["valid_fraction"] >= 0.40:
                acc_gcov.append((g, res))
            else:
                fail_gcov.append({"granule_id": g["granule_id"], "reason": redact_url_secrets(err or f"low_cov_{res['valid_fraction'] if res else 0}")})
        acc_gcov.sort(key=lambda it: (it[0]["doy"], it[0]["granule_id"]))
        unselected_gcov_ids = [by_date[d]["granule_id"] for d in dts if by_date[d]["granule_id"] not in attempted_gcov_ids]
        if len(acc_gcov) < 5:
            raise RuntimeError(f"Tile {spec.tile_name} yielded only {len(acc_gcov)} valid 2026 NISAR GCOV passes (min 5)")

        cnt_hw = np.zeros((h, w), dtype=np.int32)
        for _g, res in acc_gcov:
            cnt_hw += res["valid_mask"].astype(np.int32)
        min_req = min(5, len(acc_gcov))
        # Pure radar-geometric validity (drawn physically BEFORE opening ANY downstream label layer!)
        nisar_valid_hw = cnt_hw >= min_req
        if int(nisar_valid_hw.sum()) < 5000:
            raise RuntimeError(f"Tile {spec.tile_name} has only {int(nisar_valid_hw.sum())} pixels with >= {min_req} valid NISAR passes (min 5000)")

        # Pool A (ssl_uniform_mask == 1): 7,000 purely uniform unlabeled NISAR-valid pixels (physically drawn BEFORE labels!)
        salt = int.from_bytes(hashlib.sha256(spec.tile_name.encode("utf-8")).digest()[:4], "little") % 100_000
        rng_ssl = np.random.default_rng(seed + salt)
        uy_all, ux_all = np.where(nisar_valid_hw)
        n_ssl_target = min(7000, max_pixels, len(uy_all))
        ssl_ch = rng_ssl.choice(len(uy_all), size=n_ssl_target, replace=False)
        ssl_pool_2d = np.zeros((h, w), dtype=bool)
        ssl_pool_2d[uy_all[ssl_ch], ux_all[ssl_ch]] = True

        # 2. Real 2026-only NISAR_L2_GUNW_PROVISIONAL_V1 repeat-pass coherence (BOTH endpoints strictly in 2026!)
        gunw_all, rej_gunw_cmr, qaud_gunw = search_cmr_nisar_granules_with_audit("NISAR_L2_GUNW_PROVISIONAL_V1", bbox, max_items=80)
        fail_gunw: list[dict[str, str]] = list(rej_gunw_cmr)
        dedup_gunw: list[dict[str, str]] = []
        gw_2026_cands: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for g in gunw_all:
            win = parse_nisar_gunw_pair_window(g["granule_id"])
            if win is None:
                fail_gunw.append({"granule_id": g["granule_id"], "reason": "unparseable_gunw_window"})
                continue
            if not (win["ref_year"] == 2026 and win["ref_end_year"] == 2026 and win["sec_year"] == 2026 and win["sec_end_year"] == 2026):
                fail_gunw.append({"granule_id": g["granule_id"], "reason": f"cross_year_non_2026_endpoint:{win['ref_date']}_{win['sec_date']}"})
                continue
            gw_2026_cands.append((g, win))

        # Deduplicate by (ref_date, sec_date) preferring shorter temporal baseline <= 36d, evenly spaced across 2026
        by_gw: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for g, win in gw_2026_cands:
            key = f"{win['ref_date']}_{win['sec_date']}"
            if key not in by_gw:
                by_gw[key] = (g, win)
            else:
                dedup_gunw.append({"granule_id": g["granule_id"], "reason": f"deduplicated_same_window_kept:{by_gw[key][0]['granule_id']}"})
        gw_short = sorted([v for v in by_gw.values() if v[1]["temporal_baseline_days"] <= 36.5], key=lambda it: (it[1]["ref_doy"], it[1]["sec_doy"]))
        gw_long = sorted([v for v in by_gw.values() if v[1]["temporal_baseline_days"] > 36.5], key=lambda it: (it[1]["temporal_baseline_days"], it[1]["ref_doy"]))
        gw_pool = gw_short if len(gw_short) >= max_gunw_pairs else (gw_short + gw_long)
        if len(gw_pool) > max_gunw_pairs:
            p_gw = set(np.linspace(0, len(gw_pool) - 1, max_gunw_pairs).astype(int).tolist())
            gw_pick = [gw_pool[i] for i in range(len(gw_pool)) if i in p_gw]
            gw_back = [gw_pool[i] for i in range(len(gw_pool)) if i not in p_gw]
        else:
            gw_pick, gw_back = gw_pool, []

        acc_gunw: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        attempted_gunw_ids: set[str] = {g["granule_id"] for g, _ in gw_pick}
        if gw_pick:
            win_by_id = {g["granule_id"]: win for g, win in gw_pick}
            gw_tasks = [(g, self.nasa_user, self.nasa_pass, crs_str, tr, (h, w), bbox, 0.015) for g, _ in gw_pick]
            with ThreadPoolExecutor(max_workers=min(max(1, mp_workers), len(gw_tasks))) as pool:
                for g, res, err in pool.map(_mp_fetch_gunw, gw_tasks):
                    if res is not None and res["valid_fraction"] >= 0.30:
                        acc_gunw.append((g, win_by_id[g["granule_id"]], res))
                    else:
                        fail_gunw.append({"granule_id": g["granule_id"], "reason": redact_url_secrets(err or "low_gunw_cov")})
        for g, win in gw_back:
            if len(acc_gunw) >= max_gunw_pairs:
                break
            attempted_gunw_ids.add(g["granule_id"])
            _, res, err = _mp_fetch_gunw((g, self.nasa_user, self.nasa_pass, crs_str, tr, (h, w), bbox, 0.015))
            if res is not None and res["valid_fraction"] >= 0.30:
                acc_gunw.append((g, win, res))
            else:
                fail_gunw.append({"granule_id": g["granule_id"], "reason": redact_url_secrets(err or "low_gunw_cov")})
        acc_gunw.sort(key=lambda it: (it[1]["ref_doy"], it[1]["sec_doy"], it[0]["granule_id"]))
        unselected_gunw_ids = [g["granule_id"] for g, _w in by_gw.values() if g["granule_id"] not in attempted_gunw_ids]

        # 3. Downstream label layers (WorldCover, JRC GSW v1.5, AgriFieldNet, IndiaSAT, GEDI L4A V3) loaded AFTER Pool A!
        wc_2d, jrc_2d, used_jrc_url = _stream_mandatory_wc_jrc(bbox, crs, tr, (h, w))
        afn_2d, isat_2d, afn_chip_audit = self._rasterize_india_polygons(spec, crs, tr, (h, w))
        joint_hw = (wc_2d > 0) & nisar_valid_hw

        gedi = fetch_gedi_l4a_v3_shots_for_tile(
            bbox, crs, tr, (h, w), self.nasa_user, self.nasa_pass, max_granules=8, mp_workers=mp_workers
        )
        gedi_agbd_2d = gedi["agbd_mgha"]
        gedi_rh100_2d = gedi["rh100_m"]

        # 4. Pool B (ssl_uniform_mask == 0): <= 3,000 supplemental downstream-evaluation pixels for Stage-2 probes ONLY!
        picked = ssl_pool_2d.copy()
        rng_sup = np.random.default_rng(seed + salt + 7919)
        sup_budget = max(0, max_pixels - int(picked.sum()))
        if sup_budget > 0:
            for cap, layer in (
                (1800, joint_hw & np.isfinite(gedi_agbd_2d)),
                (800, joint_hw & (afn_2d > 0)),
                (400, joint_hw & (isat_2d > 0)),
            ):
                rem_sup = max(0, max_pixels - int(picked.sum()))
                take_cap = min(cap, rem_sup)
                if take_cap <= 0:
                    break
                ly, lx = np.where(layer & ~picked)
                if len(ly) > 0:
                    if len(ly) > take_cap:
                        ch = rng_sup.choice(len(ly), size=take_cap, replace=False)
                        ly, lx = ly[ch], lx[ch]
                    picked[ly, lx] = True
            rem_n = max(0, max_pixels - int(picked.sum()))
            if rem_n > 0:
                by, bx = np.where(joint_hw & ~picked)
                if len(by) > 0:
                    ch = rng_sup.choice(len(by), size=min(rem_n, len(by)), replace=False)
                    picked[by[ch], bx[ch]] = True
        sy, sx = np.where(picked)
        n_sel = len(sy)
        ssl_uniform_mask = ssl_pool_2d[sy, sx].astype(np.uint8)

        # 5. Pack (N, T_MAX_GCOV, 7) pure-backscatter GCOV tokens + (N, T_MAX_GCOV, 3) meta + split-valid mask + (N, 4) GUNW + 12-D stats
        gcov_seq = np.zeros((n_sel, T_MAX_GCOV, 7), dtype=np.float32)
        gcov_meta = np.zeros((n_sel, T_MAX_GCOV, 3), dtype=np.float32)
        gcov_split_valid = np.zeros((n_sel, T_MAX_GCOV), dtype=np.uint8)
        for ti, (g, res) in enumerate(acc_gcov[:T_MAX_GCOV]):
            vm_2d = res["valid_mask"]
            co_db_2d = np.where(vm_2d, 10.0 * np.log10(np.clip(np.where(vm_2d, res["co_linear"], 1e-5), 1e-5, 20.0)), np.nan)
            anom_2d = valid_masked_spatial_anomaly_2d(co_db_2d, vm_2d, kernel_px=15, scale_db=5.0)
            vm = vm_2d[sy, sx]
            co_v = np.where(vm, res["co_linear"][sy, sx], 1e-5).astype(np.float32)
            cr_v = np.where(vm, res["cross_linear"][sy, sx], 1e-5).astype(np.float32)
            rtc_v = np.where(vm, res["rtc_factor"][sy, sx], 1.0).astype(np.float32)
            spl_v = np.where(vm, res["split_delta_db"][sy, sx], 0.0).astype(np.float32)
            co_db = 10.0 * np.log10(np.clip(co_v, 1e-5, 20.0))
            cr_db = 10.0 * np.log10(np.clip(cr_v, 1e-5, 10.0))
            tok = np.stack(
                [
                    np.clip((co_db + 11.0) / 8.0, -3.0, 3.0),
                    np.clip((cr_db + 18.0) / 8.0, -3.0, 3.0),
                    np.clip((4.0 * cr_v) / np.maximum(co_v + cr_v, 1e-5), 0.0, 1.5),
                    np.clip(((co_db - cr_db) - 7.0) / 5.0, -3.0, 3.0),
                    np.clip(np.log2(np.clip(rtc_v, 0.25, 4.0)), -2.0, 2.0),
                    np.clip(spl_v / 3.0, -2.5, 2.5),
                    anom_2d[sy, sx].astype(np.float32),
                ],
                axis=-1,
            )
            tok[~vm] = 0.0
            gcov_seq[:, ti, :] = tok
            gcov_meta[:, ti, 0] = float(g["doy"])
            gcov_meta[:, ti, 1] = 1.0 if g["orbit_dir"] == "A" else 0.0
            gcov_meta[:, ti, 2] = vm.astype(np.float32)
            gcov_split_valid[:, ti] = (vm & res["split_valid_mask"][sy, sx]).astype(np.uint8)

        def _agg_gunw(items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]) -> np.ndarray:
            out_g = np.zeros((n_sel, 4), dtype=np.float32)
            if not items:
                return out_g
            c_stack = np.stack([res["coherence"][sy, sx] for _g, _win, res in items], axis=1).astype(np.float32)
            with np.errstate(all="ignore"):
                c_med = np.nanmedian(c_stack, axis=1)
                c_iqr = np.nanpercentile(c_stack, 75, axis=1) - np.nanpercentile(c_stack, 25, axis=1)
                c_min = np.nanmin(c_stack, axis=1)
                c_frac = np.mean(np.isfinite(c_stack), axis=1)
            out_g[:, 0] = np.nan_to_num(c_med, nan=0.0)
            out_g[:, 1] = np.nan_to_num(c_iqr, nan=0.0)
            out_g[:, 2] = np.nan_to_num(c_min, nan=0.0)
            out_g[:, 3] = np.nan_to_num(c_frac, nan=0.0)
            return out_g

        gunw_feat = _agg_gunw(acc_gunw)
        # Per-pair coherence and exact 4-endpoint DOYs for strict calendar-date-disjoint SSL Barlow views!
        gunw_pair_coherence = np.full((n_sel, max_gunw_pairs), np.nan, dtype=np.float32)
        gunw_pair_doys = np.full((max_gunw_pairs, 4), -1, dtype=np.int16)
        for pi, (_g, win, res) in enumerate(acc_gunw[:max_gunw_pairs]):
            gunw_pair_coherence[:, pi] = res["coherence"][sy, sx].astype(np.float32)
            gunw_pair_doys[pi] = [
                int(win["ref_doy"]),
                int(win["ref_end_doy"]),
                int(win["sec_start_doy"]),
                int(win["sec_doy"]),
            ]

        # Strict DUAL-ENDPOINT monsoon isolation: BOTH reference AND secondary acquisitions in [152, 288] (Jun 1 - Oct 15, 2026)!
        acc_gunw_monsoon = [
            (g, win, res)
            for g, win, res in acc_gunw
            if (MONSOON_DOY_START <= int(win["ref_doy"]) <= MONSOON_DOY_END)
            and (MONSOON_DOY_START <= int(win["sec_doy"]) <= MONSOON_DOY_END)
        ]
        gunw_feat_monsoon = _agg_gunw(acc_gunw_monsoon)

        nisar_stats_12d = compute_nisar_summary_stats_12d(gcov_seq, gcov_meta, gunw_feat)
        gc.collect()

        # 6. Contemporaneous 2026 official TESSERA v2.0 (scene selection & batching strictly gated by ssl_uniform_mask!)
        v2 = stream_2026_tessera_v2_for_pixels(
            bbox, crs, tr, sy, sx,
            sas_cache=self.sas_cache,
            weights_dir=self.weights_dir,
            device=self.governor.preferred_torch_device(),
            max_s2_scenes=8,
            max_s1_scenes=8,
            variants=("v2_2B_S", "v2_2B_L"),
            compute_monsoon_regime=True,
            scene_gate_mask=(ssl_uniform_mask > 0),
        )

        tmp_npz = shard_p.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_npz,
            sy=sy.astype(np.int32),
            sx=sx.astype(np.int32),
            ssl_uniform_mask=ssl_uniform_mask,
            gcov_seq=gcov_seq.astype(np.float16),
            gcov_meta=gcov_meta.astype(np.float16),
            gcov_split_valid=gcov_split_valid,
            gunw_feat=gunw_feat.astype(np.float16),
            gunw_feat_monsoon=gunw_feat_monsoon.astype(np.float16),
            gunw_pair_coherence=gunw_pair_coherence.astype(np.float16),
            gunw_pair_doys=gunw_pair_doys,
            nisar_stats_12d=nisar_stats_12d.astype(np.float16),
            emb_v2_2B_S_full2026=v2["embeddings_full"]["v2_2B_S"],
            emb_v2_2B_L_full2026=v2["embeddings_full"]["v2_2B_L"],
            emb_v2_2B_L_monsoon_s1only=v2["embeddings_monsoon_s1only"]["v2_2B_L"],
            emb_v2_2B_L_monsoon_le1s2=v2["embeddings_monsoon_le1s2"]["v2_2B_L"],
            emb_v2_2B_L_monsoon_natural=v2["embeddings_monsoon_natural"]["v2_2B_L"],
            v2_s2_clear_full=v2["s2_clear_count_full"],
            v2_s1_obs_full=v2["s1_obs_count_full"],
            v2_s2_clear_monsoon=v2["s2_clear_count_monsoon"],
            v2_s2_clear_monsoon_le1s2=v2["s2_clear_count_monsoon_le1s2"],
            v2_s1_obs_monsoon=v2["s1_obs_count_monsoon"],
            worldcover=wc_2d[sy, sx],
            jrc_occ=jrc_2d[sy, sx],
            gedi_agbd=gedi_agbd_2d[sy, sx].astype(np.float32),
            gedi_rh100=gedi_rh100_2d[sy, sx].astype(np.float32),
            afn_crop=afn_2d[sy, sx],
            indiasat_cls=isat_2d[sy, sx],
        )

        doys = [int(g["doy"]) for g, _ in acc_gcov]
        n_v1 = sum(1 for g, _ in acc_gcov if g["product_grade"] == "validated_v1")
        meta = {
            **spec.to_dict(),
            "schema_version": SCHEMA_VERSION_V040,
            "jrc_gsw_version": JRC_GSW_VERSION,
            "jrc_gsw_source_url": used_jrc_url,
            "exact_bilinear_support_enforced": True,
            "pixel_sampling_seed_method": "sha256_two_pool_label_blind_ssl_uniform_plus_eval_supplement",
            "crs": str(crs),
            "shape_hw": [int(h), int(w)],
            "sampled_pixels": int(n_sel),
            "ssl_uniform_unlabeled_pixels": int(ssl_uniform_mask.sum()),
            "eval_supplement_pixels": int(n_sel - int(ssl_uniform_mask.sum())),
            "nisar_gcov_2026": {
                "cmr_query_audit": {"v1": qaud_gcov_v1, "provisional_v1": qaud_gcov_pr},
                "passes_accepted": len(acc_gcov),
                "validated_v1_passes": int(n_v1),
                "provisional_v1_passes": int(len(acc_gcov) - n_v1),
                "monsoon_passes": sum(1 for d in doys if MONSOON_DOY_START <= d <= MONSOON_DOY_END),
                "doy_min": min(doys),
                "doy_max": max(doys),
                "doy_span_days": max(doys) - min(doys),
                "granule_ids": [g["granule_id"] for g, _ in acc_gcov],
                "mid_utc_timestamps": [g["mid_utc_iso"] for g, _ in acc_gcov],
                "product_grades": [g["product_grade"] for g, _ in acc_gcov],
                "pol_codes": [g["pol_code"] for g, _ in acc_gcov],
                "orbit_dirs": [g["orbit_dir"] for g, _ in acc_gcov],
                "doys": doys,
                "hdf5_presence_receipts": [res.get("hdf5_presence_receipt") for _g, res in acc_gcov],
                "failed_or_rejected_count": len(fail_gcov),
                "failed_or_rejected_granules": fail_gcov,
                "deduplicated_superseded_count": len(dedup_gcov),
                "deduplicated_superseded_granules": dedup_gcov,
                "unselected_beyond_pass_cap_count": len(unselected_gcov_ids),
                "unselected_beyond_pass_cap_granules": unselected_gcov_ids,
            },
            "nisar_gunw_2026": {
                "cmr_query_audit": qaud_gunw,
                "gunw_available": len(acc_gunw) > 0,
                "strict_2026_both_endpoints_enforced": True,
                "strict_monsoon_both_endpoints_enforced": True,
                "pairs_accepted": len(acc_gunw),
                "monsoon_pairs_accepted": len(acc_gunw_monsoon),
                "granule_ids": [g["granule_id"] for g, _win, _res in acc_gunw],
                "monsoon_granule_ids": [g["granule_id"] for g, _win, _res in acc_gunw_monsoon],
                "ref_dates": [win["ref_date"] for _g, win, _res in acc_gunw],
                "sec_dates": [win["sec_date"] for _g, win, _res in acc_gunw],
                "ref_doys": [int(win["ref_doy"]) for _g, win, _res in acc_gunw],
                "sec_doys": [int(win["sec_doy"]) for _g, win, _res in acc_gunw],
                "temporal_baseline_days": [float(win["temporal_baseline_days"]) for _g, win, _res in acc_gunw],
                "pols": [res["pol"] for _g, _win, res in acc_gunw],
                "failed_or_rejected_count": len(fail_gunw),
                "failed_or_rejected_granules": fail_gunw,
                "deduplicated_duplicate_window_count": len(dedup_gunw),
                "deduplicated_duplicate_window_granules": dedup_gunw,
                "unselected_beyond_pair_cap_count": len(unselected_gunw_ids),
                "unselected_beyond_pair_cap_granules": unselected_gunw_ids,
            },
            "tessera_v2_2026": v2["meta"],
            "gedi_l4a_v3": gedi["meta"],
            "worldcover_valid_px": int((wc_2d[sy, sx] > 0).sum()),
            "jrc_valid_px": int((jrc_2d[sy, sx] <= 100).sum()),
            "gedi_sampled_px": int(np.isfinite(gedi_agbd_2d[sy, sx]).sum()),
            "gedi_high_biomass_ge100_px": int((gedi_agbd_2d[sy, sx] >= 100.0).sum()),
            "afn_crop_sampled_px": int((afn_2d[sy, sx] > 0).sum()),
            "afn_chip_audit": afn_chip_audit,
            "indiasat_sampled_px": int((isat_2d[sy, sx] > 0).sum()),
            "shard_npz_sha256": _file_sha256(tmp_npz),
            "shard_size_mib": round(tmp_npz.stat().st_size / (1024.0 * 1024.0), 2),
            "ingest_sec": round(time.perf_counter() - t0, 2),
        }
        tmp_meta = meta_p.with_suffix(".tmp.json")
        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp_npz.replace(shard_p)
        tmp_meta.replace(meta_p)
        del wc_2d, jrc_2d, acc_gcov, acc_gunw, gedi
        gc.collect()
        return meta

    def _validate_uscrn_cache(self, spec: UscrnSiteSpec) -> dict[str, Any] | None:
        shard_p = self.uscrn_dir / f"{spec.station_slug}.npz"
        meta_p = self.uscrn_dir / f"{spec.station_slug}.json"
        if not (shard_p.is_file() and meta_p.is_file()):
            return None
        try:
            cm = json.loads(meta_p.read_text(encoding="utf-8"))
            v2m = cm.get("tessera_v2_2026") or {}
            shas = v2m.get("checkpoint_sha256") or {}
            st_lon = float(cm.get("station_lon", float("nan")))
            st_lat = float(cm.get("station_lat", float("nan")))
            c_lon = float(cm.get("lon", float("nan")))
            c_lat = float(cm.get("lat", float("nan")))
            n_ov = cm.get("matched_overpasses")
            k_px = cm.get("sidecar_spatial_anomaly_kernel_px")
            if (
                cm.get("schema_version") != SCHEMA_VERSION_V040
                or cm.get("station_slug") != spec.station_slug
                or cm.get("state") != spec.state
                or cm.get("climate_regime") != spec.climate_regime
                or cm.get("wban") != spec.wban
                or cm.get("ghcnd_id") != spec.ghcnd_id
                or cm.get("coord_source") != spec.coord_source
                or cm.get("coordinate_authority") != spec.coord_source
                or type(n_ov) is not int
                or n_ov < 6
                or cm.get("uscrn_product") != "NOAA_USCRN_hourly02_CRNH0203_exact_UTC"
                or cm.get("uscrn_timestamp_convention") != "CRNH0203_UTC_TIME_marks_end_of_60min_hourly_aggregation_window"
                or not (math.isfinite(st_lon) and math.isfinite(st_lat) and abs(st_lon - float(spec.lon)) <= 1e-6 and abs(st_lat - float(spec.lat)) <= 1e-6)
                or not (math.isfinite(c_lon) and math.isfinite(c_lat) and abs(c_lon - float(spec.lon)) <= 1e-6 and abs(c_lat - float(spec.lat)) <= 1e-6)
                or cm.get("sidecar_spatial_anomaly_computed") is not True
                or type(k_px) is not int
                or k_px != 15
                or (cm.get("nisar_sme2_2026") or {}).get("hdf5_soil_moisture_layer") != "science/LSAR/SME2/grids/soilMoisture"
                or (cm.get("nisar_sme2_2026") or {}).get("same_frame_exact_granule_matching_enforced") is not True
                or shas.get("v2_2B_S") != EXPECTED_V2_STUDENT_SHA256["v2_2B_S"]
                or shas.get("v2_2B_L") != EXPECTED_V2_STUDENT_SHA256["v2_2B_L"]
                or not isinstance(cm.get("shard_npz_sha256"), str)
                or cm.get("shard_npz_sha256") != _file_sha256(shard_p)
            ):
                return None
            req_keys = (
                "overpass_gcov_feats", "overpass_s1_feats", "overpass_sme2", "overpass_uscrn",
                "emb_v2_2B_S_full2026", "emb_v2_2B_L_full2026",
                "unlabeled_station_gcov_mean", "unlabeled_station_s1_mean",
                "gcov_seq", "gcov_meta", "gunw_feat", "nisar_stats_12d",
            )
            with np.load(shard_p) as zc:
                if not all(k in zc.files for k in req_keys):
                    return None
                if zc["overpass_gcov_feats"].shape != (n_ov, 9) or not np.isfinite(zc["overpass_gcov_feats"]).all():
                    return None
                if (
                    zc["overpass_s1_feats"].shape != (n_ov, 8)
                    or zc["overpass_sme2"].shape != (n_ov, 2)
                    or zc["overpass_uscrn"].shape != (n_ov, 3)
                ):
                    return None
                if zc["gcov_seq"].shape != (T_MAX_GCOV, 7) or not np.isfinite(zc["gcov_seq"]).all():
                    return None
                if zc["gcov_meta"].shape != (T_MAX_GCOV, 3) or not np.isfinite(zc["gcov_meta"]).all():
                    return None
                if zc["gunw_feat"].shape != (4,) or not np.isfinite(zc["gunw_feat"]).all():
                    return None
                for ek in ("emb_v2_2B_S_full2026", "emb_v2_2B_L_full2026"):
                    ev = zc[ek].astype(np.float32)
                    if ev.shape != (128,) or not np.isfinite(ev).all():
                        return None
                    en = float(np.linalg.norm(ev))
                    if not (0.95 < en < 1.05):
                        return None
                return cm
        except Exception:
            return None
        return None

    def build_uscrn_station_shard(
        self,
        spec: UscrnSiteSpec,
        max_overpasses: int = 16,
        force: bool = False,
        mp_workers: int = 4,
    ) -> dict[str, Any]:
        """Build one Global NOAA USCRN 2026 exact-hourly-UTC calibration shard matched to 2026 NISAR_L2_GCOV."""
        shard_p = self.uscrn_dir / f"{spec.station_slug}.npz"
        meta_p = self.uscrn_dir / f"{spec.station_slug}.json"
        if not force:
            cached = self._validate_uscrn_cache(spec)
            if cached is not None:
                return cached

        t0 = time.perf_counter()
        self.governor.wait_for_headroom(require_cuda=False, max_wait_sec=45.0)
        uscrn = fetch_noaa_uscrn_2026_hourly_utc(spec.station_slug)
        crnh_lon, crnh_lat = float(uscrn["crnh0203_rounded_lon"]), float(uscrn["crnh0203_rounded_lat"])
        if spec.wban and uscrn.get("wban") and uscrn["wban"] != spec.wban:
            raise RuntimeError(f"USCRN WBAN mismatch for {spec.station_slug}: CRNH0203={uscrn['wban']!r} vs catalog={spec.wban!r}")
        if (
            not math.isfinite(crnh_lon)
            or not math.isfinite(crnh_lat)
            or abs(round(float(spec.lon), 2) - crnh_lon) > 0.011
            or abs(round(float(spec.lat), 2) - crnh_lat) > 0.011
        ):
            raise RuntimeError(
                f"USCRN coordinate sanity check failed for {spec.station_slug}: "
                f"CRNH0203=({crnh_lon}, {crnh_lat}) vs catalog HOMR=({spec.lon}, {spec.lat})"
            )
        # Strictly center UTM 10 m grid, 3x3 sensor footprint, CMR/STAC bbox, and 200 m SME2 point read
        # on authoritative 4-decimal NOAA NCEI HOMR sensor coordinates (NOT 2-decimal rounded CRNH0203 headers).
        lon, lat = float(spec.lon), float(spec.lat)
        hourly = uscrn["hourly"]
        if not math.isfinite(lon) or len(hourly) < 500:
            raise RuntimeError(f"USCRN station {spec.station_slug} has insufficient 2026 unfrozen hourly observations ({len(hourly)})")
        hr_epochs = np.array([r["utc_epoch"] for r in hourly], dtype=np.float64)

        # 0.012 deg (~1.3 km) local 10 m UTM patch centered on exact station GPS coordinates
        crs, tr, (h, w), bbox = build_utm_10m_tile_grid(lon, lat, half_deg=0.006, pixel_m=10.0)
        sx_utm, sy_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
        cf, rf = (~tr) * (sx_utm, sy_utm)
        cy, cx = int(np.clip(math.floor(rf), 2, h - 3)), int(np.clip(math.floor(cf), 2, w - 3))
        # 3x3 (30 m x 30 m) local footprint around station sensor
        gy, gx = np.meshgrid(np.arange(cy - 1, cy + 2), np.arange(cx - 1, cx + 2), indexing="ij")
        sy_9, sx_9 = gy.reshape(-1).astype(np.int32), gx.reshape(-1).astype(np.int32)

        # 1. Label-blind annual 2026 NISAR GCOV query (selected purely by calendar coverage BEFORE looking at NOAA labels!)
        g_v1, rej_g_v1, qaud_g_v1 = search_cmr_nisar_granules_with_audit("NISAR_L2_GCOV_V1", bbox, max_items=90)
        g_pr, rej_g_pr, qaud_g_pr = search_cmr_nisar_granules_with_audit("NISAR_L2_GCOV_PROVISIONAL_V1", bbox, max_items=90)
        fail_ov: list[dict[str, str]] = list(rej_g_v1) + list(rej_g_pr)
        dedup_ov: list[dict[str, str]] = []
        by_dt: dict[str, dict[str, Any]] = {}
        for g in g_pr + g_v1:
            if g["pol_code"] not in ("DHDH", "QPDH"):
                fail_ov.append({"granule_id": g["granule_id"], "reason": f"prefilter_unsupported_pol:{g['pol_code']}"})
                continue
            if g["date_str"] in by_dt:
                prev_g = by_dt[g["date_str"]]
                dedup_ov.append({"granule_id": prev_g["granule_id"], "reason": f"deduplicated_same_date_superseded_by:{g['granule_id']}"})
            by_dt[g["date_str"]] = g  # V1 overrides provisional
        all_dts = sorted(by_dt.keys())
        if len(all_dts) > max_overpasses:
            dts = [all_dts[i] for i in np.linspace(0, len(all_dts) - 1, max_overpasses).astype(int)]
        else:
            dts = list(all_dts)
        picked_dt_set = set(dts)
        unselected_ov_ids = [by_dt[d]["granule_id"] for d in all_dts if d not in picked_dt_set]
        cands = [by_dt[d] for d in dts]

        crs_str = str(crs)
        st_tasks = [(g, self.nasa_user, self.nasa_pass, crs_str, tr, (h, w), bbox, 0.005) for g in cands]
        all_valid_radar: list[tuple[dict[str, Any], dict[str, Any]]] = []
        with ThreadPoolExecutor(max_workers=min(max(1, mp_workers), max(1, len(st_tasks)))) as pool:
            for g, res, err in pool.map(_mp_fetch_gcov, st_tasks):
                if res is not None and bool(np.any(res["valid_mask"][sy_9, sx_9])):
                    all_valid_radar.append((g, res))
                else:
                    fail_ov.append({"granule_id": g["granule_id"], "reason": redact_url_secrets(err or "station_3x3_invalid")})
        all_valid_radar.sort(key=lambda it: (it[0]["mid_utc_iso"], it[0]["granule_id"]))
        if len(all_valid_radar) < 6:
            raise RuntimeError(f"USCRN {spec.station_slug} yielded only {len(all_valid_radar)} valid 2026 NISAR GCOV passes (min 6)")

        # Extract per-pass 9-D GCOV feature vector for ALL valid radar passes (unlabeled annual stack!)
        def _extract_gcov_9d(g_item: dict[str, Any], res_item: dict[str, Any]) -> list[float]:
            vm = res_item["valid_mask"][sy_9, sx_9]
            co_lin = float(np.mean(res_item["co_linear"][sy_9, sx_9][vm]))
            cr_lin = float(np.mean(res_item["cross_linear"][sy_9, sx_9][vm]))
            rtc_v = float(np.mean(res_item["rtc_factor"][sy_9, sx_9][vm]))
            spl_v = float(np.mean(res_item["split_delta_db"][sy_9, sx_9][vm]))
            co_db = 10.0 * math.log10(max(co_lin, 1e-5))
            cr_db = 10.0 * math.log10(max(cr_lin, 1e-5))
            rvi_l = (4.0 * cr_lin) / max(co_lin + cr_lin, 1e-5)
            doy_f = float(g_item["doy"])
            return [
                co_db, cr_db, rvi_l, co_db - cr_db, rtc_v, spl_v,
                math.sin(2.0 * math.pi * doy_f / 365.25),
                math.cos(2.0 * math.pi * doy_f / 365.25),
                1.0 if g_item["orbit_dir"] == "A" else 0.0,
            ]

        all_radar_9d = [_extract_gcov_9d(g, res) for g, res in all_valid_radar]
        unlabeled_station_gcov_mean = np.mean(np.array(all_radar_9d, dtype=np.float32), axis=0).astype(np.float32)

        # 2. Strict 2026-only GUNW coherence at station with COMPLETE provenance & failure log!
        gw_cands, rej_gw_cmr, qaud_gw_st = search_cmr_nisar_granules_with_audit("NISAR_L2_GUNW_PROVISIONAL_V1", bbox, max_items=40)
        fail_gw_st: list[dict[str, str]] = list(rej_gw_cmr)
        dedup_gw_st: list[dict[str, str]] = []
        gw_2026_st: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for g in gw_cands:
            win = parse_nisar_gunw_pair_window(g["granule_id"])
            if win is None:
                fail_gw_st.append({"granule_id": g["granule_id"], "reason": "unparseable_gunw_window"})
                continue
            if not (win["ref_year"] == 2026 and win["ref_end_year"] == 2026 and win["sec_year"] == 2026 and win["sec_end_year"] == 2026):
                fail_gw_st.append({"granule_id": g["granule_id"], "reason": f"cross_year_non_2026_endpoint:{win['ref_date']}_{win['sec_date']}"})
                continue
            gw_2026_st.append((g, win))
        by_gw_st: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for g, win in gw_2026_st:
            k_gw = f"{win['ref_date']}_{win['sec_date']}"
            if k_gw not in by_gw_st:
                by_gw_st[k_gw] = (g, win)
            else:
                dedup_gw_st.append({"granule_id": g["granule_id"], "reason": f"deduplicated_same_window_kept:{by_gw_st[k_gw][0]['granule_id']}"})
        gw_sh_st = sorted([v for v in by_gw_st.values() if v[1]["temporal_baseline_days"] <= 36.5], key=lambda it: (it[1]["ref_doy"], it[1]["sec_doy"]))
        gw_lg_st = sorted([v for v in by_gw_st.values() if v[1]["temporal_baseline_days"] > 36.5], key=lambda it: (it[1]["temporal_baseline_days"], it[1]["ref_doy"]))
        gw_pool_st = gw_sh_st if len(gw_sh_st) >= 4 else (gw_sh_st + gw_lg_st)
        gw_pick = [gw_pool_st[i] for i in np.linspace(0, len(gw_pool_st) - 1, min(len(gw_pool_st), 4)).astype(int)] if gw_pool_st else []
        gw_pick_ids = {g["granule_id"] for g, _w in gw_pick}
        unselected_gw_st_ids = [g["granule_id"] for g, _w in by_gw_st.values() if g["granule_id"] not in gw_pick_ids]

        acc_gw_st: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], float]] = []
        if gw_pick:
            def _fetch_st_gunw(it: tuple[dict[str, Any], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, str | None]:
                gg, ww = it
                rgw, egw = slice_remote_gunw_coherence_to_grid(gg["h5_url"], self.nasa_user, self.nasa_pass, crs, tr, (h, w), bbox, pad_deg=0.008)
                return gg, ww, rgw, egw

            with ThreadPoolExecutor(max_workers=min(4, len(gw_pick))) as gw_pool:
                for g, win, res_gw, err_gw in gw_pool.map(_fetch_st_gunw, gw_pick):
                    if res_gw is not None and np.any(res_gw["valid_mask"][sy_9, sx_9]):
                        acc_gw_st.append((g, win, res_gw, float(np.nanmean(res_gw["coherence"][sy_9, sx_9]))))
                    else:
                        fail_gw_st.append({"granule_id": g["granule_id"], "reason": redact_url_secrets(err_gw or "station_3x3_gunw_invalid")})
        if acc_gw_st:
            c_arr = np.array([x[3] for x in acc_gw_st], dtype=np.float32)
            gunw_feat = np.array(
                [float(np.median(c_arr)), float(np.percentile(c_arr, 75) - np.percentile(c_arr, 25)), float(np.min(c_arr)), 1.0],
                dtype=np.float32,
            )
        else:
            gunw_feat = np.zeros(4, dtype=np.float32)

        # 3. Contemporaneous 2026 official TESSERA v2.0 (BOTH 2B-S & 2B-L!) + Dense 2026 S1 archive (up to 60 scenes)
        v2 = stream_2026_tessera_v2_for_pixels(
            bbox, crs, tr, sy_9, sx_9,
            sas_cache=self.sas_cache,
            weights_dir=self.weights_dir,
            device=self.governor.preferred_torch_device(),
            max_s2_scenes=10,
            max_s1_scenes=12,
            max_s1_overpass_scenes=60,
            variants=("v2_2B_S", "v2_2B_L"),
            compute_monsoon_regime=False,
        )
        emb_v2_s = np.mean(v2["embeddings_full"]["v2_2B_S"].astype(np.float32), axis=0)
        emb_v2_s = (emb_v2_s / max(float(np.linalg.norm(emb_v2_s)), 1e-6)).astype(np.float32)
        emb_v2_l = np.mean(v2["embeddings_full"]["v2_2B_L"].astype(np.float32), axis=0)
        emb_v2_l = (emb_v2_l / max(float(np.linalg.norm(emb_v2_l)), 1e-6)).astype(np.float32)

        # Precompute symmetric physical 7-D S1 C-band records across ALL fetched 2026 S1 scenes (unlabeled!)
        s1_archive_parsed: list[tuple[float, str, list[float]]] = []
        for orb, s1_doy, _s1_dt, s1_utc_s, s1_fid, _pair_sc, pair_lin in v2["s1_raw_scenes"]:
            ok_p = (pair_lin[:, 0] > 1e-5) & (pair_lin[:, 1] > 1e-5)
            if not np.any(ok_p):
                continue
            vv_l = float(np.mean(pair_lin[ok_p, 0]))
            vh_l = float(np.mean(pair_lin[ok_p, 1]))
            vv_db = 10.0 * math.log10(max(vv_l, 1e-5))
            vh_db = 10.0 * math.log10(max(vh_l, 1e-5))
            rvi_c = (4.0 * vh_l) / max(vv_l + vh_l, 1e-5)
            try:
                s1_ep = parse_strict_s1_utc_epoch(s1_utc_s, scene_id=s1_fid)
            except Exception as exc:
                raise RuntimeError(
                    f"Unparseable UTC timestamp on accepted Sentinel-1 scene {s1_fid!r} for {spec.station_slug}: {s1_utc_s!r}"
                ) from exc
            fv_s1 = [
                vv_db, vh_db, rvi_c, vv_db - vh_db,
                math.sin(2.0 * math.pi * float(s1_doy) / 365.25),
                math.cos(2.0 * math.pi * float(s1_doy) / 365.25),
                1.0 if orb == "ascending" else 0.0,
            ]
            s1_archive_parsed.append((s1_ep, s1_fid, fv_s1))
        unlabeled_station_s1_mean = (
            np.mean(np.array([x[2] for x in s1_archive_parsed], dtype=np.float32), axis=0).astype(np.float32)
            if s1_archive_parsed
            else np.zeros(7, dtype=np.float32)
        )

        # 4. Query official 200 m NISAR_L3_SME2_PROVISIONAL_V1 with complete audit
        sme2_cands, rej_sme2_cmr, qaud_sme2 = search_cmr_nisar_granules_with_audit("NISAR_L3_SME2_PROVISIONAL_V1", bbox, max_items=90)
        sme2_parsed: list[tuple[float, dict[str, Any]]] = []
        fail_sme2: list[dict[str, str]] = list(rej_sme2_cmr)
        for gs in sme2_cands:
            dt_sm = parse_nisar_gcov_mid_utc(gs["granule_id"], fallback_time_start=gs["time_start"])
            if dt_sm is not None:
                sme2_parsed.append((float(dt_sm.timestamp()), gs))
            else:
                fail_sme2.append({"granule_id": gs["granule_id"], "reason": "unparseable_sme2_utc"})

        # 5. Exact Hourly-UTC Matching (<= 90 minutes) of each valid radar overpass against NOAA CRNH0203!
        ov_gcov_feats, ov_s1_feats, ov_sme2, ov_uscrn = [], [], [], []
        ov_dates, ov_gids, ov_nisar_utc, ov_uscrn_utc, ov_uscrn_lst, ov_diff_min, ov_diff_min_exact = [], [], [], [], [], [], []
        ov_s1_ids, ov_sme2_ids = [], []
        ov_grades: list[str] = []
        unmatched_or_frozen: list[dict[str, Any]] = []
        attempted_sme2_ids: set[str] = set()
        ov_best_sme2_cands: list[dict[str, Any] | None] = []

        for (g, _res), fv9 in zip(all_valid_radar, all_radar_9d):
            dt_g = parse_nisar_gcov_mid_utc(g["granule_id"], fallback_time_start=g["time_start"])
            if dt_g is None:
                unmatched_or_frozen.append({"granule_id": g["granule_id"], "reason": "unparseable_gcov_utc"})
                continue
            g_ep = float(dt_g.timestamp())
            best_hr, best_diff_s = match_nearest_unfrozen_uscrn_5cm(hourly, g_ep, max_tol_sec=90.0 * 60.0)
            if best_hr is None:
                unmatched_or_frozen.append(
                    {
                        "granule_id": g["granule_id"],
                        "nisar_utc": format_utc_iso_exact(dt_g),
                        "reason": f"no_unfrozen_uscrn_hourly_within_90min_nearest_{round(best_diff_s / 60.0, 1) if math.isfinite(best_diff_s) else 'none'}m",
                    }
                )
                continue

            ov_gcov_feats.append(fv9)
            ov_uscrn.append([float(best_hr["sm5"]), float(best_hr["sm10"]), float(best_hr["sm20"])])
            ov_dates.append(dt_g.strftime("%Y-%m-%d"))
            ov_gids.append(g["granule_id"])
            ov_grades.append(g["product_grade"])
            ov_nisar_utc.append(format_utc_iso_exact(dt_g))
            ov_uscrn_utc.append(best_hr["utc_iso"])
            ov_uscrn_lst.append(best_hr["lst_iso"])
            ov_diff_min.append(round(best_diff_s / 60.0, 2))
            ov_diff_min_exact.append(round(best_diff_s / 60.0, 6))

            # Nearest 2026 Sentinel-1 C-band scene by exact unrounded UTC difference (symmetric 7-D + 6-dec delta_days)
            best_dd_days_raw = float("inf")
            best_fv_s1: list[float] | None = None
            best_s1_id = ""
            for s1_ep, s1_fid, fv_s1 in s1_archive_parsed:
                dd_days = abs(s1_ep - g_ep) / 86400.0
                if dd_days < best_dd_days_raw:
                    best_dd_days_raw = dd_days
                    best_fv_s1 = fv_s1
                    best_s1_id = s1_fid
            best_s1_fv = [*best_fv_s1, round(best_dd_days_raw, 6)] if best_fv_s1 is not None else ([float("nan")] * 7 + [999.0])
            ov_s1_feats.append(best_s1_fv)
            ov_s1_ids.append(best_s1_id)

            # Strict same-frame (cycle, track, orbit_dir, frame) official 200 m NISAR_L3_SME2 match within <= 60s UTC
            g_ctdf = parse_nisar_cycle_track_dir_frame(g["granule_id"])
            best_sm_cand = None
            best_sm_dt_sec = float("inf")
            for sm_ep, gs in sme2_parsed:
                s_ctdf = parse_nisar_cycle_track_dir_frame(gs["granule_id"])
                if g_ctdf is None or s_ctdf != g_ctdf:
                    continue
                dd_sec = abs(sm_ep - g_ep)
                if dd_sec < best_sm_dt_sec and dd_sec <= 60.0:
                    best_sm_dt_sec = dd_sec
                    best_sm_cand = gs
            if best_sm_cand is not None:
                attempted_sme2_ids.add(best_sm_cand["granule_id"])
            ov_best_sme2_cands.append(best_sm_cand)

        # Fetch unique matched SME2 point values concurrently (deterministic first-seen order, zero numerical change!)
        uniq_sme2_cands: list[dict[str, Any]] = []
        seen_sm_gids: set[str] = set()
        for c_sm in ov_best_sme2_cands:
            if c_sm is not None and c_sm["granule_id"] not in seen_sm_gids:
                seen_sm_gids.add(c_sm["granule_id"])
                uniq_sme2_cands.append(c_sm)
        sme2_by_gid: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
        if uniq_sme2_cands:
            def _fetch_st_sme2(gs_item: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
                sv, esv = slice_remote_sme2_point_value(gs_item["h5_url"], self.nasa_user, self.nasa_pass, lon, lat)
                return gs_item["granule_id"], sv, esv

            with ThreadPoolExecutor(max_workers=min(4, len(uniq_sme2_cands))) as sm_pool:
                for gid_s, sv, esv in sm_pool.map(_fetch_st_sme2, uniq_sme2_cands):
                    sme2_by_gid[gid_s] = (sv, esv)

        for c_sm in ov_best_sme2_cands:
            sm_rec = [float("nan"), -1.0]
            sm_gid = ""
            if c_sm is not None:
                sm_val, err_sm = sme2_by_gid.get(c_sm["granule_id"], (None, "sme2_fetch_missing"))
                if sm_val is not None:
                    sm_rec = [float(sm_val["soil_moisture_m3m3"]), float(sm_val["rqf"])]
                    sm_gid = c_sm["granule_id"]
                else:
                    fail_sme2.append({"granule_id": c_sm["granule_id"], "reason": redact_url_secrets(err_sm or "sme2_invalid")})
            ov_sme2.append(sm_rec)
            ov_sme2_ids.append(sm_gid)

        unselected_sme2_ids = [gs["granule_id"] for _ep, gs in sme2_parsed if gs["granule_id"] not in attempted_sme2_ids]

        if len(ov_gcov_feats) < 6:
            raise RuntimeError(f"USCRN {spec.station_slug} matched only {len(ov_gcov_feats)} unfrozen hourly-UTC overpasses (min 6)")

        # 6. Pack station's LABEL-BLIND annual T_MAX_GCOV stack for NisarSidecarEncoder + 12-D summary stats
        # Compute identical 15x15 valid-masked local spatial anomaly (channel 6) as build_india_shard!
        gcov_seq = np.zeros((T_MAX_GCOV, 7), dtype=np.float32)
        gcov_meta = np.zeros((T_MAX_GCOV, 3), dtype=np.float32)
        pick_t = np.linspace(0, len(all_valid_radar) - 1, min(len(all_valid_radar), T_MAX_GCOV)).astype(int)
        for ti, idx_o in enumerate(pick_t):
            g, res_o = all_valid_radar[idx_o]
            fv = all_radar_9d[idx_o]
            vm_2d = res_o["valid_mask"]
            co_db_2d = np.where(vm_2d, 10.0 * np.log10(np.clip(np.where(vm_2d, res_o["co_linear"], 1e-5), 1e-5, 20.0)), np.nan)
            anom_2d = valid_masked_spatial_anomaly_2d(co_db_2d, vm_2d, kernel_px=15, scale_db=5.0)
            vm_9 = vm_2d[sy_9, sx_9]
            anom_val = float(np.mean(anom_2d[sy_9, sx_9][vm_9])) if bool(np.any(vm_9)) else 0.0
            gcov_seq[ti] = [
                float(np.clip((fv[0] + 11.0) / 8.0, -3.0, 3.0)),
                float(np.clip((fv[1] + 18.0) / 8.0, -3.0, 3.0)),
                float(np.clip(fv[2], 0.0, 1.5)),
                float(np.clip((fv[3] - 7.0) / 5.0, -3.0, 3.0)),
                float(np.clip(math.log2(max(0.25, min(4.0, fv[4]))), -2.0, 2.0)),
                float(np.clip(fv[5] / 3.0, -2.5, 2.5)),
                anom_val,
            ]
            gcov_meta[ti] = [float(g["doy"]), 1.0 if g["orbit_dir"] == "A" else 0.0, 1.0]
        nisar_stats_12d = compute_nisar_summary_stats_12d(gcov_seq[None, :, :], gcov_meta[None, :, :], gunw_feat[None, :])[0]

        tmp_npz = shard_p.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_npz,
            gcov_seq=gcov_seq.astype(np.float32),
            gcov_meta=gcov_meta.astype(np.float32),
            gunw_feat=gunw_feat.astype(np.float32),
            nisar_stats_12d=nisar_stats_12d.astype(np.float32),
            unlabeled_station_gcov_mean=unlabeled_station_gcov_mean,
            unlabeled_station_s1_mean=unlabeled_station_s1_mean,
            emb_v2_2B_S_full2026=emb_v2_s.astype(np.float32),
            emb_v2_2B_L_full2026=emb_v2_l.astype(np.float32),
            overpass_gcov_feats=np.array(ov_gcov_feats, dtype=np.float32),
            overpass_s1_feats=np.array(ov_s1_feats, dtype=np.float32),
            overpass_sme2=np.array(ov_sme2, dtype=np.float32),
            overpass_uscrn=np.array(ov_uscrn, dtype=np.float32),
        )
        uscrn_npz_sha = _file_sha256(tmp_npz)

        n_v1 = sum(1 for gr in ov_grades if gr == "validated_v1")
        meta = {
            **spec.to_dict(),
            "schema_version": SCHEMA_VERSION_V040,
            "shard_npz_sha256": uscrn_npz_sha,
            "uscrn_product": "NOAA_USCRN_hourly02_CRNH0203_exact_UTC",
            "uscrn_timestamp_convention": "CRNH0203_UTC_TIME_marks_end_of_60min_hourly_aggregation_window",
            "uscrn_url": uscrn["url"],
            "uscrn_max_utc_match_tolerance_minutes": 90.0,
            "crnh0203_nul_corrupted_records_skipped": int(uscrn.get("nul_corrupted_records_skipped", 0)),
            "crnh0203_nul_corrupted_line_numbers": list(uscrn.get("nul_corrupted_line_numbers") or []),
            "station_lon": lon,
            "station_lat": lat,
            "crnh0203_rounded_lon": crnh_lon,
            "crnh0203_rounded_lat": crnh_lat,
            "coordinate_authority": spec.coord_source,
            "sidecar_spatial_anomaly_computed": True,
            "sidecar_spatial_anomaly_kernel_px": 15,
            "gcov_cmr_query_audit": {"v1": qaud_g_v1, "provisional_v1": qaud_g_pr},
            "unlabeled_annual_gcov_passes_count": len(all_valid_radar),
            "unlabeled_annual_gcov_granule_ids": [g["granule_id"] for g, _ in all_valid_radar],
            "unlabeled_annual_gcov_hdf5_presence_receipts": [res.get("hdf5_presence_receipt") for _g, res in all_valid_radar],
            "matched_overpasses": len(ov_gids),
            "validated_v1_overpasses": int(n_v1),
            "provisional_v1_overpasses": int(len(ov_gids) - n_v1),
            "overpass_dates": ov_dates,
            "overpass_granule_ids": ov_gids,
            "overpass_nisar_utc": ov_nisar_utc,
            "overpass_uscrn_utc": ov_uscrn_utc,
            "overpass_uscrn_lst": ov_uscrn_lst,
            "overpass_abs_utc_diff_minutes": ov_diff_min,
            "overpass_abs_utc_diff_minutes_exact": ov_diff_min_exact,
            "max_abs_utc_diff_minutes_exact": max(ov_diff_min_exact) if ov_diff_min_exact else None,
            "overpass_nearest_s1_scene_ids": ov_s1_ids,
            "failed_overpasses_count": len(fail_ov),
            "failed_overpasses": fail_ov,
            "deduplicated_superseded_gcov_count": len(dedup_ov),
            "deduplicated_superseded_gcov_granules": dedup_ov,
            "unselected_beyond_overpass_cap_count": len(unselected_ov_ids),
            "unselected_beyond_overpass_cap_granules": unselected_ov_ids,
            "unmatched_or_frozen_overpasses_count": len(unmatched_or_frozen),
            "unmatched_or_frozen_overpasses": unmatched_or_frozen,
            "nisar_gunw_2026": {
                "cmr_query_audit": qaud_gw_st,
                "gunw_available": len(acc_gw_st) > 0,
                "strict_2026_both_endpoints_enforced": True,
                "pairs_accepted": len(acc_gw_st),
                "granule_ids": [g["granule_id"] for g, _w, _r, _c in acc_gw_st],
                "ref_dates": [w["ref_date"] for _g, w, _r, _c in acc_gw_st],
                "sec_dates": [w["sec_date"] for _g, w, _r, _c in acc_gw_st],
                "ref_doys": [int(w["ref_doy"]) for _g, w, _r, _c in acc_gw_st],
                "sec_doys": [int(w["sec_doy"]) for _g, w, _r, _c in acc_gw_st],
                "temporal_baseline_days": [float(w["temporal_baseline_days"]) for _g, w, _r, _c in acc_gw_st],
                "pols": [r["pol"] for _g, _w, r, _c in acc_gw_st],
                "failed_or_rejected_count": len(fail_gw_st),
                "failed_or_rejected_granules": fail_gw_st,
                "deduplicated_duplicate_window_count": len(dedup_gw_st),
                "deduplicated_duplicate_window_granules": dedup_gw_st,
                "unselected_beyond_pair_cap_count": len(unselected_gw_st_ids),
                "unselected_beyond_pair_cap_granules": unselected_gw_st_ids,
            },
            "nisar_sme2_2026": {
                "cmr_query_audit": qaud_sme2,
                "hdf5_soil_moisture_layer": "science/LSAR/SME2/grids/soilMoisture",
                "hdf5_rqf_layer": "science/LSAR/SME2/grids/retrievalQualityFlag",
                "same_frame_exact_granule_matching_enforced": True,
                "rqf_bitmask_definition": "4-bit mask per NASA HDF5 attrs: bit0 (rqf&1)==0 recommended (1=not recommended); bit1=PMI; bit2=TSR; bit3=DSG",
                "exact_utc_matched_ids": ov_sme2_ids,
                "recommended_bit0_matched_count": int(
                    sum(1 for row in ov_sme2 if math.isfinite(row[0]) and 0 <= int(round(row[1])) <= 15 and (int(round(row[1])) & 1) == 0)
                ),
                "all_finite_matched_count": int(
                    sum(1 for row in ov_sme2 if math.isfinite(row[0]) and 0 <= int(round(row[1])) <= 15)
                ),
                "failed_or_rejected_count": len(fail_sme2),
                "failed_or_rejected_granules": fail_sme2,
                "unselected_not_nearest_overpass_count": len(unselected_sme2_ids),
                "unselected_not_nearest_overpass_granules": unselected_sme2_ids,
            },
            "sme2_exact_day_matched_count": int(
                sum(1 for row in ov_sme2 if math.isfinite(row[0]) and 0 <= int(round(row[1])) <= 15 and (int(round(row[1])) & 1) == 0)
            ),
            "gunw_pairs_used": len(acc_gw_st),
            "tessera_v2_2026": v2["meta"],
            "ingest_sec": round(time.perf_counter() - t0, 2),
        }
        tmp_meta = meta_p.with_suffix(".tmp.json")
        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp_npz.replace(shard_p)
        tmp_meta.replace(meta_p)
        return meta

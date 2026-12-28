# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct `.geoplugin.json` (`spec_version = 0.1.0`) Producer Bridge for `NISAR_Stats_12D`.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>

Emits validated 16-field `.geoplugin.json` sidecar manifests and tiled Float32
GeoTIFF/COG rasters compatible with `https://github.com/amitportal/geoplugin`
(`geoplugin check-bounds` and `assess_plugin_additive_bounds`).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

from . import __version__

GEOPLUGIN_SPEC_VERSION = "0.1.0"
VALID_TEMPORAL_MODES: tuple[str, ...] = (
    "static",
    "annual_2026",
    "monsoon_2026_all_weather",
    "causal_overpass_utc",
)

NISAR_STATS_12D_NAMES: tuple[str, ...] = (
    "hhhh_db_norm_mean",
    "hhhh_db_norm_std",
    "hvhv_db_norm_mean",
    "hvhv_db_norm_std",
    "rvi_l_mean",
    "rvi_l_std",
    "rtc_gamma_to_sigma_mean",
    "split_spectrum_diff_db_norm_mean",
    "gunw_coherence_median",
    "gunw_coherence_iqr",
    "gunw_coherence_min",
    "gunw_coherence_valid_frac",
)

NISAR_STATS_12D_UNITS: tuple[str, ...] = (
    "normalized_db_z",
    "normalized_db_z",
    "normalized_db_z",
    "normalized_db_z",
    "dimensionless_ratio",
    "dimensionless_ratio",
    "log2_ratio",
    "normalized_db_diff",
    "coherence_0_1",
    "coherence_0_1",
    "coherence_0_1",
    "fraction_0_1",
)

NISAR_STATS_12D_VALIDITY_INDICES: tuple[int, ...] = (11,)


def _default_temporal_window(temporal_mode: str) -> tuple[str, str]:
    if temporal_mode == "monsoon_2026_all_weather":
        return ("2026-06-01T00:00:00Z", "2026-10-15T23:59:59Z")
    return ("2026-01-01T00:00:00Z", "2026-12-31T23:59:59Z")


def _validate_iso8601_bounds(start_utc: str, end_utc: str) -> None:
    try:
        t0 = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end_utc.replace("Z", "+00:00"))
        t0 = t0.astimezone(timezone.utc) if t0.tzinfo else t0.replace(tzinfo=timezone.utc)
        t1 = t1.astimezone(timezone.utc) if t1.tzinfo else t1.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 temporal bounds ({start_utc!r} .. {end_utc!r}): {exc}") from exc
    if t0 > t1:
        raise ValueError(f"start_utc ({start_utc}) must be <= end_utc ({end_utc})")


def validate_utm_10m_snapped_grid(
    crs: CRS | str,
    transform: Affine,
    shape_hw: tuple[int, int],
) -> dict[str, Any]:
    """Validate that a raster grid satisfies the GeoPlugin v0.1 integer-snapped 10 m UTM contract."""
    crs_obj = CRS.from_user_input(crs)
    epsg = crs_obj.to_epsg()
    if epsg is None or not ((32601 <= epsg <= 32660) or (32701 <= epsg <= 32760)):
        raise ValueError(f"GeoPlugin v0.1 requires a projected UTM CRS (EPSG:326xx/327xx), got {crs!r}")
    if abs(float(transform.b)) > 1e-9 or abs(float(transform.d)) > 1e-9:
        raise ValueError(f"GeoPlugin v0.1 requires an unrotated north-up affine transform, got {transform!r}")
    if abs(float(transform.a) - 10.0) > 1e-6 or abs(float(transform.e) + 10.0) > 1e-6:
        raise ValueError(
            f"GeoPlugin v0.1 requires 10.0 m square north-up pixels (a=10, e=-10), "
            f"got (a={transform.a}, e={transform.e})"
        )
    origin_x = float(transform.c)
    origin_y = float(transform.f)
    if abs(origin_x % 10.0) > 1e-6 and abs((origin_x % 10.0) - 10.0) > 1e-6:
        raise ValueError(f"origin_x_m={origin_x} is not snapped to an integer 10 m UTM multiple")
    if abs(origin_y % 10.0) > 1e-6 and abs((origin_y % 10.0) - 10.0) > 1e-6:
        raise ValueError(f"origin_y_m={origin_y} is not snapped to an integer 10 m UTM multiple")
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid shape_hw: {shape_hw!r}")
    return {
        "grid_crs": f"EPSG:{epsg}",
        "pixel_size_m": 10.0,
        "origin_x_m": round(origin_x, 6),
        "origin_y_m": round(origin_y, 6),
        "shape_hw": [h, w],
    }


def build_nisar_stats12_geoplugin_manifest(
    crs: CRS | str,
    transform: Affine,
    shape_hw: tuple[int, int],
    *,
    plugin_id: str = "NISAR_Stats_12D",
    temporal_mode: str = "annual_2026",
    start_utc: str | None = None,
    end_utc: str | None = None,
    source_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and validate a 16-field `.geoplugin.json` (`spec_version = 0.1.0`) dict for `NISAR_Stats_12D`."""
    if not plugin_id or " " in plugin_id:
        raise ValueError(f"Invalid plugin_id: {plugin_id!r}")
    if temporal_mode not in VALID_TEMPORAL_MODES:
        raise ValueError(f"Unsupported temporal_mode={temporal_mode!r}; expected one of {VALID_TEMPORAL_MODES}")
    grid_meta = validate_utm_10m_snapped_grid(crs, transform, shape_hw)
    def_start, def_end = _default_temporal_window(temporal_mode)
    t_start = start_utc if start_utc is not None else def_start
    t_end = end_utc if end_utc is not None else def_end
    _validate_iso8601_bounds(t_start, t_end)

    prov: dict[str, Any] = {
        "producer": "nisar-tessera-sdk",
        "producer_version": __version__,
        "license": "AGPL-3.0-or-later",
        "radar_products": [
            "NASA-ISRO NISAR L2_GCOV (DHDH/QPDH, 10 m mode 4005 / 20 m mode 2005)",
            "NASA-ISRO NISAR L2_GUNW (repeat-pass 12-36 day interferometric coherence)",
        ],
        "host_compatibility": "TESSERA v2.0 (2B-S / 2B-L) 10 m UTM tile boundary",
        "companion_atbd_doi": "https://doi.org/10.31223/X51N89",
        "parent_benchmark_doi": "https://doi.org/10.31223/X5FV7Q",
        "zenodo_dataset_doi": "https://doi.org/10.5281/zenodo.25704963",
        "specification_repo": "https://github.com/amitportal/geoplugin",
    }
    if source_provenance:
        prov.update(source_provenance)

    return {
        "plugin_id": plugin_id,
        "spec_version": GEOPLUGIN_SPEC_VERSION,
        "spatial_class": "class_1_fine_surface",
        "native_support_radius_m": 20.0,
        "scale_type": "metric_preserving",
        "temporal_mode": temporal_mode,
        "grid_crs": grid_meta["grid_crs"],
        "pixel_size_m": grid_meta["pixel_size_m"],
        "origin_x_m": grid_meta["origin_x_m"],
        "origin_y_m": grid_meta["origin_y_m"],
        "shape_hw": grid_meta["shape_hw"],
        "start_utc": t_start,
        "end_utc": t_end,
        "channel_names": list(NISAR_STATS_12D_NAMES),
        "units": list(NISAR_STATS_12D_UNITS),
        "validity_channel_indices": list(NISAR_STATS_12D_VALIDITY_INDICES),
        "source_provenance": prov,
        "requires_site_centring_audit": False,
    }


def write_nisar_stats12_geoplugin_manifest(
    manifest: dict[str, Any],
    out_manifest_path: str | Path,
) -> Path:
    """Write a validated `.geoplugin.json` manifest cleanly to disk."""
    out_p = Path(out_manifest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_p


def export_nisar_stats12_cog_and_manifest(
    stats12_hwd: np.ndarray,
    crs: CRS | str,
    transform: Affine,
    out_tif_path: str | Path,
    out_manifest_path: str | Path | None = None,
    *,
    plugin_id: str = "NISAR_Stats_12D",
    temporal_mode: str = "annual_2026",
    start_utc: str | None = None,
    end_utc: str | None = None,
    source_provenance: dict[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Export a finite 12-band Float32 tiled GeoTIFF (COG-compatible) plus `.geoplugin.json` manifest."""
    arr = np.asarray(stats12_hwd, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 12:
        raise ValueError(f"Expected (H, W, 12) NISAR_Stats_12D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("NISAR_Stats_12D raster must be 100% finite (encode missingness via channel 11 validity)")

    h, w, _ = arr.shape
    manifest = build_nisar_stats12_geoplugin_manifest(
        crs=crs,
        transform=transform,
        shape_hw=(h, w),
        plugin_id=plugin_id,
        temporal_mode=temporal_mode,
        start_utc=start_utc,
        end_utc=end_utc,
        source_provenance=source_provenance,
    )

    out_tif = Path(out_tif_path)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=12,
        dtype="float32",
        crs=manifest["grid_crs"],
        transform=transform,
        compress="deflate",
        tiled=True,
    ) as dst:
        for bi, bname in enumerate(NISAR_STATS_12D_NAMES, start=1):
            dst.write(arr[:, :, bi - 1], bi)
            dst.set_band_description(bi, bname)
        dst.update_tags(
            GEOPLUGIN_SPEC_VERSION=manifest["spec_version"],
            GEOPLUGIN_PLUGIN_ID=manifest["plugin_id"],
            GEOPLUGIN_SCALE_TYPE=manifest["scale_type"],
            GEOPLUGIN_SPATIAL_CLASS=manifest["spatial_class"],
            GEOPLUGIN_TEMPORAL_MODE=manifest["temporal_mode"],
            NISAR_TESSERA_SDK_VERSION=__version__,
        )

    tif_sha = hashlib.sha256(out_tif.read_bytes()).hexdigest()
    manifest["source_provenance"]["geotiff_filename"] = out_tif.name
    manifest["source_provenance"]["geotiff_sha256"] = tif_sha

    man_p = (
        Path(out_manifest_path)
        if out_manifest_path is not None
        else out_tif.with_suffix(out_tif.suffix + ".geoplugin.json")
    )
    write_nisar_stats12_geoplugin_manifest(manifest, man_p)
    return out_tif, man_p, manifest


__all__ = [
    "GEOPLUGIN_SPEC_VERSION",
    "VALID_TEMPORAL_MODES",
    "NISAR_STATS_12D_NAMES",
    "NISAR_STATS_12D_UNITS",
    "NISAR_STATS_12D_VALIDITY_INDICES",
    "validate_utm_10m_snapped_grid",
    "build_nisar_stats12_geoplugin_manifest",
    "write_nisar_stats12_geoplugin_manifest",
    "export_nisar_stats12_cog_and_manifest",
]

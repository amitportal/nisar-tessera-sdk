# SPDX-License-Identifier: AGPL-3.0-or-later
"""Interoperability bridge with upstream ucam-eo/geotessera 0.1-deg int8 tile conventions.

Supports:
- Reading and writing GeoTessera-compatible ``grid_<lon>_<lat>.npy`` (``int8``),
  ``_scales.npy`` (``float16``), and georeferenced ``.tiff`` landmask triplets.
- Matryoshka representation truncation (``16``, ``32``, ``64``, ``128`` dimensions) with
  L2 renormalization and symmetric ``int8`` compression (supporting both ``float32``
  scales matching official ``TESSERA v2.0 quantize.py`` ``132 B/px`` and ``float16``
  scales ``130 B/px``; Feng et al., 2025, arXiv:2506.20380; TESSERA v2: Feng et al.,
  2026, arXiv:2607.03949v1; 2B-distilled checkpoints
  ``https://huggingface.co/geotessera/TESSERA-V-2.0-2B-S`` and
  ``https://huggingface.co/geotessera/TESSERA-V-2.0-2B-L``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

from .constants import MATRYOSHKA_DIMS
from .io_nisar import dequantize_tessera_tile, exact_four_neighbor_valid_mask, quantize_embeddings_int8


def slice_matryoshka_embedding(
    embeddings: np.ndarray,
    dim: int = 128,
    l2_norm: bool = True,
    quantize_int8: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Slice a Matryoshka-ordered ``(..., D)`` embedding tensor to its first ``dim`` channels.

    Args:
        embeddings: Float32 array of shape ``(..., D)`` where ``D >= dim``.
        dim: Target Matryoshka prefix dimensionality (typically in ``{16, 32, 64, 128}``).
        l2_norm: If ``True``, re-normalize each truncated vector onto the unit hypersphere.
        quantize_int8: If ``True``, return ``(int8_array, float16_scales)`` matching
            ``ucam-eo/geotessera`` storage conventions.

    Returns:
        L2-normalized float32 slice ``(..., dim)`` or ``(int8, float16_scale)`` tuple.
    """
    arr = np.asarray(embeddings, dtype=np.float32)
    if dim <= 0 or dim > arr.shape[-1]:
        raise ValueError(f"Requested Matryoshka dim={dim} outside valid range [1, {arr.shape[-1]}]")
    sliced = arr[..., :dim].copy()
    if l2_norm:
        norms = np.linalg.norm(sliced, axis=-1, keepdims=True)
        sliced = sliced / np.maximum(norms, 1e-6)
    if quantize_int8:
        return quantize_embeddings_int8(sliced)
    return sliced


def read_geotessera_tile(
    tile_dir: str | Path,
    tile_name: str,
    tiff_path: str | Path | None = None,
    l2_norm: bool = True,
) -> tuple[np.ndarray, CRS, Affine, np.ndarray]:
    """Read a ``ucam-eo/geotessera`` ``0.1 deg x 0.1 deg`` tile triplet into float32 ``(H, W, D)``."""
    tdir = Path(tile_dir)
    npy_p = tdir / f"{tile_name}.npy"
    scales_p = tdir / f"{tile_name}_scales.npy"
    tif_p = Path(tiff_path) if tiff_path is not None else (tdir / f"{tile_name}.tiff")
    return dequantize_tessera_tile(npy_p, scales_p, tif_p, l2_norm=l2_norm)


def write_geotessera_tile(
    out_dir: str | Path,
    tile_name: str,
    embeddings_hwd: np.ndarray,
    crs: CRS | str,
    transform: Affine,
    valid_mask_hw: np.ndarray | None = None,
    matryoshka_dim: int | None = None,
) -> dict[str, Path]:
    """Write ``(H, W, D)`` NT-128 embeddings as a drop-in ``ucam-eo/geotessera`` ``int8`` tile triplet."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(embeddings_hwd, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (H, W, D) embeddings, got shape {arr.shape}")
    h, w, _ = arr.shape
    if matryoshka_dim is not None:
        arr = slice_matryoshka_embedding(arr, dim=matryoshka_dim, l2_norm=True, quantize_int8=False)
    q_i8, scales_f16 = quantize_embeddings_int8(arr)
    if valid_mask_hw is not None:
        mask = np.asarray(valid_mask_hw, dtype=bool)
        q_i8 = np.where(mask[..., None], q_i8, np.int8(0))
        scales_f16 = np.where(mask, scales_f16, np.float16(0.0))

    npy_path = out / f"{tile_name}.npy"
    scales_path = out / f"{tile_name}_scales.npy"
    tif_path = out / f"{tile_name}.tiff"

    np.save(npy_path, q_i8)
    np.save(scales_path, scales_f16)
    mask_u8 = (
        np.asarray(valid_mask_hw, dtype=np.uint8)
        if valid_mask_hw is not None
        else np.ones((h, w), dtype=np.uint8)
    )
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(mask_u8, 1)
    return {"npy": npy_path, "scales": scales_path, "tiff": tif_path}


def export_aligned_sidecar_for_geotessera_tiff(
    reference_tiff_path: str | Path,
    sidecar_hwd: np.ndarray,
    src_crs: CRS | str,
    src_transform: Affine,
    out_dir: str | Path,
    tile_name: str,
    scale_dtype: str = "float32",
    l2_normalize: bool = True,
) -> dict[str, Path]:
    """Warp a ``(H_src, W_src, D)`` sidecar raster onto an upstream GeoTessera ``.tiff`` affine grid and export ``int8``.

    Enforces exact 4-neighbor bilinear support on finite source pixels so nodata edges never bleed into
    warped outputs. Set ``l2_normalize=True`` (default) for unit-norm neural embeddings (``NISAR_Sidecar_32D``)
    and ``l2_normalize=False`` for physical non-unit-norm stacks such as ``NISAR_Stats_12D``.
    Supports ``scale_dtype="float32"`` (matching official ``TESSERA v2.0 quantize.py`` ``132 B/px`` layout; ``36 B/px`` for ``32-D``)
    and ``scale_dtype="float16"`` (``34 B/px`` = ``25.76%`` of official ``132 B`` TESSERA or ``26.15%`` of ``130 B`` ``fp16``-scale tiles).
    """
    if scale_dtype not in ("float32", "float16"):
        raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}; expected 'float32' or 'float16'")
    arr = np.asarray(sidecar_hwd, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (H, W, D) sidecar array, got shape {arr.shape}")
    dim = int(arr.shape[2])

    with rasterio.open(reference_tiff_path) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        dst_h, dst_w = int(ref.height), int(ref.width)
        ref_mask = ref.read(1) > 0

    src_valid = np.all(np.isfinite(arr), axis=-1)
    bilinear_support = exact_four_neighbor_valid_mask(
        src_valid, src_crs, src_transform, dst_crs, dst_transform, (dst_h, dst_w)
    )

    warped = np.full((dst_h, dst_w, dim), np.nan, dtype=np.float32)
    for ci in range(dim):
        dst_band = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
        reproject(
            source=arr[:, :, ci],
            destination=dst_band,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        warped[:, :, ci] = dst_band

    valid = ref_mask & bilinear_support & np.all(np.isfinite(warped), axis=-1)
    if l2_normalize:
        norms = np.linalg.norm(np.where(valid[..., None], warped, 0.0), axis=-1, keepdims=True)
        valid = valid & (norms[..., 0] > 1e-8)
        scaled_in = np.where(valid[..., None], warped / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    else:
        scaled_in = np.where(valid[..., None], warped, 0.0).astype(np.float32)

    scale_floor = 1e-7 if scale_dtype == "float16" else 1e-12
    absmax = np.abs(scaled_in).max(axis=-1).astype(np.float32)
    scale_f32 = np.maximum(absmax / 127.0, scale_floor).astype(np.float32)
    scales_out = scale_f32.astype(np.float16 if scale_dtype == "float16" else np.float32)
    q_i8 = np.clip(np.round(scaled_in / np.maximum(scales_out.astype(np.float32)[..., None], scale_floor)), -127, 127).astype(np.int8)
    q_i8 = np.where(valid[..., None], q_i8, np.int8(0))
    scales_out = np.where(valid, scales_out, scales_out.dtype.type(0.0))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npy_path = out / f"{tile_name}.npy"
    scales_path = out / f"{tile_name}_scales.npy"
    tif_path = out / f"{tile_name}.tiff"

    np.save(npy_path, q_i8)
    np.save(scales_path, scales_out)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=dst_h,
        width=dst_w,
        count=1,
        dtype="uint8",
        crs=dst_crs,
        transform=dst_transform,
        compress="deflate",
    ) as dst:
        dst.write(valid.astype(np.uint8), 1)
    return {"npy": npy_path, "scales": scales_path, "tiff": tif_path}


def estimate_tile_storage_bytes(
    n_pixels: int = 1_135_000,
    dims: tuple[int, ...] = MATRYOSHKA_DIMS,
) -> dict[str, dict[str, float]]:
    """Estimate uncompressed storage footprint per 0.1-deg tile for FP32 vs GeoTessera INT8+FP16."""
    report: dict[str, dict[str, float]] = {}
    base_fp32_128 = float(n_pixels * 128 * 4)
    for d in dims:
        fp32_bytes = float(n_pixels * d * 4)
        # int8 vector (d bytes) + float16 per-pixel scale (2 bytes)
        int8_bytes = float(n_pixels * (d + 2))
        report[f"d{d}"] = {
            "dim": d,
            "fp32_bytes_per_pixel": float(d * 4),
            "int8_fp16_bytes_per_pixel": float(d + 2),
            "fp32_tile_mib": round(fp32_bytes / (1024.0 * 1024.0), 2),
            "int8_fp16_tile_mib": round(int8_bytes / (1024.0 * 1024.0), 2),
            "compression_vs_128d_fp32": round(base_fp32_128 / int8_bytes, 2),
        }
    return report


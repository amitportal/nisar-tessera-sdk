# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone Public Scientific CLI for `nisar-tessera-sdk` (`v0.4.0`).

Author: Amit Kumar <k.a.m.i.t@protonmail.com>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __license__, __version__
from .geoplugin_bridge import (
    NISAR_STATS_12D_NAMES,
    NISAR_STATS_12D_UNITS,
    VALID_TEMPORAL_MODES,
    build_nisar_stats12_geoplugin_manifest,
    export_nisar_stats12_cog_and_manifest,
    write_nisar_stats12_geoplugin_manifest,
)
from .geotessera_bridge import export_aligned_sidecar_for_geotessera_tiff
from .nisar_2026_streamer import SCHEMA_VERSION_V040
from .sidecar import NisarSidecarEncoder, compute_nisar_summary_stats_12d
from .sidecar_catalog import (
    GLOBAL_12_USCRN_SITES,
    INDIA_36_SITES,
    validate_catalog_disjointness,
)

DEFAULT_REPO_ROOT = Path(os.environ.get("NISAR_TESSERA_ROOT") or Path(__file__).resolve().parents[2])


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def collect_sdk_status(repo_root: Path | None = None, shard_root: Path | None = None) -> dict[str, Any]:
    """Inspect locked SDK artifacts, catalog separation, and optional local shard directory."""
    root = Path(repo_root).resolve() if repo_root is not None else DEFAULT_REPO_ROOT.resolve()
    camp_dir = Path(shard_root).resolve() if shard_root is not None else (root / ".local" / "india_campaign")
    shards_dir = camp_dir / "shards"
    uscrn_dir = camp_dir / "uscrn_shards"

    india_present = 0
    if shards_dir.is_dir():
        india_present = sum(1 for s in INDIA_36_SITES if (shards_dir / f"{s.tile_name}.npz").is_file())
    uscrn_present = 0
    if uscrn_dir.is_dir():
        uscrn_present = sum(1 for s in GLOBAL_12_USCRN_SITES if (uscrn_dir / f"{s.station_slug}.npz").is_file())

    plan_p = root / "analysis" / "analysis_plan.json"
    rep_p = root / "datasets" / f"v{__version__}" / "eartharxiv_validation_report.json"
    ckpt_p = root / "models" / f"v{__version__}" / "nisar_sidecar_v040.safetensors"
    rep = _read_json_safe(rep_p)

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package": "nisar-tessera-sdk",
        "version": __version__,
        "license": __license__,
        "schema_version": SCHEMA_VERSION_V040,
        "companion_atbd_doi": "https://doi.org/10.31223/X51N89",
        "parent_benchmark_doi": "https://doi.org/10.31223/X5FV7Q",
        "zenodo_dataset_doi": "https://doi.org/10.5281/zenodo.25704963",
        "repository": "https://github.com/amitportal/nisar-tessera-sdk",
        "artifacts": {
            "analysis_plan_present": plan_p.is_file(),
            "analysis_plan_sha256": _file_sha256(plan_p) if plan_p.is_file() else None,
            "validation_report_present": rep_p.is_file(),
            "sidecar_checkpoint_present": ckpt_p.is_file(),
            "sidecar_checkpoint_sha256": _file_sha256(ckpt_p) if ckpt_p.is_file() else None,
        },
        "locked_report": {
            "india_tiles_ingested": rep.get("india_tiles_ingested") if rep else None,
            "uscrn_stations_ingested": rep.get("uscrn_stations_ingested") if rep else None,
            "encoder_trainable_parameters": rep.get("encoder_trainable_parameters") if rep else None,
            "replay_max_scalar_abs_diff": (
                (rep.get("cross_process_replay_verification") or {}).get("max_scalar_abs_diff")
                if rep
                else None
            ),
        },
        "local_shards": {
            "india_shards_present": f"{india_present}/{len(INDIA_36_SITES)}",
            "uscrn_shards_present": f"{uscrn_present}/{len(GLOBAL_12_USCRN_SITES)}",
        },
    }


def _cmd_stats12(args: argparse.Namespace) -> int:
    import numpy as np
    import rasterio

    with np.load(args.shard_npz) as z:
        for req_k in ("gcov_seq", "gcov_meta", "gunw_feat"):
            if req_k not in z.files:
                raise SystemExit(f"Missing required array {req_k!r} in {args.shard_npz}")
        gcov_seq = np.asarray(z["gcov_seq"], dtype=np.float32)
        gcov_meta = np.asarray(z["gcov_meta"], dtype=np.float32)
        gunw_feat = np.asarray(z["gunw_feat"], dtype=np.float32)

    orig_hw: tuple[int, int] | None = None
    if gcov_seq.ndim == 2:
        t_in = int(gcov_seq.shape[0])
        if gcov_seq.shape != (t_in, 7) or gcov_meta.shape != (t_in, 3) or gunw_feat.shape != (4,):
            raise SystemExit(
                f"Shape mismatch for 2-D single-point shard: gcov_seq={gcov_seq.shape}, "
                f"gcov_meta={gcov_meta.shape}, gunw_feat={gunw_feat.shape}"
            )
        stats12 = compute_nisar_summary_stats_12d(
            gcov_seq[None, :, :],
            gcov_meta[None, :, :],
            gunw_feat[None, :],
        )
    elif gcov_seq.ndim == 3:
        n_in, t_in = int(gcov_seq.shape[0]), int(gcov_seq.shape[1])
        if gcov_seq.shape != (n_in, t_in, 7) or gcov_meta.shape != (n_in, t_in, 3) or gunw_feat.shape != (n_in, 4):
            raise SystemExit(
                f"Shape mismatch for 3-D shard: gcov_seq={gcov_seq.shape}, "
                f"gcov_meta={gcov_meta.shape}, gunw_feat={gunw_feat.shape}"
            )
        stats12 = compute_nisar_summary_stats_12d(gcov_seq, gcov_meta, gunw_feat)
    elif gcov_seq.ndim == 4:
        h_in, w_in, t_in = int(gcov_seq.shape[0]), int(gcov_seq.shape[1]), int(gcov_seq.shape[2])
        if (
            gcov_seq.shape != (h_in, w_in, t_in, 7)
            or gcov_meta.shape != (h_in, w_in, t_in, 3)
            or gunw_feat.shape != (h_in, w_in, 4)
        ):
            raise SystemExit(
                f"Shape mismatch for 4-D raster shard: gcov_seq={gcov_seq.shape}, "
                f"gcov_meta={gcov_meta.shape}, gunw_feat={gunw_feat.shape}"
            )
        orig_hw = (h_in, w_in)
        stats12 = compute_nisar_summary_stats_12d(
            gcov_seq.reshape(h_in * w_in, t_in, 7),
            gcov_meta.reshape(h_in * w_in, t_in, 3),
            gunw_feat.reshape(h_in * w_in, 4),
        ).reshape(h_in, w_in, 12)
    else:
        raise SystemExit(f"Unsupported gcov_seq ndim={gcov_seq.ndim}; expected 2, 3, or 4")

    outputs: dict[str, str] = {}
    if args.out_npy is not None:
        args.out_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_npy, stats12.astype(np.float32))
        outputs["npy"] = str(args.out_npy)

    need_ref = (
        args.out_tif is not None
        or args.align_out_dir is not None
        or args.emit_geoplugin_manifest is not None
    )
    if need_ref:
        if args.reference_tiff is None:
            raise SystemExit(
                "--reference-tiff is required when using --out-tif, --align-out-dir, or --emit-geoplugin-manifest"
            )
        with rasterio.open(args.reference_tiff) as ref:
            ref_h, ref_w = int(ref.height), int(ref.width)
            ref_crs, ref_tr = ref.crs, ref.transform
        if stats12.ndim == 3:
            if (int(stats12.shape[0]), int(stats12.shape[1])) != (ref_h, ref_w):
                raise SystemExit(
                    f"4-D raster shape {(int(stats12.shape[0]), int(stats12.shape[1]))} does not match "
                    f"--reference-tiff grid {(ref_h, ref_w)}"
                )
            arr_hwd = stats12
        elif stats12.shape[0] == ref_h * ref_w:
            arr_hwd = stats12.reshape(ref_h, ref_w, 12)
        else:
            raise SystemExit(f"Cannot reshape {stats12.shape} to reference raster {(ref_h, ref_w, 12)}")

        if args.out_tif is not None and args.emit_geoplugin_manifest is not None:
            tif_p, man_p, _man = export_nisar_stats12_cog_and_manifest(
                stats12_hwd=arr_hwd,
                crs=ref_crs,
                transform=ref_tr,
                out_tif_path=args.out_tif,
                out_manifest_path=args.emit_geoplugin_manifest,
                plugin_id=args.plugin_id,
                temporal_mode=args.temporal_mode,
                start_utc=args.start_utc,
                end_utc=args.end_utc,
                source_provenance={"source_shard": args.shard_npz.name},
            )
            outputs["tif"] = str(tif_p)
            outputs["geoplugin_manifest"] = str(man_p)
        else:
            if args.out_tif is not None:
                args.out_tif.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(
                    args.out_tif,
                    "w",
                    driver="GTiff",
                    height=arr_hwd.shape[0],
                    width=arr_hwd.shape[1],
                    count=12,
                    dtype="float32",
                    crs=ref_crs,
                    transform=ref_tr,
                    compress="deflate",
                    tiled=True,
                ) as dst:
                    for bi, bname in enumerate(NISAR_STATS_12D_NAMES, start=1):
                        dst.write(arr_hwd[:, :, bi - 1].astype(np.float32), bi)
                        dst.set_band_description(bi, bname)
                outputs["tif"] = str(args.out_tif)
            if args.emit_geoplugin_manifest is not None:
                man = build_nisar_stats12_geoplugin_manifest(
                    crs=ref_crs,
                    transform=ref_tr,
                    shape_hw=(ref_h, ref_w),
                    plugin_id=args.plugin_id,
                    temporal_mode=args.temporal_mode,
                    start_utc=args.start_utc,
                    end_utc=args.end_utc,
                    source_provenance={"source_shard": args.shard_npz.name},
                )
                man_p = write_nisar_stats12_geoplugin_manifest(man, args.emit_geoplugin_manifest)
                outputs["geoplugin_manifest"] = str(man_p)

        if args.align_out_dir is not None:
            res_paths = export_aligned_sidecar_for_geotessera_tiff(
                reference_tiff_path=args.reference_tiff,
                sidecar_hwd=arr_hwd,
                src_crs=ref_crs,
                src_transform=ref_tr,
                out_dir=args.align_out_dir,
                tile_name=args.tile_name,
                scale_dtype=args.scale_dtype,
                l2_normalize=False,
            )
            outputs.update({f"aligned_{k}": str(v) for k, v in res_paths.items()})

    print(
        json.dumps(
            {
                "n_channels": 12,
                "shape": list(stats12.shape),
                "grid_hw": list(orig_hw) if orig_hw else None,
                "channel_names": list(NISAR_STATS_12D_NAMES),
                "units": list(NISAR_STATS_12D_UNITS),
                "outputs": outputs,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        raw_argv = ["status", "--json"]

    parser = argparse.ArgumentParser(
        prog="nisar-tessera",
        description=(
            "NISAR-TESSERA SDK CLI: compute zero-training NISAR_Stats_12D, emit GeoPlugin v0.1 "
            "manifests, inspect sidecar checkpoints, and validate the 48-site benchmark catalog."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    st_p = sub.add_parser("status", help="Inspect locked SDK artifacts, hashes, and optional local shard directory.")
    st_p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    st_p.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    st_p.add_argument("--shard-root", type=Path, default=None)

    sub.add_parser("version", help="Print package version, license, and companion benchmark references.")
    sub.add_parser("catalog", help="Validate and display the 48-site India + CONUS USCRN spatial catalog.")

    sc_p = sub.add_parser("sidecar-info", help="Inspect pretrained NISAR_Sidecar_32D weights and quantization spec.")
    sc_p.add_argument("--model-dir", type=Path, default=DEFAULT_REPO_ROOT / "models" / f"v{__version__}")
    sc_p.add_argument("--stem", type=str, default="nisar_sidecar_v040")

    s12_p = sub.add_parser(
        "stats12",
        help="Compute zero-training NISAR_Stats_12D from an .npz GCOV+GUNW archive and optionally export GeoTIFF, GeoTessera int8 tiles, and a .geoplugin.json manifest.",
    )
    s12_p.add_argument("--shard-npz", type=Path, required=True, help="Input .npz containing gcov_seq, gcov_meta, and gunw_feat.")
    s12_p.add_argument("--out-npy", type=Path, default=None, help="Output .npy path for float32 NISAR_Stats_12D array.")
    s12_p.add_argument("--out-tif", type=Path, default=None, help="Output 12-band float32 tiled GeoTIFF path (requires --reference-tiff).")
    s12_p.add_argument("--reference-tiff", type=Path, default=None, help="Reference GeoTIFF defining (H, W), UTM CRS, and 10 m transform.")
    s12_p.add_argument(
        "--emit-geoplugin-manifest",
        type=Path,
        default=None,
        help="Emit a validated 16-field .geoplugin.json manifest (spec_version=0.1.0, class_1_fine_surface, metric_preserving, validity channel 11).",
    )
    s12_p.add_argument("--plugin-id", type=str, default="NISAR_Stats_12D", help="GeoPlugin plugin_id for --emit-geoplugin-manifest.")
    s12_p.add_argument("--temporal-mode", choices=VALID_TEMPORAL_MODES, default="annual_2026", help="GeoPlugin temporal_mode.")
    s12_p.add_argument("--start-utc", type=str, default=None, help="Optional ISO-8601 start_utc override for manifest.")
    s12_p.add_argument("--end-utc", type=str, default=None, help="Optional ISO-8601 end_utc override for manifest.")
    s12_p.add_argument("--align-out-dir", type=Path, default=None, help="Optional output directory for GeoTessera-aligned int8 tile export (l2_normalize=False).")
    s12_p.add_argument("--tile-name", type=str, default="nisar_stats12", help="Output tile stem when using --align-out-dir.")
    s12_p.add_argument("--scale-dtype", choices=("float32", "float16"), default="float16", help="Per-pixel scale dtype for aligned int8 export.")

    args = parser.parse_args(raw_argv)
    if args.cmd == "status":
        st = collect_sdk_status(args.repo_root, args.shard_root)
        print(json.dumps(st, indent=2))
        return 0
    if args.cmd == "version":
        print(
            json.dumps(
                {
                    "package": "nisar-tessera-sdk",
                    "version": __version__,
                    "license": __license__,
                    "author": "Amit Kumar <k.a.m.i.t@protonmail.com>",
                    "orcid": "0009-0002-7329-5412",
                    "companion_atbd_doi": "https://doi.org/10.31223/X51N89",
                    "parent_benchmark_doi": "https://doi.org/10.31223/X5FV7Q",
                    "zenodo_dataset_doi": "https://doi.org/10.5281/zenodo.25704963",
                    "repository": "https://github.com/amitportal/nisar-tessera-sdk",
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "catalog":
        print(json.dumps(validate_catalog_disjointness(), indent=2))
        return 0
    if args.cmd == "sidecar-info":
        mdir = Path(args.model_dir).resolve()
        ckpt = mdir / f"{args.stem}.safetensors"
        mod = NisarSidecarEncoder.from_pretrained(mdir, stem=args.stem, device="cpu").eval()
        print(
            json.dumps(
                {
                    "stem": args.stem,
                    "trainable_parameters": mod.trainable_parameter_count(),
                    "embedding_dim": mod.cfg.embedding_dim,
                    "matryoshka_dims": list(mod.cfg.matryoshka_dims),
                    "int8_fp16_bytes_per_pixel": mod.cfg.embedding_dim + 2,
                    "checkpoint_bytes": ckpt.stat().st_size,
                    "checkpoint_sha256": _file_sha256(ckpt),
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "stats12":
        return _cmd_stats12(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

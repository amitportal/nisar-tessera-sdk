#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Live Single-Granule NASA Earthdata Re-Download, Reproducibility, & GeoPlugin Compatibility Check.

Streams one actual 2026 NASA `NISAR_L2_PR_GCOV` granule + one matching 2026 `NISAR_L2_PR_GUNW`
granule directly from NASA Earthdata / ASF DAAC onto the snapped 10 m UTM grid of a real Indian
benchmark tile, compares every freshly streamed radar channel at the exact `(sy, sx)` coordinates
against the read-only locked shard, exports a live 12-band Float32 `NISAR_Stats_12D` GeoTIFF +
16-field `.geoplugin.json` manifest via `nisar-tessera stats12 --emit-geoplugin-manifest`, and
validates the emitted manifest directly with `geoplugin check-bounds`.

Never prints credentials and never mutates sibling `nisar-tessera` or `geoplugin` repositories.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nisar_tessera.cli import main as sdk_cli_main
from nisar_tessera.cost_ledger import CostLedger
from nisar_tessera.io_nisar import (
    build_utm_10m_tile_grid,
    load_earthdata_credentials,
    search_cmr_nisar_granules,
    slice_remote_gcov_to_grid,
    slice_remote_gunw_coherence_to_grid,
    valid_masked_spatial_anomaly_2d,
)
from nisar_tessera.sidecar_catalog import INDIA_36_SITES


def _find_granule_url(short_names: tuple[str, ...], bbox: tuple[float, float, float, float], target_gid: str) -> str:
    for sn in short_names:
        cands = search_cmr_nisar_granules(sn, bbox, max_items=100)
        for c in cands:
            if c["granule_id"] == target_gid:
                return str(c["h5_url"])
    raise RuntimeError(f"Could not locate {target_gid} via NASA CMR under {short_names}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Live NASA single-granule re-download and GeoPlugin compatibility test.")
    ap.add_argument("--site-id", type=str, default="F16", help="India catalog site_id to live-reproduce (default F16, Wave 3).")
    ap.add_argument("--source-campaign-dir", type=Path, default=REPO_ROOT.parent / "nisar-tessera" / ".local" / "india_campaign")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / ".local" / "live_repro_test")
    args = ap.parse_args()

    spec = next((s for s in INDIA_36_SITES if s.site_id == args.site_id), None)
    if spec is None:
        raise SystemExit(f"Unknown India site_id: {args.site_id}")

    src_meta_p = args.source_campaign_dir / "shards" / f"{spec.tile_name}.json"
    src_npz_p = args.source_campaign_dir / "shards" / f"{spec.tile_name}.npz"
    if not (src_meta_p.is_file() and src_npz_p.is_file()):
        raise SystemExit(f"Source read-only shard missing: {src_npz_p}")

    src_meta = json.loads(src_meta_p.read_text(encoding="utf-8"))
    gcov_ids = list(src_meta["nisar_gcov_2026"]["granule_ids"])
    gcov_doys = list(src_meta["nisar_gcov_2026"]["doys"])
    gcov_orbs = list(src_meta["nisar_gcov_2026"]["orbit_dirs"])
    gunw_ids = list(src_meta["nisar_gunw_2026"]["granule_ids"])

    # Pick first mode-4005 (10 m) GCOV pass and first GUNW pair
    pass_idx = next((i for i, gid in enumerate(gcov_ids) if "_4005_" in gid), 0)
    target_gcov_id = gcov_ids[pass_idx]
    target_gcov_doy = float(gcov_doys[pass_idx])
    target_gcov_asc = 1.0 if gcov_orbs[pass_idx] == "A" else 0.0
    target_gunw_id = gunw_ids[0]

    crs, tr, (h, w), bbox = build_utm_10m_tile_grid(spec.lon, spec.lat, half_deg=0.05, pixel_m=10.0)
    nasa_user, nasa_pass = load_earthdata_credentials(REPO_ROOT)

    gcov_url = _find_granule_url(("NISAR_L2_GCOV_V1", "NISAR_L2_GCOV_PROVISIONAL_V1"), bbox, target_gcov_id)
    gunw_url = _find_granule_url(("NISAR_L2_GUNW_PROVISIONAL_V1",), bbox, target_gunw_id)

    with CostLedger("live_repro", f"{spec.tile_name}_{target_gcov_id}") as ledger:
        gcov_res, gcov_err = slice_remote_gcov_to_grid(
            gcov_url, nasa_user, nasa_pass, crs, tr, (h, w), bbox, pad_deg=0.012
        )
        if gcov_err is not None or gcov_res is None:
            raise RuntimeError(f"Live GCOV stream failed: {gcov_err}")
        gunw_res, gunw_err = slice_remote_gunw_coherence_to_grid(
            gunw_url, nasa_user, nasa_pass, crs, tr, (h, w), bbox, pad_deg=0.015
        )
        if gunw_err is not None or gunw_res is None:
            raise RuntimeError(f"Live GUNW stream failed: {gunw_err}")

    # Reconstruct exact 7-D GCOV token array + 2-D spatial anomaly over the full 10 m UTM tile
    vm_2d = gcov_res["valid_mask"]
    co_safe = np.where(vm_2d, gcov_res["co_linear"], 1e-5).astype(np.float32)
    cr_safe = np.where(vm_2d, gcov_res["cross_linear"], 1e-5).astype(np.float32)
    rtc_safe = np.where(vm_2d, gcov_res["rtc_factor"], 1.0).astype(np.float32)
    spl_safe = np.where(vm_2d, gcov_res["split_delta_db"], 0.0).astype(np.float32)
    co_db_2d = np.where(vm_2d, 10.0 * np.log10(np.clip(co_safe, 1e-5, 20.0)), np.nan)
    anom_2d = valid_masked_spatial_anomaly_2d(co_db_2d, vm_2d, kernel_px=15, scale_db=5.0)
    co_db = 10.0 * np.log10(np.clip(co_safe, 1e-5, 20.0))
    cr_db = 10.0 * np.log10(np.clip(cr_safe, 1e-5, 10.0))

    tok_2d = np.stack(
        [
            np.clip((co_db + 11.0) / 8.0, -3.0, 3.0),
            np.clip((cr_db + 18.0) / 8.0, -3.0, 3.0),
            np.clip((4.0 * cr_safe) / np.maximum(co_safe + cr_safe, 1e-5), 0.0, 1.5),
            np.clip(((co_db - cr_db) - 7.0) / 5.0, -3.0, 3.0),
            np.clip(np.log2(np.clip(rtc_safe, 0.25, 4.0)), -2.0, 2.0),
            np.clip(spl_safe / 3.0, -2.5, 2.5),
            anom_2d.astype(np.float32),
        ],
        axis=-1,
    )
    tok_2d[~vm_2d] = 0.0

    # Compare bit-for-bit (float16 stored precision) against read-only locked shard at exact (sy, sx)
    with np.load(src_npz_p, allow_pickle=False) as z:
        sy = z["sy"].astype(np.int32)
        sx = z["sx"].astype(np.int32)
        ref_tok_f16 = z["gcov_seq"][:, pass_idx, :]
        ref_meta_v = z["gcov_meta"][:, pass_idx, 2]
        ref_gunw_p0 = z["gunw_pair_coherence"][:, 0]

    new_tok_f16 = tok_2d[sy, sx].astype(np.float16)
    tok_exact_equal = bool(np.array_equal(new_tok_f16, ref_tok_f16))
    tok_max_abs_diff = float(np.max(np.abs(new_tok_f16.astype(np.float32) - ref_tok_f16.astype(np.float32))))
    vm_exact_equal = bool(np.array_equal(vm_2d[sy, sx].astype(np.float16), ref_meta_v))

    new_gunw_p0_f16 = gunw_res["coherence"][sy, sx].astype(np.float16)
    both_fin = np.isfinite(new_gunw_p0_f16) & np.isfinite(ref_gunw_p0)
    gunw_nan_match = bool(np.array_equal(np.isfinite(new_gunw_p0_f16), np.isfinite(ref_gunw_p0)))
    gunw_exact_equal = bool(gunw_nan_match and np.array_equal(new_gunw_p0_f16[both_fin], ref_gunw_p0[both_fin]))
    gunw_max_abs_diff = (
        float(np.max(np.abs(new_gunw_p0_f16[both_fin].astype(np.float32) - ref_gunw_p0[both_fin].astype(np.float32))))
        if bool(both_fin.any())
        else 0.0
    )

    # Export a live 12-band Float32 NISAR_Stats_12D GeoTIFF + .geoplugin.json manifest via CLI
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_tif = out_dir / f"{spec.tile_name}_ref10m.tif"
    with rasterio.open(
        ref_tif, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs=crs, transform=tr, compress="deflate"
    ) as dst:
        dst.write(vm_2d.astype(np.uint8), 1)

    # Pack full-tile 4-D single-pass shard for `nisar-tessera stats12`
    coh_2d = gunw_res["coherence"]
    coh_ok = np.isfinite(coh_2d)
    gunw_4d = np.zeros((h, w, 4), dtype=np.float32)
    gunw_4d[..., 0] = np.where(coh_ok, coh_2d, 0.0)
    gunw_4d[..., 1] = 0.0
    gunw_4d[..., 2] = np.where(coh_ok, coh_2d, 0.0)
    gunw_4d[..., 3] = coh_ok.astype(np.float32)

    gcov_meta_4d = np.zeros((h, w, 1, 3), dtype=np.float32)
    gcov_meta_4d[..., 0, 0] = target_gcov_doy
    gcov_meta_4d[..., 0, 1] = target_gcov_asc
    gcov_meta_4d[..., 0, 2] = vm_2d.astype(np.float32)

    live_npz = out_dir / f"{spec.tile_name}_live_1pass.npz"
    np.savez_compressed(
        live_npz,
        gcov_seq=tok_2d[:, :, None, :].astype(np.float16),
        gcov_meta=gcov_meta_4d.astype(np.float16),
        gunw_feat=gunw_4d.astype(np.float16),
    )

    out_tif = out_dir / f"{spec.tile_name}_NISAR_Stats_12D_live.tif"
    out_man = out_dir / f"{spec.tile_name}_NISAR_Stats_12D_live.geoplugin.json"
    rc = sdk_cli_main([
        "stats12",
        "--shard-npz", str(live_npz),
        "--out-tif", str(out_tif),
        "--reference-tiff", str(ref_tif),
        "--emit-geoplugin-manifest", str(out_man),
    ])
    if rc != 0:
        raise RuntimeError(f"nisar-tessera stats12 exited with rc={rc}")

    # Validate emitted manifest with sibling `geoplugin` (read-only import!)
    geoplugin_src = REPO_ROOT.parent / "geoplugin" / "src"
    gp_audit: dict[str, Any] = {"geoplugin_available": False}
    if (geoplugin_src / "geoplugin" / "bounds.py").is_file():
        if str(geoplugin_src) not in sys.path:
            sys.path.insert(0, str(geoplugin_src))
        from geoplugin.bounds import assess_plugin_additive_bounds  # type: ignore[import-not-found]
        from geoplugin.spec import GeoPluginManifest  # type: ignore[import-not-found]

        man_obj = GeoPluginManifest.from_dict(json.loads(out_man.read_text(encoding="utf-8")))
        man_obj.validate()
        gp_audit = assess_plugin_additive_bounds(man_obj)
        gp_audit["geoplugin_available"] = True

    # Confirm sibling nisar-tessera remains bit-for-bit untouched
    nisar_git = subprocess.run(
        ["git", "-C", str(REPO_ROOT.parent / "nisar-tessera"), "--no-optional-locks", "status", "--porcelain"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    report = {
        "passed": bool(
            tok_max_abs_diff == 0.0
            and vm_exact_equal
            and gunw_max_abs_diff == 0.0
            and gp_audit.get("manifest_metadata_bounds_pass") is True
            and gp_audit.get("icc_status") == "unmeasured"
        ),
        "site_id": spec.site_id,
        "tile_name": spec.tile_name,
        "grid_crs": str(crs),
        "grid_hw": [int(h), int(w)],
        "live_gcov_granule_id": target_gcov_id,
        "live_gunw_granule_id": target_gunw_id,
        "gcov_valid_fraction": gcov_res["valid_fraction"],
        "gunw_valid_fraction": gunw_res["valid_fraction"],
        "reproducibility_vs_readonly_shard": {
            "n_pixels_compared": int(len(sy)),
            "gcov_7ch_float16_bit_exact": tok_exact_equal,
            "gcov_7ch_max_abs_diff": tok_max_abs_diff,
            "gcov_valid_mask_bit_exact": vm_exact_equal,
            "gunw_coherence_float16_bit_exact": gunw_exact_equal,
            "gunw_coherence_max_abs_diff": gunw_max_abs_diff,
        },
        "live_stream_cost": {
            "total_network_mib": round(ledger.result["total_network_bytes"] / 2**20, 2),
            "requests_mib_by_provider": {
                k: round(v / 2**20, 2) for k, v in ledger.result["requests_body_bytes_by_provider"].items()
            },
            "wall_seconds": ledger.result["wall_seconds"],
            "cpu_seconds": ledger.result["cpu_seconds_user_plus_system"],
        },
        "exported_cog_mib": round(out_tif.stat().st_size / 2**20, 2),
        "geoplugin_check_bounds": {
            "plugin_id": gp_audit.get("plugin_id"),
            "manifest_metadata_bounds_pass": gp_audit.get("manifest_metadata_bounds_pass"),
            "icc_status": gp_audit.get("icc_status"),
            "all_direct_additive_bounds_pass": gp_audit.get("all_direct_additive_bounds_pass"),
            "recommended_attachment_mode": gp_audit.get("recommended_attachment_mode"),
        },
        "sibling_nisar_tessera_git_status": nisar_git or "clean",
    }
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

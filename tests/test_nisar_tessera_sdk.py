# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline Unit Tests, Synthetic Mini-HDF5 NISAR Fixtures, & GeoPlugin Bridge Verification.

Zero network calls and zero NASA Earthdata credentials required.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nisar_tessera import (
    GLOBAL_12_USCRN_SITES,
    INDIA_36_SITES,
    NISAR_STATS_12D_NAMES,
    NISAR_STATS_12D_UNITS,
    MaskedPassReconHead,
    NisarSidecarConfig,
    NisarSidecarEncoder,
    __license__,
    __version__,
    build_nisar_stats12_geoplugin_manifest,
    build_utm_10m_tile_grid,
    compute_nisar_summary_stats_12d,
    exact_four_neighbor_valid_mask,
    export_aligned_sidecar_for_geotessera_tiff,
    export_nisar_stats12_cog_and_manifest,
    matryoshka_sidecar_barlow_twins_loss,
    quantize_sidecar_int8_roundtrip,
    valid_masked_spatial_anomaly_2d,
    validate_catalog_disjointness,
)
from nisar_tessera.cli import main as cli_main
from nisar_tessera.cost_ledger import LEDGER_SCHEMA, classify_provider, register_redirect_provider, summarize_cost_ledgers
from nisar_tessera.io_nisar import (
    format_utc_iso_exact,
    parse_nisar_cycle_track_dir_frame,
    parse_nisar_gcov_mid_utc,
    parse_nisar_gunw_pair_window,
    parse_nisar_orbit_dir,
    preload_sme2_hdf5,
    redact_url_secrets,
    slice_remote_gcov_to_grid,
    slice_remote_gunw_coherence_to_grid,
    slice_remote_sme2_point_value,
    warp_preloaded_sme2_strict,
)
from nisar_tessera.nisar_2026_streamer import (
    beam_has_required_gedi_fields,
    gedi_shot_quality_mask,
    jrc_gsw_v15_cog_urls,
    match_nearest_unfrozen_uscrn_5cm,
    parse_noaa_uscrn_hourly_utc_text,
    parse_strict_s1_utc_epoch,
    validate_all_gedi_beams_strict_v3,
)
from nisar_tessera.provenance import ssl_training_code_sha256
from nisar_tessera.sidecar_trainer import (
    NISAR_STRICT_SSL_KEYS,
    NisarSidecarTrainerAndEvaluator,
    _aggregate_gunw_pairs_torch,
    apply_holm_bonferroni,
    apply_temporal_pass_mask,
    load_analysis_plan,
    paired_spatial_cluster_inference,
    sme2_recommended_mask,
    split_disjoint_temporal_views,
    tile_centre_features,
    validate_strict_ssl_history_records,
)
from nisar_tessera.tessera_v2_bridge import (
    MONSOON_DOY_END,
    MONSOON_DOY_START,
    apply_s2_pb0400_boa_offset,
    enforce_joint_s1_pol_pair,
    read_raster_pixels_gate_isolated,
)

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


class _LocalByteRangeSession:
    """Offline mock requests.Session serving HTTP Range requests directly from a local HDF5 file."""

    def __init__(self, file_bytes: bytes) -> None:
        self._data = file_bytes

    def get(self, url: str, headers: dict[str, str] | None = None, timeout: float = 25.0, **kwargs: Any) -> Any:
        rng = (headers or {}).get("Range", "")
        assert rng.startswith("bytes="), f"Expected Range header, got {rng!r}"
        s_str, e_str = rng.split("=", 1)[1].split("-", 1)
        s, e = int(s_str), min(len(self._data) - 1, int(e_str))
        chunk = self._data[s : e + 1]

        class _Resp:
            status_code = 206
            content = chunk
            headers = {"Content-Range": f"bytes {s}-{e}/{len(self._data)}"}

            def raise_for_status(self) -> None:
                return None

        return _Resp()

    def close(self) -> None:
        return None


def _build_synthetic_gcov_h5(path: Path) -> tuple[str, tuple[float, float, float, float]]:
    """Create a realistic chunked gzip+shuffle synthetic NISAR L2_PR_GCOV HDF5 (mode 4005, DHDH)."""
    crs, tr, (h, w), bbox = build_utm_10m_tile_grid(85.35, 19.75, half_deg=0.002, pixel_m=10.0)
    epsg = int(crs.to_epsg())
    # Pad source coordinates slightly beyond bbox
    pad_n = 16
    nx = w + 2 * pad_n
    ny = h + 2 * pad_n
    x0 = tr.c - pad_n * 10.0 + 5.0
    y0 = tr.f + pad_n * 10.0 - 5.0
    xs = x0 + np.arange(nx, dtype=np.float64) * 10.0
    ys = y0 - np.arange(ny, dtype=np.float64) * 10.0

    rng = np.random.default_rng(2026)
    hh = rng.uniform(0.05, 0.35, size=(ny, nx)).astype(np.float32)
    hv = rng.uniform(0.01, 0.08, size=(ny, nx)).astype(np.float32)
    rtc = rng.uniform(0.75, 1.25, size=(ny, nx)).astype(np.float32)
    mask = np.ones((ny, nx), dtype=np.uint8)
    mask[0, 0] = 0

    # FrequencyB at 20 m spacing
    nx_b, ny_b = max(4, nx // 2), max(4, ny // 2)
    xs_b = x0 + 5.0 + np.arange(nx_b, dtype=np.float64) * 20.0
    ys_b = y0 - 5.0 - np.arange(ny_b, dtype=np.float64) * 20.0
    hh_b = (hh[: ny_b * 2 : 2, : nx_b * 2 : 2] * 0.92).astype(np.float32)
    mask_b = np.ones((ny_b, nx_b), dtype=np.uint8)

    with h5py.File(path, "w") as h5:
        ga = h5.create_group("science/LSAR/GCOV/grids/frequencyA")
        ga.create_dataset("listOfCovarianceTerms", data=np.array([b"HHHH", b"HVHV"]))
        ga.create_dataset("xCoordinates", data=xs)
        ga.create_dataset("yCoordinates", data=ys)
        ga.create_dataset("projection", data=np.int32(epsg))
        ch = (min(16, ny), min(16, nx))
        ga.create_dataset("HHHH", data=hh, chunks=ch, compression="gzip", shuffle=True)
        ga.create_dataset("HVHV", data=hv, chunks=ch, compression="gzip", shuffle=True)
        ga.create_dataset("rtcGammaToSigmaFactor", data=rtc, chunks=ch, compression="gzip", shuffle=True)
        ga.create_dataset("mask", data=mask, chunks=ch, compression="gzip", shuffle=False)

        gb = h5.create_group("science/LSAR/GCOV/grids/frequencyB")
        gb.create_dataset("xCoordinates", data=xs_b)
        gb.create_dataset("yCoordinates", data=ys_b)
        gb.create_dataset("projection", data=np.int32(epsg))
        ch_b = (min(8, ny_b), min(8, nx_b))
        gb.create_dataset("HHHH", data=hh_b, chunks=ch_b, compression="gzip", shuffle=True)
        gb.create_dataset("mask", data=mask_b, chunks=ch_b, compression="gzip", shuffle=False)
    return f"EPSG:{epsg}", bbox


def _build_synthetic_gunw_h5(path: Path) -> tuple[str, tuple[float, float, float, float]]:
    """Create a realistic chunked gzip+shuffle synthetic NISAR L2_PR_GUNW HDF5."""
    crs, tr, (h, w), bbox = build_utm_10m_tile_grid(85.35, 19.75, half_deg=0.002, pixel_m=10.0)
    epsg = int(crs.to_epsg())
    pad_n = 8
    nx = max(8, (w // 2) + 2 * pad_n)
    ny = max(8, (h // 2) + 2 * pad_n)
    x0 = tr.c - pad_n * 20.0 + 10.0
    y0 = tr.f + pad_n * 20.0 - 10.0
    xs = x0 + np.arange(nx, dtype=np.float64) * 20.0
    ys = y0 - np.arange(ny, dtype=np.float64) * 20.0
    rng = np.random.default_rng(77)
    coh = rng.uniform(0.25, 0.85, size=(ny, nx)).astype(np.float32)

    with h5py.File(path, "w") as h5:
        g = h5.create_group("science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram")
        g.create_dataset("xCoordinates", data=xs)
        g.create_dataset("yCoordinates", data=ys)
        g.create_dataset("projection", data=np.int32(epsg))
        hh = g.create_group("HH")
        hh.create_dataset(
            "coherenceMagnitude",
            data=coh,
            chunks=(min(8, ny), min(8, nx)),
            compression="gzip",
            shuffle=True,
        )
    return f"EPSG:{epsg}", bbox


def _build_synthetic_sme2_h5(path: Path) -> tuple[float, float]:
    """Create a synthetic 200 m EPSG:6933 NISAR L3_PR_SME2 HDF5 around an exact station coordinate."""
    from pyproj import Transformer

    lon, lat = -96.6098, 39.1027
    px, py = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True).transform(lon, lat)
    xs = (px - 600.0) + np.arange(8, dtype=np.float64) * 200.0
    ys = (py + 600.0) - np.arange(8, dtype=np.float64) * 200.0
    sm = np.full((8, 8), 0.245, dtype=np.float32)
    rqf = np.full((8, 8), 8, dtype=np.int32)  # bit 0 == 0 (recommended) + bit 3 (DSG)
    unc = np.full((8, 8), 0.042, dtype=np.float32)
    hh = np.full((8, 8), 0.14, dtype=np.float32)
    hv = np.full((8, 8), 0.03, dtype=np.float32)
    nesz = np.full((8, 8), -32.0, dtype=np.float32)
    lia = np.full((8, 8), 41.2, dtype=np.float32)

    with h5py.File(path, "w") as h5:
        g = h5.create_group("science/LSAR/SME2/grids")
        g.create_dataset("xCoordinates", data=xs)
        g.create_dataset("yCoordinates", data=ys)
        g.create_dataset("projection", data=np.int32(6933))
        g.create_dataset("soilMoisture", data=sm)
        g.create_dataset("retrievalQualityFlag", data=rqf)
        g.create_dataset("soilMoistureUncertainty", data=unc)
        fa = g.create_group("radarData/frequencyA")
        fa.create_dataset("sigma0HH", data=hh)
        fa.create_dataset("sigma0HV", data=hv)
        fa.create_dataset("noiseEquivalentBackscatterHH", data=nesz)
        fb = g.create_group("radarData/frequencyB")
        fb.create_dataset("sigma0HH", data=hh * 0.95)
        anc = g.create_group("ancillaryData")
        anc.create_dataset("localIncidenceAngle", data=lia)
    return lon, lat


def test_offline_synthetic_mini_hdf5_gcov_gunw_sme2_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real HDF5 byte-range chunk streaming + gzip/shuffle decode on offline synthetic GCOV/GUNW/SME2."""
    import nisar_tessera.io_nisar as io_mod

    gcov_p = tmp_path / "mini_gcov.h5"
    gunw_p = tmp_path / "mini_gunw.h5"
    sme2_p = tmp_path / "mini_sme2.h5"
    _epsg_g, bbox_g = _build_synthetic_gcov_h5(gcov_p)
    _epsg_w, _bbox_w = _build_synthetic_gunw_h5(gunw_p)
    st_lon, st_lat = _build_synthetic_sme2_h5(sme2_p)

    crs, tr, shape_hw, _ = build_utm_10m_tile_grid(85.35, 19.75, half_deg=0.002, pixel_m=10.0)

    def _run_with_local_h5(h5_file: Path, fn: Any, *args: Any, **kwargs: Any) -> Any:
        raw = h5_file.read_bytes()
        monkeypatch.setattr(io_mod, "_resolve_earthdata_signed_url", lambda u, usr, pw, timeout_sec=25.0: (u, {}))
        monkeypatch.setattr(io_mod, "_make_pooled_session", lambda pool_size=16: _LocalByteRangeSession(raw))
        return fn(*args, **kwargs)

    gcov_res, gcov_err = _run_with_local_h5(
        gcov_p,
        slice_remote_gcov_to_grid,
        "https://offline.test/mini_gcov.h5",
        "u",
        "p",
        crs,
        tr,
        shape_hw,
        bbox_g,
        pad_deg=0.0005,
    )
    assert gcov_err is None and gcov_res is not None
    assert gcov_res["co_key"] == "HHHH" and gcov_res["cross_key"] == "HVHV"
    assert gcov_res["valid_fraction"] > 0.90
    assert gcov_res["hdf5_presence_receipt"]["freqB_group"] is True
    assert float(np.nanmedian(gcov_res["split_delta_db"][gcov_res["split_valid_mask"]])) > 0.1

    gunw_res, gunw_err = _run_with_local_h5(
        gunw_p,
        slice_remote_gunw_coherence_to_grid,
        "https://offline.test/mini_gunw.h5",
        "u",
        "p",
        crs,
        tr,
        shape_hw,
        bbox_g,
        pad_deg=0.0005,
    )
    assert gunw_err is None and gunw_res is not None
    assert gunw_res["pol"] == "HH"
    assert gunw_res["valid_fraction"] > 0.90
    coh_vals = gunw_res["coherence"][gunw_res["valid_mask"]]
    assert float(coh_vals.min()) >= 0.20 and float(coh_vals.max()) <= 0.90

    sme2_res, sme2_err = _run_with_local_h5(
        sme2_p,
        slice_remote_sme2_point_value,
        "https://offline.test/mini_sme2.h5",
        "u",
        "p",
        st_lon,
        st_lat,
    )
    assert sme2_err is None and sme2_res is not None
    assert abs(sme2_res["soil_moisture_m3m3"] - 0.245) < 1e-5
    assert sme2_res["rqf"] == 8 and (sme2_res["rqf"] & 1) == 0

    # Also verify preload_sme2_hdf5 + strict 4-neighbor warp
    pre = preload_sme2_hdf5(sme2_p)
    dst_crs, dst_tr, dst_shape, _ = build_utm_10m_tile_grid(st_lon, st_lat, half_deg=0.001, pixel_m=10.0)
    warped = warp_preloaded_sme2_strict(pre, dst_crs, dst_tr, dst_shape)
    assert bool(warped["strict_clear_rqf0_10m"].any())
    assert np.allclose(warped["sme2_native_200m_sm"][warped["strict_clear_rqf0_10m"]], 0.245, atol=1e-5)


def test_geoplugin_manifest_producer_and_cross_validation_with_geoplugin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `nisar-tessera stats12 --emit-geoplugin-manifest` and validate with sibling `geoplugin`."""
    rng = np.random.default_rng(42)
    h, w, t_max = 8, 8, 6
    gcov_seq = rng.normal(size=(h, w, t_max, 7)).astype(np.float32)
    gcov_meta = np.zeros((h, w, t_max, 3), dtype=np.float32)
    gcov_meta[..., 0] = np.linspace(30.0, 300.0, t_max)
    gcov_meta[..., 2] = 1.0
    gunw_feat = rng.uniform(0.15, 0.85, size=(h, w, 4)).astype(np.float32)
    gunw_feat[..., 3] = 1.0

    npz_p = tmp_path / "mini_tile.npz"
    np.savez_compressed(npz_p, gcov_seq=gcov_seq, gcov_meta=gcov_meta, gunw_feat=gunw_feat)

    ref_tif = tmp_path / "ref_utm10m.tif"
    tr = from_origin(500000.0, 2000080.0, 10.0, 10.0)
    with rasterio.open(
        ref_tif, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs="EPSG:32645", transform=tr
    ) as dst:
        dst.write(np.ones((h, w), dtype=np.uint8), 1)

    out_tif = tmp_path / "nisar_stats12.tif"
    out_man = tmp_path / "nisar_stats12.geoplugin.json"
    rc = cli_main([
        "stats12",
        "--shard-npz", str(npz_p),
        "--out-tif", str(out_tif),
        "--reference-tiff", str(ref_tif),
        "--emit-geoplugin-manifest", str(out_man),
    ])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["n_channels"] == 12
    assert cli_out["outputs"]["geoplugin_manifest"] == str(out_man)
    assert out_tif.is_file() and out_man.is_file()

    man_doc = json.loads(out_man.read_text(encoding="utf-8"))
    req_16 = (
        "plugin_id", "spec_version", "spatial_class", "native_support_radius_m",
        "scale_type", "temporal_mode", "grid_crs", "pixel_size_m",
        "origin_x_m", "origin_y_m", "shape_hw", "start_utc", "end_utc",
        "channel_names", "units", "validity_channel_indices",
    )
    for k in req_16:
        assert k in man_doc, f"Missing required GeoPlugin v0.1 field {k}"
    assert man_doc["spec_version"] == "0.1.0"
    assert man_doc["spatial_class"] == "class_1_fine_surface"
    assert man_doc["native_support_radius_m"] == 20.0
    assert man_doc["scale_type"] == "metric_preserving"
    assert man_doc["validity_channel_indices"] == [11]
    assert len(man_doc["channel_names"]) == 12 and len(man_doc["units"]) == 12
    assert man_doc["channel_names"] == list(NISAR_STATS_12D_NAMES)
    assert man_doc["units"] == list(NISAR_STATS_12D_UNITS)

    with rasterio.open(out_tif) as ds:
        assert ds.count == 12
        assert ds.profile.get("tiled") is True
        assert ds.tags().get("GEOPLUGIN_SPEC_VERSION") == "0.1.0"
        assert ds.tags().get("GEOPLUGIN_SCALE_TYPE") == "metric_preserving"
        assert np.isfinite(ds.read()).all()

    # Reject unsnapped UTM origin (origin_x % 10 != 0) and non-UTM CRS
    with pytest.raises(ValueError, match="not snapped"):
        build_nisar_stats12_geoplugin_manifest("EPSG:32645", from_origin(500003.0, 2000080.0, 10.0, 10.0), (h, w))
    with pytest.raises(ValueError, match="UTM CRS"):
        build_nisar_stats12_geoplugin_manifest("EPSG:4326", from_origin(80.0, 20.0, 10.0, 10.0), (h, w))

    # Direct Python API export helper
    stats12 = compute_nisar_summary_stats_12d(
        gcov_seq.reshape(h * w, t_max, 7),
        gcov_meta.reshape(h * w, t_max, 3),
        gunw_feat.reshape(h * w, 4),
    ).reshape(h, w, 12)
    tif2, man2, doc2 = export_nisar_stats12_cog_and_manifest(
        stats12, "EPSG:32645", tr, tmp_path / "api_stats12.tif", temporal_mode="monsoon_2026_all_weather"
    )
    assert tif2.is_file() and man2.is_file()
    assert doc2["temporal_mode"] == "monsoon_2026_all_weather"
    assert doc2["start_utc"] == "2026-06-01T00:00:00Z"

    # Cross-validate directly against sibling `geoplugin` validator when present on disk (read-only import!)
    geoplugin_src = REPO_ROOT.parent / "geoplugin" / "src"
    if (geoplugin_src / "geoplugin" / "spec.py").is_file():
        if str(geoplugin_src) not in sys.path:
            sys.path.insert(0, str(geoplugin_src))
        from geoplugin.bounds import assess_plugin_additive_bounds  # type: ignore[import-not-found]
        from geoplugin.cli import main as geoplugin_cli_main  # type: ignore[import-not-found]
        from geoplugin.spec import GeoPluginManifest  # type: ignore[import-not-found]

        gp_man = GeoPluginManifest.from_dict(man_doc)
        gp_man.validate()
        res_man_only = assess_plugin_additive_bounds(gp_man)
        assert res_man_only["manifest_metadata_bounds_pass"] is True
        assert res_man_only["icc_status"] == "unmeasured"
        assert res_man_only["all_direct_additive_bounds_pass"] is False

        # CLI check-bounds invocation
        assert geoplugin_cli_main(["check-bounds", "--manifest", str(out_man)]) == 0
        chk_out = json.loads(capsys.readouterr().out)
        assert chk_out["plugin_id"] == "NISAR_Stats_12D"
        assert chk_out["manifest_metadata_bounds_pass"] is True
        assert chk_out["icc_status"] == "unmeasured"
        assert chk_out["all_direct_additive_bounds_pass"] is False

        # Full array-level audit on synthetic low-ICC multi-site features -> measured_pass!
        feats = rng.normal(size=(400, 12)).astype(np.float32)
        cids = np.repeat(np.arange(8), 50)
        umask = np.ones(400, dtype=bool)
        res_arr = assess_plugin_additive_bounds(gp_man, features=feats, cluster_ids=cids, uniform_mask=umask)
        assert res_arr["icc_status"] == "measured_pass"
        assert res_arr["all_direct_additive_bounds_pass"] is True


def test_catalog_and_cryptographic_lineage_invariants() -> None:
    rep = validate_catalog_disjointness(INDIA_36_SITES, GLOBAL_12_USCRN_SITES)
    assert rep["valid"] is True
    assert rep["total_sites"] == 48
    assert rep["india_full_splits"] == {"train": 16, "val": 4, "test": 16}
    assert rep["uscrn_total_stations"] == 12

    plan, sha, index = load_analysis_plan(REPO_ROOT)
    assert sha == "c16fd5c4ffb0b4d56d66bbeac627e8d354d2f4b5e1058d0a9d82196dc1f734c5"
    assert sum(1 for v in index.values() if v == "H1_nisar_added_value") == 6
    assert sum(1 for v in index.values() if v == "H2_learned_sidecar_vs_cheap_stats") == 4
    assert plan["version"] == 2

    assert ssl_training_code_sha256(REPO_ROOT) == "3994acd860b0476865fbfc2e8850a2d416ee6b914c268f22ebf14493c24ef35f"
    assert "worldcover" not in NISAR_STRICT_SSL_KEYS
    assert "gedi_agbd" not in NISAR_STRICT_SSL_KEYS


def test_exact_bilinear_support_and_spatial_anomaly_no_bleed() -> None:
    tr_aligned = from_origin(0.0, 40.0, 10.0, 10.0)
    v_al = np.ones((4, 4), dtype=bool)
    v_al[0, 0] = False
    v_al[2, 2] = False
    m_al = exact_four_neighbor_valid_mask(v_al, "EPSG:32645", tr_aligned, "EPSG:32645", tr_aligned, (4, 4))
    assert bool(m_al[0, 0]) is False and bool(m_al[2, 2]) is False
    assert bool(m_al[1, 1]) is True and bool(m_al[3, 3]) is True

    arr = np.full((31, 31), -10.0, dtype=np.float32)
    mask = np.ones((31, 31), dtype=bool)
    arr[:15, :15] = 9999.0
    mask[:15, :15] = False
    anom = valid_masked_spatial_anomaly_2d(arr, mask, kernel_px=21, scale_db=5.0)
    assert np.all(anom[~mask] == 0.0)
    assert float(np.max(np.abs(anom[mask]))) < 1e-6


def test_pure_nisar_sidecar_forward_quantization_and_disjoint_views(tmp_path: Path) -> None:
    torch.manual_seed(17)
    mod = NisarSidecarEncoder(NisarSidecarConfig()).eval()
    rec = MaskedPassReconHead(emb_dim=32, out_dim=3).eval()
    assert mod.trainable_parameter_count() == 752545
    assert not any(isinstance(m, torch.nn.GRU) for m in mod.modules())

    bsz, t_max = 16, 10
    seq = torch.randn(bsz, t_max, 7)
    meta = torch.zeros(bsz, t_max, 3)
    meta[..., 0] = torch.linspace(30.0, 330.0, t_max).unsqueeze(0).expand(bsz, -1)
    meta[..., 1] = torch.randint(0, 2, (bsz, t_max)).float()
    meta[..., 2] = 1.0
    gw = torch.rand(bsz, 4) * 0.5

    gen1 = torch.Generator(device="cpu").manual_seed(42)
    s1, m1, gw1, held1 = apply_temporal_pass_mask(seq, meta, gw, generator=gen1)
    assert float(gw1.abs().max().item()) == 0.0
    seq_pert = seq.clone()
    seq_pert[held1] = 123.45
    gen2 = torch.Generator(device="cpu").manual_seed(42)
    s2, m2, gw2, _ = apply_temporal_pass_mask(seq_pert, meta, gw, generator=gen2)
    with torch.no_grad():
        assert float((mod(s1, m1, gw1) - mod(s2, m2, gw2)).abs().max().item()) == 0.0
        assert float((rec(mod(s1, m1, gw1), meta[..., 0], meta[..., 1]) - rec(mod(s2, m2, gw2), meta[..., 0], meta[..., 1])).abs().max().item()) == 0.0

    p_coh = torch.rand(bsz, 4) * 0.8 + 0.1
    p_doys = torch.tensor(
        [[30, 30, 63, 63], [150, 150, 180, 180], [180, 180, 230, 230], [297, 297, 330, 330]],
        dtype=torch.int32,
    ).unsqueeze(0).expand(bsz, -1, -1).clone()
    (sa, ma, ga), (sb, mb, gb), mask_a, mask_b = split_disjoint_temporal_views(
        seq, meta, p_coh, p_doys, generator=torch.Generator().manual_seed(9), return_pair_masks=True
    )
    assert not bool(((ma[..., 2] > 0.5) & (mb[..., 2] > 0.5)).any())
    assert not bool((mask_a & mask_b).any())
    agg_t = _aggregate_gunw_pairs_torch(p_coh, torch.ones((bsz, 4), dtype=torch.bool), torch.full((bsz,), 4, dtype=torch.long)).numpy()
    assert np.allclose(agg_t[:, 0], np.nanmedian(p_coh.numpy(), axis=1), atol=1e-6)

    with torch.no_grad():
        assert torch.isfinite(matryoshka_sidecar_barlow_twins_loss(mod(sa, ma, ga), mod(sb, mb, gb)))

    mod.save_pretrained(tmp_path, stem="test_sidecar")
    reloaded = NisarSidecarEncoder.from_pretrained(tmp_path, stem="test_sidecar", device="cpu").eval()
    trainer = NisarSidecarTrainerAndEvaluator(tmp_path)
    z1 = trainer.encode_sidecar_cpu_deterministic(mod, seq.numpy(), meta.numpy(), gw.numpy())
    z2 = trainer.encode_sidecar_cpu_deterministic(reloaded, seq.numpy(), meta.numpy(), gw.numpy())
    assert float(np.max(np.abs(z1 - z2))) == 0.0
    z_i8 = quantize_sidecar_int8_roundtrip(z1)
    assert float(np.mean(np.sum(z1 * z_i8, axis=-1))) > 0.999


def test_parsers_inference_cost_ledger_and_bridge_invariants(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Joint S1 polarization + continuous S2 BOA offset
    pair, partial = enforce_joint_s1_pol_pair(
        np.array([6000.0, 5500.0, 0.0], dtype=np.float32),
        np.array([True, True, False]),
        np.array([3500.0, 0.0, 3200.0], dtype=np.float32),
        np.array([True, False, True]),
    )
    assert partial == 2 and list(pair[:, 0] > 0.0) == [True, False, False]
    boa, n_dark = apply_s2_pb0400_boa_offset(np.array([[0.0, 800.0, 1500.0]], dtype=np.float32), np.array([True]), 5.12)
    assert n_dark == 1 and np.allclose(boa[0], [0.0, 0.0, 500.0])

    # Granule parsers & secret redaction
    assert parse_nisar_orbit_dir("NISAR_L2_PR_GCOV_023_077_D_083_4005_DHDH_A_20260619T131956_20260619T132030_P05023_N_F_J_001") == "D"
    gid = "NISAR_L2_PR_GCOV_024_106_A_019_4005_DHDH_A_20260703T130006_20260703T130041_P05036_P_F_J_001"
    assert parse_nisar_cycle_track_dir_frame(gid) == ("024", "106", "A", "019")
    assert format_utc_iso_exact(parse_nisar_gcov_mid_utc(gid)) == "2026-07-03T13:00:23.5Z"
    gw = parse_nisar_gunw_pair_window(
        "NISAR_L2_PR_GUNW_023_113_A_008_024_4000_SH_20260622T003309_20260622T003343_20260704T003308_20260704T003343_P05023_N_F_J_001"
    )
    assert gw is not None and MONSOON_DOY_START <= gw["ref_doy"] <= MONSOON_DOY_END and MONSOON_DOY_START <= gw["sec_doy"] <= MONSOON_DOY_END
    assert "SECRET" not in redact_url_secrets("https://d1.cloudfront.net/a.h5?Signature=SECRET&Policy=P1")

    # USCRN parser + NUL-block corruption + 5cm matcher + SME2 RQF + GEDI V3 + JRC v1.5
    row1 = "63899 20260308 0200 20260308 0200 7.003 -87.05 31.14 " + " ".join(["15.0"] * 20) + " 0.210 0.220 0.230 -99.0 -99.0 18.5 18.0 -1.0"
    parsed = parse_noaa_uscrn_hourly_utc_text(("\x00" * 244) + row1 + "\n", "AL_Brewton_3_NNE")
    assert parsed["nul_corrupted_records_skipped"] == 1 and not np.isfinite(parsed["hourly"][0]["sm20"])
    rec_m, _ = match_nearest_unfrozen_uscrn_5cm([{"utc_epoch": 100.0, "sm5": 0.22}], 160.0)
    assert rec_m is not None
    assert sme2_recommended_mask(np.array([0.2, 0.2, 0.2], dtype=np.float32), np.array([8, 9, 16], dtype=np.float32)).tolist() == [True, False, False]
    assert parse_strict_s1_utc_epoch("2026-09-08T00:10:50.500Z") > 0.0
    assert beam_has_required_gedi_fields({"lat_lowestmode": 1, "lon_lowestmode": 1, "agbd": 1, "agbd_se": 1, "degrade_flag": 1, "elev_highestreturn": 1, "elev_lowestmode": 1, "l4a_quality_flag_rel3": 1, "l2a_quality_flag_rel3": 1})[0] is True
    assert validate_all_gedi_beams_strict_v3({"BEAM0000": {"lat_lowestmode": np.ones(3)}})[1] is not None
    assert gedi_shot_quality_mask(np.array([1, 1]), np.array([1, 1]), np.array([0, 0]), np.array([100.0, 100.0]), np.array([10.0, -1.0]), np.array([20.0, 20.0])).tolist() == [True, False]
    assert "v1_5_2024" in jrc_gsw_v15_cog_urls(85.35, 21.95)[0]

    # Gate-isolated raster reads & SSL history validation & tile centring
    class _MockDs:
        def read(self, band: int, window: Any) -> np.ndarray:
            if int(window.col_off) + int(window.width) > 50:
                raise OSError("sup fail")
            return np.full((int(window.height), int(window.width)), 7.0, dtype=np.float32)

    vals, ok, errs = read_raster_pixels_gate_isolated(_MockDs(), np.array([5, 80]), np.array([5, 80]), np.array([True, True]), np.array([True, False]))
    assert errs == 1 and ok.tolist() == [True, False] and float(vals[0]) == 7.0
    assert len(validate_strict_ssl_history_records([{"epoch": 1, "train_ssl_loss": 0.4, "nonfinite_batches_skipped": 0}])) == 1

    x = np.ones((200, 2), dtype=np.float32)
    x[100:] = 10.0
    uni = np.concatenate([np.ones(100, dtype=np.uint8), np.zeros(100, dtype=np.uint8)])
    tc = tile_centre_features(x, np.zeros(200, dtype=np.int32), uni)
    assert np.allclose(tc[:100], 0.0) and np.allclose(tc[100:], 9.0)

    # Paired cluster inference + Holm-Bonferroni
    blocks = np.repeat(np.arange(10), 20)
    y = np.tile(np.array([0, 1] * 10), 10)
    base = y.copy()
    base[::2] = 1 - base[::2]
    r_win = paired_spatial_cluster_inference(blocks, y, base, y, lambda yt, yp: float(np.mean(yt == yp)), n_boot=200)
    apply_holm_bonferroni([r_win], alpha=0.05)
    assert r_win["outcome"] == "WIN"

    # Cost ledger + aligned GeoTessera bridge + CLI version/status/catalog/sidecar-info
    register_redirect_provider("https://nisar.asf.earthdatacloud.nasa.gov/f.h5", "https://d9.cloudfront.net/f.h5")
    assert classify_provider("https://d9.cloudfront.net/f.h5") == "nasa_earthdata_asf"
    (tmp_path / "india_T1.json").write_text(
        json.dumps({"schema": LEDGER_SCHEMA, "completed_ok": True, "shard_npz_sha256": "s1", "total_network_bytes": 4 * 2**20, "requests_body_bytes_by_provider": {"nasa_earthdata_asf": 2 * 2**20}, "gdal_network_downloaded_bytes": 2 * 2**20, "cpu_seconds_user_plus_system": 10.0, "wall_seconds": 20.0, "stored_shard_bytes": 2**20}),
        encoding="utf-8",
    )
    assert summarize_cost_ledgers(tmp_path, [("india", "T1", tmp_path / "x.npz", "s1")])["n_sites_measured"] == 1

    ref_tif = tmp_path / "ref_sub.tif"
    with rasterio.open(ref_tif, "w", driver="GTiff", height=4, width=4, count=1, dtype="uint8", crs="EPSG:32645", transform=from_origin(500005.0, 2000045.0, 10.0, 10.0)) as dst:
        dst.write(np.ones((4, 4), dtype=np.uint8), 1)
    aligned = export_aligned_sidecar_for_geotessera_tiff(
        ref_tif, np.full((6, 6, 12), 2.0, dtype=np.float32), "EPSG:32645", from_origin(500000.0, 2000050.0, 10.0, 10.0), tmp_path / "al", "t", l2_normalize=False
    )
    assert aligned["npy"].is_file() and aligned["scales"].is_file() and aligned["tiff"].is_file()

    assert cli_main(["version"]) == 0
    assert json.loads(capsys.readouterr().out)["license"] == "AGPL-3.0-or-later"
    assert cli_main(["catalog"]) == 0
    assert json.loads(capsys.readouterr().out)["total_sites"] == 48
    assert cli_main(["status", "--json"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["package"] == "nisar-tessera-sdk"
    assert cli_main(["sidecar-info"]) == 0
    assert json.loads(capsys.readouterr().out)["trainable_parameters"] == 752545


def test_public_sdk_hygiene_and_zero_leaks() -> None:
    assert __license__ == "AGPL-3.0-or-later"
    assert __version__ == "0.4.0"
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in (".env", "*.npz", "*.h5", "*:Zone.Identifier", ".local/"):
        assert pat in gi, f"Missing {pat!r} in .gitignore"

    home_prefix = "/" + "home/"
    banned_internal = ("STRICTLY_PRIVATE", "nisar_daemon_ctl.sh", "nisar-tessera-india.service", "GATE5_ADVERSARIAL")
    for fp in REPO_ROOT.rglob("*"):
        if not fp.is_file():
            continue
        if any(part in {".git", ".venv", ".local", "__pycache__", ".pytest_cache", "releases"} for part in fp.parts):
            continue
        if fp.suffix.lower() not in {".py", ".md", ".toml", ".cff", ".typ", ".bib", ".sh"}:
            continue
        if fp.name == Path(__file__).name:
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        assert not EMOJI_RE.search(txt), f"Emoji found in {fp.relative_to(REPO_ROOT)}"
        assert home_prefix not in txt, f"Absolute home path found in {fp.relative_to(REPO_ROOT)}"
        for tok in banned_internal:
            assert tok not in txt, f"Private/daemon string {tok!r} found in {fp.relative_to(REPO_ROOT)}"

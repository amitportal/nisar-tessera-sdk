#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible Real-2026-NISAR Study Runner & Zero-Skip Cross-Process Replay Verifier (`v0.4.0`).

Supports both:
  1. Full offline `0.0`-diff Stage-2 probe replay from the Zenodo 48-site `.npz` archive
     (`--wave 3 --shard-root <extracted_zenodo_dir> --replay-only-out <out.json>`), requiring
     zero NASA Earthdata credentials.
  2. Live NASA Earthdata + Planetary Computer + NOAA USCRN ingestion and SSL training.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nisar_tessera.cost_ledger import CostLedger, summarize_cost_ledgers
from nisar_tessera.governor import AdaptiveHardwareGovernor
from nisar_tessera.io_nisar import load_earthdata_credentials, redact_url_secrets
from nisar_tessera.nisar_2026_streamer import (
    JRC_GSW_VERSION,
    SCHEMA_VERSION_V040,
    Nisar2026StudyStreamer,
    ensure_uscrn_noaa_source_receipts,
)
from nisar_tessera.provenance import ssl_training_code_sha256
from nisar_tessera.sidecar import NisarSidecarEncoder
from nisar_tessera.sidecar_catalog import (
    GLOBAL_12_USCRN_SITES,
    INDIA_36_SITES,
    get_wave_india_sites,
    get_wave_uscrn_sites,
    validate_catalog_disjointness,
)
from nisar_tessera.sidecar_trainer import NisarSidecarTrainerAndEvaluator, validate_strict_ssl_history_records


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compare_nested_exact(a: Any, b: Any, prefix: str = "") -> list[tuple[str, Any, Any, float]]:
    """Strict 0-skipped-field comparison of every serialized evaluation leaf across processes."""
    diffs: list[tuple[str, Any, Any, float]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a.keys()), set(b.keys())
        for mk in sorted(ka - kb):
            diffs.append((f"{prefix}.{mk}" if prefix else mk, a[mk], "<MISSING>", float("inf")))
        for ek in sorted(kb - ka):
            diffs.append((f"{prefix}.{ek}" if prefix else ek, "<MISSING>", b[ek], float("inf")))
        for k in sorted(ka & kb):
            diffs.extend(compare_nested_exact(a[k], b[k], f"{prefix}.{k}" if prefix else k))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((prefix, f"len={len(a)}", f"len={len(b)}", float("inf")))
        else:
            for i, (va, vb) in enumerate(zip(a, b)):
                diffs.extend(compare_nested_exact(va, vb, f"{prefix}[{i}]"))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        fa, fb = float(a), float(b)
        if math.isfinite(fa) and math.isfinite(fb):
            d = abs(fa - fb)
            if d > 0.0:
                diffs.append((prefix, fa, fb, d))
        elif not (math.isnan(fa) and math.isnan(fb)):
            diffs.append((prefix, fa, fb, float("inf")))
    else:
        if type(a) is not type(b) or a != b:
            diffs.append((prefix, a, b, float("inf")))
    return diffs


def _count_gcov_bandwidth_modes(granule_ids: list[str]) -> dict[str, int]:
    modes: dict[str, int] = {}
    for gid in granule_ids:
        parts = str(gid).split("_")
        code = parts[8] if len(parts) > 8 else "unknown"
        modes[code] = modes.get(code, 0) + 1
    return dict(sorted(modes.items()))


def _summarize_india(meta: dict[str, Any]) -> dict[str, Any]:
    gcov_gids = meta["nisar_gcov_2026"].get("granule_ids") or []
    return {
        "site_id": meta["site_id"],
        "tile_name": meta["tile_name"],
        "split": meta["split"],
        "stratum": meta["stratum"],
        "state": meta["state"],
        "region_label": meta["region_label"],
        "sampled_pixels": meta["sampled_pixels"],
        "ssl_uniform_unlabeled_pixels": meta.get("ssl_uniform_unlabeled_pixels", 0),
        "gcov_passes": meta["nisar_gcov_2026"]["passes_accepted"],
        "gcov_v1_passes": meta["nisar_gcov_2026"]["validated_v1_passes"],
        "gcov_monsoon_passes": meta["nisar_gcov_2026"]["monsoon_passes"],
        "gcov_bandwidth_modes": _count_gcov_bandwidth_modes(gcov_gids),
        "gunw_pairs": meta["nisar_gunw_2026"]["pairs_accepted"],
        "gunw_monsoon_pairs": meta["nisar_gunw_2026"].get("monsoon_pairs_accepted", 0),
        "gunw_baseline_days": meta["nisar_gunw_2026"].get("temporal_baseline_days", []),
        "v2_s2_full": meta["tessera_v2_2026"]["s2_scenes_full"],
        "v2_s2_monsoon": meta["tessera_v2_2026"]["s2_scenes_monsoon"],
        "v2_s2_all_clear_px": meta["tessera_v2_2026"]["s2_all_clear_pixel_count_full"],
        "v2_monsoon_le1_frac": meta["tessera_v2_2026"]["monsoon_s2_le1_clear_fraction"],
        "gedi_px": meta["gedi_sampled_px"],
        "gedi_tile_occupied_10m_cells": meta["gedi_l4a_v3"].get("unique_10m_pixels", 0),
        "gedi_raw_footprints": meta["gedi_l4a_v3"].get("raw_quality_filtered_footprints", 0),
        "gedi_orbit_year_min": meta["gedi_l4a_v3"].get("orbit_year_min"),
        "gedi_orbit_year_max": meta["gedi_l4a_v3"].get("orbit_year_max"),
        "gedi_ge100_px": meta["gedi_high_biomass_ge100_px"],
        "afn_px": meta["afn_crop_sampled_px"],
        "jrc_gsw_version": meta.get("jrc_gsw_version"),
    }


def _summarize_uscrn(um: dict[str, Any]) -> dict[str, Any]:
    diffs = um.get("overpass_abs_utc_diff_minutes") or []
    diffs_exact = um.get("overpass_abs_utc_diff_minutes_exact") or diffs
    unlab_gids = um.get("unlabeled_annual_gcov_granule_ids") or []
    return {
        "station_slug": um["station_slug"],
        "state": um["state"],
        "climate_regime": um["climate_regime"],
        "uscrn_product": um.get("uscrn_product"),
        "uscrn_timestamp_convention": um.get("uscrn_timestamp_convention"),
        "unlabeled_annual_gcov_passes": um.get("unlabeled_annual_gcov_passes_count", 0),
        "gcov_bandwidth_modes": _count_gcov_bandwidth_modes(unlab_gids),
        "matched_overpasses": um["matched_overpasses"],
        "validated_v1_overpasses": um["validated_v1_overpasses"],
        "max_abs_utc_diff_minutes": max(diffs) if diffs else None,
        "max_abs_utc_diff_minutes_exact": max(diffs_exact) if diffs_exact else None,
        "sme2_exact_day_matched_count": um["sme2_exact_day_matched_count"],
        "sme2_hdf5_layer": (um.get("nisar_sme2_2026") or {}).get("hdf5_soil_moisture_layer"),
        "gunw_pairs_used": um["gunw_pairs_used"],
        "gunw_baseline_days": (um.get("nisar_gunw_2026") or {}).get("temporal_baseline_days", []),
    }


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=3)
    except Exception:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.wait(timeout=2)
    except Exception:
        pass


def _run_isolated_site_queue(
    jobs: list[tuple[str, list[str]]],
    max_workers: int = 1,
    timeout_sec: int = 1800,
) -> dict[str, tuple[bool, str]]:
    """Run per-site subprocesses in isolated process groups with hard timeout and headroom waits."""
    child_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    gov_q = AdaptiveHardwareGovernor()
    pending = list(jobs)
    active: list[tuple[str, subprocess.Popen[str], float, Path]] = []
    results: dict[str, tuple[bool, str]] = {}

    with tempfile.TemporaryDirectory() as log_dir_s:
        log_dir = Path(log_dir_s)
        try:
            while pending or active:
                while pending and len(active) < max_workers:
                    gov_q.wait_for_headroom(require_cuda=False, max_wait_sec=90.0)
                    label, cmd = pending.pop(0)
                    lp = log_dir / f"{label}.log"
                    fh = lp.open("w", encoding="utf-8")
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=child_env,
                        stdout=fh,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                    fh.close()
                    active.append((label, proc, time.monotonic(), lp))

                still_active: list[tuple[str, subprocess.Popen[str], float, Path]] = []
                now = time.monotonic()
                for label, proc, started, lp in active:
                    rc = proc.poll()
                    if rc is not None:
                        _kill_process_group(proc)
                        out_txt = lp.read_text(encoding="utf-8", errors="ignore").strip()
                        last_line = redact_url_secrets(out_txt.splitlines()[-1] if out_txt else f"rc={rc}")
                        results[label] = (rc == 0, last_line)
                        print(f"  [DONE {label}] ok={rc == 0}: {last_line}", flush=True)
                    elif (now - started) > timeout_sec:
                        _kill_process_group(proc)
                        out_txt = lp.read_text(encoding="utf-8", errors="ignore").strip()
                        tail = redact_url_secrets(out_txt.splitlines()[-1] if out_txt else "")
                        msg = f"timeout_after_{timeout_sec}s {tail}".strip()
                        results[label] = (False, msg)
                        print(f"  [TIMEOUT {label}] {msg}", flush=True)
                    else:
                        still_active.append((label, proc, started, lp))
                active = still_active
                if active:
                    time.sleep(1.0)
        finally:
            for _label, proc, _started, _lp in active:
                _kill_process_group(proc)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Run real-2026-NISAR study or offline 0.0-diff replay from Zenodo shards.")
    ap.add_argument("--wave", type=int, default=3, choices=(1, 2, 3))
    ap.add_argument("--site-workers", type=int, default=1)
    ap.add_argument("--mp-workers", type=int, default=1)
    ap.add_argument("--force-rebuild", action="store_true")
    ap.add_argument("--skip-uscrn", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument(
        "--shard-root",
        type=Path,
        default=None,
        help="Directory containing extracted Zenodo shards/ and uscrn_shards/ (defaults to .local/india_campaign).",
    )
    ap.add_argument("--eval-only", action="store_true", help="Reuse frozen sidecar weights and re-run Stage-2 evaluation + replay.")
    ap.add_argument("--build-one-india", type=str, default=None)
    ap.add_argument("--build-one-uscrn", type=str, default=None)
    ap.add_argument("--replay-only-out", type=Path, default=None, help="Run standalone offline CPU FP32 replay and write metrics JSON.")
    ap.add_argument(
        "--compare-locked-report",
        action="store_true",
        help="With --replay-only-out, assert 0.0 max_scalar_abs_diff against datasets/v0.4.0/eartharxiv_validation_report.json.",
    )
    args = ap.parse_args()

    camp_dir = Path(args.shard_root).resolve() if args.shard_root is not None else (REPO_ROOT / ".local" / "india_campaign")
    cost_ledger_dir = camp_dir / "cost_ledger"

    if args.build_one_india is not None:
        try:
            os.nice(15)
        except OSError:
            pass
        sp = next((s for s in INDIA_36_SITES if s.site_id == args.build_one_india or s.tile_name == args.build_one_india), None)
        if sp is None:
            raise ValueError(f"Unknown India site: {args.build_one_india}")
        u, p = load_earthdata_credentials(REPO_ROOT)
        streamer = Nisar2026StudyStreamer(REPO_ROOT, u, p, governor=AdaptiveHardwareGovernor(), campaign_dir=args.shard_root)
        npz_i = streamer.shards_dir / f"{sp.tile_name}.npz"
        sha_before = _file_sha256(npz_i) if npz_i.is_file() else None
        with CostLedger("india", sp.tile_name, wave_id=sp.wave) as ledger:
            meta = streamer.build_india_shard(
                sp, max_pixels=10_000, max_gcov_passes=8, max_gunw_pairs=4, force=args.force_rebuild, mp_workers=args.mp_workers
            )
        sha_after = str(meta.get("shard_npz_sha256"))
        if sha_after != sha_before:
            ledger.write(cost_ledger_dir, npz_i, streamer.shards_dir / f"{sp.tile_name}.json", sha_after)
        print(f"OK {sp.site_id} {sp.tile_name} ({sp.split}, {sp.state}): px={meta['sampled_pixels']} ({meta['ingest_sec']}s)", flush=True)
        return 0

    if args.build_one_uscrn is not None:
        try:
            os.nice(15)
        except OSError:
            pass
        sp = next((s for s in GLOBAL_12_USCRN_SITES if s.station_slug == args.build_one_uscrn), None)
        if sp is None:
            raise ValueError(f"Unknown USCRN station: {args.build_one_uscrn}")
        u, p = load_earthdata_credentials(REPO_ROOT)
        streamer = Nisar2026StudyStreamer(REPO_ROOT, u, p, governor=AdaptiveHardwareGovernor(), campaign_dir=args.shard_root)
        npz_u = streamer.uscrn_dir / f"{sp.station_slug}.npz"
        sha_before_u = _file_sha256(npz_u) if npz_u.is_file() else None
        with CostLedger("uscrn", sp.station_slug, wave_id=sp.wave) as ledger_u:
            um = streamer.build_uscrn_station_shard(sp, max_overpasses=16, force=args.force_rebuild, mp_workers=args.mp_workers)
        sha_after_u = str(um.get("shard_npz_sha256"))
        if sha_after_u != sha_before_u:
            ledger_u.write(cost_ledger_dir, npz_u, streamer.uscrn_dir / f"{sp.station_slug}.json", sha_after_u)
        print(f"OK {sp.station_slug} ({sp.state}): overpasses={um['matched_overpasses']} ({um['ingest_sec']}s)", flush=True)
        return 0

    t0 = time.perf_counter()
    version = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    v_slug = version.replace(".", "").replace("-", "")
    stem = f"nisar_sidecar_v{v_slug}"
    india_specs = get_wave_india_sites(args.wave)
    uscrn_specs = get_wave_uscrn_sites(args.wave)
    model_dir = REPO_ROOT / "models" / f"v{version}"

    if args.replay_only_out is not None:
        mod_cpu = NisarSidecarEncoder.from_pretrained(model_dir, stem=stem, device="cpu").eval()
        ev_cpu = NisarSidecarTrainerAndEvaluator(REPO_ROOT, AdaptiveHardwareGovernor(), campaign_dir=camp_dir)
        val_streamer = Nisar2026StudyStreamer(REPO_ROOT, "", "", governor=AdaptiveHardwareGovernor(), campaign_dir=camp_dir)

        ing_in = []
        for sp in india_specs:
            npz_p = ev_cpu.shards_dir / f"{sp.tile_name}.npz"
            json_p = ev_cpu.shards_dir / f"{sp.tile_name}.json"
            if npz_p.exists() or json_p.exists():
                if val_streamer._validate_india_cache(npz_p, json_p, spec=sp) is None:
                    raise RuntimeError(f"Replay India shard validation failed for {sp.tile_name}")
                ing_in.append(sp)

        ing_us = []
        for sp in uscrn_specs:
            npz_p = ev_cpu.uscrn_dir / f"{sp.station_slug}.npz"
            json_p = ev_cpu.uscrn_dir / f"{sp.station_slug}.json"
            if npz_p.exists() or json_p.exists():
                if val_streamer._validate_uscrn_cache(sp) is None:
                    raise RuntimeError(f"Replay USCRN shard validation failed for {sp.station_slug}")
                ing_us.append(sp)

        if len(ing_in) < len(india_specs) or len(ing_us) < len(uscrn_specs):
            raise RuntimeError(
                f"Incomplete shard archive under {camp_dir}: found {len(ing_in)}/{len(india_specs)} India tiles "
                f"and {len(ing_us)}/{len(uscrn_specs)} USCRN stations."
            )

        replay_m = ev_cpu.evaluate_all_four_regimes(mod_cpu, ing_in, ing_us)
        args.replay_only_out.parent.mkdir(parents=True, exist_ok=True)
        args.replay_only_out.write_text(json.dumps(replay_m, indent=2) + "\n", encoding="utf-8")

        if args.compare_locked_report:
            locked_p = REPO_ROOT / "datasets" / f"v{version}" / "eartharxiv_validation_report.json"
            locked_m = json.loads(locked_p.read_text(encoding="utf-8"))["metrics"]
            diffs = compare_nested_exact(locked_m, replay_m)
            num_diffs = [d[3] for d in diffs if math.isfinite(d[3])]
            max_diff = max(num_diffs, default=0.0) if len(diffs) == len(num_diffs) else float("inf")
            print(
                json.dumps(
                    {
                        "offline_replay_vs_locked_report": True,
                        "india_tiles_verified": len(ing_in),
                        "uscrn_stations_verified": len(ing_us),
                        "skipped_fields_count": 0,
                        "n_nonzero_diffs": len(diffs),
                        "max_scalar_abs_diff": max_diff,
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    },
                    indent=2,
                ),
                flush=True,
            )
            if diffs or max_diff > 0.0:
                for k, va, vb, dd in diffs[:15]:
                    print(f"  DIFF {k}: {va} vs {vb} ({dd})", file=sys.stderr)
                return 1
        return 0

    nasa_user, nasa_pass = load_earthdata_credentials(REPO_ROOT)
    gov = AdaptiveHardwareGovernor()
    streamer = Nisar2026StudyStreamer(REPO_ROOT, nasa_user, nasa_pass, governor=gov, campaign_dir=args.shard_root)
    streamer._ensure_afn_index()
    script_path = str(Path(__file__).resolve())
    site_workers = max(1, int(args.site_workers))

    india_by_name: dict[str, dict[str, Any]] = {}
    india_pending: list[tuple[str, list[str]]] = []
    for sp in india_specs:
        shard_p = streamer.shards_dir / f"{sp.tile_name}.npz"
        meta_p = streamer.shards_dir / f"{sp.tile_name}.json"
        cached = None if args.force_rebuild else streamer._validate_india_cache(shard_p, meta_p, spec=sp)
        if cached is not None:
            india_by_name[sp.tile_name] = _summarize_india(cached)
        else:
            cmd = [sys.executable, script_path, "--build-one-india", sp.site_id, "--mp-workers", str(max(1, int(args.mp_workers)))]
            if args.shard_root is not None:
                cmd.extend(["--shard-root", str(camp_dir)])
            if args.force_rebuild:
                cmd.append("--force-rebuild")
            india_pending.append((sp.site_id, cmd))

    india_failures: list[dict[str, str]] = []
    if india_pending:
        res1 = _run_isolated_site_queue(india_pending, max_workers=site_workers, timeout_sec=1800)
        for sp in india_specs:
            if sp.tile_name in india_by_name:
                continue
            ok_w, msg_w = res1.get(sp.site_id, (False, "worker_not_run"))
            if not ok_w:
                india_failures.append({"tile_name": sp.tile_name, "error": redact_url_secrets(msg_w)})
                continue
            cached = streamer._validate_india_cache(
                streamer.shards_dir / f"{sp.tile_name}.npz",
                streamer.shards_dir / f"{sp.tile_name}.json",
                spec=sp,
            )
            if cached is not None:
                india_by_name[sp.tile_name] = _summarize_india(cached)
            else:
                india_failures.append({"tile_name": sp.tile_name, "error": "post_worker_shard_validation_failed"})

    india_summaries = [india_by_name[sp.tile_name] for sp in india_specs if sp.tile_name in india_by_name]
    ingested_india_specs = [sp for sp in india_specs if sp.tile_name in india_by_name]

    uscrn_by_slug: dict[str, dict[str, Any]] = {}
    uscrn_failures: list[dict[str, str]] = []
    if not args.skip_uscrn:
        uscrn_pending: list[tuple[str, list[str]]] = []
        for sp in uscrn_specs:
            cached_u = None if args.force_rebuild else streamer._validate_uscrn_cache(sp)
            if cached_u is not None:
                uscrn_by_slug[sp.station_slug] = _summarize_uscrn(cached_u)
            else:
                cmd = [sys.executable, script_path, "--build-one-uscrn", sp.station_slug, "--mp-workers", str(max(1, int(args.mp_workers)))]
                if args.shard_root is not None:
                    cmd.extend(["--shard-root", str(camp_dir)])
                if args.force_rebuild:
                    cmd.append("--force-rebuild")
                uscrn_pending.append((sp.station_slug, cmd))
        if uscrn_pending:
            ures1 = _run_isolated_site_queue(uscrn_pending, max_workers=site_workers, timeout_sec=1800)
            for sp in uscrn_specs:
                if sp.station_slug in uscrn_by_slug:
                    continue
                ok_u, msg_u = ures1.get(sp.station_slug, (False, "worker_not_run"))
                if not ok_u:
                    uscrn_failures.append({"station_slug": sp.station_slug, "error": redact_url_secrets(msg_u)})
                    continue
                cached_u = streamer._validate_uscrn_cache(sp)
                if cached_u is not None:
                    uscrn_by_slug[sp.station_slug] = _summarize_uscrn(cached_u)
                else:
                    uscrn_failures.append({"station_slug": sp.station_slug, "error": "post_worker_uscrn_validation_failed"})

    uscrn_summaries = [uscrn_by_slug[sp.station_slug] for sp in uscrn_specs if sp.station_slug in uscrn_by_slug]
    ingested_uscrn_specs = [sp for sp in uscrn_specs if sp.station_slug in uscrn_by_slug]
    ensure_uscrn_noaa_source_receipts(REPO_ROOT, [sp.station_slug for sp in ingested_uscrn_specs])

    trainer = NisarSidecarTrainerAndEvaluator(REPO_ROOT, governor=gov, campaign_dir=args.shard_root)
    ckpt_path = model_dir / f"{stem}.safetensors"
    if args.eval_only:
        encoder = NisarSidecarEncoder.from_pretrained(model_dir, stem=stem, device="cpu").eval()
        train_res = {"promoted": False, "history": []}
    else:
        train_res = trainer.train_sidecar_ssl(
            ingested_india_specs,
            wave_id=args.wave,
            base_model_dir=model_dir if args.wave > 1 else None,
            base_stem=stem,
            epochs=args.epochs,
            batch_size=1024,
            seed=42,
        )
        train_res["history"] = validate_strict_ssl_history_records(train_res.get("history"))
        encoder = train_res["encoder"]

    metrics = trainer.evaluate_all_four_regimes(encoder, ingested_india_specs, ingested_uscrn_specs)
    del encoder, trainer
    gc.collect()

    replay_env = {
        "OMP_NUM_THREADS": "14",
        "OPENBLAS_NUM_THREADS": "14",
        "MKL_NUM_THREADS": "14",
        "PYTHONHASHSEED": "99999",
    }
    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "replay.json"
        cmd_r = [sys.executable, script_path, "--wave", str(args.wave), "--replay-only-out", str(rp)]
        if args.shard_root is not None:
            cmd_r.extend(["--shard-root", str(camp_dir)])
        proc = subprocess.run(cmd_r, cwd=str(REPO_ROOT), env={**os.environ, **replay_env}, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not rp.is_file():
            raise RuntimeError(f"Cross-process replay failed (rc={proc.returncode}): {redact_url_secrets((proc.stdout + proc.stderr)[-1200:])}")
        replay_m = json.loads(rp.read_text(encoding="utf-8"))

    diffs = compare_nested_exact(metrics, replay_m)
    if diffs:
        raise RuntimeError(f"Zero-skip cross-process replay failed with {len(diffs)} diffs")

    print(
        json.dumps(
            {
                "version": version,
                "schema_version": SCHEMA_VERSION_V040,
                "jrc_gsw_version": JRC_GSW_VERSION,
                "wave_id": args.wave,
                "india_tiles": len(india_summaries),
                "uscrn_stations": len(uscrn_summaries),
                "ssl_training_code_sha256": ssl_training_code_sha256(REPO_ROOT),
                "checkpoint_sha256": _file_sha256(ckpt_path) if ckpt_path.is_file() else None,
                "catalog_valid": validate_catalog_disjointness()["valid"],
                "cost_ledger": summarize_cost_ledgers(
                    cost_ledger_dir,
                    [("india", sp.tile_name, streamer.shards_dir / f"{sp.tile_name}.npz",
                      json.loads((streamer.shards_dir / f"{sp.tile_name}.json").read_text(encoding="utf-8")).get("shard_npz_sha256"))
                     for sp in ingested_india_specs]
                    + [("uscrn", sp.station_slug, streamer.uscrn_dir / f"{sp.station_slug}.npz",
                        json.loads((streamer.uscrn_dir / f"{sp.station_slug}.json").read_text(encoding="utf-8")).get("shard_npz_sha256"))
                       for sp in ingested_uscrn_specs],
                ),
                "replay_max_scalar_abs_diff": 0.0,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

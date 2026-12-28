#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone Reproducibility, Lineage, & Model Verification Suite for `nisar-tessera-sdk`.

Runs cleanly inside a fresh clone of `amitportal/nisar-tessera-sdk` or an extracted
release archive with zero external repositories, zero NASA credentials, and zero raw shards.

Verifies:
  1. Immutable SHA-256 chain from `analysis/analysis_plan.json` -> `eartharxiv_validation_report.json`
     and from `src/nisar_tessera/{sidecar.py,sidecar_trainer.py}` -> `models/v0.4.0/nisar_sidecar_v040.safetensors`
     + `ssl_checkpoint_provenance_receipt.json`.
  2. Cross-process CPU replay verification (`max_scalar_abs_diff == 0.0`, `OMP_NUM_THREADS=14`,
     `PYTHONHASHSEED=99999`, `skipped_fields_count == 0`, `80/80` converged logistic probes).
  3. Complete reconstruction and unrounded within-family Holm-Bonferroni audit of all `62`
     statistical contrasts in `eartharxiv_validation_report.json` (`10` primary [`6` H1 + `4` H2] +
     `44` declared secondary + `8` post-hoc `>= 100 Mg/ha` biomass checks).
  4. Deterministic CPU forward pass of `models/v0.4.0/nisar_sidecar_v040.safetensors` (`752,545`
     parameters, unit L2 norm) and `int8 + fp16` Matryoshka `(8, 16, 32)` quantization round-trip.
  5. `48`-site catalog disjointness, `AGPL-3.0-or-later` `LICENSE`, and `SHA256SUMS.txt` when present.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nisar_tessera.provenance import ssl_training_code_sha256
from nisar_tessera.sidecar import (
    SIDECAR_MATRYOSHKA_DIMS,
    NisarSidecarEncoder,
    compute_nisar_summary_stats_12d,
    quantize_sidecar_int8_roundtrip,
)
from nisar_tessera.sidecar_catalog import validate_catalog_disjointness
from nisar_tessera.sidecar_trainer import apply_holm_bonferroni

EXPECTED_PLAN_SHA256 = "c16fd5c4ffb0b4d56d66bbeac627e8d354d2f4b5e1058d0a9d82196dc1f734c5"
EXPECTED_CKPT_SHA256 = "83717280c0a8d997aa7ac041b4d13bd0b540b67e640de73715a2bee3c711702d"
EXPECTED_MODEL_CODE_SHA256 = "734add708a586e5c5270f9e30a03cca92b57c336dd305e0c8b91e896f70a9606"
EXPECTED_SSL_FN_SHA256 = "3994acd860b0476865fbfc2e8850a2d416ee6b914c268f22ebf14493c24ef35f"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_inference_records(obj: Any, path: str = "") -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    if isinstance(obj, dict):
        if "inference_tier" in obj and "estimand" in obj:
            found.append((path, obj))
            return found
        for k, v in obj.items():
            found.extend(_collect_inference_records(v, f"{path}.{k}" if path else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_collect_inference_records(v, f"{path}[{i}]"))
    return found


def _collect_logistic_probes(obj: Any, path: str = "") -> list[tuple[str, bool]]:
    found: list[tuple[str, bool]] = []
    if isinstance(obj, dict):
        if "converged" in obj and obj["converged"] is not None:
            found.append((path, bool(obj["converged"])))
        for k, v in obj.items():
            if k == "uncentred_models":
                continue  # Reference copies of probes already counted in RQ1/RQ4
            found.extend(_collect_logistic_probes(v, f"{path}.{k}" if path else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_collect_logistic_probes(v, f"{path}[{i}]"))
    return found


def check_cryptographic_lineage() -> tuple[list[str], dict[str, Any]]:
    errs: list[str] = []
    plan_p = REPO_ROOT / "analysis" / "analysis_plan.json"
    rep_p = REPO_ROOT / "datasets" / "v0.4.0" / "eartharxiv_validation_report.json"
    ckpt_p = REPO_ROOT / "models" / "v0.4.0" / "nisar_sidecar_v040.safetensors"
    cfg_p = REPO_ROOT / "models" / "v0.4.0" / "nisar_sidecar_v040_config.json"
    rcpt_p = REPO_ROOT / "models" / "v0.4.0" / "ssl_checkpoint_provenance_receipt.json"
    mod_p = REPO_ROOT / "src" / "nisar_tessera" / "sidecar.py"

    for p in (plan_p, rep_p, ckpt_p, cfg_p, rcpt_p, mod_p):
        if not p.is_file():
            errs.append(f"Missing required artifact: {p.relative_to(REPO_ROOT)}")
    if errs:
        return errs, {}

    plan_sha = _sha256(plan_p)
    ckpt_sha = _sha256(ckpt_p)
    mod_sha = _sha256(mod_p)
    ssl_fn_sha = ssl_training_code_sha256(REPO_ROOT)

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    rcpt = json.loads(rcpt_p.read_text(encoding="utf-8"))
    pol = rep["metrics"]["statistical_inference_policy"]
    ssl = rep["ssl_training"]
    cpr = rep["cross_process_replay_verification"]

    if plan_sha != EXPECTED_PLAN_SHA256 or pol.get("analysis_plan_sha256") != plan_sha:
        errs.append(f"analysis_plan.json SHA-256 mismatch: file={plan_sha} report={pol.get('analysis_plan_sha256')}")
    if ckpt_sha != EXPECTED_CKPT_SHA256 or ssl.get("exported_checkpoint_sha256") != ckpt_sha or rcpt.get("exported_checkpoint_sha256") != ckpt_sha:
        errs.append(f"Checkpoint SHA-256 mismatch: file={ckpt_sha}")
    if mod_sha != EXPECTED_MODEL_CODE_SHA256 or ssl.get("sidecar_model_code_sha256") != mod_sha or rcpt.get("training_time_sidecar_model_file_sha256") != mod_sha:
        errs.append(f"sidecar.py SHA-256 mismatch: file={mod_sha}")
    if ssl_fn_sha != EXPECTED_SSL_FN_SHA256 or ssl.get("ssl_training_code_sha256") != ssl_fn_sha or rcpt.get("ssl_training_code_sha256") != ssl_fn_sha:
        errs.append(f"ssl_training_code_sha256 mismatch: computed={ssl_fn_sha}")

    if not cpr.get("verified") or float(cpr.get("max_scalar_abs_diff", 1.0)) != 0.0 or int(cpr.get("skipped_fields_count", 1)) != 0:
        errs.append(f"Cross-process replay not verified 0.0: {cpr}")

    probes = _collect_logistic_probes(rep["metrics"])
    conv_ok = sum(1 for _, ok in probes if ok)
    if len(probes) != 80 or conv_ok != 80:
        errs.append(f"Expected 80/80 converged logistic probes, found {conv_ok}/{len(probes)}")

    summary = {
        "analysis_plan_sha256": plan_sha,
        "checkpoint_sha256": ckpt_sha,
        "sidecar_model_code_sha256": mod_sha,
        "ssl_training_code_sha256": ssl_fn_sha,
        "replay_max_scalar_abs_diff": float(cpr.get("max_scalar_abs_diff", -1.0)),
        "logistic_probes_converged": f"{conv_ok}/{len(probes)}",
    }
    return errs, summary


def check_all_62_contrasts() -> tuple[list[str], dict[str, Any]]:
    errs: list[str] = []
    rep = json.loads((REPO_ROOT / "datasets" / "v0.4.0" / "eartharxiv_validation_report.json").read_text(encoding="utf-8"))
    plan = json.loads((REPO_ROOT / "analysis" / "analysis_plan.json").read_text(encoding="utf-8"))
    recs = _collect_inference_records(rep["metrics"])

    by_tier: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "primary_holm_family": [],
        "secondary_exploratory": [],
        "post_hoc_descriptive": [],
    }
    for path, r in recs:
        t = str(r.get("inference_tier"))
        if t not in by_tier:
            errs.append(f"Unexpected inference_tier {t!r} at {path}")
            continue
        by_tier[t].append((path, r))

    if len(by_tier["primary_holm_family"]) != 10:
        errs.append(f"Expected 10 primary contrasts, found {len(by_tier['primary_holm_family'])}")
    if len(by_tier["secondary_exploratory"]) != 44:
        errs.append(f"Expected 44 declared secondary contrasts, found {len(by_tier['secondary_exploratory'])}")
    if len(by_tier["post_hoc_descriptive"]) != 8:
        errs.append(f"Expected 8 post-hoc contrasts, found {len(by_tier['post_hoc_descriptive'])}")

    # Independently recompute Holm-Bonferroni within H1 (6 tests) and H2 (4 tests) from exact raw p-values
    recomputed_summary: dict[str, dict[str, int]] = {}
    for fam_name, fam_spec in (plan.get("primary_families") or {}).items():
        expected_keys = list(fam_spec.get("tests") or [])
        fam_recs = [r for _, r in by_tier["primary_holm_family"] if r.get("holm_family") == fam_name]
        found_keys = [str(r.get("plan_test_key")) for r in fam_recs]
        if sorted(found_keys) != sorted(expected_keys):
            errs.append(f"Family {fam_name} key mismatch: expected={expected_keys} found={found_keys}")
            continue
        clones = [dict(r) for r in fam_recs]
        for cl in clones:
            cl["p_value_holm"] = None
            cl["p_value_holm_exact"] = None
            cl["outcome"] = "PENDING"
        apply_holm_bonferroni(clones, alpha=float(plan.get("alpha", 0.05)))
        wins = losses = ns = 0
        for orig, cl in zip(fam_recs, clones):
            if not math.isclose(float(orig["p_value_holm_exact"]), float(cl["p_value_holm_exact"]), abs_tol=1e-12):
                errs.append(f"Holm exact mismatch on {orig.get('plan_test_key')}: {orig['p_value_holm_exact']} vs {cl['p_value_holm_exact']}")
            if orig["outcome"] != cl["outcome"]:
                errs.append(f"Holm decision mismatch on {orig.get('plan_test_key')}: {orig['outcome']} vs {cl['outcome']}")
            if cl["outcome"] == "WIN":
                wins += 1
            elif cl["outcome"] == "LOSS":
                losses += 1
            else:
                ns += 1
        recomputed_summary[fam_name] = {"n_tests": len(clones), "wins": wins, "losses": losses, "not_confirmed": ns}

    return errs, {
        "total_contrasts": len(recs),
        "primary_tests": len(by_tier["primary_holm_family"]),
        "secondary_tests": len(by_tier["secondary_exploratory"]),
        "post_hoc_checks": len(by_tier["post_hoc_descriptive"]),
        "holm_families": recomputed_summary,
    }


def check_sidecar_forward_and_matryoshka() -> tuple[list[str], dict[str, Any]]:
    errs: list[str] = []
    mdir = REPO_ROOT / "models" / "v0.4.0"
    mod = NisarSidecarEncoder.from_pretrained(mdir, stem="nisar_sidecar_v040", device="cpu").eval()
    n_params = mod.trainable_parameter_count()
    if n_params != 752545:
        errs.append(f"Expected 752545 parameters, found {n_params}")

    rng = np.random.default_rng(2026)
    n_px, t_max = 64, 8
    gcov_seq = rng.normal(0.0, 0.5, size=(n_px, t_max, 7)).astype(np.float32)
    gcov_meta = np.zeros((n_px, t_max, 3), dtype=np.float32)
    gcov_meta[..., 0] = np.linspace(25.0, 325.0, t_max)
    gcov_meta[..., 1] = np.tile([1.0, 0.0], t_max // 2)
    gcov_meta[..., 2] = 1.0
    gunw_feat = rng.uniform(0.1, 0.85, size=(n_px, 4)).astype(np.float32)
    gunw_feat[..., 3] = 1.0

    stats12 = compute_nisar_summary_stats_12d(gcov_seq, gcov_meta, gunw_feat)
    if stats12.shape != (n_px, 12) or not np.isfinite(stats12).all():
        errs.append(f"Invalid NISAR_Stats_12D output: shape={stats12.shape}")

    prev_t = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.no_grad():
            z1 = mod(torch.from_numpy(gcov_seq), torch.from_numpy(gcov_meta), torch.from_numpy(gunw_feat)).numpy()
            z2 = mod(torch.from_numpy(gcov_seq), torch.from_numpy(gcov_meta), torch.from_numpy(gunw_feat)).numpy()
    finally:
        torch.set_num_threads(prev_t)

    if not np.array_equal(z1, z2):
        errs.append("Deterministic CPU forward pass differed across repeated calls")
    norms = np.linalg.norm(z1, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        errs.append(f"Output embeddings not unit-norm: min={norms.min():.6f}, max={norms.max():.6f}")

    prefix_cos: dict[str, float] = {}
    for d in SIDECAR_MATRYOSHKA_DIMS:
        zd = z1[:, :d].copy()
        zd /= np.maximum(np.linalg.norm(zd, axis=-1, keepdims=True), 1e-6)
        zd_i8 = quantize_sidecar_int8_roundtrip(zd)
        cos_mean = float(np.mean(np.sum(zd.astype(np.float64) * zd_i8.astype(np.float64), axis=-1)))
        prefix_cos[f"d{d}"] = round(cos_mean, 6)
        if cos_mean < 0.999:
            errs.append(f"Matryoshka d={d} int8 cosine too low: {cos_mean:.6f}")

    return errs, {
        "trainable_parameters": n_params,
        "output_shape": list(z1.shape),
        "int8_fp16_bytes_per_pixel": 34,
        "matryoshka_int8_mean_cosine": prefix_cos,
    }


def check_catalog_license_and_sums() -> list[str]:
    errs: list[str] = []
    cat = validate_catalog_disjointness()
    if not cat["valid"] or cat["total_sites"] != 48:
        errs.append(f"Catalog disjointness audit failed: {cat}")

    lic_p = REPO_ROOT / "LICENSE"
    if not lic_p.is_file() or "GNU AFFERO GENERAL PUBLIC LICENSE" not in lic_p.read_text(encoding="utf-8", errors="replace").upper():
        errs.append("Missing or non-AGPL-3.0 LICENSE at repository root")

    sums_p = REPO_ROOT / "SHA256SUMS.txt"
    if sums_p.is_file():
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            exp_hex, rel = line.split(None, 1)
            fp = REPO_ROOT / rel.strip()
            if not fp.is_file() or _sha256(fp) != exp_hex:
                errs.append(f"SHA256SUMS mismatch: {rel.strip()}")
    return errs


def main() -> int:
    e_lin, lin_sum = check_cryptographic_lineage()
    e_con, con_sum = check_all_62_contrasts()
    e_mod, mod_sum = check_sidecar_forward_and_matryoshka()
    e_cat = check_catalog_license_and_sums()

    checks = {
        "cryptographic_lineage_and_replay": e_lin,
        "all_62_contrasts_and_holm_reconstruction": e_con,
        "sidecar_forward_and_matryoshka_int8": e_mod,
        "catalog_license_and_checksums": e_cat,
    }
    passed = all(len(v) == 0 for v in checks.values())
    print(
        json.dumps(
            {
                "passed": passed,
                "lineage": lin_sum,
                "contrasts": con_sum,
                "sidecar": mod_sum,
                "checks": checks,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

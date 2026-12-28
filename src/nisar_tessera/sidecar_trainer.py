# SPDX-License-Identifier: AGPL-3.0-or-later
"""Leak-Free Pure-NISAR Sidecar Self-Supervised Trainer & Four-Regime EarthArXiv Evaluator (`v0.4.0-dev`).

Author: Amit Kumar <k.a.m.i.t@protonmail.com>

Enforces strict scientific separation:
  - Stage 1 (Zero-Label Self-Supervised Pretraining of 32-D NisarSidecarEncoder):
    Loads ONLY ``NISAR_STRICT_SSL_KEYS`` (pure Level-2 NISAR GCOV sequences, acquisition meta,
    12-day GUNW coherence summary, and frozen 2026 TESSERA v2.0 2B-L strictly as an external
    cross-modal contrastive target—NEVER passed into NisarSidecarEncoder or MaskedPassReconHead!).
    Zero downstream ground-truth labels (GEDI, WorldCover, JRC, IndiaSAT, AgriFieldNet, Mining,
    USCRN soil moisture) are ever opened during SSL training or validation checkpoint selection.
  - Stage 2 (Frozen Out-of-Sample Four-Regime Evaluation):
    Single-thread CPU FP32 encoding (``torch.set_num_threads(1)``, ``threadpool_limits(1)``) +
    ``float64`` linear/Ridge probes, ZERO wall-clock timing fields in evaluation JSONs so
    separate-subprocess ``OMP_NUM_THREADS=14`` replay reproduces 100% of serialized leaves with
    ``0`` skipped fields and ``max_abs_diff == 0.0``.
    Unrounded ``paired_spatial_cluster_inference`` + ``apply_holm_bonferroni`` across all
    confirmatory comparisons (``MIN_CONFIRMATORY_BLOCKS = 8``).
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .governor import AdaptiveHardwareGovernor
from .sidecar import (
    CrossModalAlignmentHead,
    MaskedPassReconHead,
    NisarSidecarConfig,
    NisarSidecarEncoder,
    compute_nisar_summary_stats_12d,
    l2_normalize,
    matryoshka_sidecar_barlow_twins_loss,
    quantize_sidecar_int8_roundtrip,
    symmetric_infonce_loss,
    vicreg_decorrelation_loss,
)

MIN_CONFIRMATORY_BLOCKS = 8

WORLDCOVER_CLASS_NAMES: dict[int, str] = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare/sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}


def validate_strict_ssl_history_records(history: Any) -> list[dict[str, Any]]:
    """Strictly validate Stage-1 SSL epoch history (non-empty list, positive finite loss, exact int 0 skips)."""
    if not isinstance(history, list) or len(history) < 1:
        raise RuntimeError(f"SSL training history must be a non-empty list, got: {history!r}")
    validated: list[dict[str, Any]] = []
    for idx, hrec in enumerate(history):
        if not isinstance(hrec, dict):
            raise RuntimeError(f"SSL history entry {idx} is not a dict: {hrec!r}")
        ep = hrec.get("epoch")
        if type(ep) is not int or ep < 1:
            raise RuntimeError(f"SSL history entry {idx} has invalid non-int or <1 epoch: {ep!r}")
        loss_v = hrec.get("train_ssl_loss")
        if type(loss_v) not in (int, float) or not math.isfinite(float(loss_v)) or float(loss_v) <= 0.0:
            raise RuntimeError(f"SSL history entry {idx} has invalid train_ssl_loss: {loss_v!r}")
        nfb = hrec.get("nonfinite_batches_skipped")
        if type(nfb) is not int or nfb != 0:
            raise RuntimeError(
                f"SSL history entry {idx} requires exact integer nonfinite_batches_skipped == 0, got {nfb!r} ({type(nfb).__name__})"
            )
        validated.append(dict(hrec))
    return validated


def _site_field(site: Any, key: str, default: Any = None) -> Any:
    if isinstance(site, dict):
        return site.get(key, default)
    return getattr(site, key, default)


def sme2_recommended_mask(sme2_vals: np.ndarray, rqf_vals: np.ndarray) -> np.ndarray:
    """NASA NISAR_L3_PR_SME2 4-bit retrievalQualityFlag (domain 0..15): bit 0 == 0 is recommended (bit 1=PMI, bit 2=TSR, bit 3=DSG)."""
    rqf_i = np.where(np.isfinite(rqf_vals), np.rint(rqf_vals).astype(np.int64), -1)
    return np.isfinite(sme2_vals) & (rqf_i >= 0) & (rqf_i <= 15) & ((rqf_i & 1) == 0)

# Strictly zero-label SSL keys: NEVER includes GEDI, Crop, WorldCover, JRC, or USCRN!
# ``ssl_uniform_mask`` marks pixels sampled uniformly from pure radar-geometric validity BEFORE any label layer is touched.
NISAR_STRICT_SSL_KEYS: tuple[str, ...] = (
    "gcov_seq",
    "gcov_meta",
    "gunw_feat",
    "gunw_pair_coherence",
    "gunw_pair_doys",
    "emb_v2_2B_L_full2026",
    "ssl_uniform_mask",
)


def _load_keys(npz_path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(npz_path) as z:
        missing = [k for k in keys if k not in z.files]
        if missing:
            raise RuntimeError(f"Shard {npz_path.name} missing required keys: {missing}")
        return {k: z[k] for k in keys}


def paired_spatial_cluster_inference(
    block_ids: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 42,
    min_confirmatory_blocks: int = MIN_CONFIRMATORY_BLOCKS,
    higher_is_better: bool = True,
    inference_tier: str = "primary_holm_family",
    exchangeability_note: str | None = None,
) -> dict[str, Any]:
    """Unified equal-weight cluster-mean paired inference with explicit block exclusions & unrounded decisions."""
    uniq_blocks = np.unique(block_ids)
    pooled_base = float(metric_fn(y_true, pred_base)) if len(y_true) >= 2 else float("nan")
    pooled_cand = float(metric_fn(y_true, pred_cand)) if len(y_true) >= 2 else float("nan")
    pooled_delta = (pooled_cand - pooled_base) if (math.isfinite(pooled_base) and math.isfinite(pooled_cand)) else float("nan")

    valid_blocks: list[int] = []
    excluded_insufficient: list[int] = []
    excluded_undefined: list[int] = []
    block_base_vals: list[float] = []
    block_cand_vals: list[float] = []
    block_deltas: list[float] = []
    for b in uniq_blocks:
        idx_b = np.where(block_ids == b)[0]
        if len(idx_b) < 2:
            excluded_insufficient.append(int(b))
            continue
        mb = float(metric_fn(y_true[idx_b], pred_base[idx_b]))
        mc = float(metric_fn(y_true[idx_b], pred_cand[idx_b]))
        if math.isfinite(mb) and math.isfinite(mc):
            valid_blocks.append(int(b))
            block_base_vals.append(mb)
            block_cand_vals.append(mc)
            block_deltas.append(mc - mb)
        else:
            excluded_undefined.append(int(b))

    n_blocks = len(valid_blocks)
    if n_blocks < 2:
        return {
            "estimand": "equal_weight_cluster_mean_difference",
            "inference_tier": inference_tier,
            "higher_is_better": bool(higher_is_better),
            "n_blocks": int(n_blocks),
            "min_confirmatory_blocks": int(min_confirmatory_blocks),
            "excluded_blocks_insufficient_n": excluded_insufficient,
            "excluded_blocks_undefined_metric": excluded_undefined,
            "n_positive_block_improvements": 0,
            "exchangeability_note": exchangeability_note,
            "power_status": "UNDERPOWERED_PILOT",
            "permutation_method": "insufficient_clusters",
            "cluster_mean_base": round(block_base_vals[0], 4) if block_base_vals else None,
            "cluster_mean_cand": round(block_cand_vals[0], 4) if block_cand_vals else None,
            "cluster_mean_delta": round(block_deltas[0], 4) if block_deltas else None,
            "cluster_delta_ci95": None,
            "cluster_delta_ci95_exact": None,
            "descriptive_pooled_base": round(pooled_base, 4) if math.isfinite(pooled_base) else None,
            "descriptive_pooled_cand": round(pooled_cand, 4) if math.isfinite(pooled_cand) else None,
            "descriptive_pooled_delta": round(pooled_delta, 4) if math.isfinite(pooled_delta) else None,
            "p_value_raw": None,
            "p_value_raw_exact": None,
            "p_value_holm": None,
            "p_value_holm_exact": None,
            "min_achievable_p": 1.0,
            "outcome": "INCONCLUSIVE_UNDERPOWERED",
        }

    b_arr = np.asarray(block_base_vals, dtype=np.float64)
    c_arr = np.asarray(block_cand_vals, dtype=np.float64)
    d_arr = np.asarray(block_deltas, dtype=np.float64)
    obs_mean = float(np.mean(d_arr))
    abs_obs = abs(obs_mean)
    n_pos_imp = int(np.sum(d_arr > 0.0) if higher_is_better else np.sum(d_arr < 0.0))

    if n_blocks <= 16:
        perm_method = "exact_2_pow_B"
        n_perm = 1 << n_blocks
        bits = (np.arange(n_perm, dtype=np.int32)[:, None] >> np.arange(n_blocks, dtype=np.int32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = np.abs((signs @ d_arr) / float(n_blocks))
        hits = int(np.sum(perm_means >= abs_obs - 1e-12))
        p_raw = float(hits / n_perm)
        min_p = float(2.0 / n_perm)
    else:
        perm_method = "monte_carlo_smoothed_10000"
        rng_p = np.random.default_rng(seed + 7919)
        n_mc = 10_000
        signs = rng_p.choice(np.array([-1.0, 1.0]), size=(n_mc, n_blocks))
        perm_means = np.abs((signs @ d_arr) / float(n_blocks))
        hits = int(np.sum(perm_means >= abs_obs - 1e-12))
        p_raw = float((1 + hits) / (1 + n_mc))
        min_p = float(1.0 / (1 + n_mc))

    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    boot_deltas = np.mean(d_arr[chosen], axis=1)
    lo_raw = float(np.percentile(boot_deltas, 2.5))
    hi_raw = float(np.percentile(boot_deltas, 97.5))

    is_conf = n_blocks >= min_confirmatory_blocks
    if inference_tier == "post_hoc_descriptive":
        power_status = "POST_HOC_STRATUM_CONDITIONED"
        outcome = "POST_HOC_DESCRIPTIVE_UNADJUSTED"
    elif not is_conf:
        outcome = "INCONCLUSIVE_UNDERPOWERED"
        power_status = "UNDERPOWERED_PILOT"
    else:
        power_status = "PRIMARY_HOLM_ELIGIBLE" if inference_tier == "primary_holm_family" else "EXPLORATORY_SECONDARY"
        is_imp = (lo_raw > 0.0 and p_raw < 0.05) if higher_is_better else (hi_raw < 0.0 and p_raw < 0.05)
        is_deg = (hi_raw < 0.0 and p_raw < 0.05) if higher_is_better else (lo_raw > 0.0 and p_raw < 0.05)
        if inference_tier == "primary_holm_family":
            outcome = "WIN" if is_imp else ("LOSS" if is_deg else "NO_SIGNIFICANT_DIFFERENCE")
        else:
            outcome = (
                "EXPLORATORY_NOMINAL_IMPROVEMENT_UNADJUSTED"
                if is_imp
                else ("EXPLORATORY_NOMINAL_DEGRADATION_UNADJUSTED" if is_deg else "NO_SIGNIFICANT_DIFFERENCE")
            )

    return {
        "estimand": "equal_weight_cluster_mean_difference",
        "inference_tier": inference_tier,
        "higher_is_better": bool(higher_is_better),
        "n_blocks": int(n_blocks),
        "min_confirmatory_blocks": int(min_confirmatory_blocks),
        "excluded_blocks_insufficient_n": excluded_insufficient,
        "excluded_blocks_undefined_metric": excluded_undefined,
        "n_positive_block_improvements": n_pos_imp,
        "exchangeability_note": exchangeability_note,
        "power_status": power_status,
        "permutation_method": perm_method,
        "cluster_mean_base": round(float(np.mean(b_arr)), 4),
        "cluster_mean_cand": round(float(np.mean(c_arr)), 4),
        "cluster_mean_delta": round(obs_mean, 4),
        "cluster_delta_ci95": [round(lo_raw, 4), round(hi_raw, 4)],
        "cluster_delta_ci95_exact": [lo_raw, hi_raw],
        "descriptive_pooled_base": round(pooled_base, 4) if math.isfinite(pooled_base) else None,
        "descriptive_pooled_cand": round(pooled_cand, 4) if math.isfinite(pooled_cand) else None,
        "descriptive_pooled_delta": round(pooled_delta, 4) if math.isfinite(pooled_delta) else None,
        "p_value_raw": round(p_raw, 5),
        "p_value_raw_exact": p_raw,
        "p_value_holm": None,
        "p_value_holm_exact": None,
        "min_achievable_p": round(min_p, 5),
        "outcome": outcome,
    }


def apply_holm_bonferroni(records: list[dict[str, Any]], alpha: float = 0.05) -> None:
    """In-place Holm-Bonferroni multiplicity correction strictly using unrounded float64 p-values and CIs."""
    eligible = [
        r
        for r in records
        if r.get("power_status") == "PRIMARY_HOLM_ELIGIBLE" and r.get("p_value_raw_exact") is not None
    ]
    m = len(eligible)
    if m == 0:
        return
    order = sorted(range(m), key=lambda i: float(eligible[i]["p_value_raw_exact"]))
    running_max = 0.0
    for rank, idx in enumerate(order):
        rec = eligible[idx]
        adj = min(1.0, float(rec["p_value_raw_exact"]) * (m - rank))
        running_max = max(running_max, adj)
        rec["p_value_holm_exact"] = float(running_max)
        rec["p_value_holm"] = round(float(running_max), 5)
        ci = rec.get("cluster_delta_ci95_exact")
        hib = bool(rec.get("higher_is_better", True))
        if ci is None:
            rec["outcome"] = "NO_SIGNIFICANT_DIFFERENCE"
        elif hib:
            if float(ci[0]) > 0.0 and running_max < alpha:
                rec["outcome"] = "WIN"
            elif float(ci[1]) < 0.0 and running_max < alpha:
                rec["outcome"] = "LOSS"
            else:
                rec["outcome"] = "NO_SIGNIFICANT_DIFFERENCE"
        else:
            if float(ci[1]) < 0.0 and running_max < alpha:
                rec["outcome"] = "WIN"
            elif float(ci[0]) > 0.0 and running_max < alpha:
                rec["outcome"] = "LOSS"
            else:
                rec["outcome"] = "NO_SIGNIFICANT_DIFFERENCE"


def apply_temporal_pass_mask(
    gcov_seq: torch.Tensor,
    gcov_meta: torch.Tensor,
    gunw_feat: torch.Tensor,
    holdout_frac: float = 0.25,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask ~25% of observed NISAR GCOV passes and ALWAYS zero GUNW input (zero acquisition-date leakage!)."""
    bsz, n_t, _ = gcov_seq.shape
    dev = gcov_seq.device
    valid = gcov_meta[..., 2] > 0.5
    n_obs = valid.sum(dim=1)

    if generator is not None:
        u = torch.rand((bsz, n_t), generator=generator, device="cpu").to(dev)
    else:
        u = torch.rand((bsz, n_t), device=dev)

    scores = torch.where(valid, u, torch.full_like(u, 2.0))
    order = torch.argsort(scores, dim=1)
    n_mask = torch.clamp((n_obs.float() * holdout_frac).round().long(), min=1)
    n_mask = torch.where(n_obs >= 2, torch.minimum(n_mask, n_obs - 1), torch.zeros_like(n_mask))

    ranks = torch.argsort(order, dim=1)
    held_out = valid & (ranks < n_mask.unsqueeze(1))

    seq_in = gcov_seq.clone()
    meta_in = gcov_meta.clone()
    seq_in[held_out] = 0.0
    meta_in[held_out] = 0.0

    # Strictly zero GUNW during masked-pass GCOV reconstruction so interferograms sharing held-out dates never leak!
    gunw_in = torch.zeros_like(gunw_feat)
    return seq_in, meta_in, gunw_in, held_out


def _aggregate_gunw_pairs_torch(
    pair_coh: torch.Tensor,
    pair_active: torch.Tensor,
    total_valid_slots: torch.Tensor,
) -> torch.Tensor:
    """Compute exact [median, P75-P25 IQR, min, valid_frac] over <= 4 active GUNW coherence pairs per row."""
    bsz, n_p = pair_coh.shape
    dev = pair_coh.device
    ok = pair_active & torch.isfinite(pair_coh)
    vals = torch.where(ok, pair_coh.float(), torch.full((bsz, n_p), float("inf"), device=dev, dtype=torch.float32))
    if n_p < 4:
        pad = torch.full((bsz, 4 - n_p), float("inf"), device=dev, dtype=torch.float32)
        vals = torch.cat([vals, pad], dim=1)
    elif n_p > 4:
        vals = vals[:, :4]
    v_sorted, _ = torch.sort(vals, dim=1)
    v_safe = torch.where(torch.isfinite(v_sorted), v_sorted, torch.zeros_like(v_sorted))
    v0, v1, v2, v3 = v_safe[:, 0], v_safe[:, 1], v_safe[:, 2], v_safe[:, 3]
    k = ok.sum(dim=1)

    med = torch.zeros(bsz, device=dev, dtype=torch.float32)
    iqr = torch.zeros(bsz, device=dev, dtype=torch.float32)
    cmin = torch.where(k >= 1, v0, torch.zeros_like(v0))

    med = torch.where(k == 1, v0, med)
    med = torch.where(k == 2, 0.5 * (v0 + v1), med)
    med = torch.where(k == 3, v1, med)
    med = torch.where(k >= 4, 0.5 * (v1 + v2), med)

    iqr = torch.where(k == 2, 0.5 * (v1 - v0), iqr)
    iqr = torch.where(k == 3, 0.5 * (v2 - v0), iqr)
    iqr = torch.where(k >= 4, (0.75 * v2 + 0.25 * v3) - (0.25 * v0 + 0.75 * v1), iqr)

    denom = total_valid_slots.float().clamp(min=1.0)
    frac = torch.where(total_valid_slots > 0, k.float() / denom, torch.zeros_like(med))
    return torch.stack([med, iqr, cmin, frac], dim=-1)


def split_disjoint_temporal_views(
    gcov_seq: torch.Tensor,
    gcov_meta: torch.Tensor,
    gunw_pair_coh: torch.Tensor,
    gunw_pair_doys: torch.Tensor,
    generator: torch.Generator | None = None,
    return_pair_masks: bool = False,
) -> Any:
    """Partition unique calendar DOYs 1..366 into D_A ^ D_B = empty FIRST so views share ZERO SAR dates."""
    bsz, _n_t, _ = gcov_seq.shape
    dev = gcov_seq.device
    valid = gcov_meta[..., 2] > 0.5
    gcov_doys_idx = torch.where(
        valid,
        gcov_meta[..., 0].round().long().clamp(1, 366),
        torch.zeros_like(gcov_meta[..., 0], dtype=torch.long),
    )

    # Identify unique valid GCOV acquisition DOYs present per row (1..366)
    has_gcov_doy = torch.zeros((bsz, 367), dtype=torch.bool, device=dev)
    has_gcov_doy.scatter_(1, gcov_doys_idx, valid)
    has_gcov_doy[:, 0] = False
    n_uniq_doys = has_gcov_doy.sum(dim=1)
    if bool((n_uniq_doys < 2).any()):
        raise RuntimeError("split_disjoint_temporal_views requires >= 2 distinct valid GCOV acquisition DOYs per pixel")

    if generator is not None:
        u_doy = torch.rand((bsz, 367), generator=generator, device="cpu").to(dev)
    else:
        u_doy = torch.rand((bsz, 367), device=dev)

    # Partition the present unique GCOV DOYs strictly in half, and randomly assign non-GCOV DOYs to D_A or D_B
    doy_scores = torch.where(has_gcov_doy, u_doy, torch.full_like(u_doy, 2.0))
    doy_ranks = torch.argsort(torch.argsort(doy_scores, dim=1), dim=1)
    half_doy = torch.clamp(n_uniq_doys // 2, min=1)
    doy_in_a = torch.where(has_gcov_doy, doy_ranks < half_doy.unsqueeze(1), u_doy < 0.5)
    doy_in_a[:, 0] = False
    doy_in_b = ~doy_in_a
    doy_in_b[:, 0] = False

    # Derive GCOV slot membership strictly from the disjoint DOY partition (duplicate DOYs stay together in ONE view!)
    keep_a = valid & doy_in_a.gather(1, gcov_doys_idx)
    keep_b = valid & doy_in_b.gather(1, gcov_doys_idx)

    # Admit GUNW pair p to View A iff ALL 4 endpoint DOYs fall in D_A; to View B iff ALL 4 fall in D_B!
    n_p = gunw_pair_coh.shape[1]
    slot_exists = (gunw_pair_doys[..., 0] > 0) & (gunw_pair_doys[..., 3] > 0)
    pdoys = gunw_pair_doys.long().clamp(0, 366)
    flat_pdoys = pdoys.reshape(bsz, n_p * 4)
    in_a_ep = doy_in_a.gather(1, flat_pdoys).reshape(bsz, n_p, 4)
    in_b_ep = doy_in_b.gather(1, flat_pdoys).reshape(bsz, n_p, 4)
    pair_in_a = slot_exists & in_a_ep.all(dim=-1)
    pair_in_b = slot_exists & in_b_ep.all(dim=-1)

    total_slots = slot_exists.sum(dim=1)
    ga = _aggregate_gunw_pairs_torch(gunw_pair_coh, pair_in_a, total_slots)
    gb = _aggregate_gunw_pairs_torch(gunw_pair_coh, pair_in_b, total_slots)

    sa, ma = gcov_seq.clone(), gcov_meta.clone()
    sa[~keep_a] = 0.0
    ma[~keep_a] = 0.0
    sb, mb = gcov_seq.clone(), gcov_meta.clone()
    sb[~keep_b] = 0.0
    mb[~keep_b] = 0.0
    if return_pair_masks:
        return (sa, ma, ga), (sb, mb, gb), pair_in_a, pair_in_b
    return (sa, ma, ga), (sb, mb, gb)


_LR_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def _lr_reg_kw(c_val: float) -> dict[str, float]:
    return {"alpha": 1.0 / float(c_val)} if _LR_HAS_ALPHA else {"C": float(c_val)}


def _fit_predict_multiclass(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, fixed_labels: list[int]
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    if len(y_tr) < 20 or len(y_te) < 10 or len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return {"n_train": int(len(y_tr)), "n_test": int(len(y_te)), "accuracy": None, "macro_f1": None, "converged": None}, None, None
    xtr64 = np.asarray(x_tr, dtype=np.float64)
    xte64 = np.asarray(x_te, dtype=np.float64)
    with threadpool_limits(limits=1):
        sc = StandardScaler()
        xtr_s = sc.fit_transform(xtr64)
        xte_s = sc.transform(xte64)
        clf = LogisticRegression(
            **_lr_reg_kw(1.5), solver="lbfgs", max_iter=5000, tol=1e-4, class_weight="balanced", random_state=42
        )
        clf.fit(xtr_s, y_tr)
        max_iter_used = int(np.max(clf.n_iter_))
        converged = bool(max_iter_used < int(clf.max_iter))
        if not converged:
            raise RuntimeError(f"LogisticRegression probe failed to converge within max_iter={clf.max_iter} (n_iter={clf.n_iter_})")
        yp = clf.predict(xte_s)
        prob1 = clf.predict_proba(xte_s)[:, 1] if (len(fixed_labels) == 2 and len(np.unique(y_tr)) == 2) else None
    out: dict[str, Any] = {
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "accuracy": round(float(accuracy_score(y_te, yp)), 4),
        "macro_f1": round(float(f1_score(y_te, yp, labels=fixed_labels, average="macro", zero_division=0)), 4),
        "solver_max_n_iter": max_iter_used,
        "converged": converged,
    }
    if prob1 is not None and len(np.unique(y_te)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y_te, prob1)), 4)
    return out, yp, prob1


def _fit_predict_ridge(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, alpha: float = 100.0
) -> tuple[dict[str, Any], np.ndarray | None]:
    if len(y_tr) < 20 or len(y_te) < 10:
        return {"n_train": int(len(y_tr)), "n_test": int(len(y_te)), "r2": None, "rmse": None, "spearman_rho": None}, None
    xtr64 = np.asarray(x_tr, dtype=np.float64)
    xte64 = np.asarray(x_te, dtype=np.float64)
    ytr64 = np.asarray(y_tr, dtype=np.float64)
    yte64 = np.asarray(y_te, dtype=np.float64)
    with threadpool_limits(limits=1):
        sc = StandardScaler()
        xtr_s = sc.fit_transform(xtr64)
        xte_s = sc.transform(xte64)
        reg = Ridge(alpha=alpha)
        reg.fit(xtr_s, ytr64)
        yp = reg.predict(xte_s)
    rho = float(spearmanr(yte64, yp).statistic)
    rmse = float(math.sqrt(float(np.mean((yte64 - yp) ** 2))))
    return (
        {
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "r2": round(float(r2_score(yte64, yp)), 4),
            "rmse": round(rmse, 4),
            "spearman_rho": round(rho, 4) if math.isfinite(rho) else 0.0,
        },
        yp,
    )


ANALYSIS_PLAN_RELPATH = Path("analysis") / "analysis_plan.json"


def load_analysis_plan(repo_root: Path) -> tuple[dict[str, Any], str, dict[str, str]]:
    """Load the versioned analysis plan, its SHA-256, and a test-key -> primary-family index."""
    plan_p = Path(repo_root) / ANALYSIS_PLAN_RELPATH
    if not plan_p.is_file():
        raise RuntimeError(f"Missing analysis plan: {plan_p}")
    raw = plan_p.read_bytes()
    plan = json.loads(raw.decode("utf-8"))
    index: dict[str, str] = {}
    for fam, spec in (plan.get("primary_families") or {}).items():
        for key in spec.get("tests") or []:
            if key in index:
                raise RuntimeError(f"Analysis plan lists test {key!r} in two primary families")
            index[str(key)] = str(fam)
    if not index:
        raise RuntimeError("Analysis plan defines no primary tests")
    return plan, hashlib.sha256(raw).hexdigest(), index


def tile_centre_features(x: np.ndarray, cluster_idx: np.ndarray, uniform_mask: np.ndarray) -> np.ndarray:
    """Subtract each tile's mean feature vector, computed only on label-blind uniform-pool pixels."""
    out = np.asarray(x, dtype=np.float64).copy()
    for c in np.unique(cluster_idx):
        m_t = cluster_idx == c
        ref = m_t & (uniform_mask > 0)
        if int(ref.sum()) < 50:
            raise RuntimeError(f"Tile cluster {int(c)} has only {int(ref.sum())} uniform-pool pixels for tile centring (min 50)")
        out[m_t] -= out[ref].mean(axis=0)
    return out.astype(np.float32)


class NisarSidecarTrainerAndEvaluator:
    """Zero-label pure-NISAR sidecar trainer and deterministic four-regime evaluator."""

    def __init__(
        self,
        repo_root: Path,
        governor: AdaptiveHardwareGovernor | None = None,
        campaign_dir: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.campaign_dir = (
            Path(campaign_dir)
            if campaign_dir is not None
            else (self.repo_root / ".local" / "india_campaign")
        )
        self.shards_dir = self.campaign_dir / "shards"
        self.uscrn_dir = self.campaign_dir / "uscrn_shards"
        self.ckpt_dir = (
            self.repo_root / ".local" / "india_campaign" / "checkpoints"
            if campaign_dir is not None
            else (self.campaign_dir / "checkpoints")
        )
        if campaign_dir is None:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.governor = governor or AdaptiveHardwareGovernor()

    def _collect_ssl_tensors(self, sites: list[Any], max_per_tile: int = 7_000) -> dict[str, dict[str, np.ndarray]]:
        """Load ONLY ``NISAR_STRICT_SSL_KEYS`` and filter strictly to ``ssl_uniform_mask > 0`` (100% label-blind!)."""
        ordered = sorted(sites, key=lambda s: str(_site_field(s, "tile_name") or _site_field(s, "site_id")))
        splits: dict[str, list[dict[str, np.ndarray]]] = {"train": [], "val": []}
        for tidx, site in enumerate(ordered):
            sp = str(_site_field(site, "split"))
            if sp not in ("train", "val"):
                continue
            tname = str(_site_field(site, "tile_name") or _site_field(site, "site_id"))
            p = self.shards_dir / f"{tname}.npz"
            arrs = _load_keys(p, NISAR_STRICT_SSL_KEYS)
            uni = arrs["ssl_uniform_mask"].astype(bool)
            n = int(uni.sum())
            if n < 64:
                raise RuntimeError(f"Shard {tname} has only {n} uniform unlabeled SSL pixels (min 64)")
            g_seq = arrs["gcov_seq"][uni]
            g_meta = arrs["gcov_meta"][uni]
            g_gunw = arrs["gunw_feat"][uni]
            g_pcoh = arrs["gunw_pair_coherence"][uni]
            g_tess = arrs["emb_v2_2B_L_full2026"][uni]
            step = max(1, n // max_per_tile) if n > max_per_tile else 1
            n_sub = len(g_seq[::step])
            g_pdoys = np.broadcast_to(arrs["gunw_pair_doys"][None, :, :], (n_sub, *arrs["gunw_pair_doys"].shape)).copy()
            splits[sp].append(
                {
                    "gcov_seq": g_seq[::step].astype(np.float32),
                    "gcov_meta": g_meta[::step].astype(np.float32),
                    "gunw_feat": g_gunw[::step].astype(np.float32),
                    "gunw_pair_coherence": g_pcoh[::step].astype(np.float32),
                    "gunw_pair_doys": g_pdoys.astype(np.int32),
                    "emb_v2_2B_L_full2026": g_tess[::step].astype(np.float32),
                    "tile_idx": np.full(n_sub, tidx, dtype=np.int32),
                }
            )
        return {k: {ak: np.concatenate([it[ak] for it in v], axis=0) for ak in v[0].keys()} for k, v in splits.items() if v}

    def _compute_ssl_val_loss(
        self,
        encoder: NisarSidecarEncoder,
        recon_head: MaskedPassReconHead,
        va: dict[str, np.ndarray],
        device: torch.device,
    ) -> dict[str, float]:
        """Deterministic equal-tile-weight pure-NISAR validation masked-pass reconstruction loss."""
        encoder.eval()
        recon_head.eval()
        uniq_tiles = sorted(int(t) for t in np.unique(va["tile_idx"]))
        gen = torch.Generator(device="cpu").manual_seed(2026)
        tile_rec: list[float] = []
        tile_bt: list[float] = []

        with torch.no_grad():
            for tid in uniq_tiles:
                t_idx = np.where(va["tile_idx"] == tid)[0]
                rec_vals, bt_vals = [], []
                for st in range(0, len(t_idx), 1024):
                    idx = t_idx[st : st + 1024]
                    if len(idx) < 32:
                        continue
                    b_seq = torch.from_numpy(va["gcov_seq"][idx]).to(device)
                    b_meta = torch.from_numpy(va["gcov_meta"][idx]).to(device)
                    b_gunw = torch.from_numpy(va["gunw_feat"][idx]).to(device)
                    b_pcoh = torch.from_numpy(va["gunw_pair_coherence"][idx]).to(device)
                    b_pdoys = torch.from_numpy(va["gunw_pair_doys"][idx]).to(device)

                    seq_in, meta_in, gunw_in, held = apply_temporal_pass_mask(b_seq, b_meta, b_gunw, generator=gen)
                    if not held.any():
                        continue
                    e_m = encoder(seq_in, meta_in, gunw_in)
                    pred = recon_head(e_m, b_meta[..., 0], b_meta[..., 1])
                    tgt = b_seq[..., 0:3]
                    l_rec = (F.smooth_l1_loss(pred, tgt, reduction="none") * held.unsqueeze(-1)).sum() / (held.sum().clamp(min=1.0) * 3.0)

                    (sa, ma, ga), (sb, mb, gb) = split_disjoint_temporal_views(b_seq, b_meta, b_pcoh, b_pdoys, generator=gen)
                    za = encoder(sa, ma, ga)
                    zb = encoder(sb, mb, gb)
                    l_bt = matryoshka_sidecar_barlow_twins_loss(za, zb)
                    rec_vals.append(float(l_rec.item()))
                    bt_vals.append(float(l_bt.item()))
                if rec_vals:
                    tile_rec.append(float(np.mean(rec_vals)))
                    tile_bt.append(float(np.mean(bt_vals)))

        if not tile_rec:
            raise RuntimeError("Zero validation tiles/batches scored during pure-NISAR SSL validation")
        vr = float(np.mean(tile_rec))
        vb = float(np.mean(tile_bt))
        return {
            "val_tiles_scored": len(tile_rec),
            "val_masked_pass_recon": round(vr, 5),
            "val_masked_pass_recon_raw": vr,
            "val_barlow_twins": round(vb, 5),
            "val_barlow_twins_raw": vb,
        }

    def train_sidecar_ssl(
        self,
        sites: list[Any],
        wave_id: int = 1,
        base_model_dir: Path | None = None,
        base_stem: str = "nisar_sidecar_v040",
        epochs: int = 10,
        batch_size: int = 1024,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train 32-D NisarSidecarEncoder via 100% zero-label pure-NISAR temporal SSL + cross-modal InfoNCE."""
        t0 = time.perf_counter()
        torch.manual_seed(seed + wave_id)
        np.random.seed(seed + wave_id)

        ssl_data = self._collect_ssl_tensors(sites, max_per_tile=8_000)
        if "train" not in ssl_data or "val" not in ssl_data:
            raise RuntimeError("Both train and val splits are required for zero-label sidecar SSL training")
        tr, va = ssl_data["train"], ssl_data["val"]

        has_prior = False
        if base_model_dir is not None and (base_model_dir / f"{base_stem}.safetensors").is_file():
            encoder = NisarSidecarEncoder.from_pretrained(base_model_dir, stem=base_stem, device="cpu")
            has_prior = True
        else:
            encoder = NisarSidecarEncoder(NisarSidecarConfig(version="0.4.0"))

        incumbent_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()} if has_prior else None
        recon_head = MaskedPassReconHead(emb_dim=encoder.cfg.embedding_dim, out_dim=3)
        xmodal_head = CrossModalAlignmentHead(in_dim=encoder.cfg.embedding_dim, out_dim=128)

        device = self.governor.preferred_torch_device()
        encoder.to(device)
        recon_head.to(device)
        xmodal_head.to(device)

        # Evaluate incumbent on validation set strictly via decoder-free temporal split Barlow Twins
        baseline_val_bt_raw: float | None = None
        if has_prior:
            baseline_val_bt_raw = float(self._compute_ssl_val_loss(encoder, recon_head, va, device)["val_barlow_twins_raw"])

        params = list(encoder.parameters()) + list(recon_head.parameters()) + list(xmodal_head.parameters())
        opt = torch.optim.AdamW(params, lr=1.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        n_tr = len(tr["gcov_seq"])
        best_val_bt_raw = float("inf")
        best_val_rec_raw = float("inf")
        selected_epoch: int | None = None
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, Any]] = []

        for ep in range(1, epochs + 1):
            telem = self.governor.wait_for_headroom(require_cuda=False, max_wait_sec=30.0)
            encoder.train()
            recon_head.train()
            xmodal_head.train()
            rng_ep = np.random.default_rng(seed + wave_id * 100 + ep)
            perm = rng_ep.permutation(n_tr)
            ep_losses: list[float] = []
            nonfinite_batches = 0

            for st in range(0, len(perm), batch_size):
                idx = perm[st : st + batch_size]
                if len(idx) < 64:
                    continue
                b_seq = torch.from_numpy(tr["gcov_seq"][idx]).to(device)
                b_meta = torch.from_numpy(tr["gcov_meta"][idx]).to(device)
                b_gunw = torch.from_numpy(tr["gunw_feat"][idx]).to(device)
                b_pcoh = torch.from_numpy(tr["gunw_pair_coherence"][idx]).to(device)
                b_pdoys = torch.from_numpy(tr["gunw_pair_doys"][idx]).to(device)
                b_tess = torch.from_numpy(tr["emb_v2_2B_L_full2026"][idx]).to(device)

                seq_in, meta_in, gunw_in, held = apply_temporal_pass_mask(b_seq, b_meta, b_gunw)
                (sa, ma, ga), (sb, mb, gb) = split_disjoint_temporal_views(b_seq, b_meta, b_pcoh, b_pdoys)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    # 1. Pure-NISAR masked-pass temporal reconstruction (ZERO optical/C-band input!)
                    e_m = encoder(seq_in, meta_in, gunw_in)
                    pred = recon_head(e_m, b_meta[..., 0], b_meta[..., 1])
                    tgt = b_seq[..., 0:3]
                    l_rec = (F.smooth_l1_loss(pred, tgt, reduction="none") * held.unsqueeze(-1)).sum() / (held.sum().clamp(min=1.0) * 3.0)

                    # 2. Disjoint temporal split-view Matryoshka (8,16,32) Barlow Twins + VICReg
                    za = encoder(sa, ma, ga)
                    zb = encoder(sb, mb, gb)
                    l_bt = matryoshka_sidecar_barlow_twins_loss(za, zb)
                    l_vic = vicreg_decorrelation_loss(za, target_std=0.17)

                    # 3. Cross-modal InfoNCE toward frozen 2026 TESSERA v2.0 (external target only, never fed into encoder!)
                    z_full = encoder(b_seq, b_meta, b_gunw)
                    z_proj = xmodal_head(z_full)
                    l_nce = symmetric_infonce_loss(z_proj, l2_normalize(b_tess), xmodal_head.logit_scale)

                    loss = 1.0 * l_rec + 0.15 * l_bt + 0.12 * l_vic + 0.15 * l_nce

                if not torch.isfinite(loss):
                    nonfinite_batches += 1
                    raise RuntimeError(f"Non-finite Stage-1 SSL loss encountered at wave={wave_id} epoch={ep}: {loss.item()}")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                scaler.step(opt)
                scaler.update()
                ep_losses.append(float(loss.item()))
                self.governor.micro_breather(telem)

            if not ep_losses:
                raise RuntimeError(f"Stage-1 SSL epoch {ep} processed zero valid training batches.")
            sched.step()
            vm = self._compute_ssl_val_loss(encoder, recon_head, va, device)
            history.append(
                {
                    "epoch": ep,
                    "train_ssl_loss": round(float(np.mean(ep_losses)), 5),
                    "nonfinite_batches_skipped": int(nonfinite_batches),
                    "val_tiles_scored": vm["val_tiles_scored"],
                    "val_masked_pass_recon": vm["val_masked_pass_recon"],
                    "val_barlow_twins": vm["val_barlow_twins"],
                }
            )
            # Decoder-free val_barlow_twins_raw aligns within-wave selection with cross-wave promotion!
            if math.isfinite(vm["val_barlow_twins_raw"]) and vm["val_barlow_twins_raw"] < best_val_bt_raw - 1e-12:
                best_val_bt_raw = float(vm["val_barlow_twins_raw"])
                best_val_rec_raw = float(vm["val_masked_pass_recon_raw"])
                selected_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}

        if selected_epoch is None or best_state is None or not math.isfinite(best_val_bt_raw):
            if not has_prior:
                raise RuntimeError("Stage 1 SSL produced zero finite improving validation epochs; refusing to export unvalidated initial weights.")
            promoted = False
        else:
            promoted = True if baseline_val_bt_raw is None else bool(best_val_bt_raw < baseline_val_bt_raw - 1e-12)

        if promoted:
            assert best_state is not None
            encoder.load_state_dict(best_state)
            eff_bt_raw = best_val_bt_raw
        else:
            assert incumbent_state is not None and baseline_val_bt_raw is not None
            encoder.load_state_dict(incumbent_state)
            eff_bt_raw = baseline_val_bt_raw

        encoder.cpu().eval()
        del recon_head, xmodal_head
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "wave_id": wave_id,
            "promoted": bool(promoted),
            "selected_epoch": selected_epoch,
            "promotion_criterion": "strict_unrounded_decoder_free_val_barlow_twins_with_incumbent_restore",
            "baseline_val_barlow_twins": round(baseline_val_bt_raw, 5) if baseline_val_bt_raw is not None else None,
            "candidate_best_val_barlow_twins": round(best_val_bt_raw, 5) if math.isfinite(best_val_bt_raw) else None,
            "effective_val_barlow_twins": round(eff_bt_raw, 5),
            "candidate_best_val_masked_pass_recon": round(best_val_rec_raw, 5) if math.isfinite(best_val_rec_raw) else None,
            "history": history,
            "encoder": encoder,
            "train_sec": round(time.perf_counter() - t0, 2),
        }

    @torch.no_grad()
    def encode_sidecar_cpu_deterministic(
        self,
        encoder: NisarSidecarEncoder,
        gcov_seq: np.ndarray,
        gcov_meta: np.ndarray,
        gunw_feat: np.ndarray,
        batch_size: int = 4096,
    ) -> np.ndarray:
        """Deterministic single-thread CPU FP32 encoding for 0.0-diff cross-process replay."""
        encoder = encoder.to(torch.device("cpu")).eval()
        n = len(gcov_seq)
        out = np.zeros((n, encoder.cfg.embedding_dim), dtype=np.float32)
        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with threadpool_limits(limits=1):
                for st in range(0, n, batch_size):
                    en = min(st + batch_size, n)
                    bs = torch.from_numpy(np.asarray(gcov_seq[st:en], dtype=np.float32))
                    bm = torch.from_numpy(np.asarray(gcov_meta[st:en], dtype=np.float32))
                    bg = torch.from_numpy(np.asarray(gunw_feat[st:en], dtype=np.float32))
                    out[st:en] = encoder(bs, bm, bg).float().numpy()
        finally:
            torch.set_num_threads(prev_threads)
        return out

    def evaluate_all_four_regimes(
        self,
        encoder: NisarSidecarEncoder,
        india_sites: list[Any],
        uscrn_stations: list[Any],
    ) -> dict[str, Any]:
        """Run all 4 EarthArXiv research questions with zero wall-clock fields and Holm-Bonferroni correction."""
        def _trim_mem() -> None:
            gc.collect()
            try:
                import ctypes

                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass

        ordered_in = sorted(india_sites, key=lambda s: str(_site_field(s, "tile_name") or _site_field(s, "site_id")))
        eval_keys = (
            "ssl_uniform_mask",
            "gcov_seq", "gcov_meta", "gunw_feat", "gunw_feat_monsoon", "nisar_stats_12d",
            "emb_v2_2B_S_full2026", "emb_v2_2B_L_full2026",
            "emb_v2_2B_L_monsoon_s1only", "emb_v2_2B_L_monsoon_le1s2", "emb_v2_2B_L_monsoon_natural",
            "v2_s2_clear_full", "v2_s1_obs_full",
            "v2_s2_clear_monsoon", "v2_s2_clear_monsoon_le1s2", "v2_s1_obs_monsoon",
            "worldcover", "jrc_occ", "indiasat_cls", "afn_crop",
            "gedi_agbd", "gedi_rh100",
        )
        splits: dict[str, list[dict[str, np.ndarray]]] = {"train": [], "test": []}
        tile_order: dict[str, list[str]] = {"train": [], "test": []}
        test_tile_cids: list[tuple[int, str, str]] = []

        for tidx, site in enumerate(ordered_in):
            sp = str(_site_field(site, "split"))
            if sp not in ("train", "test"):
                continue
            tname = str(_site_field(site, "tile_name") or _site_field(site, "site_id"))
            sid_lbl = str(_site_field(site, "site_id") or tname)
            p = self.shards_dir / f"{tname}.npz"
            arrs = _load_keys(p, eval_keys)
            n = len(arrs["gcov_seq"])
            tile_order[sp].append(tname)
            if sp == "test":
                test_tile_cids.append((tidx, sid_lbl, tname))
            rec = {k: arrs[k].astype(np.float32) if arrs[k].dtype == np.float16 else arrs[k] for k in eval_keys}
            rec["cluster_idx"] = np.full(n, tidx, dtype=np.int32)
            splits[sp].append(rec)

        tr = {k: np.concatenate([it[k] for it in splits["train"]], axis=0) for k in splits["train"][0].keys()}
        te = {k: np.concatenate([it[k] for it in splits["test"]], axis=0) for k in splits["test"][0].keys()}
        del splits
        _trim_mem()

        # Common dual-modality validity filter across 2026 TESSERA v2.0 + 2026 NISAR
        tr_ok = (tr["v2_s2_clear_full"] >= 2) & (tr["v2_s1_obs_full"] >= 2)
        te_ok = (te["v2_s2_clear_full"] >= 2) & (te["v2_s1_obs_full"] >= 2)

        e_nisar_tr = self.encode_sidecar_cpu_deterministic(encoder, tr["gcov_seq"], tr["gcov_meta"], tr["gunw_feat"])
        e_nisar_te = self.encode_sidecar_cpu_deterministic(encoder, te["gcov_seq"], te["gcov_meta"], te["gunw_feat"])
        e_nisar_nogunw_tr = self.encode_sidecar_cpu_deterministic(encoder, tr["gcov_seq"], tr["gcov_meta"], np.zeros_like(tr["gunw_feat"]))
        e_nisar_nogunw_te = self.encode_sidecar_cpu_deterministic(encoder, te["gcov_seq"], te["gcov_meta"], np.zeros_like(te["gunw_feat"]))
        e_nisar_i8_tr = quantize_sidecar_int8_roundtrip(e_nisar_tr)
        e_nisar_i8_te = quantize_sidecar_int8_roundtrip(e_nisar_te)
        cos_i8_te = np.sum(e_nisar_te[te_ok].astype(np.float64) * e_nisar_i8_te[te_ok].astype(np.float64), axis=-1)
        int8_fidelity_summary = {
            "format": "32_int8_plus_1_fp16_scale_34_bytes_per_pixel",
            "official_tessera_v2_quantizer_bytes_per_pixel": 132,
            "relative_to_132_byte_official_int8_fp32_tessera_pct": round(100.0 * 34.0 / 132.0, 2),
            "relative_to_130_byte_int8_fp16_tessera_pct": round(100.0 * 34.0 / 130.0, 2),
            "n_test_pixels_measured": int(len(cos_i8_te)),
            "test_cosine_similarity_mean": round(float(np.mean(cos_i8_te)), 6),
            "test_cosine_similarity_p01": round(float(np.percentile(cos_i8_te, 1.0)), 6),
            "test_cosine_similarity_min": round(float(np.min(cos_i8_te)), 6),
            "probe_evaluation_protocol": "int8_plus_fp16_scale_roundtrip_l2_renormalized_with_probe_refit",
        }

        # Strictly monsoon-window NISAR (Jun 1 - Oct 15, DOY 152..288; ZERO dry-season GCOV or GUNW leakage!)
        def _monsoon_nisar_slice(seq: np.ndarray, meta: np.ndarray, gunw_mon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            in_m = (meta[:, :, 2] > 0.5) & (meta[:, :, 0] >= 152.0) & (meta[:, :, 0] <= 288.0)
            has_m = np.any(in_m, axis=1)
            sm = np.where(in_m[:, :, None], seq, 0.0).astype(np.float32)
            mm = np.where(in_m[:, :, None], meta, 0.0).astype(np.float32)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Mean of empty slice|Degrees of freedom <= 0 for slice",
                    category=RuntimeWarning,
                )
                stats_m = compute_nisar_summary_stats_12d(sm, mm, gunw_mon)
            emb_m = self.encode_sidecar_cpu_deterministic(encoder, sm, mm, gunw_mon)
            return stats_m, emb_m, has_m

        m_stats_tr, m_emb_tr, m_has_tr = _monsoon_nisar_slice(tr["gcov_seq"], tr["gcov_meta"], tr["gunw_feat_monsoon"])
        m_stats_te, m_emb_te, m_has_te = _monsoon_nisar_slice(te["gcov_seq"], te["gcov_meta"], te["gunw_feat_monsoon"])
        for _d in (tr, te):
            for _k in ("gcov_seq", "gcov_meta", "gunw_feat", "gunw_feat_monsoon"):
                _d.pop(_k, None)
        _trim_mem()

        reps_monsoon_tr = {
            "TESSERA_v2_L_monsoon_s1only": tr["emb_v2_2B_L_monsoon_s1only"],
            "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Stats": np.concatenate([tr["emb_v2_2B_L_monsoon_s1only"], m_stats_tr], axis=-1),
            "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Sidecar": np.concatenate([tr["emb_v2_2B_L_monsoon_s1only"], m_emb_tr], axis=-1),
            "TESSERA_v2_L_monsoon_le1s2": tr["emb_v2_2B_L_monsoon_le1s2"],
            "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Stats": np.concatenate([tr["emb_v2_2B_L_monsoon_le1s2"], m_stats_tr], axis=-1),
            "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Sidecar": np.concatenate([tr["emb_v2_2B_L_monsoon_le1s2"], m_emb_tr], axis=-1),
            "TESSERA_v2_L_monsoon_natural": tr["emb_v2_2B_L_monsoon_natural"],
            "TESSERA_v2_L_monsoon_natural_plus_NISAR_Stats": np.concatenate([tr["emb_v2_2B_L_monsoon_natural"], m_stats_tr], axis=-1),
            "TESSERA_v2_L_monsoon_natural_plus_NISAR_Sidecar": np.concatenate([tr["emb_v2_2B_L_monsoon_natural"], m_emb_tr], axis=-1),
            "TESSERA_v2_L_full2026_reference": tr["emb_v2_2B_L_full2026"],
        }
        reps_monsoon_te = {
            "TESSERA_v2_L_monsoon_s1only": te["emb_v2_2B_L_monsoon_s1only"],
            "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Stats": np.concatenate([te["emb_v2_2B_L_monsoon_s1only"], m_stats_te], axis=-1),
            "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Sidecar": np.concatenate([te["emb_v2_2B_L_monsoon_s1only"], m_emb_te], axis=-1),
            "TESSERA_v2_L_monsoon_le1s2": te["emb_v2_2B_L_monsoon_le1s2"],
            "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Stats": np.concatenate([te["emb_v2_2B_L_monsoon_le1s2"], m_stats_te], axis=-1),
            "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Sidecar": np.concatenate([te["emb_v2_2B_L_monsoon_le1s2"], m_emb_te], axis=-1),
            "TESSERA_v2_L_monsoon_natural": te["emb_v2_2B_L_monsoon_natural"],
            "TESSERA_v2_L_monsoon_natural_plus_NISAR_Stats": np.concatenate([te["emb_v2_2B_L_monsoon_natural"], m_stats_te], axis=-1),
            "TESSERA_v2_L_monsoon_natural_plus_NISAR_Sidecar": np.concatenate([te["emb_v2_2B_L_monsoon_natural"], m_emb_te], axis=-1),
            "TESSERA_v2_L_full2026_reference": te["emb_v2_2B_L_full2026"],
        }
        for _d in (tr, te):
            for _k in ("emb_v2_2B_L_monsoon_le1s2", "emb_v2_2B_L_monsoon_natural"):
                _d.pop(_k, None)

        primary_holm_family: list[dict[str, Any]] = []
        secondary_inference: list[dict[str, Any]] = []
        post_hoc_inference: list[dict[str, Any]] = []

        plan, plan_sha, plan_index = load_analysis_plan(self.repo_root)
        plan_produced: set[str] = set()

        def _plan_tier(scope: str, cname: str) -> tuple[str, str | None]:
            key = f"{scope}/{cname}"
            fam = plan_index.get(key)
            if fam is not None:
                plan_produced.add(key)
                return "primary_holm_family", fam
            return "secondary_exploratory", None

        def _file_rec(rec: dict[str, Any], scope: str, cname: str, fam: str | None) -> None:
            rec["plan_test_key"] = f"{scope}/{cname}"
            if fam is not None:
                rec["holm_family"] = fam
                primary_holm_family.append(rec)
            else:
                secondary_inference.append(rec)

        # ======================================================================
        # RQ1: Monsoon Cloud-Blackout Resilience & Land-Cover/Crop Recovery (India)
        # ======================================================================
        wc_tr_raw = tr_ok & (tr["worldcover"] > 0)
        wc_te_raw = te_ok & (te["worldcover"] > 0)
        wc_classes = sorted([int(c) for c in np.unique(tr["worldcover"][wc_tr_raw]) if int((tr["worldcover"][wc_tr_raw] == c).sum()) >= 100])
        wc_tr_m = wc_tr_raw & np.isin(tr["worldcover"], wc_classes)
        wc_te_m = wc_te_raw & np.isin(te["worldcover"], wc_classes)

        mon_te_raw = wc_te_raw & (te["v2_s1_obs_monsoon"] >= 1) & m_has_te
        all_seen_wc_cls = sorted(
            int(c)
            for c in np.unique(np.concatenate([tr["worldcover"][wc_tr_raw], te["worldcover"][wc_te_raw]]))
        )
        excluded_wc_cls = [c for c in all_seen_wc_cls if c not in wc_classes]
        test_tiles_with_excluded: dict[str, dict[str, Any]] = {}
        for cid_t, sid_t, tname_t in test_tile_cids:
            m_t = te["cluster_idx"] == cid_t
            ex_full_m = m_t & wc_te_raw & (~wc_te_m)
            ex_mon_m = m_t & mon_te_raw & (~wc_te_m)
            n_ex_full = int(ex_full_m.sum())
            n_ex_mon = int(ex_mon_m.sum())
            if n_ex_full > 0 or n_ex_mon > 0:
                test_tiles_with_excluded[tname_t] = {
                    "site_id": sid_t,
                    "kept_full2026_px": int((m_t & wc_te_m).sum()),
                    "excluded_full2026_px": n_ex_full,
                    "kept_monsoon_px": int((m_t & mon_te_raw & wc_te_m).sum()),
                    "excluded_monsoon_px": n_ex_mon,
                    "excluded_by_class": {
                        str(int(c)): int((ex_full_m & (te["worldcover"] == c)).sum())
                        for c in excluded_wc_cls
                        if int((ex_full_m & (te["worldcover"] == c)).sum()) > 0
                    },
                }
        wc_class_support_filter: dict[str, Any] = {
            "min_train_pixels_per_class": 100,
            "retained_classes": wc_classes,
            "retained_class_names": {str(c): WORLDCOVER_CLASS_NAMES.get(c, f"class_{c}") for c in wc_classes},
            "train_raw_counts_by_class": {
                str(int(c)): int((tr["worldcover"][wc_tr_raw] == c).sum())
                for c in sorted(np.unique(tr["worldcover"][wc_tr_raw]))
            },
            "excluded_classes": excluded_wc_cls,
            "excluded_class_names": {str(c): WORLDCOVER_CLASS_NAMES.get(c, f"class_{c}") for c in excluded_wc_cls},
            "full2026_test_eligible_before_class_filter": int(wc_te_raw.sum()),
            "full2026_test_eligible_after_class_filter": int(wc_te_m.sum()),
            "full2026_test_excluded_pixels_total": int((wc_te_raw & (~wc_te_m)).sum()),
            "full2026_test_excluded_by_class": {
                str(int(c)): int((wc_te_raw & (te["worldcover"] == c)).sum())
                for c in excluded_wc_cls
                if int((wc_te_raw & (te["worldcover"] == c)).sum()) > 0
            },
            "monsoon_test_eligible_before_class_filter": int(mon_te_raw.sum()),
            "monsoon_test_eligible_after_class_filter": int((mon_te_raw & wc_te_m).sum()),
            "monsoon_test_excluded_pixels_total": int((mon_te_raw & (~wc_te_m)).sum()),
            "monsoon_test_excluded_by_class": {
                str(int(c)): int((mon_te_raw & (te["worldcover"] == c)).sum())
                for c in excluded_wc_cls
                if int((mon_te_raw & (te["worldcover"] == c)).sum()) > 0
            },
            "test_tiles_with_excluded_pixels": test_tiles_with_excluded,
        }

        def _f1_wc(yt: np.ndarray, yp: np.ndarray, _cls: list[int] = wc_classes) -> float:
            return float(f1_score(yt, yp, labels=_cls, average="macro", zero_division=0))

        # Fit and score linear probes on all eligible pixels (zero random subsampling)
        wtr_i = np.where(wc_tr_m)[0]
        wte_i = np.where(wc_te_m)[0]

        # Strictly Jun 1 - Oct 15 monsoon-valid pixels (both S1 and NISAR observed in monsoon, ZERO dry fallback!)
        mon_wc_tr_m = wc_tr_m & (tr["v2_s1_obs_monsoon"] >= 1) & m_has_tr
        mon_wc_te_m = wc_te_m & (te["v2_s1_obs_monsoon"] >= 1) & m_has_te
        mtr_i = np.where(mon_wc_tr_m)[0]
        mte_i = np.where(mon_wc_te_m)[0]

        s2_mon_te_vals = te["v2_s2_clear_monsoon"][mte_i]
        s2_le1_te_vals = te["v2_s2_clear_monsoon_le1s2"][mte_i]
        nat_starved_te = s2_mon_te_vals <= 1
        mtr_uni = tr["ssl_uniform_mask"][mtr_i] > 0
        mte_uni = te["ssl_uniform_mask"][mte_i] > 0
        rq1_monsoon: dict[str, Any] = {
            "protocol": "strict_jun1_oct15_2026_monsoon_window_natural_and_controlled_scene_cap_dual_endpoint_gunw_isolated",
            "cohort_eligibility_rule": "v2_s2_clear_full >= 2 & v2_s1_obs_full >= 2 & v2_s1_obs_monsoon >= 1 & monsoon_nisar_gcov_passes >= 1 & worldcover_in_train_supported_classes_ge100px",
            "class_support_filter": wc_class_support_filter,
            "s2_count_scope": "within_retained_max8_annual_cloud_prefiltered_tessera_input_stack_not_exhaustive_s2_archive",
            "le1s2_condition_definition": "first_accepted_monsoon_s2_scene_retained_with_real_cloud_mask_yielding_0_or_1_clear_obs",
            "classes": wc_classes,
            "n_train": int(len(mtr_i)),
            "n_test": int(len(mte_i)),
            "n_test_clusters": int(len(np.unique(te["cluster_idx"][mte_i]))) if len(mte_i) > 0 else 0,
            "sampling_composition": {
                "n_train_uniform": int(mtr_uni.sum()),
                "n_train_supplemental": int((~mtr_uni).sum()),
                "n_test_uniform": int(mte_uni.sum()),
                "n_test_supplemental": int((~mte_uni).sum()),
            },
            "observed_monsoon_s2_distribution_test": {
                "n_0_clear_s2_px": int((s2_mon_te_vals == 0).sum()),
                "n_1_clear_s2_px": int((s2_mon_te_vals == 1).sum()),
                "n_le1_clear_s2_px": int(nat_starved_te.sum()),
                "n_ge2_clear_s2_px": int((~nat_starved_te).sum()),
            },
            "le1s2_scene_cap_distribution_test": {
                "n_0_clear_s2_obs_px": int((s2_le1_te_vals == 0).sum()),
                "n_1_clear_px": int((s2_le1_te_vals == 1).sum()),
            },
            "monsoon_nisar_present_fraction_train": round(float(np.mean(m_has_tr[wc_tr_m])), 4) if int(wc_tr_m.sum()) > 0 else 0.0,
            "monsoon_nisar_present_fraction_test": round(float(np.mean(m_has_te[wc_te_m])), 4) if int(wc_te_m.sum()) > 0 else 0.0,
            "models": {},
            "uniform_pool_only_sensitivity": {
                "n_train": int(mtr_uni.sum()),
                "n_test": int(mte_uni.sum()),
                "models": {},
            },
            "natural_cloud_starved_le1_s2_subset": {},
            "gap_recovery_pct_vs_full2026": {},
            "paired_cluster_inference": {},
        }
        m_preds: dict[str, np.ndarray] = {}
        for mname in reps_monsoon_tr:
            res_m, yp, _ = _fit_predict_multiclass(
                reps_monsoon_tr[mname][mtr_i], tr["worldcover"][mtr_i],
                reps_monsoon_te[mname][mte_i], te["worldcover"][mte_i], fixed_labels=wc_classes,
            )
            rq1_monsoon["models"][mname] = res_m
            res_mu, _, _ = _fit_predict_multiclass(
                reps_monsoon_tr[mname][mtr_i[mtr_uni]], tr["worldcover"][mtr_i[mtr_uni]],
                reps_monsoon_te[mname][mte_i[mte_uni]], te["worldcover"][mte_i[mte_uni]], fixed_labels=wc_classes,
            )
            rq1_monsoon["uniform_pool_only_sensitivity"]["models"][mname] = res_mu
            if yp is not None:
                m_preds[mname] = yp
                if int(nat_starved_te.sum()) >= 50:
                    yt_ns = te["worldcover"][mte_i][nat_starved_te]
                    yp_ns = yp[nat_starved_te]
                    rq1_monsoon["natural_cloud_starved_le1_s2_subset"][mname] = {
                        "n_test": int(nat_starved_te.sum()),
                        "accuracy": round(float(accuracy_score(yt_ns, yp_ns)), 4),
                        "macro_f1": round(float(f1_score(yt_ns, yp_ns, labels=wc_classes, average="macro", zero_division=0)), 4),
                    }

        f1_ref = rq1_monsoon["models"].get("TESSERA_v2_L_full2026_reference", {}).get("macro_f1")
        if f1_ref is not None:
            for reg_tag, b_k in (("s1only", "TESSERA_v2_L_monsoon_s1only"), ("le1s2", "TESSERA_v2_L_monsoon_le1s2"), ("natural", "TESSERA_v2_L_monsoon_natural")):
                f1_b = rq1_monsoon["models"].get(b_k, {}).get("macro_f1")
                if f1_b is not None and (float(f1_ref) - float(f1_b)) > 1e-6:
                    for suf in ("plus_NISAR_Stats", "plus_NISAR_Sidecar"):
                        f1_c = rq1_monsoon["models"].get(f"{b_k}_{suf}", {}).get("macro_f1")
                        if f1_c is not None:
                            rq1_monsoon["gap_recovery_pct_vs_full2026"][f"{reg_tag}_{suf}"] = round(
                                100.0 * (float(f1_c) - float(f1_b)) / (float(f1_ref) - float(f1_b)), 1
                            )

        for cname, base_k, cand_k, _legacy_primary_flag in (
            ("monsoon_s1only_plus_sidecar_vs_s1only", "TESSERA_v2_L_monsoon_s1only", "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Sidecar", True),
            ("monsoon_s1only_plus_stats_vs_s1only", "TESSERA_v2_L_monsoon_s1only", "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Stats", False),
            ("monsoon_s1only_sidecar_vs_stats", "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Stats", "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Sidecar", False),
            ("monsoon_le1s2_plus_sidecar_vs_le1s2", "TESSERA_v2_L_monsoon_le1s2", "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Sidecar", True),
            ("monsoon_le1s2_plus_stats_vs_le1s2", "TESSERA_v2_L_monsoon_le1s2", "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Stats", False),
            ("monsoon_natural_plus_sidecar_vs_natural", "TESSERA_v2_L_monsoon_natural", "TESSERA_v2_L_monsoon_natural_plus_NISAR_Sidecar", False),
            ("monsoon_natural_plus_stats_vs_natural", "TESSERA_v2_L_monsoon_natural", "TESSERA_v2_L_monsoon_natural_plus_NISAR_Stats", False),
        ):
            if base_k in m_preds and cand_k in m_preds:
                tier_m, fam_m = _plan_tier("RQ1_monsoon", cname)
                rec = paired_spatial_cluster_inference(
                    te["cluster_idx"][mte_i], te["worldcover"][mte_i], m_preds[base_k], m_preds[cand_k], _f1_wc,
                    inference_tier=tier_m,
                )
                rq1_monsoon["paired_cluster_inference"][cname] = rec
                _file_rec(rec, "RQ1_monsoon", cname, fam_m)

        _keep_afn_m = {
            "TESSERA_v2_L_monsoon_s1only",
            "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Sidecar",
            "TESSERA_v2_L_monsoon_le1s2",
            "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Sidecar",
        }
        for _mk in list(reps_monsoon_tr):
            if _mk not in _keep_afn_m:
                reps_monsoon_tr.pop(_mk, None)
                reps_monsoon_te.pop(_mk, None)
        _trim_mem()

        reps_full_tr = {
            "TESSERA_v2_2B_S": tr["emb_v2_2B_S_full2026"],
            "TESSERA_v2_2B_L": tr["emb_v2_2B_L_full2026"],
            "NISAR_Stats_12D": tr["nisar_stats_12d"],
            "NISAR_Sidecar_32D": e_nisar_tr,
            "TESSERA_v2_S_plus_NISAR_Stats_12D": np.concatenate([tr["emb_v2_2B_S_full2026"], tr["nisar_stats_12d"]], axis=-1),
            "TESSERA_v2_S_plus_NISAR_Sidecar_32D": np.concatenate([tr["emb_v2_2B_S_full2026"], e_nisar_tr], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Stats_12D": np.concatenate([tr["emb_v2_2B_L_full2026"], tr["nisar_stats_12d"]], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Sidecar_noGUNW": np.concatenate([tr["emb_v2_2B_L_full2026"], e_nisar_nogunw_tr], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Sidecar_32D": np.concatenate([tr["emb_v2_2B_L_full2026"], e_nisar_tr], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Sidecar_32D_int8": np.concatenate([tr["emb_v2_2B_L_full2026"], e_nisar_i8_tr], axis=-1),
        }
        reps_full_te = {
            "TESSERA_v2_2B_S": te["emb_v2_2B_S_full2026"],
            "TESSERA_v2_2B_L": te["emb_v2_2B_L_full2026"],
            "NISAR_Stats_12D": te["nisar_stats_12d"],
            "NISAR_Sidecar_32D": e_nisar_te,
            "TESSERA_v2_S_plus_NISAR_Stats_12D": np.concatenate([te["emb_v2_2B_S_full2026"], te["nisar_stats_12d"]], axis=-1),
            "TESSERA_v2_S_plus_NISAR_Sidecar_32D": np.concatenate([te["emb_v2_2B_S_full2026"], e_nisar_te], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Stats_12D": np.concatenate([te["emb_v2_2B_L_full2026"], te["nisar_stats_12d"]], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Sidecar_noGUNW": np.concatenate([te["emb_v2_2B_L_full2026"], e_nisar_nogunw_te], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Sidecar_32D": np.concatenate([te["emb_v2_2B_L_full2026"], e_nisar_te], axis=-1),
            "TESSERA_v2_L_plus_NISAR_Sidecar_32D_int8": np.concatenate([te["emb_v2_2B_L_full2026"], e_nisar_i8_te], axis=-1),
        }
        del e_nisar_nogunw_tr, e_nisar_nogunw_te, e_nisar_i8_tr, e_nisar_i8_te
        _trim_mem()

        # Full-year 2026 WorldCover enrichment check (no undefined non-inferiority margin claimed!)
        wtr_uni = tr["ssl_uniform_mask"][wtr_i] > 0
        wte_uni = te["ssl_uniform_mask"][wte_i] > 0
        rq1_full_wc: dict[str, Any] = {
            "protocol": "full_year_2026_worldcover_enrichment_check",
            "cohort_eligibility_rule": "v2_s2_clear_full >= 2 & v2_s1_obs_full >= 2 & worldcover > 0 & worldcover_in_train_supported_classes_ge100px",
            "class_support_filter": wc_class_support_filter,
            "classes": wc_classes,
            "n_train": int(len(wtr_i)),
            "n_test": int(len(wte_i)),
            "n_test_clusters": int(len(np.unique(te["cluster_idx"][wte_i]))),
            "sampling_composition": {
                "n_train_uniform": int(wtr_uni.sum()),
                "n_train_supplemental": int((~wtr_uni).sum()),
                "n_test_uniform": int(wte_uni.sum()),
                "n_test_supplemental": int((~wte_uni).sum()),
            },
            "models": {},
            "uniform_pool_only_sensitivity": {
                "n_train": int(wtr_uni.sum()),
                "n_test": int(wte_uni.sum()),
                "models": {},
            },
            "paired_cluster_inference": {},
        }
        fw_preds: dict[str, np.ndarray] = {}
        for mname in reps_full_tr:
            res_f, yp, _ = _fit_predict_multiclass(
                reps_full_tr[mname][wtr_i], tr["worldcover"][wtr_i],
                reps_full_te[mname][wte_i], te["worldcover"][wte_i], fixed_labels=wc_classes,
            )
            rq1_full_wc["models"][mname] = res_f
            if mname in (
                "TESSERA_v2_2B_S",
                "TESSERA_v2_2B_L",
                "NISAR_Stats_12D",
                "NISAR_Sidecar_32D",
                "TESSERA_v2_L_plus_NISAR_Stats_12D",
                "TESSERA_v2_L_plus_NISAR_Sidecar_32D",
            ):
                res_fu, _, _ = _fit_predict_multiclass(
                    reps_full_tr[mname][wtr_i[wtr_uni]], tr["worldcover"][wtr_i[wtr_uni]],
                    reps_full_te[mname][wte_i[wte_uni]], te["worldcover"][wte_i[wte_uni]], fixed_labels=wc_classes,
                )
                rq1_full_wc["uniform_pool_only_sensitivity"]["models"][mname] = res_fu
            if yp is not None:
                fw_preds[mname] = yp
        for cname, base_k, cand_k in (
            ("full2026_L_plus_sidecar_vs_L", "TESSERA_v2_2B_L", "TESSERA_v2_L_plus_NISAR_Sidecar_32D"),
            ("full2026_L_plus_stats_vs_L", "TESSERA_v2_2B_L", "TESSERA_v2_L_plus_NISAR_Stats_12D"),
            ("full2026_sidecar_vs_stats", "TESSERA_v2_L_plus_NISAR_Stats_12D", "TESSERA_v2_L_plus_NISAR_Sidecar_32D"),
            ("full2026_S_plus_sidecar_vs_S_plus_stats", "TESSERA_v2_S_plus_NISAR_Stats_12D", "TESSERA_v2_S_plus_NISAR_Sidecar_32D"),
        ):
            if base_k in fw_preds and cand_k in fw_preds:
                tier_f, fam_f = _plan_tier("RQ1_full2026_worldcover", cname)
                rec = paired_spatial_cluster_inference(
                    te["cluster_idx"][wte_i], te["worldcover"][wte_i], fw_preds[base_k], fw_preds[cand_k], _f1_wc,
                    inference_tier=tier_f,
                )
                rq1_full_wc["paired_cluster_inference"][cname] = rec
                _file_rec(rec, "RQ1_full2026_worldcover", cname, fam_f)

        # AgriFieldNet smallholder field-surveyed crop transfer (strictly on tiles with AgriFieldNet crop masks)
        afn_tr_m = tr_ok & (tr["afn_crop"] > 0)
        afn_te_m = te_ok & (te["afn_crop"] > 0)
        afn_cls = sorted([int(c) for c in np.unique(tr["afn_crop"][afn_tr_m]) if int((tr["afn_crop"][afn_tr_m] == c).sum()) >= 25])
        rq1_afn: dict[str, Any] = {"status": "insufficient_samples", "classes": afn_cls}
        if len(afn_cls) >= 2 and int((afn_te_m & np.isin(te["afn_crop"], afn_cls)).sum()) >= 20:
            atr = np.where(afn_tr_m & np.isin(tr["afn_crop"], afn_cls))[0]
            ate = np.where(afn_te_m & np.isin(te["afn_crop"], afn_cls))[0]
            rq1_afn = {
                "status": "ok",
                "classes": afn_cls,
                "n_train": int(len(atr)),
                "n_test": int(len(ate)),
                "n_test_clusters": int(len(np.unique(te["cluster_idx"][ate]))),
                "full2026_models": {
                    m: _fit_predict_multiclass(reps_full_tr[m][atr], tr["afn_crop"][atr], reps_full_te[m][ate], te["afn_crop"][ate], afn_cls)[0]
                    for m in reps_full_tr
                },
                "monsoon_models": {
                    m: _fit_predict_multiclass(reps_monsoon_tr[m][atr], tr["afn_crop"][atr], reps_monsoon_te[m][ate], te["afn_crop"][ate], afn_cls)[0]
                    for m in ("TESSERA_v2_L_monsoon_s1only", "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Sidecar", "TESSERA_v2_L_monsoon_le1s2", "TESSERA_v2_L_monsoon_le1s2_plus_NISAR_Sidecar")
                },
            }
        del reps_monsoon_tr, reps_monsoon_te
        _trim_mem()

        # ======================================================================
        # RQ2: Direct Spaceborne Waveform LiDAR Forest Biomass & Structure (NASA GEDI L4A V3)
        # ======================================================================
        g_tr_m = tr_ok & np.isfinite(tr["gedi_agbd"]) & np.isfinite(tr["gedi_rh100"])
        g_te_m = te_ok & np.isfinite(te["gedi_agbd"]) & np.isfinite(te["gedi_rh100"])
        gtr_i, gte_i = np.where(g_tr_m)[0], np.where(g_te_m)[0]

        def _rho_fn(yt: np.ndarray, yp: np.ndarray) -> float:
            if len(yt) < 5 or float(np.std(yt)) < 1e-8 or float(np.std(yp)) < 1e-8:
                return float("nan")
            r = float(spearmanr(yt, yp).statistic)
            return r if math.isfinite(r) else float("nan")

        def _rmse_fn(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(math.sqrt(float(np.mean((yt - yp) ** 2)))) if len(yt) >= 3 else float("nan")

        def _eval_gedi_target(tkey: str, primary_tag: str) -> dict[str, Any]:
            res_t: dict[str, Any] = {
                "target": tkey,
                "observation_unit": "10m_grid_cell_median_of_25m_gedi_footprints_rh100_elev_highestreturn_minus_elev_lowestmode",
                "n_train_pixel_medians": int(len(gtr_i)),
                "n_test_pixel_medians": int(len(gte_i)),
                "n_test_clusters": int(len(np.unique(te["cluster_idx"][gte_i]))) if len(gte_i) > 0 else 0,
                "models": {},
                "low_biomass_lt_100_mgha_models": {},
                "high_biomass_ge_100_mgha_models": {},
                "paired_cluster_inference_rho": {},
                "paired_cluster_inference_rmse": {},
                "paired_cluster_inference_high_biomass_ge_100_rmse": {},
            }
            if len(gtr_i) < 30 or len(gte_i) < 20:
                res_t["status"] = "insufficient_gedi_pixels"
                return res_t
            res_t["status"] = "ok"
            ytr_v = tr[tkey][gtr_i]
            yte_v = te[tkey][gte_i]
            hi_mask = te["gedi_agbd"][gte_i] >= 100.0
            lo_mask = ~hi_mask
            hi_clusters = te["cluster_idx"][gte_i][hi_mask]
            uniq_hi_c = np.unique(hi_clusters)
            elig_hi_c = [int(c) for c in uniq_hi_c if int((hi_clusters == c).sum()) >= 3]
            res_t["n_test_low_biomass_lt_100_mgha"] = int(lo_mask.sum())
            res_t["n_test_high_biomass_ge_100_mgha"] = int(hi_mask.sum())
            res_t["n_test_clusters_with_any_high_biomass_ge_100"] = int(len(uniq_hi_c))
            res_t["n_eligible_high_biomass_rmse_clusters"] = int(len(elig_hi_c))
            res_t["n_test_high_biomass_ge_100_in_eligible_rmse_clusters"] = int(
                sum(int((hi_clusters == c).sum()) for c in elig_hi_c)
            )
            preds_g: dict[str, np.ndarray] = {}
            for mname in reps_full_tr:
                rm, yp = _fit_predict_ridge(reps_full_tr[mname][gtr_i], ytr_v, reps_full_te[mname][gte_i], yte_v, alpha=120.0)
                res_t["models"][mname] = rm
                if yp is not None:
                    preds_g[mname] = yp
                    if int(lo_mask.sum()) >= 15:
                        yl, pl = yte_v[lo_mask], yp[lo_mask]
                        rh_l = float(spearmanr(yl, pl).statistic)
                        res_t["low_biomass_lt_100_mgha_models"][mname] = {
                            "n_test": int(lo_mask.sum()),
                            "r2": round(float(r2_score(yl, pl)), 4),
                            "rmse": round(float(math.sqrt(float(np.mean((yl - pl) ** 2)))), 4),
                            "spearman_rho": round(rh_l, 4) if math.isfinite(rh_l) else None,
                        }
                    if int(hi_mask.sum()) >= 15:
                        yh, ph = yte_v[hi_mask], yp[hi_mask]
                        rh_h = float(spearmanr(yh, ph).statistic)
                        res_t["high_biomass_ge_100_mgha_models"][mname] = {
                            "n_test": int(hi_mask.sum()),
                            "r2": round(float(r2_score(yh, ph)), 4),
                            "rmse": round(float(math.sqrt(float(np.mean((yh - ph) ** 2)))), 4),
                            "spearman_rho": round(rh_h, 4) if math.isfinite(rh_h) else None,
                        }
            for cname, base_k, cand_k, _legacy_prim_flag in (
                (f"{primary_tag}_L_plus_sidecar_vs_L", "TESSERA_v2_2B_L", "TESSERA_v2_L_plus_NISAR_Sidecar_32D", True),
                (f"{primary_tag}_L_plus_stats_vs_L", "TESSERA_v2_2B_L", "TESSERA_v2_L_plus_NISAR_Stats_12D", False),
                (f"{primary_tag}_sidecar_vs_stats", "TESSERA_v2_L_plus_NISAR_Stats_12D", "TESSERA_v2_L_plus_NISAR_Sidecar_32D", False),
                (f"{primary_tag}_sidecar_with_gunw_vs_nogunw", "TESSERA_v2_L_plus_NISAR_Sidecar_noGUNW", "TESSERA_v2_L_plus_NISAR_Sidecar_32D", False),
            ):
                if base_k in preds_g and cand_k in preds_g:
                    g_scope = f"RQ2_{primary_tag}"
                    tier_g, fam_g = _plan_tier(g_scope, cname)
                    rec_r = paired_spatial_cluster_inference(
                        te["cluster_idx"][gte_i], yte_v, preds_g[base_k], preds_g[cand_k], _rho_fn,
                        higher_is_better=True,
                        inference_tier=tier_g,
                    )
                    rec_e = paired_spatial_cluster_inference(
                        te["cluster_idx"][gte_i], yte_v, preds_g[base_k], preds_g[cand_k], _rmse_fn,
                        higher_is_better=False,
                        inference_tier="secondary_exploratory",
                    )
                    res_t["paired_cluster_inference_rho"][cname] = rec_r
                    res_t["paired_cluster_inference_rmse"][cname] = rec_e
                    _file_rec(rec_r, g_scope, cname, fam_g)
                    _file_rec(rec_e, f"{g_scope}_rmse", cname, None)
                    if int(hi_mask.sum()) >= 15:
                        rec_hi = paired_spatial_cluster_inference(
                            te["cluster_idx"][gte_i][hi_mask], yte_v[hi_mask], preds_g[base_k][hi_mask], preds_g[cand_k][hi_mask],
                            _rmse_fn, higher_is_better=False, inference_tier="post_hoc_descriptive",
                        )
                        res_t["paired_cluster_inference_high_biomass_ge_100_rmse"][cname] = rec_hi
                        post_hoc_inference.append(rec_hi)
            return res_t

        rq2_gedi = {
            "agbd_mgha": _eval_gedi_target("gedi_agbd", "gedi_agbd"),
            "rh100_m": _eval_gedi_target("gedi_rh100", "gedi_rh100"),
        }

        # ======================================================================
        # RQ3: Global NOAA USCRN 2026 Exact-Overpass-Date In-Situ Soil Moisture (LOSO CV!)
        # ======================================================================
        rq3_uscrn: dict[str, Any] = self._evaluate_uscrn_2026_loso(encoder, uscrn_stations, _plan_tier, _file_rec)

        # ======================================================================
        # RQ4: Corrected JRC GSW v1.5 (1984-2024) Historical Surface-Water Occurrence Regimes
        # ======================================================================
        j_tr_m = tr_ok & (tr["jrc_occ"] <= 100)
        j_te_m = te_ok & (te["jrc_occ"] <= 100)
        j_tr_y = np.where(tr["jrc_occ"] >= 50, 2, np.where(tr["jrc_occ"] >= 2, 1, 0)).astype(np.int32)
        j_te_y = np.where(te["jrc_occ"] >= 50, 2, np.where(te["jrc_occ"] >= 2, 1, 0)).astype(np.int32)
        jtr_i = np.where(j_tr_m)[0]
        jte_i = np.where(j_te_m)[0]
        j_cls = [0, 1, 2]

        def _f1_jrc(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(f1_score(yt, yp, labels=j_cls, average="macro", zero_division=0))

        jtr_uni = tr["ssl_uniform_mask"][jtr_i] > 0
        jte_uni = te["ssl_uniform_mask"][jte_i] > 0
        rq4_jrc: dict[str, Any] = {
            "protocol": "jrc_gsw_v1_5_1984_2024_historical_surface_water_occurrence_bins_lt2_2to49_ge50_pct",
            "jrc_gsw_version": "v1_5_2024_1984_2024",
            "class_definitions": {
                "0": "historical_occurrence_lt_2pct",
                "1": "historical_occurrence_2_to_49pct",
                "2": "historical_occurrence_ge_50pct",
            },
            "n_train": int(len(jtr_i)),
            "n_test": int(len(jte_i)),
            "n_test_clusters": int(len(np.unique(te["cluster_idx"][jte_i]))),
            "sampling_composition": {
                "n_train_uniform": int(jtr_uni.sum()),
                "n_train_supplemental": int((~jtr_uni).sum()),
                "n_test_uniform": int(jte_uni.sum()),
                "n_test_supplemental": int((~jte_uni).sum()),
            },
            "models": {},
            "uniform_pool_only_sensitivity": {
                "n_train": int(jtr_uni.sum()),
                "n_test": int(jte_uni.sum()),
                "models": {},
            },
            "paired_cluster_inference": {},
            "threshold_perturbation_sensitivity": {},
        }
        jp_map: dict[str, np.ndarray] = {}
        for mname in reps_full_tr:
            rm, yp, _ = _fit_predict_multiclass(reps_full_tr[mname][jtr_i], j_tr_y[jtr_i], reps_full_te[mname][jte_i], j_te_y[jte_i], j_cls)
            rq4_jrc["models"][mname] = rm
            if mname in (
                "TESSERA_v2_2B_S",
                "TESSERA_v2_2B_L",
                "NISAR_Stats_12D",
                "NISAR_Sidecar_32D",
                "TESSERA_v2_L_plus_NISAR_Stats_12D",
                "TESSERA_v2_L_plus_NISAR_Sidecar_32D",
            ):
                rm_u, _, _ = _fit_predict_multiclass(
                    reps_full_tr[mname][jtr_i[jtr_uni]], j_tr_y[jtr_i[jtr_uni]],
                    reps_full_te[mname][jte_i[jte_uni]], j_te_y[jte_i[jte_uni]], j_cls,
                )
                rq4_jrc["uniform_pool_only_sensitivity"]["models"][mname] = rm_u
            if yp is not None:
                jp_map[mname] = yp
        for cname, b_k, c_k in (
            ("full2026_L_plus_sidecar_vs_L", "TESSERA_v2_2B_L", "TESSERA_v2_L_plus_NISAR_Sidecar_32D"),
            ("full2026_L_plus_stats_vs_L", "TESSERA_v2_2B_L", "TESSERA_v2_L_plus_NISAR_Stats_12D"),
            ("full2026_L_plus_sidecar_vs_L_plus_stats", "TESSERA_v2_L_plus_NISAR_Stats_12D", "TESSERA_v2_L_plus_NISAR_Sidecar_32D"),
            ("full2026_S_plus_sidecar_vs_S_plus_stats", "TESSERA_v2_S_plus_NISAR_Stats_12D", "TESSERA_v2_S_plus_NISAR_Sidecar_32D"),
            ("full2026_sidecar_standalone_vs_L", "TESSERA_v2_2B_L", "NISAR_Sidecar_32D"),
        ):
            if b_k in jp_map and c_k in jp_map:
                tier_j, fam_j = _plan_tier("RQ4_jrc", cname)
                rec_j = paired_spatial_cluster_inference(
                    te["cluster_idx"][jte_i], j_te_y[jte_i], jp_map[b_k], jp_map[c_k], _f1_jrc,
                    inference_tier=tier_j,
                )
                rq4_jrc["paired_cluster_inference"][cname] = rec_j
                _file_rec(rec_j, "RQ4_jrc", cname, fam_j)

        # Threshold-perturbation sensitivity check on identical cohort (testing robustness across bin boundaries!)
        for s_tag, lo_t, hi_t in (("lt1_1to49_ge50", 1, 50), ("lt5_5to59_ge60", 5, 60)):
            ytr_s = np.where(tr["jrc_occ"][jtr_i] >= hi_t, 2, np.where(tr["jrc_occ"][jtr_i] >= lo_t, 1, 0)).astype(np.int32)
            yte_s = np.where(te["jrc_occ"][jte_i] >= hi_t, 2, np.where(te["jrc_occ"][jte_i] >= lo_t, 1, 0)).astype(np.int32)
            rq4_jrc["threshold_perturbation_sensitivity"][s_tag] = {
                "thresholds_pct": [int(lo_t), int(hi_t)],
                "models": {
                    mk: _fit_predict_multiclass(reps_full_tr[mk][jtr_i], ytr_s, reps_full_te[mk][jte_i], yte_s, j_cls)[0]
                    for mk in ("TESSERA_v2_2B_L", "TESSERA_v2_L_plus_NISAR_Stats_12D", "TESSERA_v2_L_plus_NISAR_Sidecar_32D")
                },
            }

        # Free non-diagnostic full-year matrices before allocating tile-centred copies (~1.35 GiB saved)
        _keep_site_full = {"TESSERA_v2_L_plus_NISAR_Stats_12D", "TESSERA_v2_L_plus_NISAR_Sidecar_32D"}
        for _mk in list(reps_full_tr):
            if _mk not in _keep_site_full:
                reps_full_tr.pop(_mk, None)
                reps_full_te.pop(_mk, None)
        tr.pop("emb_v2_2B_S_full2026", None)
        te.pop("emb_v2_2B_S_full2026", None)
        _trim_mem()

        # ======================================================================
        # Declared secondary diagnostic: site-identity shortcut via per-tile centring of NISAR features
        # ======================================================================
        site_diag: dict[str, Any] = {
            "protocol": "subtract_per_tile_mean_nisar_feature_vector_before_concatenation_reference_pixels_label_blind_uniform_pool_only",
            "interpretation": "a gain from centring supports a site-identity shortcut; centring also removes real between-tile signal, so this is a diagnostic only",
            "regimes": {},
        }
        st_full_tc_tr = tile_centre_features(tr["nisar_stats_12d"], tr["cluster_idx"], tr["ssl_uniform_mask"])
        st_full_tc_te = tile_centre_features(te["nisar_stats_12d"], te["cluster_idx"], te["ssl_uniform_mask"])
        sc_full_tc_tr = tile_centre_features(e_nisar_tr, tr["cluster_idx"], tr["ssl_uniform_mask"])
        sc_full_tc_te = tile_centre_features(e_nisar_te, te["cluster_idx"], te["ssl_uniform_mask"])
        st_mon_tc_tr = tile_centre_features(m_stats_tr, tr["cluster_idx"], tr["ssl_uniform_mask"])
        st_mon_tc_te = tile_centre_features(m_stats_te, te["cluster_idx"], te["ssl_uniform_mask"])
        sc_mon_tc_tr = tile_centre_features(m_emb_tr, tr["cluster_idx"], tr["ssl_uniform_mask"])
        sc_mon_tc_te = tile_centre_features(m_emb_te, te["cluster_idx"], te["ssl_uniform_mask"])
        l_full_tr, l_full_te = tr["emb_v2_2B_L_full2026"], te["emb_v2_2B_L_full2026"]
        l_mon_tr, l_mon_te = tr["emb_v2_2B_L_monsoon_s1only"], te["emb_v2_2B_L_monsoon_s1only"]
        tc_full = {
            "stats": (np.concatenate([l_full_tr, st_full_tc_tr], axis=-1), np.concatenate([l_full_te, st_full_tc_te], axis=-1)),
            "sidecar": (np.concatenate([l_full_tr, sc_full_tc_tr], axis=-1), np.concatenate([l_full_te, sc_full_tc_te], axis=-1)),
        }
        tc_mon = {
            "stats": (np.concatenate([l_mon_tr, st_mon_tc_tr], axis=-1), np.concatenate([l_mon_te, st_mon_tc_te], axis=-1)),
            "sidecar": (np.concatenate([l_mon_tr, sc_mon_tc_tr], axis=-1), np.concatenate([l_mon_te, sc_mon_tc_te], axis=-1)),
        }

        def _site_cls_regime(
            regime: str, tc_sets: dict[str, tuple[np.ndarray, np.ndarray]], tri: np.ndarray, tei: np.ndarray,
            ytr: np.ndarray, yte: np.ndarray, cls: list[int], metric: Callable[[np.ndarray, np.ndarray], float],
            base_preds: dict[str, np.ndarray], base_keys: dict[str, str], base_models: dict[str, Any],
        ) -> None:
            reg: dict[str, Any] = {"uncentred_models": {}, "models": {}, "paired_cluster_inference": {}}
            for kind in ("stats", "sidecar"):
                bk = base_keys[kind]
                if bk in base_models:
                    reg["uncentred_models"][f"L_plus_{kind}"] = base_models[bk]
                res_tc, yp_tc, _ = _fit_predict_multiclass(tc_sets[kind][0][tri], ytr[tri], tc_sets[kind][1][tei], yte[tei], cls)
                reg["models"][f"L_plus_{kind}_tilecentred"] = res_tc
                if yp_tc is not None and bk in base_preds:
                    cname = f"L_plus_{kind}_tilecentred_vs_L_plus_{kind}"
                    scope = f"SITE_ID_{regime}"
                    tier_s, fam_s = _plan_tier(scope, cname)
                    rec_s = paired_spatial_cluster_inference(
                        te["cluster_idx"][tei], yte[tei], base_preds[bk], yp_tc, metric, inference_tier=tier_s,
                    )
                    reg["paired_cluster_inference"][cname] = rec_s
                    _file_rec(rec_s, scope, cname, fam_s)
            site_diag["regimes"][regime] = reg

        _site_cls_regime(
            "full2026_worldcover", tc_full, wtr_i, wte_i, tr["worldcover"], te["worldcover"], wc_classes, _f1_wc, fw_preds,
            {"stats": "TESSERA_v2_L_plus_NISAR_Stats_12D", "sidecar": "TESSERA_v2_L_plus_NISAR_Sidecar_32D"},
            rq1_full_wc["models"],
        )
        _site_cls_regime(
            "monsoon_s1only", tc_mon, mtr_i, mte_i, tr["worldcover"], te["worldcover"], wc_classes, _f1_wc, m_preds,
            {"stats": "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Stats", "sidecar": "TESSERA_v2_L_monsoon_s1only_plus_NISAR_Sidecar"},
            rq1_monsoon["models"],
        )
        _site_cls_regime(
            "jrc", tc_full, jtr_i, jte_i, j_tr_y, j_te_y, j_cls, _f1_jrc, jp_map,
            {"stats": "TESSERA_v2_L_plus_NISAR_Stats_12D", "sidecar": "TESSERA_v2_L_plus_NISAR_Sidecar_32D"},
            rq4_jrc["models"],
        )

        def _abs_bias_fn(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(abs(float(np.mean(yp - yt)))) if len(yt) >= 3 else float("nan")

        if len(gtr_i) >= 30 and len(gte_i) >= 20:
            reg_g: dict[str, Any] = {
                "target": "gedi_agbd",
                "uncentred_models": {},
                "models": {},
                "paired_cluster_inference": {},
                "paired_cluster_inference_rmse": {},
                "paired_cluster_inference_abs_bias": {},
                "per_tile_sidecar_bias_rmse": [],
            }
            ytr_g, yte_g = tr["gedi_agbd"][gtr_i], te["gedi_agbd"][gte_i]
            for kind, base_name in (("stats", "TESSERA_v2_L_plus_NISAR_Stats_12D"), ("sidecar", "TESSERA_v2_L_plus_NISAR_Sidecar_32D")):
                _rb, yp_b = _fit_predict_ridge(reps_full_tr[base_name][gtr_i], ytr_g, reps_full_te[base_name][gte_i], yte_g, alpha=120.0)
                rm_tc, yp_tc = _fit_predict_ridge(tc_full[kind][0][gtr_i], ytr_g, tc_full[kind][1][gte_i], yte_g, alpha=120.0)
                reg_g["uncentred_models"][f"L_plus_{kind}"] = _rb
                reg_g["models"][f"L_plus_{kind}_tilecentred"] = rm_tc
                if yp_b is not None and yp_tc is not None:
                    cname = f"L_plus_{kind}_tilecentred_vs_L_plus_{kind}"
                    tier_s, fam_s = _plan_tier("SITE_ID_gedi_agbd", cname)
                    rec_s = paired_spatial_cluster_inference(
                        te["cluster_idx"][gte_i], yte_g, yp_b, yp_tc, _rho_fn, higher_is_better=True, inference_tier=tier_s,
                    )
                    reg_g["paired_cluster_inference"][cname] = rec_s
                    _file_rec(rec_s, "SITE_ID_gedi_agbd", cname, fam_s)

                    rec_rmse = paired_spatial_cluster_inference(
                        te["cluster_idx"][gte_i], yte_g, yp_b, yp_tc, _rmse_fn, higher_is_better=False, inference_tier="secondary_exploratory",
                    )
                    reg_g["paired_cluster_inference_rmse"][cname] = rec_rmse
                    _file_rec(rec_rmse, "SITE_ID_gedi_agbd_rmse", cname, None)

                    rec_bias = paired_spatial_cluster_inference(
                        te["cluster_idx"][gte_i], yte_g, yp_b, yp_tc, _abs_bias_fn, higher_is_better=False, inference_tier="secondary_exploratory",
                    )
                    reg_g["paired_cluster_inference_abs_bias"][cname] = rec_bias
                    _file_rec(rec_bias, "SITE_ID_gedi_agbd_abs_bias", cname, None)

                    if kind == "sidecar":
                        per_tile_rows: list[dict[str, Any]] = []
                        g_cids = te["cluster_idx"][gte_i]
                        for cid_t, sid_t, tname_t in test_tile_cids:
                            m_c = g_cids == cid_t
                            n_c = int(m_c.sum())
                            if n_c < 3:
                                continue
                            err_b = yp_b[m_c] - yte_g[m_c]
                            err_tc = yp_tc[m_c] - yte_g[m_c]
                            per_tile_rows.append(
                                {
                                    "site_id": sid_t,
                                    "tile_name": tname_t,
                                    "n_test": n_c,
                                    "uncentred_mean_bias_mgha": round(float(np.mean(err_b)), 2),
                                    "tilecentred_mean_bias_mgha": round(float(np.mean(err_tc)), 2),
                                    "uncentred_rmse_mgha": round(float(math.sqrt(float(np.mean(err_b ** 2)))), 2),
                                    "tilecentred_rmse_mgha": round(float(math.sqrt(float(np.mean(err_tc ** 2)))), 2),
                                }
                            )
                        per_tile_rows.sort(key=lambda r: (-int(r["n_test"]), str(r["site_id"])))
                        reg_g["per_tile_sidecar_bias_rmse"] = per_tile_rows
            site_diag["regimes"]["gedi_agbd"] = reg_g
        if rq1_afn.get("status") == "ok":
            site_diag["regimes"]["agrifieldnet_descriptive"] = {
                "note": "descriptive only; too few test clusters for inference",
                "n_test_clusters": rq1_afn.get("n_test_clusters"),
                "models": {
                    f"L_plus_{kind}_tilecentred": _fit_predict_multiclass(
                        tc_full[kind][0][atr], tr["afn_crop"][atr], tc_full[kind][1][ate], te["afn_crop"][ate], afn_cls
                    )[0]
                    for kind in ("stats", "sidecar")
                },
            }

        # Fail closed if the plan names a primary test that the evaluator did not produce.
        missing_plan_tests = sorted(set(plan_index) - plan_produced)
        if missing_plan_tests:
            raise RuntimeError(f"Analysis plan primary tests not produced by the evaluator: {missing_plan_tests}")

        # Apply Holm-Bonferroni correction separately within each primary family declared in the plan.
        holm_family_sizes: dict[str, int] = {}
        for fam_name in (plan.get("primary_families") or {}):
            fam_recs = [r for r in primary_holm_family if r.get("holm_family") == fam_name]
            apply_holm_bonferroni(fam_recs, alpha=float(plan.get("alpha", 0.05)))
            holm_family_sizes[fam_name] = len([r for r in fam_recs if r.get("power_status") == "PRIMARY_HOLM_ELIGIBLE"])

        return {
            "protocol": "contemporaneous_2026_tessera_v2_plus_real_nisar_l2_gcov_gunw_sidecar_zero_label_ssl",
            "encoder_trainable_parameters": encoder.trainable_parameter_count(),
            "int8_quantization_fidelity": int8_fidelity_summary,
            "reproducibility_protocol": {
                "india_train_sites": tile_order["train"],
                "india_test_sites": tile_order["test"],
                "uscrn_stations_evaluated": sorted(
                    str(_site_field(s, "station_slug"))
                    for s in uscrn_stations
                    if (self.uscrn_dir / f"{_site_field(s, 'station_slug')}.npz").is_file()
                ),
                "eval_inference_precision": "fp32",
                "eval_inference_device": "cpu",
                "eval_torch_threads": 1,
                "eval_blas_threads": 1,
                "eval_probe_dtype": "float64",
                "timing_fields_omitted": True,
            },
            "statistical_inference_policy": {
                "estimand": "equal_weight_cluster_mean_difference",
                "pre_registered_analysis_plan": False,
                "analysis_plan_relpath": str(ANALYSIS_PLAN_RELPATH),
                "analysis_plan_version": plan.get("version"),
                "analysis_plan_mode": plan.get("plan_mode"),
                "analysis_plan_sha256": plan_sha,
                "holm_family_sizes": holm_family_sizes,
                "min_confirmatory_blocks": MIN_CONFIRMATORY_BLOCKS,
                "primary_holm_family_size": holm_family_sizes.get("H1_nisar_added_value", 0),
                "primary_total_tests": len([r for r in primary_holm_family if r.get("power_status") == "PRIMARY_HOLM_ELIGIBLE"]),
                "secondary_exploratory_count": len(secondary_inference),
                "post_hoc_descriptive_count": len(post_hoc_inference),
                "unrounded_threshold_decisions": True,
            },
            "RQ1_monsoon_cloud_blackout_and_crops": {
                "monsoon_optical_scarcity": rq1_monsoon,
                "full2026_worldcover_enrichment_check": rq1_full_wc,
                "agrifieldnet_smallholder_crops": rq1_afn,
            },
            "RQ2_gedi_l4a_v3_lidar_biomass_and_structure": rq2_gedi,
            "RQ3_global_uscrn_2026_insitu_soil_moisture": rq3_uscrn,
            "RQ4_jrc_v1_5_surface_water_occurrence_regimes": {
                "jrc_historical_surface_water_occurrence_bins": rq4_jrc,
            },
            "SITE_IDENTITY_tile_centring_diagnostic": site_diag,
        }

    def _evaluate_uscrn_2026_loso(
        self,
        encoder: NisarSidecarEncoder,
        uscrn_stations: list[Any],
        plan_tier: Callable[[str, str], tuple[str, str | None]],
        file_rec: Callable[[dict[str, Any], str, str, str | None], None],
    ) -> dict[str, Any]:
        """Leave-One-Station-Out (LOSO) spatial CV on exact hourly-UTC 2026 NOAA USCRN 5 cm soil moisture."""
        ordered = sorted(uscrn_stations, key=lambda s: str(_site_field(s, "station_slug")))
        rows_gcov, rows_gcov_anom, rows_s1, rows_s1_anom = [], [], [], []
        rows_tess_s, rows_tess_l, rows_sidecar, rows_stats = [], [], [], []
        rows_sm5, rows_sm10, rows_sme2, rows_rqf, rows_sid = [], [], [], [], []
        station_names: list[str] = []

        for st in ordered:
            slug = str(_site_field(st, "station_slug"))
            p = self.uscrn_dir / f"{slug}.npz"
            if not p.is_file():
                continue
            with np.load(p) as z:
                ov_f = z["overpass_gcov_feats"].astype(np.float32)             # (K, 9)
                ov_s1 = z["overpass_s1_feats"].astype(np.float32)              # (K, 8): [vv_db, vh_db, rvi_c, diff, sin, cos, asc, delta_days]
                ov_u = z["overpass_uscrn"].astype(np.float32)                  # (K, 3) [sm5, sm10, sm20]
                ov_sm = z["overpass_sme2"].astype(np.float32)                  # (K, 2) [sm_200m, rqf]
                unlab_g_mean = z["unlabeled_station_gcov_mean"].astype(np.float32)  # (9,)
                unlab_s1_mean = z["unlabeled_station_s1_mean"].astype(np.float32)   # (7,)
                st_seq = z["gcov_seq"].astype(np.float32)
                st_meta = z["gcov_meta"].astype(np.float32)
                st_gunw = z["gunw_feat"].astype(np.float32)
                st_stats = z["nisar_stats_12d"].astype(np.float32)
                st_emb_s = z["emb_v2_2B_S_full2026"].astype(np.float32)
                st_emb_l = z["emb_v2_2B_L_full2026"].astype(np.float32)
            if st_seq.ndim == 2:
                st_seq = st_seq[None, :, :]
            if st_meta.ndim == 2:
                st_meta = st_meta[None, :, :]
            if st_gunw.ndim == 1:
                st_gunw = st_gunw[None, :]
            if st_stats.ndim == 1:
                st_stats = st_stats[None, :]
            if st_emb_s.ndim == 1:
                st_emb_s = st_emb_s[None, :]
            if st_emb_l.ndim == 1:
                st_emb_l = st_emb_l[None, :]

            sm5 = ov_u[:, 0]
            ok5 = np.isfinite(sm5)
            if int(ok5.sum()) < 4:
                continue
            ov_f = ov_f[ok5]
            ov_s1 = ov_s1[ok5]
            sm5 = sm5[ok5]
            sm10 = ov_u[ok5, 1]
            sme2 = ov_sm[ok5, 0]
            rqf = np.nan_to_num(ov_sm[ok5, 1], nan=-1.0).astype(np.int32)

            st_sc = self.encode_sidecar_cpu_deterministic(encoder, st_seq, st_meta, st_gunw)  # (1, 32)
            k = len(sm5)
            station_names.append(slug)
            cur_id = len(station_names) - 1
            rows_gcov.append(ov_f)
            rows_gcov_anom.append(ov_f - unlab_g_mean[None, :])
            rows_s1.append(ov_s1)
            rows_s1_anom.append(ov_s1[:, :7] - unlab_s1_mean[None, :])
            rows_tess_s.append(np.repeat(st_emb_s, k, axis=0))
            rows_tess_l.append(np.repeat(st_emb_l, k, axis=0))
            rows_sidecar.append(np.repeat(st_sc, k, axis=0))
            rows_stats.append(np.repeat(st_stats, k, axis=0))
            rows_sm5.append(sm5)
            rows_sm10.append(sm10)
            rows_sme2.append(sme2)
            rows_rqf.append(rqf)
            rows_sid.append(np.full(k, cur_id, dtype=np.int32))

        n_st = len(station_names)
        if n_st < 4:
            return {"status": "insufficient_uscrn_stations", "n_stations": n_st}

        X_gcov = np.concatenate(rows_gcov, axis=0)
        X_gcov_anom = np.concatenate(rows_gcov_anom, axis=0)
        X_s1_raw = np.concatenate(rows_s1, axis=0)
        X_s1_anom = np.concatenate(rows_s1_anom, axis=0)
        X_tess_s = np.concatenate(rows_tess_s, axis=0)
        X_tess_l = np.concatenate(rows_tess_l, axis=0)
        X_sc = np.concatenate(rows_sidecar, axis=0)
        X_st = np.concatenate(rows_stats, axis=0)
        y5 = np.concatenate(rows_sm5, axis=0).astype(np.float64)
        y10 = np.concatenate(rows_sm10, axis=0).astype(np.float64)
        sme2_all = np.concatenate(rows_sme2, axis=0).astype(np.float64)
        rqf_all = np.concatenate(rows_rqf, axis=0)
        sids = np.concatenate(rows_sid, axis=0)

        feature_sets = {
            "Static_TESSERA_v2_2B_S_only": X_tess_s,
            "Static_TESSERA_v2_2B_L_only": X_tess_l,
            "SinglePass_NISAR_GCOV_9D_causal": X_gcov,
            "Overpass_NISAR_GCOV_with_Unlabeled_Station_Context": np.concatenate([X_gcov, X_gcov_anom], axis=-1),
            "Overpass_GCOV_plus_NISAR_Sidecar_32D": np.concatenate([X_gcov, X_gcov_anom, X_sc], axis=-1),
            "Overpass_GCOV_plus_TESSERA_v2_L": np.concatenate([X_gcov, X_gcov_anom, X_tess_l], axis=-1),
            "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D": np.concatenate([X_gcov, X_gcov_anom, X_tess_l, X_sc], axis=-1),
            "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Stats_12D": np.concatenate([X_gcov, X_gcov_anom, X_tess_l, X_st], axis=-1),
        }

        def _station_ubrmse(yt: np.ndarray, yp: np.ndarray) -> float:
            err = (yp - np.mean(yp)) - (yt - np.mean(yt))
            return float(math.sqrt(float(np.mean(err * err))))

        def _station_temp_rho(yt: np.ndarray, yp: np.ndarray) -> float:
            if len(yt) < 4 or float(np.std(yt)) < 1e-6 or float(np.std(yp)) < 1e-6:
                return float("nan")
            r = float(spearmanr(yt - np.mean(yt), yp - np.mean(yp)).statistic)
            return r if math.isfinite(r) else float("nan")

        def _station_rmse(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(math.sqrt(float(np.mean((yp - yt) ** 2))))

        def _run_loso_ridge(X_in: np.ndarray, y_in: np.ndarray, s_in: np.ndarray) -> np.ndarray:
            X64 = np.asarray(X_in, dtype=np.float64)
            yp_oof = np.zeros_like(y_in, dtype=np.float64)
            for hold_id in np.unique(s_in):
                te_m = s_in == hold_id
                tr_m = ~te_m
                with threadpool_limits(limits=1):
                    sc = StandardScaler()
                    reg = Ridge(alpha=50.0)
                    reg.fit(sc.fit_transform(X64[tr_m]), y_in[tr_m])
                    yp_oof[te_m] = reg.predict(sc.transform(X64[te_m]))
            return yp_oof

        oof_preds: dict[str, np.ndarray] = {}
        models_out: dict[str, Any] = {}
        for mname, X in feature_sets.items():
            yp_oof = _run_loso_ridge(X, y5, sids)
            oof_preds[mname] = yp_oof
            per_st_ub = [_station_ubrmse(y5[sids == i], yp_oof[sids == i]) for i in range(n_st)]
            per_st_bias = [float(np.mean(yp_oof[sids == i] - y5[sids == i])) for i in range(n_st)]
            per_st_rho = [_station_temp_rho(y5[sids == i], yp_oof[sids == i]) for i in range(n_st)]
            fin_rho = [r for r in per_st_rho if math.isfinite(r)]
            models_out[mname] = {
                "n_stations": n_st,
                "n_station_overpass_pairs": int(len(y5)),
                "pooled_r2": round(float(r2_score(y5, yp_oof)), 4),
                "pooled_rmse_m3m3": round(float(math.sqrt(float(np.mean((yp_oof - y5) ** 2)))), 5),
                "mean_station_ubrmse_m3m3": round(float(np.mean(per_st_ub)), 5),
                "mean_abs_station_bias_m3m3": round(float(np.mean(np.abs(per_st_bias))), 5),
                "max_abs_station_bias_m3m3": round(float(np.max(np.abs(per_st_bias))), 5),
                "mean_within_station_temporal_rho": round(float(np.mean(fin_rho)), 4) if fin_rho else None,
                "n_stations_with_defined_temporal_rho": len(fin_rho),
            }

        # Operational Matched-Window Sentinel-1 RTC (<= 6d) vs Exact-Overpass NISAR L2_GCOV Comparison (zero zero-fill!)
        s1_common_m = np.all(np.isfinite(X_s1_raw[:, :7]), axis=1) & (X_s1_raw[:, 7] <= 6.0)
        s1_dt_vals = X_s1_raw[s1_common_m, 7].astype(np.float64) if np.any(s1_common_m) else np.array([], dtype=np.float64)
        s1_common_summary: dict[str, Any] = {
            "protocol": "operational_matched_window_pipeline_comparison_s1_within_6d_vs_exact_nisar_overpass_zero_zerofill",
            "interpretation_scope": "Compares operational Sentinel-1 RTC (nearest pass <=6d, distinct annual S1 context) against exact-overpass NISAR L2_GCOV; does NOT isolate a pure C-band vs L-band wavelength effect due to temporal offset and distinct acquisition stacks.",
            "n_common_pairs": int(s1_common_m.sum()),
            "n_stations": int(len(np.unique(sids[s1_common_m]))) if np.any(s1_common_m) else 0,
            "s1_abs_delta_days_median": round(float(np.median(s1_dt_vals)), 3) if len(s1_dt_vals) > 0 else None,
            "s1_abs_delta_days_p90": round(float(np.percentile(s1_dt_vals, 90.0)), 3) if len(s1_dt_vals) > 0 else None,
            "s1_abs_delta_days_max": round(float(np.max(s1_dt_vals)), 3) if len(s1_dt_vals) > 0 else None,
            "n_rows_abs_delta_gt_2d": int(np.sum(s1_dt_vals > 2.0)) if len(s1_dt_vals) > 0 else 0,
            "models": {},
        }
        if int(s1_common_m.sum()) >= 16 and int(len(np.unique(sids[s1_common_m]))) >= 4:
            y_c = y5[s1_common_m]
            s_c = sids[s1_common_m]
            gcov_7_c = X_gcov[s1_common_m][:, [0, 1, 2, 3, 6, 7, 8]]
            gcov_7a_c = X_gcov_anom[s1_common_m][:, [0, 1, 2, 3, 6, 7, 8]]
            s1_7_c = X_s1_raw[s1_common_m, :7]
            s1_7a_c = X_s1_anom[s1_common_m]
            tess_c = X_tess_l[s1_common_m]
            c_feats = {
                "S1_Cband_7D_singlepass": s1_7_c,
                "NISAR_Lband_7D_singlepass": gcov_7_c,
                "S1_Cband_7D_with_Unlabeled_Station_Context": np.concatenate([s1_7_c, s1_7a_c], axis=-1),
                "NISAR_Lband_7D_with_Unlabeled_Station_Context": np.concatenate([gcov_7_c, gcov_7a_c], axis=-1),
                "S1_Cband_7D_plus_TESSERA_v2_L": np.concatenate([s1_7_c, s1_7a_c, tess_c], axis=-1),
                "NISAR_Lband_7D_plus_TESSERA_v2_L": np.concatenate([gcov_7_c, gcov_7a_c, tess_c], axis=-1),
            }
            for cm_name, cm_X in c_feats.items():
                yp_c = _run_loso_ridge(cm_X, y_c, s_c)
                st_u = [int(i) for i in np.unique(s_c)]
                ub_c = [_station_ubrmse(y_c[s_c == i], yp_c[s_c == i]) for i in st_u if int((s_c == i).sum()) >= 2]
                rh_c = [_station_temp_rho(y_c[s_c == i], yp_c[s_c == i]) for i in st_u if int((s_c == i).sum()) >= 4]
                fin_rh_c = [r for r in rh_c if math.isfinite(r)]
                s1_common_summary["models"][cm_name] = {
                    "n_common_pairs": int(len(y_c)),
                    "n_stations": len(st_u),
                    "pooled_r2": round(float(r2_score(y_c, yp_c)), 4),
                    "pooled_rmse_m3m3": round(float(math.sqrt(float(np.mean((yp_c - y_c) ** 2)))), 5),
                    "mean_station_ubrmse_m3m3": round(float(np.mean(ub_c)), 5) if ub_c else None,
                    "mean_within_station_temporal_rho": round(float(np.mean(fin_rh_c)), 4) if fin_rh_c else None,
                    "n_stations_with_defined_temporal_rho": len(fin_rh_c),
                }

        # Official 200 m NISAR_L3_SME2 common-cohort comparison (top-level official product layer; 4-bit retrievalQualityFlag:
        # bit0 (rqf&1)==0 recommended, bit1=PMI, bit2=TSR, bit3=DSG; LOSO fitted on B-1 non-held-out stations, scored on subset!)
        sme2_rec = sme2_recommended_mask(sme2_all, rqf_all)
        rqf_all_i = np.where(np.isfinite(rqf_all), np.rint(rqf_all).astype(np.int64), -1)
        sme2_fin = np.isfinite(sme2_all) & (rqf_all_i >= 0) & (rqf_all_i <= 15)

        def _score_sme2_subset(mask: np.ndarray) -> dict[str, Any]:
            sub_out: dict[str, Any] = {"common_cohort_loso_models": {}}
            if int(mask.sum()) >= 5:
                y_sm = y5[mask]
                p_sm = sme2_all[mask]
                sub_out["pooled_rmse_m3m3"] = round(float(math.sqrt(float(np.mean((p_sm - y_sm) ** 2)))), 5)
                sub_out["pooled_ubrmse_m3m3"] = round(_station_ubrmse(y_sm, p_sm), 5)
                sub_out["pooled_r2"] = round(float(r2_score(y_sm, p_sm)), 4)
                rh_sm = float(spearmanr(y_sm, p_sm).statistic) if float(np.std(p_sm)) > 1e-8 else float("nan")
                sub_out["pooled_spearman_rho"] = round(rh_sm, 4) if math.isfinite(rh_sm) else None
                for mname, yp_oof in oof_preds.items():
                    pm = yp_oof[mask]
                    rh_m = float(spearmanr(y_sm, pm).statistic) if float(np.std(pm)) > 1e-8 else float("nan")
                    sub_out["common_cohort_loso_models"][mname] = {
                        "pooled_rmse_m3m3": round(float(math.sqrt(float(np.mean((pm - y_sm) ** 2)))), 5),
                        "pooled_ubrmse_m3m3": round(_station_ubrmse(y_sm, pm), 5),
                        "pooled_r2": round(float(r2_score(y_sm, pm)), 4),
                        "pooled_spearman_rho": round(rh_m, 4) if math.isfinite(rh_m) else None,
                    }
            return sub_out

        rec_scores = _score_sme2_subset(sme2_rec)
        fin_scores = _score_sme2_subset(sme2_fin)
        sme2_summary: dict[str, Any] = {
            "sme2_hdf5_layer": "science/LSAR/SME2/grids/soilMoisture",
            "sme2_rqf_layer": "science/LSAR/SME2/grids/retrievalQualityFlag",
            "rqf_bitmask_definition": "4-bit mask per NASA HDF5 attrs: bit0 (rqf&1)==0 recommended (1=not recommended); bit1=PMI; bit2=TSR; bit3=DSG",
            "sme2_matching_rule": "strict_same_frame_cycle_track_dir_frame_matched_within_60s",
            "loso_models_fitting_cohort": f"full_{int(len(y5))}_row_{n_st}_station_loso_{n_st - 1}_non_held_out_train_folds",
            "scoring_cohort": f"strict_same_frame_{int(sme2_rec.sum())}_row_bit0_recommended_sme2_subset_only",
            "n_recommended_overpass_pairs": int(sme2_rec.sum()),
            "n_stations_with_recommended": int(len(np.unique(sids[sme2_rec]))) if np.any(sme2_rec) else 0,
            "stations_with_recommended": [station_names[int(i)] for i in sorted(np.unique(sids[sme2_rec]))] if np.any(sme2_rec) else [],
            "observed_recommended_rqf_values": sorted(int(v) for v in np.unique(rqf_all[sme2_rec])) if np.any(sme2_rec) else [],
            "observed_all_finite_rqf_values": sorted(int(v) for v in np.unique(rqf_all[sme2_fin])) if np.any(sme2_fin) else [],
            **rec_scores,
            "unfiltered_all_finite_diagnostic_cohort": {
                "scoring_cohort": f"strict_same_frame_{int(sme2_fin.sum())}_row_all_finite_top_level_sme2_including_not_recommended_bit0_1",
                "n_finite_overpass_pairs": int(sme2_fin.sum()),
                "n_stations": int(len(np.unique(sids[sme2_fin]))) if np.any(sme2_fin) else 0,
                "stations": [station_names[int(i)] for i in sorted(np.unique(sids[sme2_fin]))] if np.any(sme2_fin) else [],
                **fin_scores,
            },
        }

        inf_out: dict[str, Any] = {}
        loso_note = "approximate_sign_flip_and_station_bootstrap_without_refit_loso_folds_share_B_minus_2_training_stations"
        for cname, base_k, cand_k, fn, hib, is_prim, cscope in (
            ("uscrn_ubrmse_gcov_tessera_sidecar_vs_static_tessera", "Static_TESSERA_v2_2B_L_only", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D", _station_ubrmse, False, True, "joint_dynamic_gcov_plus_sidecar_vs_static_tessera"),
            ("uscrn_rmse_gcov_tessera_sidecar_vs_gcov_only", "Overpass_NISAR_GCOV_with_Unlabeled_Station_Context", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D", _station_rmse, False, True, "joint_tessera_plus_sidecar_vs_gcov_only"),
            ("uscrn_ubrmse_gcov_tessera_stats_vs_static_tessera", "Static_TESSERA_v2_2B_L_only", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Stats_12D", _station_ubrmse, False, False, "joint_dynamic_gcov_plus_stats_vs_static_tessera"),
            ("uscrn_rmse_gcov_tessera_stats_vs_gcov_only", "Overpass_NISAR_GCOV_with_Unlabeled_Station_Context", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Stats_12D", _station_rmse, False, False, "joint_tessera_plus_stats_vs_gcov_only"),
            ("uscrn_rmse_sidecar_vs_gcov_plus_tessera", "Overpass_GCOV_plus_TESSERA_v2_L", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D", _station_rmse, False, False, "isolated_sidecar_32d_given_gcov_ctx_and_tessera"),
            ("uscrn_ubrmse_sidecar_vs_gcov_plus_tessera", "Overpass_GCOV_plus_TESSERA_v2_L", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D", _station_ubrmse, False, False, "isolated_sidecar_32d_given_gcov_ctx_and_tessera"),
            ("uscrn_rmse_stats_vs_gcov_plus_tessera", "Overpass_GCOV_plus_TESSERA_v2_L", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Stats_12D", _station_rmse, False, False, "isolated_stats_12d_given_gcov_ctx_and_tessera"),
            ("uscrn_ubrmse_stats_vs_gcov_plus_tessera", "Overpass_GCOV_plus_TESSERA_v2_L", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Stats_12D", _station_ubrmse, False, False, "isolated_stats_12d_given_gcov_ctx_and_tessera"),
            ("uscrn_rmse_sidecar_vs_stats_given_gcov_tessera", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Stats_12D", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D", _station_rmse, False, False, "learned_sidecar_vs_cheap_stats_given_gcov_ctx_and_tessera"),
            ("uscrn_temporal_rho_gcov_tessera_sidecar_vs_gcov_only", "Overpass_NISAR_GCOV_with_Unlabeled_Station_Context", "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D", _station_temp_rho, True, False, "joint_tessera_plus_sidecar_vs_gcov_only"),
        ):
            tier_u, fam_u = plan_tier("RQ3_uscrn", cname)
            rec = paired_spatial_cluster_inference(
                sids, y5, oof_preds[base_k], oof_preds[cand_k], fn, higher_is_better=hib,
                inference_tier=tier_u,
                exchangeability_note=loso_note,
            )
            rec["contrast_scope"] = cscope
            inf_out[cname] = rec
            file_rec(rec, "RQ3_uscrn", cname, fam_u)

        per_station_breakdown: list[dict[str, Any]] = []
        for sid_i, slug_i in enumerate(station_names):
            m_s = sids == sid_i
            ys = y5[m_s]
            st_rec: dict[str, Any] = {
                "station_slug": slug_i,
                "n_overpasses": int(m_s.sum()),
                "uscrn_sm5_mean": round(float(np.mean(ys)), 4),
                "uscrn_sm5_std": round(float(np.std(ys)), 4),
                "models": {},
            }
            for mk in (
                "Static_TESSERA_v2_2B_L_only",
                "SinglePass_NISAR_GCOV_9D_causal",
                "Overpass_NISAR_GCOV_with_Unlabeled_Station_Context",
                "Overpass_GCOV_plus_TESSERA_v2_L",
                "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Stats_12D",
                "Overpass_GCOV_plus_TESSERA_v2_L_plus_NISAR_Sidecar_32D",
            ):
                ps = oof_preds[mk][m_s]
                trho = _station_temp_rho(ys, ps)
                st_rec["models"][mk] = {
                    "rmse_m3m3": round(_station_rmse(ys, ps), 5),
                    "ubrmse_m3m3": round(_station_ubrmse(ys, ps), 5),
                    "temporal_rho": round(trho, 4) if math.isfinite(trho) else None,
                }
            per_station_breakdown.append(st_rec)

        return {
            "status": "ok",
            "protocol": "leave_one_station_out_loso_cv_exact_hourly_utc_2026_uscrn_5cm_dielectric_probes",
            "n_stations": n_st,
            "stations": station_names,
            "n_station_overpass_pairs": int(len(y5)),
            "n_pairs_with_valid_10cm": int(np.isfinite(y10).sum()),
            "models": models_out,
            "common_cohort_s1_vs_nisar_within_6d": s1_common_summary,
            "per_station_breakdown": per_station_breakdown,
            "official_200m_nisar_l3_sme2_recommended_common_cohort": sme2_summary,
            "paired_station_cluster_inference": inf_out,
        }

    def export_release(
        self,
        encoder: NisarSidecarEncoder,
        version: str,
        metrics: dict[str, Any],
    ) -> dict[str, Path]:
        out_dir = self.repo_root / "models" / f"v{version}"
        out_dir.mkdir(parents=True, exist_ok=True)
        v_slug = version.replace(".", "").replace("-", "")
        paths = encoder.save_pretrained(out_dir, stem=f"nisar_sidecar_v{v_slug}")
        m_p = out_dir / "ablation_and_validation_metrics.json"
        m_p.write_text(json.dumps({"version": version, "eartharxiv_2026_nisar_sidecar": metrics}, indent=2) + "\n", encoding="utf-8")
        paths["metrics"] = m_p
        return paths

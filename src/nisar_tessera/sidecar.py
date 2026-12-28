# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-NISAR 32-D Self-Supervised Temporal & Interferometric Sidecar Architecture (`v0.4.0`).

Author: Amit Kumar <k.a.m.i.t@protonmail.com>

Contains:
- ``compute_nisar_summary_stats_12d``: Deterministic 12-D non-neural physical L-band radar
  baseline computed directly from observed 2026 NISAR L2_GCOV passes + L2_GUNW coherence.
- ``NisarSidecarEncoder``: Compact (752,545-parameter / ~0.75M, zero GRU) O(T * K) inducing-attention temporal
  encoder mapping pure NISAR L2_GCOV time series + repeat-pass L2_GUNW coherence into a 32-D
  L2-normalized Matryoshka (8/16/32) sidecar embedding quantizable via near-lossless ``int8 + fp16 scale``.
  Accepts ZERO optical (Sentinel-2) or C-band (Sentinel-1) inputs.
- ``MaskedPassReconHead`` & ``CrossModalAlignmentHead``: Training-only SSL pretext heads.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .io_nisar import quantize_embeddings_int8

SIDECAR_MATRYOSHKA_DIMS: tuple[int, ...] = (8, 16, 32)
GCOV_PASS_DIM: int = 7  # [co_db_n, cross_db_n, rvi_l, pol_ratio_n, rtc_n, split_db_n, local_anom]
GCOV_META_DIM: int = 3  # [doy, is_asc, valid_flag]
GUNW_FEAT_DIM: int = 4  # [coh_median, coh_iqr, coh_min, gunw_valid_frac]
NISAR_STATS_12D_DIM: int = 12


def l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=-1, keepdim=True).clamp(min=eps)


def symmetric_infonce_loss(z_a: torch.Tensor, z_b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    scale = torch.clamp(logit_scale.exp(), max=50.0)
    logits = scale * (l2_normalize(z_a) @ l2_normalize(z_b).T)
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def vicreg_decorrelation_loss(z: torch.Tensor, target_std: float = 0.17) -> torch.Tensor:
    """VICReg variance + off-diagonal covariance regularization preventing collapse."""
    z_c = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(target_std - std))
    cov = (z_c.T @ z_c) / max(1, z.shape[0] - 1)
    d = cov.shape[0]
    off_mask = ~torch.eye(d, dtype=torch.bool, device=z.device)
    cov_loss = torch.mean(cov[off_mask] ** 2)
    return var_loss + 25.0 * cov_loss


def quantize_sidecar_int8_roundtrip(emb: np.ndarray) -> np.ndarray:
    """Simulate GeoTessera-compatible ``int8 + fp16 scale`` storage roundtrip and L2-renormalize."""
    q, s = quantize_embeddings_int8(emb)
    rec = q.astype(np.float32) * s.astype(np.float32)[:, None]
    return rec / np.maximum(np.linalg.norm(rec, axis=-1, keepdims=True), 1e-6)


def compute_nisar_summary_stats_12d(
    gcov_seq: np.ndarray,
    gcov_meta: np.ndarray,
    gunw_feat: np.ndarray,
) -> np.ndarray:
    """Deterministic 12-D non-neural physical summary baseline from 2026 NISAR L2_GCOV + L2_GUNW.

    Channels:
      0: co_db_n temporal mean         4: rvi_l temporal mean          8: gunw coh_median
      1: co_db_n temporal std          5: rvi_l temporal std           9: gunw coh_iqr
      2: cross_db_n temporal mean      6: rtc_n temporal mean         10: gunw coh_min
      3: cross_db_n temporal std       7: split_db_n temporal mean    11: gunw_valid_frac
    """
    seq = np.asarray(gcov_seq, dtype=np.float32)
    meta = np.asarray(gcov_meta, dtype=np.float32)
    gunw = np.asarray(gunw_feat, dtype=np.float32)
    valid = meta[:, :, 2] > 0.5

    def _m_s(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = np.where(valid, arr, np.nan)
        with np.errstate(all="ignore"):
            m = np.nanmean(v, axis=1)
            s = np.nanstd(v, axis=1)
        return np.nan_to_num(m, nan=0.0).astype(np.float32), np.nan_to_num(s, nan=0.0).astype(np.float32)

    co_m, co_s = _m_s(seq[:, :, 0])
    cr_m, cr_s = _m_s(seq[:, :, 1])
    rv_m, rv_s = _m_s(seq[:, :, 2])
    rtc_m, _ = _m_s(seq[:, :, 4])
    spl_m, _ = _m_s(seq[:, :, 5])
    g_clean = np.nan_to_num(gunw, nan=0.0).astype(np.float32)
    out = np.stack(
        [
            co_m, co_s, cr_m, cr_s,
            rv_m, rv_s, rtc_m, spl_m,
            g_clean[:, 0], g_clean[:, 1], g_clean[:, 2], g_clean[:, 3],
        ],
        axis=-1,
    ).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)) * self.weight


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.w_gv = nn.Linear(d_model, hidden_dim * 2)
        self.w_out = nn.Linear(hidden_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = torch.chunk(self.w_gv(x), 2, dim=-1)
        return self.drop(self.w_out(F.silu(g) * v))


class ExplicitMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        bsz, lq, _ = q.shape
        lk = k.shape[1]
        qh = self.q_proj(q).view(bsz, lq, self.n_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        if key_valid_mask is not None:
            scores = scores.masked_fill(key_valid_mask.view(bsz, 1, 1, lk) <= 0.5, -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(bsz, lq, self.d_model)
        return self.out_proj(ctx)


class CircularDoyOrbitEncoder(nn.Module):
    """Exact 2*pi-periodic DOY harmonics + ascending/descending orbit direction."""

    def __init__(self, d_model: int, harmonics: int = 6) -> None:
        super().__init__()
        freqs = torch.arange(1, harmonics + 1, dtype=torch.float32) * (2.0 * math.pi / 365.25)
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Sequential(nn.Linear(2 * harmonics + 2, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, doy: torch.Tensor, is_asc: torch.Tensor) -> torch.Tensor:
        ang = doy.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        feat = torch.cat([torch.sin(ang), torch.cos(ang), is_asc.unsqueeze(-1), 1.0 - is_asc.unsqueeze(-1)], dim=-1)
        return self.proj(feat)


@dataclass
class NisarSidecarConfig:
    version: str = "0.4.0"
    embedding_dim: int = 32
    matryoshka_dims: tuple[int, ...] = SIDECAR_MATRYOSHKA_DIMS
    gcov_pass_dim: int = GCOV_PASS_DIM
    gunw_feat_dim: int = GUNW_FEAT_DIM
    d_model: int = 128
    n_heads: int = 4
    n_inducing: int = 6
    n_latent_layers: int = 3
    ffn_dim: int = 256
    dropout: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["matryoshka_dims"] = list(self.matryoshka_dims)
        return d

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> NisarSidecarConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "matryoshka_dims" in data:
            data["matryoshka_dims"] = tuple(int(x) for x in data["matryoshka_dims"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


class NisarSidecarEncoder(nn.Module):
    """Pure-NISAR L-band 32-D temporal + interferometric sidecar encoder (ZERO optical/C-band inputs)."""

    def __init__(self, cfg: NisarSidecarConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or NisarSidecarConfig()
        d = self.cfg.d_model

        self.pass_in = nn.Sequential(nn.Linear(self.cfg.gcov_pass_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.gunw_in = nn.Sequential(nn.Linear(self.cfg.gunw_feat_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.time_enc = CircularDoyOrbitEncoder(d)

        self.inducing = nn.Parameter(torch.randn(1, self.cfg.n_inducing, d) * 0.02)
        self.norm_q = RMSNorm(d)
        self.norm_kv = RMSNorm(d)
        self.cross_attn = ExplicitMHA(d, self.cfg.n_heads, dropout=self.cfg.dropout)
        self.norm_cf = RMSNorm(d)
        self.cross_ffn = SwiGLUFFN(d, self.cfg.ffn_dim, dropout=self.cfg.dropout)

        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RMSNorm(d),
                        "attn": ExplicitMHA(d, self.cfg.n_heads, dropout=self.cfg.dropout),
                        "norm2": RMSNorm(d),
                        "ffn": SwiGLUFFN(d, self.cfg.ffn_dim, dropout=self.cfg.dropout),
                    }
                )
                for _ in range(self.cfg.n_latent_layers)
            ]
        )
        self.final_norm = RMSNorm(d)
        self.pool_w = nn.Linear(d, 1)
        self.out_proj = nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, self.cfg.embedding_dim))

    def forward(
        self,
        gcov_seq: torch.Tensor,
        gcov_meta: torch.Tensor,
        gunw_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Encode ``(B, T, 7)`` GCOV + ``(B, T, 3)`` meta + ``(B, 4)`` GUNW -> L2-norm ``(B, 32)``."""
        bsz = gcov_seq.shape[0]
        doy = gcov_meta[..., 0]
        is_asc = gcov_meta[..., 1]
        valid = torch.clamp(gcov_meta[..., 2], 0.0, 1.0)

        tok_pass = self.pass_in(gcov_seq) + self.time_enc(doy, is_asc)
        tok_gunw = self.gunw_in(gunw_feat).unsqueeze(1)
        gunw_valid = torch.ones((bsz, 1), device=gcov_seq.device, dtype=gcov_seq.dtype)

        tokens = torch.cat([tok_gunw, tok_pass], dim=1)
        mask = torch.cat([gunw_valid, valid], dim=1)

        q = self.inducing.expand(bsz, -1, -1)
        lat = q + self.cross_attn(self.norm_q(q), self.norm_kv(tokens), self.norm_kv(tokens), key_valid_mask=mask)
        lat = lat + self.cross_ffn(self.norm_cf(lat))
        for blk in self.blocks:
            h = blk["norm1"](lat)
            lat = lat + blk["attn"](h, h, h)
            lat = lat + blk["ffn"](blk["norm2"](lat))
        lat = self.final_norm(lat)

        w = torch.softmax(self.pool_w(lat), dim=1)
        pooled = torch.cat([torch.sum(w * lat, dim=1), torch.mean(lat, dim=1)], dim=-1)
        return l2_normalize(self.out_proj(pooled))

    def trainable_parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def save_pretrained(self, out_dir: str | Path, stem: str = "nisar_sidecar_v040") -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        w_p = out / f"{stem}.safetensors"
        c_p = out / f"{stem}_config.json"
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(w_p))
        cfg_d = self.cfg.to_dict()
        cfg_d["trainable_parameters"] = self.trainable_parameter_count()
        c_p.write_text(json.dumps(cfg_d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {"safetensors": w_p, "config": c_p}

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, stem: str = "nisar_sidecar_v040", device: str | torch.device = "cpu"
    ) -> NisarSidecarEncoder:
        mdir = Path(model_dir)
        cfg = NisarSidecarConfig.from_json(mdir / f"{stem}_config.json")
        mod = cls(cfg)
        mod.load_state_dict(load_file(str(mdir / f"{stem}.safetensors"), device=str(device)))
        return mod.to(device)


class MaskedPassReconHead(nn.Module):
    """Training-only decoder predicting held-out NISAR pass [co_db_n, cross_db_n, rvi_l] from e_nisar + (doy, is_asc)."""

    def __init__(self, emb_dim: int = 32, out_dim: int = 3, hidden_dim: int = 96) -> None:
        super().__init__()
        self.time_enc = CircularDoyOrbitEncoder(hidden_dim // 2, harmonics=4)
        self.net = nn.Sequential(
            nn.Linear(emb_dim + hidden_dim // 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, e_nisar: torch.Tensor, target_doy: torch.Tensor, target_asc: torch.Tensor) -> torch.Tensor:
        t_feat = self.time_enc(target_doy, target_asc)
        e_exp = e_nisar.unsqueeze(1).expand(-1, target_doy.shape[1], -1)
        return self.net(torch.cat([e_exp, t_feat], dim=-1))


class CrossModalAlignmentHead(nn.Module):
    """Training-only projection aligning e_nisar -> 128-D TESSERA space for InfoNCE (discarded at export)."""

    def __init__(self, in_dim: int = 32, out_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, 96), nn.SiLU(), nn.Linear(96, out_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, e_nisar: torch.Tensor) -> torch.Tensor:
        return l2_normalize(self.proj(e_nisar))


def matryoshka_sidecar_barlow_twins_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    dims: tuple[int, ...] = SIDECAR_MATRYOSHKA_DIMS,
    lambd: float = 0.015,
) -> torch.Tensor:
    """Multi-scale Barlow Twins invariance + redundancy reduction across nested (8, 16, 32) prefixes."""
    total = torch.tensor(0.0, device=z_a.device, dtype=z_a.dtype)
    bsz = max(1, z_a.shape[0])
    for d in dims:
        a = l2_normalize(z_a[:, :d])
        b = l2_normalize(z_b[:, :d])
        a_n = (a - a.mean(dim=0, keepdim=True)) / (a.std(dim=0, keepdim=True) + 1e-4)
        b_n = (b - b.mean(dim=0, keepdim=True)) / (b.std(dim=0, keepdim=True) + 1e-4)
        c = (a_n.T @ b_n) / float(bsz)
        on_diag = torch.diagonal(c).add_(-1.0).pow_(2).sum()
        off_mask = ~torch.eye(d, dtype=torch.bool, device=z_a.device)
        off_diag = c[off_mask].pow_(2).sum()
        total = total + (on_diag + lambd * off_diag) / float(d)
    return total / float(len(dims))

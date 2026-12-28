# SPDX-License-Identifier: AGPL-3.0-or-later
"""Code provenance helpers for NISAR-TESSERA.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>

The Stage-1 checkpoint depends only on the self-supervised training code. Evaluation code lives in
the same module, so a whole-file hash forces a full retrain after any evaluation-only change. This
module hashes only the source of the functions that shape the trained weights, plus the full model
definition file, so the checkpoint stays bound to exactly the code that produced it.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

# Module-level functions and assignments in sidecar_trainer.py that shape the trained weights.
SSL_TRAINING_MODULE_SYMBOLS: tuple[str, ...] = (
    "NISAR_STRICT_SSL_KEYS",
    "_load_keys",
    "apply_temporal_pass_mask",
    "_aggregate_gunw_pairs_torch",
    "split_disjoint_temporal_views",
)
# Methods of NisarSidecarTrainerAndEvaluator that shape the trained weights.
SSL_TRAINING_CLASS = "NisarSidecarTrainerAndEvaluator"
SSL_TRAINING_METHODS: tuple[str, ...] = (
    "_collect_ssl_tensors",
    "_compute_ssl_val_loss",
    "train_sidecar_ssl",
)


def _segment_digest_lines(src: str) -> list[str]:
    tree = ast.parse(src)
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in SSL_TRAINING_MODULE_SYMBOLS:
            found[node.name] = ast.get_source_segment(src, node) or ""
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id in SSL_TRAINING_MODULE_SYMBOLS:
                    found[tgt.id] = ast.get_source_segment(src, node) or ""
        elif isinstance(node, ast.ClassDef) and node.name == SSL_TRAINING_CLASS:
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name in SSL_TRAINING_METHODS:
                    found[f"{SSL_TRAINING_CLASS}.{sub.name}"] = ast.get_source_segment(src, sub) or ""
    expected = list(SSL_TRAINING_MODULE_SYMBOLS) + [f"{SSL_TRAINING_CLASS}.{m}" for m in SSL_TRAINING_METHODS]
    missing = [k for k in expected if not found.get(k)]
    if missing:
        raise RuntimeError(f"SSL training code provenance: symbols not found in sidecar_trainer.py: {missing}")
    return [f"{k}\n{found[k]}" for k in expected]


def ssl_training_code_sha256(repo_root: Path) -> str:
    """SHA-256 over the SSL training function sources plus the full sidecar model file."""
    trainer_src = (repo_root / "src" / "nisar_tessera" / "sidecar_trainer.py").read_text(encoding="utf-8")
    model_bytes = (repo_root / "src" / "nisar_tessera" / "sidecar.py").read_bytes()
    h = hashlib.sha256()
    for seg in _segment_digest_lines(trainer_src):
        h.update(seg.encode("utf-8"))
        h.update(b"\x00")
    h.update(b"sidecar.py\x00")
    h.update(model_bytes)
    return h.hexdigest()

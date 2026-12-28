#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Idempotent Zenodo REST API Packager & Publisher for the 48-Site `NISAR-TESSERA v0.4.0` Benchmark Archive.

Loads `ZENODO_PAT` strictly in Python memory from `.env` or `os.environ` without ever printing,
logging, or echoing any secret value. Supports:
  - `--dry-run`: Build/verify the clean staging archive, scan for zero secrets/paths/`allow_pickle=False`,
    and print exact file sizes, SHA-256 checksums, and Zenodo deposition metadata without network calls.
  - `--stage-draft` (default): Create or resume an unpublished Zenodo draft deposition, upload every
    file via the Zenodo bucket PUT API with MD5 verification, update metadata with `prereserve_doi`,
    and save the reserved DOI in `.local/zenodo_staging/deposition_state.json`.
  - `--sandbox`: Target `https://sandbox.zenodo.org/api` instead of production `https://zenodo.org/api`.
  - `--publish --confirm-permanent-doi`: Permanently publish the staged draft deposition and mint the
    immutable Zenodo DOI.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_CAMPAIGN = REPO_ROOT.parent / "nisar-tessera" / ".local" / "india_campaign"
DEFAULT_STAGING_DIR = REPO_ROOT / ".local" / "zenodo_staging" / "v0.4.0"

_HOME_PAT = "/" + "home/"
LEAK_PAT = re.compile(
    rf"({_HOME_PAT}|/Users/|ZENODO_PAT|NASA_PASS|NASA_USER|EARTHDATA_TOKEN|Bearer |Authorization:|password=|token=|Signature=|X-Amz-Signature)",
    re.I,
)


def _load_zenodo_pat(repo_root: Path) -> str:
    """Load ZENODO_PAT strictly in memory without logging."""
    tok = os.environ.get("ZENODO_PAT", "").strip()
    if tok:
        return tok
    env_p = repo_root / ".env"
    if env_p.is_file():
        for raw in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            if "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "ZENODO_PAT":
                tok = v.strip().strip('"').strip("'")
                if tok:
                    return tok
    raise RuntimeError("ZENODO_PAT not found in environment or local gitignored .env")


def _file_hashes(path: Path) -> tuple[str, str]:
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h_sha.update(chunk)
            h_md5.update(chunk)
    return h_sha.hexdigest(), h_md5.hexdigest()


def audit_source_campaign_zero_leaks(source_campaign: Path) -> dict[str, Any]:
    """Read-only zero-leak & pure-numeric NPZ audit of all 48 shards, 20 cost ledgers, and NOAA receipts."""
    shards_dir = source_campaign / "shards"
    uscrn_dir = source_campaign / "uscrn_shards"
    ledger_dir = source_campaign / "cost_ledger"
    receipts_p = source_campaign / "uscrn_noaa_source_receipts.json"

    in_npz = sorted(shards_dir.glob("*.npz"))
    in_json = sorted(shards_dir.glob("*.json"))
    us_npz = sorted(uscrn_dir.glob("*.npz"))
    us_json = sorted(uscrn_dir.glob("*.json"))
    ledgers = sorted(ledger_dir.glob("*.json"))

    if len(in_npz) != 36 or len(in_json) != 36:
        raise RuntimeError(f"Expected 36 India npz+json shards, found {len(in_npz)} npz / {len(in_json)} json")
    if len(us_npz) != 12 or len(us_json) != 12:
        raise RuntimeError(f"Expected 12 USCRN npz+json shards, found {len(us_npz)} npz / {len(us_json)} json")
    if len(ledgers) != 20 or not receipts_p.is_file():
        raise RuntimeError(f"Expected 20 cost ledgers + uscrn_noaa_source_receipts.json, found {len(ledgers)} ledgers")

    for jp in [*in_json, *us_json, *ledgers, receipts_p]:
        txt = jp.read_text(encoding="utf-8")
        m = LEAK_PAT.search(txt)
        if m is not None:
            raise RuntimeError(f"Zero-leak audit failed on {jp.name}: matched forbidden pattern {m.group(0)!r}")

    for npzp in [*in_npz, *us_npz]:
        with np.load(npzp, allow_pickle=False) as z:
            for k in z.files:
                if not (np.issubdtype(z[k].dtype, np.number) or np.issubdtype(z[k].dtype, np.bool_)):
                    raise RuntimeError(f"Non-numeric array {k} ({z[k].dtype}) in {npzp.name}")

    return {
        "india_npz_count": len(in_npz),
        "uscrn_npz_count": len(us_npz),
        "cost_ledger_count": len(ledgers),
        "noaa_receipts_present": True,
        "zero_leaks_verified": True,
        "all_npz_allow_pickle_false_numeric": True,
    }


def _deterministic_tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    ti.mtime = 1766900000  # Fixed deterministic timestamp
    ti.mode = 0o644 if ti.isfile() else 0o755
    return ti


def build_staging_bundle(
    source_campaign: Path,
    staging_dir: Path,
    force_repack: bool = False,
) -> tuple[list[Path], dict[str, Any]]:
    """Build deterministic Zenodo upload bundle strictly inside gitignored `.local/zenodo_staging/v0.4.0/`."""
    audit = audit_source_campaign_zero_leaks(source_campaign)
    staging_dir.mkdir(parents=True, exist_ok=True)

    tar_path = staging_dir / "nisar_tessera_v040_48site_shards.tar.gz"
    if force_repack or not tar_path.is_file():
        tmp_tar = tar_path.with_suffix(".tmp.tar.gz")
        with tarfile.open(tmp_tar, "w:gz", compresslevel=1) as tf:
            for sub_rel, glob_pat in (
                ("shards", "*.json"),
                ("shards", "*.npz"),
                ("uscrn_shards", "*.json"),
                ("uscrn_shards", "*.npz"),
                ("cost_ledger", "*.json"),
            ):
                for fp in sorted((source_campaign / sub_rel).glob(glob_pat)):
                    tf.add(fp, arcname=f"{sub_rel}/{fp.name}", filter=_deterministic_tar_filter)
            tf.add(
                source_campaign / "uscrn_noaa_source_receipts.json",
                arcname="uscrn_noaa_source_receipts.json",
                filter=_deterministic_tar_filter,
            )
        tmp_tar.replace(tar_path)

    copy_map = [
        (REPO_ROOT / "DATASET_CARD.md", staging_dir / "DATASET_CARD.md"),
        (REPO_ROOT / "LICENSE", staging_dir / "LICENSE"),
        (REPO_ROOT / "analysis" / "analysis_plan.json", staging_dir / "analysis_plan.json"),
        (REPO_ROOT / "datasets" / "v0.4.0" / "eartharxiv_validation_report.json", staging_dir / "eartharxiv_validation_report.json"),
        (REPO_ROOT / "models" / "v0.4.0" / "nisar_sidecar_v040.safetensors", staging_dir / "nisar_sidecar_v040.safetensors"),
        (REPO_ROOT / "models" / "v0.4.0" / "nisar_sidecar_v040_config.json", staging_dir / "nisar_sidecar_v040_config.json"),
        (REPO_ROOT / "models" / "v0.4.0" / "ssl_checkpoint_provenance_receipt.json", staging_dir / "ssl_checkpoint_provenance_receipt.json"),
    ]
    staged_files: list[Path] = [tar_path]
    for src_p, dst_p in copy_map:
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing required artifact for Zenodo staging: {src_p}")
        shutil.copy2(src_p, dst_p)
        staged_files.append(dst_p)

    # Generate SHA256SUMS.txt covering all staged payload files
    sums_lines: list[str] = []
    manifest_info: list[dict[str, Any]] = []
    for fp in sorted(staged_files, key=lambda p: p.name):
        sha, md5 = _file_hashes(fp)
        sums_lines.append(f"{sha}  {fp.name}")
        manifest_info.append(
            {
                "filename": fp.name,
                "bytes": fp.stat().st_size,
                "mib": round(fp.stat().st_size / 2**20, 3),
                "sha256": sha,
                "md5": md5,
            }
        )
    sums_p = staging_dir / "SHA256SUMS.txt"
    sums_p.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    staged_files.append(sums_p)
    sha_s, md5_s = _file_hashes(sums_p)
    manifest_info.append(
        {
            "filename": sums_p.name,
            "bytes": sums_p.stat().st_size,
            "mib": round(sums_p.stat().st_size / 2**20, 3),
            "sha256": sha_s,
            "md5": md5_s,
        }
    )
    return sorted(staged_files, key=lambda p: p.name), {"audit": audit, "files": manifest_info}


def build_zenodo_metadata() -> dict[str, Any]:
    return {
        "metadata": {
            "title": "NISAR-TESSERA v0.4.0: 48-Site Real 2026 NASA-ISRO NISAR L-Band SAR + Contemporaneous TESSERA v2.0 Benchmark Shards and Sidecar Weights",
            "upload_type": "dataset",
            "version": "0.4.0",
            "publication_date": "2026-12-28",
            "description": (
                "<p>Processed 48-site multi-sensor benchmark shards, cost ledgers, NOAA USCRN source receipts, "
                "analysis protocol (<code>analysis_plan.json</code>), locked validation report "
                "(<code>eartharxiv_validation_report.json</code>), and pretrained 752,545-parameter "
                "<code>NISAR_Sidecar_32D</code> weights (<code>nisar_sidecar_v040.safetensors</code>) enabling "
                "offline <code>0.0</code>-difference probe replay of the 2026 NASA-ISRO NISAR L-band SAR + frozen "
                "<code>TESSERA v2.0</code> (2B-S and 2B-L) study without requiring a NASA Earthdata account.</p>"
                "<p>Contains 36 spatially separated Indian 0.1-deg UTM 10 m tiles across 19 states (360,000 pixels; "
                "252,000 uniform unlabeled radar pixels + 108,000 evaluation pixels; 285 NISAR L2_GCOV passes, "
                "144 strict-2026 L2_GUNW pairs, NASA GEDI L4A V3, ESA WorldCover 2021 v200, EC JRC GSW v1.5 "
                "1984-2024, and AgriFieldNet India) and 12 CONUS NOAA USCRN 5 cm soil-moisture stations "
                "(164 unfrozen exact-UTC overpasses with same-frame 200 m NISAR L3_SME2 and Sentinel-1 RTC).</p>"
                "<p>Companion ATBD &amp; Level-3 COG preprint (EarthArXiv, CC BY 4.0): "
                "<a href=\"https://doi.org/10.31223/X51N89\">https://doi.org/10.31223/X51N89</a>. "
                "Companion SDK and reproducibility scripts: "
                "<a href=\"https://github.com/amitportal/nisar-tessera-sdk\">https://github.com/amitportal/nisar-tessera-sdk</a> "
                "(AGPL-3.0-or-later). Parent 120-site benchmark preprint: "
                "<a href=\"https://doi.org/10.31223/X5FV7Q\">https://doi.org/10.31223/X5FV7Q</a>.</p>"
            ),
            "creators": [
                {
                    "name": "Kumar, Amit",
                    "affiliation": "Independent Researcher",
                    "orcid": "0009-0002-7329-5412",
                }
            ],
            "access_right": "open",
            "license": "agpl-3.0-or-later",
            "keywords": [
                "NISAR",
                "TESSERA v2.0",
                "L-band SAR",
                "interferometric coherence",
                "GeoPlugin",
                "soil moisture",
                "USCRN",
                "GEDI biomass",
                "monsoon remote sensing",
                "Earth foundation models",
            ],
            "related_identifiers": [
                {
                    "identifier": "10.31223/X51N89",
                    "relation": "isSupplementTo",
                    "scheme": "doi",
                    "resource_type": "publication-preprint",
                },
                {
                    "identifier": "10.31223/X5FV7Q",
                    "relation": "isSupplementTo",
                    "scheme": "doi",
                    "resource_type": "publication-preprint",
                },
                {
                    "identifier": "https://github.com/amitportal/nisar-tessera-sdk",
                    "relation": "isSupplementedBy",
                    "scheme": "url",
                    "resource_type": "software",
                },
                {
                    "identifier": "https://github.com/amitportal/geoplugin",
                    "relation": "references",
                    "scheme": "url",
                    "resource_type": "software",
                },
                {
                    "identifier": "https://amitportal.github.io/geoplugin-explorer",
                    "relation": "references",
                    "scheme": "url",
                    "resource_type": "software",
                },
            ],
            "prereserve_doi": True,
        }
    }


def _api_base(sandbox: bool) -> str:
    return "https://sandbox.zenodo.org/api" if sandbox else "https://zenodo.org/api"


def _zenodo_request(sess: requests.Session, method: str, url: str, **kwargs: Any) -> requests.Response:
    resp = sess.request(method, url, **kwargs)
    if resp.status_code >= 400:
        # Never print request headers/tokens
        body_excerpt = (resp.text or "")[:800]
        raise RuntimeError(f"Zenodo API {method} {url} returned HTTP {resp.status_code}: {body_excerpt}")
    return resp


def main() -> int:
    ap = argparse.ArgumentParser(description="Package and publish NISAR-TESSERA v0.4.0 48-site archive to Zenodo.")
    ap.add_argument("--source-campaign-dir", type=Path, default=DEFAULT_SOURCE_CAMPAIGN)
    ap.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    ap.add_argument("--force-repack", action="store_true", help="Rebuild nisar_tessera_v040_48site_shards.tar.gz.")
    ap.add_argument("--dry-run", action="store_true", help="Build and audit staging bundle locally without contacting Zenodo.")
    ap.add_argument("--sandbox", action="store_true", help="Use sandbox.zenodo.org instead of production zenodo.org.")
    ap.add_argument("--stage-draft", action="store_true", help="Create/update unpublished draft deposition and reserve DOI (default if --publish not set).")
    ap.add_argument("--publish", action="store_true", help="Permanently publish the staged draft deposition and mint DOI.")
    ap.add_argument("--update-published-metadata", action="store_true", help="Unlock published deposition metadata (actions/edit), PUT updated metadata without altering files or DOI, and republish.")
    ap.add_argument("--confirm-permanent-doi", action="store_true", help="Required safety confirmation flag for --publish.")
    args = ap.parse_args()

    meta_payload = build_zenodo_metadata()
    if args.update_published_metadata:
        staged_files: list[Path] = []
        bundle_info: dict[str, Any] = {}
    else:
        staged_files, bundle_info = build_staging_bundle(
            args.source_campaign_dir, args.staging_dir, force_repack=args.force_repack
        )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "staging_dir": str(args.staging_dir),
                    "audit": bundle_info["audit"],
                    "files": bundle_info["files"],
                    "total_mib": round(sum(f["bytes"] for f in bundle_info["files"]) / 2**20, 2),
                    "metadata_title": meta_payload["metadata"]["title"],
                    "license": meta_payload["metadata"]["license"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.publish and not args.confirm_permanent_doi:
        raise SystemExit("Refusing irreversible Zenodo --publish without --confirm-permanent-doi.")

    token = _load_zenodo_pat(REPO_ROOT)
    base_url = _api_base(args.sandbox)
    state_name = "deposition_state_sandbox.json" if args.sandbox else "deposition_state_prod.json"
    state_p = args.staging_dir / state_name

    sess = requests.Session()
    sess.headers.update({"Authorization": f"Bearer {token}"})

    try:
        dep: dict[str, Any] | None = None
        if state_p.is_file():
            prev = json.loads(state_p.read_text(encoding="utf-8"))
            prev_id = prev.get("deposition_id")
            if prev_id is not None:
                r_chk = sess.get(f"{base_url}/deposit/depositions/{prev_id}", timeout=30)
                if r_chk.status_code == 200:
                    dep = r_chk.json()

        if dep is None:
            r_new = _zenodo_request(sess, "POST", f"{base_url}/deposit/depositions", json={}, timeout=30)
            dep = r_new.json()

        dep_id = int(dep["id"])
        submitted = bool(dep.get("submitted", False))

        if args.update_published_metadata:
            if not submitted:
                raise RuntimeError(f"Deposition {dep_id} is not published yet; use --stage-draft or --publish instead.")
            if dep.get("state") != "inprogress":
                dep = _zenodo_request(
                    sess,
                    "POST",
                    f"{base_url}/deposit/depositions/{dep_id}/actions/edit",
                    timeout=30,
                ).json()
            meta_edit = json.loads(json.dumps(meta_payload))
            meta_edit["metadata"].pop("prereserve_doi", None)
            dep = _zenodo_request(
                sess,
                "PUT",
                f"{base_url}/deposit/depositions/{dep_id}",
                json=meta_edit,
                timeout=30,
            ).json()
            dep = _zenodo_request(
                sess,
                "POST",
                f"{base_url}/deposit/depositions/{dep_id}/actions/publish",
                timeout=60,
            ).json()
            submitted = bool(dep.get("submitted", True))
            uploaded_summary = [
                {"filename": str(f["filename"]), "status": "published_metadata_updated", "md5": str(f.get("checksum", ""))}
                for f in (dep.get("files") or [])
            ]
        elif not submitted:
            # Update metadata first (reserves DOI if prereserve_doi=True)
            r_meta = _zenodo_request(
                sess,
                "PUT",
                f"{base_url}/deposit/depositions/{dep_id}",
                json=meta_payload,
                timeout=30,
            )
            dep = r_meta.json()
            bucket_url = str(dep["links"]["bucket"])

            # Check existing uploaded files by name + md5 to keep uploads idempotent
            existing_by_name = {
                str(f["filename"]): str(f.get("checksum", "")).replace("md5:", "")
                for f in (dep.get("files") or [])
            }
            uploaded_summary: list[dict[str, Any]] = []
            for fp in staged_files:
                sha_hex, md5_hex = _file_hashes(fp)
                if existing_by_name.get(fp.name) == md5_hex:
                    uploaded_summary.append({"filename": fp.name, "status": "already_verified_md5", "md5": md5_hex, "sha256": sha_hex})
                    continue
                with fp.open("rb") as fh:
                    r_up = _zenodo_request(
                        sess,
                        "PUT",
                        f"{bucket_url}/{fp.name}",
                        data=fh,
                        headers={"Content-Type": "application/octet-stream"},
                        timeout=600,
                    )
                up_doc = r_up.json()
                remote_csum = str(up_doc.get("checksum", ""))
                if remote_csum and remote_csum.replace("md5:", "") != md5_hex:
                    raise RuntimeError(f"Zenodo MD5 mismatch for {fp.name}: local={md5_hex} remote={remote_csum}")
                uploaded_summary.append({"filename": fp.name, "status": "uploaded_verified_md5", "md5": md5_hex, "sha256": sha_hex})

            # Refresh deposition to capture exact reserved DOI and file list
            dep = _zenodo_request(sess, "GET", f"{base_url}/deposit/depositions/{dep_id}", timeout=30).json()
        else:
            uploaded_summary = [{"filename": str(f["filename"]), "status": "already_published", "md5": str(f.get("checksum", ""))} for f in (dep.get("files") or [])]

        prereserved_doi = (dep.get("metadata") or {}).get("prereserve_doi", {}).get("doi") or dep.get("doi")

        if args.publish and not submitted:
            r_pub = _zenodo_request(sess, "POST", f"{base_url}/deposit/depositions/{dep_id}/actions/publish", timeout=60)
            dep = r_pub.json()
            submitted = bool(dep.get("submitted", True))

        final_doi = dep.get("doi") or prereserved_doi
        record_url = (dep.get("links") or {}).get("record_html") or (dep.get("links") or {}).get("html")
        state_out = {
            "environment": "sandbox" if args.sandbox else "production",
            "deposition_id": dep_id,
            "submitted": submitted,
            "doi": final_doi,
            "doi_url": f"https://doi.org/{final_doi}" if final_doi else None,
            "record_url": record_url,
            "files": uploaded_summary,
        }
        state_p.write_text(json.dumps(state_out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(state_out, indent=2), flush=True)
        return 0
    finally:
        sess.close()


if __name__ == "__main__":
    raise SystemExit(main())

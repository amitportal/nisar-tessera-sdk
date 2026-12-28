# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-site ingestion cost ledger for NISAR-TESSERA.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>

Measures what it costs to build one India tile or USCRN station shard:

- HTTP response body bytes received through Python ``requests`` (all NASA CMR/Earthdata/ASF HDF5
  range reads, GEDI, NOAA, STAC metadata), split by data provider;
- GDAL/libcurl network bytes for cloud-optimised GeoTIFF reads (Sentinel-2, Sentinel-1, WorldCover,
  JRC), read from GDAL's own network statistics when that API is available;
- process CPU seconds (user + system, including child processes) and wall-clock seconds;
- stored shard size on disk.

The ledger only observes. It never changes what is downloaded or how data is processed.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

LEDGER_SCHEMA = "nisar_tessera_cost_ledger_v1"
PROVIDER_CLASSIFIER_VERSION = 2

_REDIRECT_LOCK = threading.Lock()
_REDIRECT_HOST_PROVIDERS: dict[str, str] = {}


def _classify_static_host(host: str) -> str:
    if "noaa.gov" in host:
        return "noaa"
    if "nasa.gov" in host or "asf.alaska.edu" in host or (
        "amazonaws.com" in host and any(t in host for t in ("cumulus", "nisar", "ornl", "asf", "lp-prod", "gesdisc"))
    ):
        return "nasa_earthdata_asf"
    if any(t in host for t in ("microsoft.com", "windows.net", "planetarycomputer")):
        return "planetary_computer"
    if "esa-worldcover" in host:
        return "esa_worldcover"
    if any(t in host for t in ("water-world", "cloudferro", "googleapis.com")):
        return "jrc_gsw"
    if "huggingface" in host or "hf.co" in host:
        return "huggingface"
    return "other"


def register_redirect_provider(source_url: str, target_url: str) -> None:
    """Bind a redirected CDN/object-store hostname (for example CloudFront) to its origin provider."""
    src_prov = classify_provider(source_url)
    if src_prov == "other":
        return
    tgt_host = (urlparse(target_url).hostname or "").lower()
    if tgt_host and _classify_static_host(tgt_host) == "other":
        with _REDIRECT_LOCK:
            _REDIRECT_HOST_PROVIDERS[tgt_host] = src_prov


def classify_provider(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    static = _classify_static_host(host)
    if static != "other":
        return static
    with _REDIRECT_LOCK:
        mapped = _REDIRECT_HOST_PROVIDERS.get(host)
    if mapped:
        return mapped
    url_low = url.lower()
    if "cloudfront.net" in host and any(
        tok in url_low for tok in ("a-userid=", "earthdata", "nisar", "gedi", "key-pair-id=", "policy=", "signature=")
    ):
        return "nasa_earthdata_asf"
    return "other"


class _RequestsByteCounter:
    """Counts response body bytes for every ``requests.Session.send`` call in this process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.bytes_by_provider: dict[str, int] = {}
        self.requests_by_provider: dict[str, int] = {}
        self._orig_send: Any = None

    def install(self) -> None:
        import requests

        if self._orig_send is not None:
            return
        orig = requests.Session.send
        counter = self

        def _counting_send(sess: Any, request: Any, **kwargs: Any) -> Any:
            resp = orig(sess, request, **kwargs)
            try:
                n = 0 if kwargs.get("stream") else len(resp.content or b"")
                req_url = str(getattr(request, "url", "") or "")
                final_url = str(getattr(resp, "url", None) or req_url)
                hist = list(getattr(resp, "history", None) or [])
                if hist:
                    orig_url = str(getattr(hist[0], "url", None) or req_url)
                    if orig_url and final_url:
                        register_redirect_provider(orig_url, final_url)
                req_prov = classify_provider(req_url)
                if req_prov != "other" and final_url:
                    register_redirect_provider(req_url, final_url)
                prov = req_prov if req_prov != "other" else classify_provider(final_url)
                with counter._lock:
                    counter.bytes_by_provider[prov] = counter.bytes_by_provider.get(prov, 0) + int(n)
                    counter.requests_by_provider[prov] = counter.requests_by_provider.get(prov, 0) + 1
            except Exception:
                pass
            return resp

        requests.Session.send = _counting_send  # type: ignore[method-assign]
        self._orig_send = orig

    def uninstall(self) -> None:
        if self._orig_send is None:
            return
        import requests

        requests.Session.send = self._orig_send  # type: ignore[method-assign]
        self._orig_send = None


def _loaded_libgdal() -> ctypes.CDLL | None:
    try:
        import rasterio  # noqa: F401  (ensures the bundled libgdal is loaded)

        with open("/proc/self/maps", encoding="utf-8") as fh:
            paths = sorted({ln.split()[-1] for ln in fh if "libgdal" in ln and ln.split()[-1].startswith("/")})
        if not paths:
            return None
        lib = ctypes.CDLL(paths[0])
        lib.VSINetworkStatsGetAsSerializedJSON.restype = ctypes.c_void_p
        lib.VSINetworkStatsGetAsSerializedJSON.argtypes = [ctypes.c_void_p]
        lib.VSIFree.argtypes = [ctypes.c_void_p]
        return lib
    except Exception:
        return None


def _gdal_downloaded_bytes(lib: ctypes.CDLL | None) -> int | None:
    if lib is None:
        return None
    try:
        ptr = lib.VSINetworkStatsGetAsSerializedJSON(None)
        if not ptr:
            return 0
        try:
            doc = json.loads(ctypes.string_at(ptr).decode("utf-8") or "{}")
        finally:
            lib.VSIFree(ptr)
        total = 0
        for handler in (doc.get("handlers") or {}).values():
            for meth in (handler.get("methods") or {}).values():
                total += int(meth.get("downloaded_bytes", 0) or 0)
        return total
    except Exception:
        return None


class CostLedger:
    """Context manager that measures the cost of building one shard in this process."""

    def __init__(self, site_kind: str, site_key: str, wave_id: int | None = None) -> None:
        self.site_kind = site_kind
        self.site_key = site_key
        self.wave_id = wave_id
        self._req = _RequestsByteCounter()
        self._gdal: ctypes.CDLL | None = None
        self.result: dict[str, Any] = {}

    def __enter__(self) -> "CostLedger":
        os.environ["CPL_VSIL_NETWORK_STATS_ENABLED"] = "YES"
        self._gdal = _loaded_libgdal()
        if self._gdal is not None:
            try:
                self._gdal.VSINetworkStatsReset()
            except Exception:
                self._gdal = None
        self._req.install()
        self._ru0 = resource.getrusage(resource.RUSAGE_SELF)
        self._rc0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        self._t0 = time.perf_counter()
        self._utc0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        wall = time.perf_counter() - self._t0
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        rc1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (ru1.ru_utime - self._ru0.ru_utime) + (ru1.ru_stime - self._ru0.ru_stime)
        cpu += (rc1.ru_utime - self._rc0.ru_utime) + (rc1.ru_stime - self._rc0.ru_stime)
        gdal_bytes = _gdal_downloaded_bytes(self._gdal)
        self._req.uninstall()
        req_total = int(sum(self._req.bytes_by_provider.values()))
        self.result = {
            "schema": LEDGER_SCHEMA,
            "provider_classifier_version": PROVIDER_CLASSIFIER_VERSION,
            "site_kind": self.site_kind,
            "site_key": self.site_key,
            "wave_id": self.wave_id,
            "started_utc": self._utc0,
            "completed_ok": exc_type is None,
            "wall_seconds": round(wall, 2),
            "cpu_seconds_user_plus_system": round(cpu, 2),
            "peak_rss_mib": round(ru1.ru_maxrss / 1024.0, 1),
            "requests_body_bytes_by_provider": dict(sorted(self._req.bytes_by_provider.items())),
            "requests_count_by_provider": dict(sorted(self._req.requests_by_provider.items())),
            "requests_body_bytes_total": req_total,
            "gdal_network_downloaded_bytes": gdal_bytes,
            "gdal_network_stats_available": gdal_bytes is not None,
            "total_network_bytes": req_total + int(gdal_bytes or 0),
        }

    def write(self, out_dir: Path, shard_npz: Path, shard_json: Path, shard_npz_sha256: str) -> Path:
        rec = dict(self.result)
        rec["shard_npz_sha256"] = shard_npz_sha256
        rec["stored_shard_bytes"] = int(shard_npz.stat().st_size + shard_json.stat().st_size)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = out_dir / f"{self.site_kind}_{self.site_key}.json"
        tmp = out_p.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_p)
        return out_p


def summarize_cost_ledgers(
    ledger_dir: Path, sites: list[tuple[str, str, Path, str | None]]
) -> dict[str, Any]:
    """Summarise ledgers for (kind, key, shard_npz_path, current_shard_sha256) tuples; only bound ledgers count."""
    import statistics

    measured: dict[str, list[dict[str, Any]]] = {}
    unmeasured: list[dict[str, str]] = []
    for kind, key, _npz, cur_sha in sites:
        lp = ledger_dir / f"{kind}_{key}.json"
        if not lp.is_file():
            unmeasured.append({"site_kind": kind, "site_key": key, "reason": "no_ledger_shard_built_before_cost_ledger_v1"})
            continue
        rec = json.loads(lp.read_text(encoding="utf-8"))
        if rec.get("schema") != LEDGER_SCHEMA or rec.get("shard_npz_sha256") != cur_sha or rec.get("completed_ok") is not True:
            unmeasured.append({"site_kind": kind, "site_key": key, "reason": "ledger_not_bound_to_current_shard"})
            continue
        measured.setdefault(kind, []).append(rec)

    def _med(vals: list[float]) -> float | None:
        return round(float(statistics.median(vals)), 2) if vals else None

    def _norm_provider_bytes(rec: dict[str, Any]) -> tuple[dict[str, int], bool]:
        raw = {str(k): int(v) for k, v in (rec.get("requests_body_bytes_by_provider") or {}).items()}
        if int(rec.get("provider_classifier_version", 1) or 1) < 2 and raw.get("other", 0) > 0:
            norm = dict(raw)
            norm["nasa_earthdata_asf"] = norm.get("nasa_earthdata_asf", 0) + norm.pop("other", 0)
            return norm, True
        return raw, False

    by_kind: dict[str, Any] = {}
    for kind, recs in measured.items():
        norm_pairs = [_norm_provider_bytes(r) for r in recs]
        norm_maps = [m for m, _ in norm_pairs]
        n_reattrib = sum(1 for _, flag in norm_pairs if flag)
        provs_norm = sorted({p for m in norm_maps for p in m})
        provs_raw = sorted({p for r in recs for p in (r.get("requests_body_bytes_by_provider") or {})})
        entry: dict[str, Any] = {
            "n_sites_measured": len(recs),
            "median_total_network_mib": _med([r["total_network_bytes"] / 2**20 for r in recs]),
            "median_requests_body_mib_by_provider": {
                p: _med([m.get(p, 0) / 2**20 for m in norm_maps]) for p in provs_norm
            },
            "median_requests_body_mib_by_provider_raw_as_logged": {
                p: _med([(r.get("requests_body_bytes_by_provider") or {}).get(p, 0) / 2**20 for r in recs]) for p in provs_raw
            },
            "n_pre_v2_cloudfront_reattributed_sites": int(n_reattrib),
            "median_gdal_network_mib": _med(
                [r["gdal_network_downloaded_bytes"] / 2**20 for r in recs if r.get("gdal_network_downloaded_bytes") is not None]
            ),
            "median_cpu_seconds": _med([r["cpu_seconds_user_plus_system"] for r in recs]),
            "median_wall_seconds": _med([r["wall_seconds"] for r in recs]),
            "median_stored_shard_mib": _med([r["stored_shard_bytes"] / 2**20 for r in recs]),
        }
        if n_reattrib > 0:
            pre_v2_other_vals = [
                (r.get("requests_body_bytes_by_provider") or {}).get("other", 0) / 2**20
                for r, (_, flag) in zip(recs, norm_pairs)
                if flag
            ]
            entry["median_pre_v2_raw_other_mib"] = _med(pre_v2_other_vals)
            entry["pre_v2_cloudfront_reattribution_note"] = (
                "Pre-v2 ledgers logged NASA Earthdata/ASF CloudFront (*.cloudfront.net) HDF5 byte-range "
                "redirects under 'other'; raw ledger files remain unmodified on disk while "
                "median_requests_body_mib_by_provider folds those pre-v2 Earthdata CloudFront bytes into "
                "nasa_earthdata_asf (native redirect-chain tracking applies from classifier v2 / Wave 3 onward). "
                "median_pre_v2_raw_other_mib reports the raw 'other' median strictly across pre-v2 reattributed sites."
            )
        by_kind[kind] = entry
    return {
        "schema": LEDGER_SCHEMA,
        "n_sites_total": len(sites),
        "n_sites_measured": sum(len(v) for v in measured.values()),
        "by_site_kind": by_kind,
        "unmeasured_sites": unmeasured,
    }

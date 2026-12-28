# `nisar-tessera-sdk` (`v0.4.0`)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25704963-1682d4.svg)](https://doi.org/10.5281/zenodo.25704963)
[![Companion ATBD: EarthArXiv](https://img.shields.io/badge/EarthArXiv_ATBD-10.31223%2FX51N89-1b6b5d.svg)](https://doi.org/10.31223/X51N89)
[![Parent Benchmark: EarthArXiv](https://img.shields.io/badge/EarthArXiv_Benchmark-10.31223%2FX5FV7Q-2a5b8c.svg)](https://doi.org/10.31223/X5FV7Q)

**Standalone Open-Source Python SDK, Byte-Range NASA-ISRO NISAR HDF5 Streamer, Deterministic `NISAR_Stats_12D` + `.geoplugin.json` Producer, and Pretrained `NISAR_Sidecar_32D` Encoder for Frozen `10 m` `TESSERA v2.0` Embeddings**

- **Author:** Amit Kumar (`k.a.m.i.t@protonmail.com`, ORCID [`0009-0002-7329-5412`](https://orcid.org/0009-0002-7329-5412), Independent Researcher)
- **License:** `AGPL-3.0-or-later` (see [LICENSE](LICENSE))
- **Parent 120-Site Benchmark Preprint (EarthArXiv, `CC BY 4.0`):** [`https://doi.org/10.31223/X5FV7Q`](https://doi.org/10.31223/X5FV7Q)
- **Companion ATBD & Level-3 COG Preprint (EarthArXiv, `CC BY 4.0`):** *Streaming NISAR L-Band Radar onto Frozen 10 m TESSERA v2.0 Embeddings: Algorithm Theoretical Basis, Open Python SDK, and Seasonal Level-3 GeoTIFF Specification* — [`https://doi.org/10.31223/X51N89`](https://doi.org/10.31223/X51N89)
- **Zenodo 48-Site Processed Shard Archive (`AGPL-3.0-or-later`):** [`https://doi.org/10.5281/zenodo.25704963`](https://doi.org/10.5281/zenodo.25704963)
- **Parent GeoPlugin Framework (`AGPL-3.0-or-later`):** [`https://github.com/amitportal/geoplugin`](https://github.com/amitportal/geoplugin)
- **Interactive WebAssembly Explorer:** [`https://amitportal.github.io/geoplugin-explorer`](https://amitportal.github.io/geoplugin-explorer)
- **Release Assets (`v0.4.0`):** Prebuilt Python wheel/sdist, pretrained `nisar_sidecar_v040.safetensors` weights (`752,545` params), standalone verification archive, and `SHA256SUMS` on [GitHub Releases](https://github.com/amitportal/nisar-tessera-sdk/releases/tag/v0.4.0)

---

## Overview (`128 + 12`)

Frozen pixel-wise Earth foundation models such as `TESSERA v2.0` (`2B-S` and `2B-L`) give every `10 m` pixel `128` ready-to-use numbers compressed from Sentinel-2 optical and Sentinel-1 C-band (`5.55 cm`) radar. `nisar-tessera-sdk` leaves all `128` frozen host numbers completely untouched and appends `12` deterministic NASA-ISRO `NISAR` L-band (`24.2 cm`) radar summary numbers (`NISAR_Stats_12D`: `128 + 12 = 140` channels) at the integer-snapped `10 m` UTM tile boundary—without backbone retraining, without GPUs, and without downloading `30–50 GB` raw HDF5 granules.

All `10` primary single-sensor hypothesis tests (`H1`: `0/6` confirmed; `H2`: `1/4` confirmed, showing deterministic `NISAR_Stats_12D` beats the `752,545`-parameter `NISAR_Sidecar_32D` neural encoder on CONUS `NOAA USCRN` `5 cm` soil moisture, `0.1061` vs `0.1319 m^3/m^3` mean station RMSE, `11/12` stations, `p_holm = 0.00391`) are published in `Kumar (2026), EarthArXiv 10.31223/X5FV7Q`. This repository provides the clean runnable SDK, `.geoplugin.json` producer bridge, Zenodo offline-replay archive tooling, technical figures (`figures/`), and pretrained `nisar_sidecar_v040.safetensors` weights (`34 B/px` `int8 + fp16` at `0.999987` cosine) accompanying our published EarthArXiv companion preprint (`Kumar, 2026, EarthArXiv 10.31223/X51N89`, *Streaming NISAR L-Band Radar onto Frozen 10 m TESSERA v2.0 Embeddings: Algorithm Theoretical Basis, Open Python SDK, and Seasonal Level-3 GeoTIFF Specification*).

---

## Quickstart

### 1. Install
```bash
pip install -e ".[dev,remote]"
```

### 2. Run Offline Unit Tests & Standalone Lineage Verifier (No NASA Earthdata Account Required)
```bash
pytest -q tests/
python scripts/verify_nisar_sdk_reproducibility.py
```

### 3. Compute `NISAR_Stats_12D` and Emit a Validated `.geoplugin.json` Manifest
```bash
nisar-tessera stats12 \
  --shard-npz /path/to/tile.npz \
  --reference-tiff /path/to/utm10m_reference.tif \
  --out-tif ./NISAR_Stats_12D.tif \
  --emit-geoplugin-manifest ./NISAR_Stats_12D.geoplugin.json
```

Validate the emitted `16`-field `spec_version = "0.1.0"` manifest directly with `geoplugin`:
```bash
geoplugin check-bounds --manifest ./NISAR_Stats_12D.geoplugin.json
```

### 4. Full 48-Site `0.0`-Difference Offline Probe Replay (No NASA Earthdata Account Required)
Download and extract `nisar_tessera_v040_48site_shards.tar.gz` from Zenodo ([`https://doi.org/10.5281/zenodo.25704963`](https://doi.org/10.5281/zenodo.25704963)) into `./zenodo_shards`, then run:
```bash
OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14 MKL_NUM_THREADS=14 PYTHONHASHSEED=99999 \
  python scripts/run_eartharxiv_study.py \
    --wave 3 \
    --shard-root ./zenodo_shards \
    --replay-only-out ./replay_metrics.json \
    --compare-locked-report
```

### 5. Live Single-Granule NASA Earthdata Re-Download Verification (Optional, Requires Earthdata Login)
With `NASA_USER` and `NASA_PASS` in `.env` or environment variables:
```bash
python scripts/verify_live_single_granule_repro.py --site-id F16
```
Verified on tile `F16` (`grid_78.95_15.85`, `EPSG:32644`, `1118 x 1083`): streams `1` `mode 4005` `L2_GCOV` + `1` `L2_GUNW` granule in `46.56 MiB` (`38.82 s`, `1.36` CPU s), reproduces all `10,000` archived pixels with `0.0` `float16` max abs diff, and exports a `19.03 MiB` 12-band Float32 tiled deflate COG validated by `geoplugin check-bounds`.

---

## Repository Layout

- `src/nisar_tessera/`: Clean Python SDK (`constants.py`, `io_nisar.py`, `nisar_2026_streamer.py`, `geotessera_bridge.py`, `tessera_v2_bridge.py`, `sidecar.py`, `sidecar_trainer.py`, `sidecar_catalog.py`, `cost_ledger.py`, `provenance.py`, `governor.py`, `geoplugin_bridge.py`, `cli.py`).
- `analysis/analysis_plan.json`: Immutable Analysis Plan v2 (`SHA-256 = c16fd5c4ffb0b4d56d66bbeac627e8d354d2f4b5e1058d0a9d82196dc1f734c5`).
- `datasets/v0.4.0/eartharxiv_validation_report.json`: Locked 48-site validation report (`62` contrasts: `10` primary + `44` declared secondary + `8` post-hoc; `80/80` converged logistic probes; `max_scalar_abs_diff = 0.0`).
- `models/v0.4.0/`: Pretrained `nisar_sidecar_v040.safetensors` (`752,545` params), config, metrics, and `ssl_checkpoint_provenance_receipt.json`.
- `figures/`: Publication-grade vector PDF and 300-DPI PNG technical figures generated by `scripts/generate_atbd_figures.py`.
- `scripts/`: Study runner (`run_eartharxiv_study.py`), standalone verifier (`verify_nisar_sdk_reproducibility.py`), live NASA single-granule verifier (`verify_live_single_granule_repro.py`), technical figure generator (`generate_atbd_figures.py`), and Zenodo REST API packager/publisher (`publish_zenodo_dataset.py`).
- `tests/`: Fast offline unit tests with synthetic mini-HDF5 `L2_GCOV`/`L2_GUNW`/`L3_SME2` fixtures and `.geoplugin.json` validation.

---

## Citation

If you use this SDK, pretrained weights, or 48-site benchmark archive, please cite the companion ATBD & SDK preprint (`10.31223/X51N89`), the parent 120-site benchmark preprint (`10.31223/X5FV7Q`), and the Zenodo archive (`10.5281/zenodo.25704963`):

```bibtex
@misc{kumar2026nisaratbd,
  author    = {Kumar, Amit},
  title     = {Streaming NISAR L-Band Radar onto Frozen 10 m TESSERA v2.0 Embeddings: Algorithm Theoretical Basis, Open Python SDK, and Seasonal Level-3 GeoTIFF Specification},
  year      = {2026},
  month     = dec,
  publisher = {EarthArXiv},
  doi       = {10.31223/X51N89},
  url       = {https://doi.org/10.31223/X51N89}
}

@misc{kumar2026geoplugin,
  author    = {Kumar, Amit},
  title     = {Attaching Physical and Activity Features to Frozen TESSERA v2.0 Embeddings Without Backbone Retraining: Retrospective Benchmarks and Design Guidelines Across 120 Sites},
  year      = {2026},
  month     = dec,
  publisher = {EarthArXiv},
  doi       = {10.31223/X5FV7Q},
  url       = {https://doi.org/10.31223/X5FV7Q}
}

@misc{kumar2026nisarzenodo,
  author    = {Kumar, Amit},
  title     = {NISAR-TESSERA v0.4.0: 48-Site Real 2026 NASA-ISRO NISAR L-Band SAR + Contemporaneous TESSERA v2.0 Benchmark Shards and Sidecar Weights},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {0.4.0},
  doi       = {10.5281/zenodo.25704963},
  url       = {https://doi.org/10.5281/zenodo.25704963}
}
```

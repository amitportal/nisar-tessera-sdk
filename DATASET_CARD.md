# Dataset Card: Real 2026 NISAR + Contemporaneous 2026 TESSERA v2.0 Benchmark Shards (`v0.4.0`)

- **Schema Version:** `0.4.0-nisar-sidecar-v3`
- **Author:** Amit Kumar (`k.a.m.i.t@protonmail.com`, ORCID `0009-0002-7329-5412`, Independent Researcher)
- **License:** `AGPL-3.0-or-later` (upstream NASA, ESA, NOAA, Radiant Earth, and EC JRC datasets retain their original open public licenses)
- **SDK & Replay Code:** `https://github.com/amitportal/nisar-tessera-sdk`
- **Zenodo Dataset Archive DOI:** `https://doi.org/10.5281/zenodo.25704963` (`10.5281/zenodo.25704963`)
- **Companion ATBD & Level-3 COG Preprint (EarthArXiv, `CC BY 4.0`):** `https://doi.org/10.31223/X51N89` (`10.31223/X51N89`)
- **Parent 120-Site Benchmark Preprint (EarthArXiv, `CC BY 4.0`):** `https://doi.org/10.31223/X5FV7Q` (`10.31223/X5FV7Q`)
- **GeoPlugin Framework & Live Explorer:** `https://github.com/amitportal/geoplugin` · `https://amitportal.github.io/geoplugin-explorer`
- **Locked Summary Report:** `datasets/v0.4.0/eartharxiv_validation_report.json`

## Spatially Separated 48-Site Catalog (`36` India Tiles + `12` CONUS USCRN Stations)

### 1. India Land-Surface Tiles (`36` `0.1-deg` UTM `10 m` Sites Across `19` States)
- **Coverage & Separation:** `36` active sites (`16` train, `4` validation, `16` test sites; `0` failed sites). Minimum pairwise center separation is `0.5385 deg` (~`58 km`).
- **Pixel Pools:** `360,000` sampled pixels total (`10,000` per site). Exactly `252,000` pixels (`7,000` per site) are drawn uniformly from radar-valid pixels (`ssl_uniform_mask == 1`) without consulting any label array. Up to `3,000` supplemental pixels per site (`108,000` total) support Stage-2 evaluation probes only.
- **Real `2026 NISAR` L-Band Radar:** `285` `L2_GCOV` passes (`230` mode `4005` at `10 m` + `55` mode `2005` at `20 m` warped to `10 m`; `235` `DHDH` dual-pol + `50` `QPDH` quad-pol `frequencyA` extracting identical `HHHH`/`HVHV` channels; `87` validated `V1`). Strict `2026` `L2_GUNW` interferograms contribute `144` pairs (`105` dual-endpoint monsoon pairs inside `Jun 1 – Oct 15`; baselines `12–36` days).
- **Contemporaneous `2026 TESSERA v2.0`:** Official SHA-256-pinned `2B-S` and `2B-L` checkpoints run on `ssl_uniform_mask`-gated scenes (`<= 8` cloud-prefiltered annual Sentinel-2 scenes with continuous ESA `PB >= 04.00` BOA offset `max(DN - 1000, 0)`, plus joint `VV & VH` Sentinel-1 RTC).
- **Reference Labels:**
  - `NASA GEDI_L4A_AGB_Density_V3_2508` (`2022–2025`): all `900/900` CMR candidates accounted for (`288` inside the `8/site` cap — `228` processed [`73` with shots, `155` zero-shot, `0` failed] + `60` skipped after pixel quota — and `612` beyond cap). `11,496` footprints aggregate into `11,496` occupied `10 m` cells (`11,486` sampled; Stage-2 probe cohort `4,796` train / `5,224` test; `RH100 = elev_highestreturn - elev_lowestmode`).
  - `ESA WorldCover 2021 v200` and corrected `EC JRC Global Surface Water v1.5 (1984–2024)` (`occurrence_{ew}_{ns}_v1_5_2024.tif`).
  - `AgriFieldNet India (2021–2022)` `label.tif` masks (`1,165` chips indexed, `0` failed; `B = 2` test sites).

### 2. CONUS `NOAA USCRN 2026` Soil-Moisture Stations (`12` Stations Across `11` States)
- **Coverage & Matching:** `12` stations (`0` failed; minimum separation `2.6057 deg`). Across `164` matched unfrozen `5 cm` overpasses (`162` also with `10 cm`), the exact maximum UTC offset is `54.9250 min` (`<= 55.0 min`, preserving `.5Z` GCOV midpoints).
- **Sensor Co-Location:** Every `3x3` (`30 m x 30 m`) station footprint and `200 m L3_SME2` point read centers on authoritative 4-decimal (`~10 m`) NOAA NCEI HOMR coordinates (`WBAN`-verified), correcting `96–607 m` rounding offsets in `CRNH0203` headers. `CRNH0203 UTC_TIME` marks the end of each 60-minute window; matching filters to finite unfrozen `5 cm` rows (`SOIL_TEMP_5 > 1.0 C`), and parsing screens `20 cm` using field 36 (`SOIL_TEMP_20 > 1.0 C`).
- **Two-Stage Annual Radar Stack:** Stations first pass an annual archive check (`>= 500` usable unfrozen `2026` hourly rows). Each station then fetches up to `16` calendar-spaced `2026 GCOV` passes (`170` total: `157` mode `4005` + `13` mode `2005`; `162` `DHDH` + `8` `QPDH`; `79` matched `V1`) for overpass matching and `unlabeled_station_gcov_mean`, uniformly subsampled to `T_MAX_GCOV = 12` tokens/station (`134` total) with the same `15x15` local spatial-anomaly channel as India.
- **Comparators & Receipts:** Each station includes `2026 GUNW` (`48` pairs), pinned `2026 TESSERA v2.0` (`2B-S` and `2B-L`), joint-pol Sentinel-1 RTC (`n = 151` matched-window `<= 6 d` pairs, `median |dt| = 1.959 d`), and strict same-frame `(cycle, track, orbit_dir, frame)` official `200 m NISAR_L3_SME2` (`science/LSAR/SME2/grids/soilMoisture`, 4-bit `0..15` `retrievalQualityFlag`: `70` `bit 0 == 0` pairs across `8` stations; `129` all-finite pairs across `12` stations). Verbatim HOMR, GHCND, and matched `CRNH0203` lines are archived in `uscrn_noaa_source_receipts.json`.

## Offline `0.0`-Difference Replay Without NASA Earthdata Credentials

Extract `nisar_tessera_v040_48site_shards.tar.gz` into a local directory (for example `./zenodo_shards`) and run:

```bash
OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14 MKL_NUM_THREADS=14 PYTHONHASHSEED=99999 \
  python scripts/run_eartharxiv_study.py \
    --wave 3 \
    --shard-root ./zenodo_shards \
    --replay-only-out /tmp/nisar_v040_replay.json \
    --compare-locked-report
```

This replays all `80/80` logistic and Ridge probes and all `62` statistical contrasts directly from the archived `.npz` arrays and verifies `max_scalar_abs_diff == 0.0` against `datasets/v0.4.0/eartharxiv_validation_report.json`.

## Provenance Disclosures & Known Limits

- **Candidate Conservation & Secret Redaction:** Every shard logs untruncated rejections, read errors, deduplicated granules, and unselected candidates conserving `100%` of CMR/STAC query results. `redact_url_secrets` strips OAuth and signed URL parameters. All `48` `.npz` files contain pure numeric arrays (`allow_pickle=False`).
- **Wave-1 vs Wave 2–3 Cached Shard Differences:** Active ingestion enforces fail-closed `GCOV` HDF5 presence receipts (`hdf5_presence_receipts`, `gcov_split_valid`), isolated `scene_gate_mask` COG read windows, strict V3-only GEDI beam validation (`agbd_se >= 0.0`), and `6`-decimal Sentinel-1 offsets. Wave-1 cached India shards predate those receipt fields, used combined read windows (`0` S2 and `0` S1 `read_error` rejections), and truncated `0.5 s` on `97/285` GCOV midpoint strings (integer-DOY India checks are unaffected; all `164` USCRN midpoints preserve exact `.5Z` precision including `116` half-second rows). Cached Wave-1 USCRN tensors store `3`-decimal S1 offsets (`118/164` rows; scene-ID verification confirms the exact same `151` rows inside `<= 6.0 d`).
- **Upstream NOAA File Glitch:** Upstream NOAA `CRNH0203` fixed-width NUL corruption occurred on `AL_Brewton_3_NNE` (1 zeroed `244`-byte record on line 1587), skipped without imputation while all remaining rows passed strict WBAN and coordinate checks.
- **Split-Spectrum Channel 7 Note:** In `v0.4.0`, `NISAR_Stats_12D` channel 7 (`frequencyA - frequencyB` mean) averages over all valid `GCOV` passes, including `0.0`-filled slots where `frequencyB` is masked (`5,393` pixels across `10/16` Wave-2/3 sites carrying `gcov_split_valid`; max `GEDI` `R^2` shift `0.0004` on `2B-L + NISAR_Stats_12D` and `0.0017` across all `GEDI` models). This keeps stored `.npz` features consistent with Wave-1 shards that predate `gcov_split_valid`.
- **WorldCover Support Filter:** WorldCover probes retain only classes with `>= 100` valid training pixels (`8` classes: `10` Tree cover, `20` Shrubland, `30` Grassland, `40` Cropland, `50` Built-up, `60` Bare/sparse vegetation, `80` Permanent water bodies, `95` Mangroves), excluding `914/158,635` monsoon test pixels (`914/159,746` full-year test pixels), all class `90` (Herbaceous wetland).
- **Label Vintage:** `WorldCover 2021`, `JRC GSW v1.5 (1984–2024)`, `AgriFieldNet (2021–2022)`, and `GEDI L4A V3 (2022–2025)` predate `2026` satellite imagery and are disclosed alongside all diagnostic results.

# Model Card: `nisar_sidecar_v040` (`NISAR_Sidecar_32D`) & Zero-Training `NISAR_Stats_12D`

- **Model Release:** `v0.4.0` (`schema_version = 0.4.0-nisar-sidecar-v3`)
- **Author:** Amit Kumar (`k.a.m.i.t@protonmail.com`, ORCID `0009-0002-7329-5412`, Independent Researcher)
- **License:** `AGPL-3.0-or-later`
- **Companion ATBD & Level-3 COG Preprint (EarthArXiv, `CC BY 4.0`):** `https://doi.org/10.31223/X51N89` (`10.31223/X51N89`)
- **Parent 120-Site Benchmark Preprint (EarthArXiv, `CC BY 4.0`):** `https://doi.org/10.31223/X5FV7Q` (`10.31223/X5FV7Q`)
- **Zenodo 48-Site Archive & Weights DOI:** `https://doi.org/10.5281/zenodo.25704963` (`10.5281/zenodo.25704963`)
- **Artifacts:** `models/v0.4.0/nisar_sidecar_v040.safetensors`, `models/v0.4.0/nisar_sidecar_v040_config.json`, `models/v0.4.0/ablation_and_validation_metrics.json`, `models/v0.4.0/ssl_checkpoint_provenance_receipt.json`

## Architecture & Inputs

- **`NISAR_Sidecar_32D` (`NisarSidecarEncoder`):** A `752,545`-parameter (`~0.75M`) inducing-attention temporal encoder with no GRUs (`d_model = 128`, `n_heads = 4`, `n_inducing = 6`, `n_latent_layers = 3`, `ffn_dim = 256`, `dropout = 0.05`). It accepts only `NISAR` L-band inputs `(gcov_seq [B, T, 7], gcov_meta [B, T, 3], gunw_feat [B, 4])` and outputs a unit-norm `32-D` Matryoshka `(8, 16, 32)` vector with zero Sentinel-2 or Sentinel-1 inputs. Quantized as `32 int8 + 1 fp16 scale` (`34` bytes/pixel = `25.76%` of an official `132`-byte `TESSERA v2.0` pixel, or `26.15%` of a `130`-byte `fp16`-scale tile), round-trip cosine similarity across `n = 159,746` test pixels averages `0.999987` (`p01 = 0.999976`, `min = 0.999953`).
- **`NISAR_Stats_12D` (`compute_nisar_summary_stats_12d`):** A zero-training `12-D` physical summary computed directly from real `2026` `NISAR_L2_GCOV` backscatter (`4005` and `2005` modes; `DHDH` and `QPDH` passes) and strict `2026` `NISAR_L2_GUNW` coherence (`12–36`-day baselines), exportable with a `16`-field `.geoplugin.json` manifest (`class_1_fine_surface`, `metric_preserving`, `native_support_radius_m = 20.0`, validity channel `11`).

## Zero-Label Self-Supervised Training (Stage 1)

- **Label-Blind Pool & Scene Gate:** Training uses only uniform radar-valid pixels (`ssl_uniform_mask == 1`, `>= 5` valid `GCOV` passes, drawn with an independent SHA-256 seed and zero label access). Wave 3 covers `112,000` uniform train pixels (`16` train sites) and `28,000` validation pixels (`4` validation sites), with minimum site separation `0.5385 deg`.
- **Leakage-Free Pretext & Fail-Closed Guard:** Masked-pass reconstruction (`25%` held-out passes) zeroes `gunw_feat`. Split-view Barlow Twins and VICReg partition unique calendar DOYs (`1..366`) first into disjoint sets before assigning `GCOV` passes and 4-endpoint `GUNW` pairs. Cross-modal InfoNCE aligns toward frozen `2026 TESSERA v2.0 2B-L` as an external target only. Active training fails closed on any non-finite loss (`nonfinite_batches_skipped == 0`).
- **Checkpoint Promotion & Provenance:** Wave-3 warm-start continuation did not improve validation Barlow-Twins loss (`promoted = false`; rejected Wave-3 candidate best `0.69619` at epoch `1`, `val_masked_pass_recon = 0.06836`), so incumbent restore kept the Wave-1 checkpoint trained on `8` train sites (`56,000` uniform pixels, `effective_val_barlow_twins = 0.62697` on Wave-3 validation sites). `models/v0.4.0/ssl_checkpoint_provenance_receipt.json` cryptographically binds the checkpoint (`SHA-256 = 83717280c0a8...`) to `sidecar.py` (`734add708a58...`) and the AST SSL training functions in `sidecar_trainer.py` (`ssl_training_code_sha256 = 3994acd860b0...`).

## Recommended Default & Empirical Failure Mechanism

- **Recommended Low-Cost Default (`NISAR_Stats_12D`):** As reported in `Kumar (2026), EarthArXiv 10.31223/X5FV7Q`, `NISAR_Sidecar_32D` won `0/4` planned `H2` contrasts while zero-training `NISAR_Stats_12D` beat `NISAR_Sidecar_32D` on CONUS `USCRN` `5 cm` soil moisture (`0.1061` vs `0.1319 m^3/m^3` mean station RMSE, `11/12` stations, `p_holm = 0.00391`).
- **Why Unit-Sphere Contrastive SSL Degrades Soil-Moisture Retrieval:** Projecting radar embeddings onto the unit hypersphere (`||z||_2 = 1`) preserves angular land-cover separation under monsoon clouds (`0-S2` pooled Macro-F1 `0.2810 -> 0.3801`, `JRC v1.5` `0.7144 -> 0.7323`) while discarding absolute decibel backscatter amplitude (`sigma0_HH`/`sigma0_HV`) that governs topsoil dielectric response, compounded by biome shift from India SSL pretraining to CONUS stations.
- **Quantization Fidelity:** Round-trip `int8 + fp16 scale` (`34 B/px`) closely preserves downstream linear probe metrics (`GEDI AGBD R^2 -0.0285 -> -0.0285`, `RH100 0.0037 -> 0.0036`, `JRC 0.7323 -> 0.7320`). Because zero-training `NISAR_Stats_12D` preserves physical decibel scale, requires zero GPU training, and avoids cross-biome overfitting, it is the recommended operational Level-3 default.

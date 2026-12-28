# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact electromagnetic frequency, wavelength, and representation constants for NISAR-TESSERA.

All radar wavelengths are derived from vacuum speed of light c = 299,792,458 m/s
and verified mission / HDF5 granule center frequencies:
- ESA Sentinel-1 C-SAR: 5.405 GHz -> 5.5466 cm
- ISRO NISAR S-SAR (Joint Mode 3700): 3.200 GHz -> 9.3685 cm
- NASA JPL NISAR L-SAR (Nominal): 1.2575 GHz -> 23.8404 cm
- NASA JPL NISAR L-SAR frequencyA (40 MHz science band): 1.2390 GHz -> 24.1963 cm
- NASA JPL NISAR L-SAR frequencyB (5 MHz split-spectrum band): 1.2935 GHz -> 23.1768 cm
"""

from __future__ import annotations

SPEED_OF_LIGHT_MPS: float = 299_792_458.0


def freq_ghz_to_wavelength_cm(freq_ghz: float) -> float:
    """Convert microwave carrier frequency in GHz to vacuum wavelength in centimeters."""
    if freq_ghz <= 0.0:
        raise ValueError(f"Frequency must be positive, got {freq_ghz}")
    return (SPEED_OF_LIGHT_MPS / (freq_ghz * 1.0e9)) * 100.0


def wavelength_cm_to_freq_ghz(wavelength_cm: float) -> float:
    """Convert vacuum wavelength in centimeters to microwave carrier frequency in GHz."""
    if wavelength_cm <= 0.0:
        raise ValueError(f"Wavelength must be positive, got {wavelength_cm}")
    return (SPEED_OF_LIGHT_MPS / (wavelength_cm * 1.0e-2)) / 1.0e9


# ESA Sentinel-1 C-Band SAR (used in TESSERA v1/v2 alongside Sentinel-2 MSI)
SENTINEL1_CSAR_FREQ_GHZ: float = 5.405
SENTINEL1_CSAR_WAVELENGTH_CM: float = freq_ghz_to_wavelength_cm(SENTINEL1_CSAR_FREQ_GHZ)

# ISRO NISAR S-Band SAR (regional India/Himalayas/cryosphere/cal-val duty cycle)
NISAR_SSAR_FREQ_GHZ: float = 3.200
NISAR_SSAR_WAVELENGTH_CM: float = freq_ghz_to_wavelength_cm(NISAR_SSAR_FREQ_GHZ)

# NASA JPL NISAR L-Band SAR (global 12-day repeat land/ice coverage)
NISAR_LSAR_NOMINAL_FREQ_GHZ: float = 1.2575
NISAR_LSAR_NOMINAL_WAVELENGTH_CM: float = freq_ghz_to_wavelength_cm(NISAR_LSAR_NOMINAL_FREQ_GHZ)

# Measured split-spectrum science sub-bands from operational NISAR L2_GCOV / L3_SME2 HDF5 granules
NISAR_LSAR_FREQA_GHZ: float = 1.2390
NISAR_LSAR_FREQA_WAVELENGTH_CM: float = freq_ghz_to_wavelength_cm(NISAR_LSAR_FREQA_GHZ)
NISAR_LSAR_FREQB_GHZ: float = 1.2935
NISAR_LSAR_FREQB_WAVELENGTH_CM: float = freq_ghz_to_wavelength_cm(NISAR_LSAR_FREQB_GHZ)

# Nominal NISAR SweepSAR incidence angle (degrees; left-looking 33-47 deg swath, ~41.2 deg center)
NISAR_NOMINAL_INCIDENCE_DEG: float = 41.2
NISAR_NOMINAL_SEC_INCIDENCE: float = 1.3292

# Matryoshka nested representation prefixes compatible with TESSERA v2 scaling rules
MATRYOSHKA_DIMS: tuple[int, ...] = (16, 32, 64, 128)


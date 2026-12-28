# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spatially Separated 48-Site Catalog (`36` India Real-NISAR Tiles + `12` Global NOAA USCRN 2026 Stations).

Author: Amit Kumar <k.a.m.i.t@protonmail.com>

All 48 sites were live-verified against NASA CMR (2026 ``NISAR_L2_GCOV_V1`` + ``PROVISIONAL_V1``,
2026 ``NISAR_L2_GUNW_PROVISIONAL_V1``, and ``GEDI_L4A_AGB_Density_V3_2508``) and NOAA USCRN 2026.
Every pair of Indian tiles maintains >= 0.50 deg (~55 km) center separation (zero adjacent tiles);
every pair of CONUS USCRN stations maintains >= 1.20 deg (~130 km) separation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class IndiaSiteSpec:
    site_id: str
    tile_name: str
    lon: float
    lat: float
    stratum: str  # "forest" | "crop" | "wetland_disturbance"
    state: str
    region_label: str
    split: str  # "train" | "val" | "test"
    wave: int   # 1, 2, or 3

    @property
    def bbox_wgs84(self) -> tuple[float, float, float, float]:
        return (
            round(self.lon - 0.05, 4),
            round(self.lat - 0.05, 4),
            round(self.lon + 0.05, 4),
            round(self.lat + 0.05, 4),
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "bbox_wgs84": list(self.bbox_wgs84)}


@dataclass(frozen=True)
class UscrnSiteSpec:
    station_slug: str
    state: str
    climate_regime: str
    lon: float
    lat: float
    wave: int  # 1, 2, or 3
    wban: str = ""
    ghcnd_id: str = ""
    coord_source: str = "NOAA_NCEI_HOMR_DDdddd"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _i(sid: str, lon: float, lat: float, stratum: str, state: str, region: str, split: str, wave: int) -> IndiaSiteSpec:
    return IndiaSiteSpec(
        site_id=sid,
        tile_name=f"grid_{lon:.2f}_{lat:.2f}",
        lon=lon,
        lat=lat,
        stratum=stratum,
        state=state,
        region_label=region,
        split=split,
        wave=wave,
    )


# 36 live-verified spatially separated (>= 0.50 deg pairwise) Indian 0.1 deg tiles:
# Wave 1: 20 tiles (8 train, 2 val, 10 test clusters -> B = 10 >= 8 confirmatory right away!)
# Wave 2: +8 tiles -> 28 total (12 train, 3 val, 13 test clusters)
# Wave 3: +8 tiles -> 36 total (16 train, 4 val, 16 test clusters)
INDIA_36_SITES: tuple[IndiaSiteSpec, ...] = (
    # ================= WAVE 1 (20 tiles: 8 train, 2 val, 10 test clusters) =================
    # Forest / GEDI L4A V3 (4 train, 1 val, 5 test)
    _i("F01", 76.25, 11.65, "forest", "Kerala", "Wayanad Western Ghats", "train", 1),
    _i("F05", 80.55, 22.35, "forest", "Madhya Pradesh", "Kanha Sal Highlands", "train", 1),
    _i("F07", 86.35, 21.85, "forest", "Odisha", "Similipal Moist Deciduous", "train", 1),
    _i("F10", 90.55, 25.45, "forest", "Meghalaya", "Garo Hills Subtropical", "train", 1),
    _i("F06", 77.15, 21.45, "forest", "Maharashtra", "Melghat Satpura Teak", "val", 1),
    _i("F02", 75.65, 12.35, "forest", "Karnataka", "Kodagu Evergreen Forest", "test", 1),
    _i("F08", 81.85, 18.85, "forest", "Chhattisgarh", "Bastar Dense Sal", "test", 1),
    _i("F09", 93.35, 26.65, "forest", "Assam", "Kaziranga Floodplain Forest", "test", 1),
    _i("F11", 78.85, 29.55, "forest", "Uttarakhand", "Corbett Himalayan Foothills", "test", 1),
    _i("F13", 88.85, 21.95, "forest", "West Bengal", "Sundarbans Tidal Mangrove", "test", 1),
    # Monsoon Cropland / AgriFieldNet & IndiaSAT (3 train, 1 val, 2 test)
    _i("C01", 82.35, 27.15, "crop", "Uttar Pradesh", "Gonda-Shravasti AgriFieldNet", "train", 1),
    _i("C03", 87.75, 25.65, "crop", "Bihar", "Purnia-Kishanganj AgriFieldNet", "train", 1),
    _i("C05", 76.35, 25.25, "crop", "Rajasthan", "Kota AgriFieldNet", "train", 1),
    _i("C07", 75.85, 30.85, "crop", "Punjab", "Ludhiana Rice-Wheat Belt", "val", 1),
    _i("C02", 81.45, 27.45, "crop", "Uttar Pradesh", "Bahraich AgriFieldNet", "test", 1),
    _i("C04", 83.55, 19.35, "crop", "Odisha", "Rayagada AgriFieldNet", "test", 1),
    # Wetland & Anthropogenic Disturbance Landscapes (1 train, 3 test)
    _i("M01", 85.35, 21.95, "wetland_disturbance", "Odisha", "Keonjhar Mining-Forest Mosaic", "train", 1),
    _i("W01", 85.35, 19.75, "wetland_disturbance", "Odisha", "Chilika Lagoon & Marshes", "test", 1),
    _i("W02", 76.35, 9.65, "wetland_disturbance", "Kerala", "Vembanad Backwater Wetland", "test", 1),
    _i("M02", 86.35, 23.75, "wetland_disturbance", "Jharkhand", "Jharia Coalfield Disturbance", "test", 1),
    # ================= WAVE 2 (+8 tiles -> 28 total: 12 train, 3 val, 13 test) =================
    _i("F03", 74.65, 14.85, "forest", "Karnataka", "Uttara Kannada Forest", "train", 2),
    _i("F12", 89.55, 26.65, "forest", "West Bengal", "Buxa Dooars Sub-Himalayan", "val", 2),
    _i("F15", 81.55, 17.45, "forest", "Andhra Pradesh", "Papikonda Eastern Ghats", "test", 2),
    _i("C06", 76.75, 24.65, "crop", "Rajasthan", "Jhalawar AgriFieldNet", "train", 2),
    _i("C08", 73.85, 18.55, "crop", "Maharashtra", "Pune-Western Deccan Crop", "train", 2),
    _i("C09", 78.35, 17.45, "crop", "Telangana", "Hyderabad Peri-Urban Crop", "test", 2),
    _i("W03", 85.95, 24.55, "wetland_disturbance", "Bihar", "Kiul-Jamui Alluvial Basin", "train", 2),
    _i("M04", 76.45, 15.15, "wetland_disturbance", "Karnataka", "Bellary Iron-Ore Belt", "test", 2),
    # ================= WAVE 3 (+8 tiles -> 36 total: 16 train, 4 val, 16 test) =================
    _i("F04", 76.75, 11.45, "forest", "Tamil Nadu", "Nilgiris Montane Shola", "train", 3),
    _i("F14", 86.85, 20.75, "forest", "Odisha", "Bhitarkanika Mangrove", "train", 3),
    _i("F16", 78.95, 15.85, "forest", "Andhra Pradesh", "Nallamala Dry Deciduous", "test", 3),
    _i("C10", 80.15, 17.25, "crop", "Telangana", "Khammam Cotton-Paddy", "train", 3),
    _i("C11", 82.95, 25.25, "crop", "Uttar Pradesh", "Varanasi Gangetic Plain", "val", 3),
    _i("C12", 78.45, 28.15, "crop", "Uttar Pradesh", "Bulandshahr Western UP", "test", 3),
    _i("M05", 95.75, 27.25, "wetland_disturbance", "Assam", "Upper Assam Forest-Disturbance", "train", 3),
    _i("W04", 93.85, 24.55, "wetland_disturbance", "Manipur", "Loktak Floating Phumdi", "test", 3),
)

# 12 live-verified CONUS NOAA USCRN 2026 calibration stations (100% DHDH/QPDH NISAR_L2_GCOV_V1, >= 1.2 deg apart!)
# Coordinates are authoritative 4-decimal (DDdddd, ~10 m) NOAA NCEI HOMR sensor locations (NOT 2-decimal rounded CRNH0203 headers).
# Wave 1: 8 stations -> B = 8 LOSO confirmatory clusters right away; Wave 2: +2 -> 10; Wave 3: +2 -> 12
GLOBAL_12_USCRN_SITES: tuple[UscrnSiteSpec, ...] = (
    # Wave 1 (8 stations across 8 states & 6 climate regimes)
    UscrnSiteSpec("AZ_Elgin_5_S", "Arizona", "semiarid_grassland", -110.5087, 31.5907, 1, wban="53132", ghcnd_id="USW00053132"),
    UscrnSiteSpec("CA_Fallbrook_5_NE", "California", "mediterranean_chaparral", -117.1904, 33.4392, 1, wban="53151", ghcnd_id="USW00053151"),
    UscrnSiteSpec("CO_Cortez_8_SE", "Colorado", "arid_plateau_steppe", -108.5035, 37.2553, 1, wban="03061", ghcnd_id="USW00003061"),
    UscrnSiteSpec("KS_Manhattan_6_SSW", "Kansas", "tallgrass_prairie", -96.6098, 39.1027, 1, wban="53974", ghcnd_id="USW00053974"),
    UscrnSiteSpec("IA_Des_Moines_17_E", "Iowa", "cornbelt_cropland", -93.2855, 41.5562, 1, wban="54902", ghcnd_id="USW00054902"),
    UscrnSiteSpec("GA_Newton_11_SW", "Georgia", "humid_subtropical_cropland", -84.4465, 31.1923, 1, wban="63829", ghcnd_id="USW00063829"),
    UscrnSiteSpec("LA_Monroe_26_N", "Louisiana", "alluvial_humid_plain", -92.1165, 32.8833, 1, wban="53961", ghcnd_id="USW00053961"),
    UscrnSiteSpec("FL_Titusville_7_E", "Florida", "subtropical_coastal_wetland", -80.6929, 28.6159, 1, wban="92821", ghcnd_id="USW00092821"),
    # Wave 2 (+2 stations)
    UscrnSiteSpec("AL_Brewton_3_NNE", "Alabama", "humid_subtropical_forest", -87.0518, 31.1449, 2, wban="63899", ghcnd_id="USW00063899"),
    UscrnSiteSpec("KS_Oakley_19_SSW", "Kansas", "high_plains_cropland", -100.9627, 38.8701, 2, wban="03067", ghcnd_id="USW00003067"),
    # Wave 3 (+2 stations)
    UscrnSiteSpec("IL_Champaign_9_SW", "Illinois", "midwest_rowcrop", -88.3729, 40.0528, 3, wban="54808", ghcnd_id="USW00054808"),
    UscrnSiteSpec("ID_Murphy_10_W", "Idaho", "arid_shrubland", -116.7505, 43.2044, 3, wban="04127", ghcnd_id="USW00004127"),
)


def get_wave_india_sites(max_wave: int) -> list[IndiaSiteSpec]:
    return [s for s in INDIA_36_SITES if s.wave <= max_wave]


def get_wave_uscrn_sites(max_wave: int) -> list[UscrnSiteSpec]:
    return [s for s in GLOBAL_12_USCRN_SITES if s.wave <= max_wave]


def validate_catalog_disjointness(
    india_sites: tuple[IndiaSiteSpec, ...] = INDIA_36_SITES,
    uscrn_sites: tuple[UscrnSiteSpec, ...] = GLOBAL_12_USCRN_SITES,
    min_india_deg: float = 0.50,
    min_uscrn_deg: float = 1.20,
) -> dict[str, Any]:
    min_in = float("inf")
    in_viol: list[str] = []
    for i in range(len(india_sites)):
        for j in range(i + 1, len(india_sites)):
            a, b = india_sites[i], india_sites[j]
            d = math.hypot(a.lon - b.lon, a.lat - b.lat)
            if d < min_in:
                min_in = d
            if d < min_india_deg:
                in_viol.append(f"{a.site_id}-{b.site_id}:{d:.4f}")

    min_us = float("inf")
    us_viol: list[str] = []
    for i in range(len(uscrn_sites)):
        for j in range(i + 1, len(uscrn_sites)):
            a, b = uscrn_sites[i], uscrn_sites[j]
            d = math.hypot(a.lon - b.lon, a.lat - b.lat)
            if d < min_us:
                min_us = d
            if d < min_uscrn_deg:
                us_viol.append(f"{a.station_slug}-{b.station_slug}:{d:.4f}")

    return {
        "valid": (len(in_viol) == 0 and len(us_viol) == 0),
        "total_sites": len(india_sites) + len(uscrn_sites),
        "india_total_sites": len(india_sites),
        "india_wave1_splits": {s: sum(1 for t in india_sites if t.wave == 1 and t.split == s) for s in ("train", "val", "test")},
        "india_full_splits": {s: sum(1 for t in india_sites if t.split == s) for s in ("train", "val", "test")},
        "india_states": len({t.state for t in india_sites}),
        "india_min_pairwise_deg": round(min_in, 4),
        "india_violations": in_viol,
        "uscrn_total_stations": len(uscrn_sites),
        "uscrn_wave1_stations": sum(1 for s in uscrn_sites if s.wave == 1),
        "uscrn_states": len({s.state for s in uscrn_sites}),
        "uscrn_min_pairwise_deg": round(min_us, 4),
        "uscrn_violations": us_viol,
    }

"""Multi-Source Archaeological & Palaeoenvironmental Enrichment Engine.

Integrates six open-licensed UK datasets into compact static client-side & offline Android indices:
  1. British Archaeological Radiocarbon (`14C`) Database (`p3k14c 2025.07`, MIT/CC0) calibrated
     via Reimer et al. (2020) IntCal20 Bayesian 95.4% (2-sigma) posterior intervals.
  2. WWII & 20th-Century Military Defence Confounders (`HE_AIM_data` OGL v3.0 + OSM ODbL).
  3. Historic England Aerial Investigation & Mapping (`HE_AIM_data`, OGL v3.0) unscheduled
     Prehistoric & Roman cropmarks/earthworks linked to NRHE (`HE_UID`) and County HER (`HER_NO`).
  4. Portable Antiquities Scheme (`PAS`) & British Museum National Bronze Age Index (`BAI`)
     `1 km` findspot grid + 296-district Iron Age/Roman coin & detectorist survey-intensity baseline.
  5. Ordnance Survey `OS Open Rivers` watercourse proximity + British Geological Survey (`BGS`)
     Superficial Quaternary deposits (`alluvial_or_peat_masked`, `river_terrace_gravel`, etc.).
  6. Historic England Archaeological Investigation, Geophysics & Scientific Dating Reports
     (`Historic_England_Research_Spatial_Reports`, OGL v3.0, OASIS-linked RRS archive).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTCAL20_PATH = REPO_ROOT / "data" / "external_sources" / "intcal20.14c"

# Embedded Reimer et al. (2020) IntCal20 reference knots (cal BP = 1950 - cal_yr_AD, c14_bp, sigma)
# Used automatically if `data/external_sources/intcal20.14c` has not been downloaded yet.
_FALLBACK_INTCAL20_KNOTS: List[Tuple[float, float, float]] = [
    (0.0, 102.0, 11.0),
    (250.0, 200.0, 11.0),
    (500.0, 441.0, 11.0),
    (750.0, 845.0, 11.0),
    (1000.0, 1088.0, 11.0),
    (1250.0, 1294.0, 11.0),
    (1450.0, 1554.0, 11.0),
    (1550.0, 1656.0, 11.0),
    (1650.0, 1742.0, 11.0),
    (1750.0, 1824.0, 11.0),
    (2000.0, 2036.0, 11.0),
    (2250.0, 2215.0, 12.0),
    (2500.0, 2450.0, 12.0),
    (2750.0, 2576.0, 12.0),
    (3000.0, 2876.0, 12.0),
    (3250.0, 3051.0, 12.0),
    (3500.0, 3285.0, 12.0),
    (3750.0, 3482.0, 12.0),
    (4000.0, 3668.0, 12.0),
    (4250.0, 3845.0, 12.0),
    (4400.0, 3951.0, 12.0),
    (4500.0, 4020.0, 12.0),
    (4750.0, 4195.0, 13.0),
    (5000.0, 4408.0, 13.0),
    (5250.0, 4532.0, 13.0),
    (5500.0, 4755.0, 13.0),
    (5750.0, 5015.0, 14.0),
    (6000.0, 5243.0, 14.0),
    (6500.0, 5704.0, 15.0),
    (7000.0, 6125.0, 16.0),
    (8000.0, 7180.0, 18.0),
    (9000.0, 8085.0, 20.0),
    (10000.0, 8885.0, 22.0),
    (11000.0, 9640.0, 24.0),
    (12000.0, 10255.0, 26.0),
]

_CACHED_CURVE: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None


def _load_intcal20_arrays(curve_path: Path = DEFAULT_INTCAL20_PATH) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _CACHED_CURVE
    if _CACHED_CURVE is not None:
        return _CACHED_CURVE

    rows: List[Tuple[float, float, float]] = []
    if curve_path.exists():
        for raw in curve_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) >= 3:
                try:
                    cal_bp = float(parts[0])
                    c14_bp = float(parts[1])
                    sig = float(parts[2])
                    if 0.0 <= cal_bp <= 25000.0:
                        rows.append((cal_bp, c14_bp, sig))
                except ValueError:
                    continue

    if len(rows) < 20:
        # Interpolate embedded knots onto a 5-year grid
        knots = sorted(_FALLBACK_INTCAL20_KNOTS, key=lambda t: t[0])
        grid_bp = np.arange(0.0, 12005.0, 5.0, dtype=np.float64)
        k_cal = np.array([t[0] for t in knots], dtype=np.float64)
        k_c14 = np.array([t[1] for t in knots], dtype=np.float64)
        k_sig = np.array([t[2] for t in knots], dtype=np.float64)
        _CACHED_CURVE = (
            grid_bp,
            np.interp(grid_bp, k_cal, k_c14),
            np.interp(grid_bp, k_cal, k_sig),
        )
        return _CACHED_CURVE

    rows.sort(key=lambda t: t[0])
    cal_bp_arr = np.array([t[0] for t in rows], dtype=np.float64)
    c14_arr = np.array([t[1] for t in rows], dtype=np.float64)
    sig_arr = np.array([t[2] for t in rows], dtype=np.float64)
    _CACHED_CURVE = (cal_bp_arr, c14_arr, sig_arr)
    return _CACHED_CURVE


def format_cal_year_bc_ad(yr: int) -> str:
    if yr <= 0:
        return f"{1 - yr if yr == 0 else abs(yr)} cal BC"
    return f"cal AD {yr}"


def calibrate_c14_bp_intcal20(
    c14_age_bp: float,
    c14_err: float,
    curve_path: Path = DEFAULT_INTCAL20_PATH,
) -> Dict[str, Any]:
    """Calibrate an uncalibrated radiocarbon age (`BP ± sigma`) via IntCal20 95.4% posterior interval.

    Astronomical / archaeological calendar convention: negative integer = BC (`-2450` -> `2450 cal BC`),
    positive integer = AD (`410` -> `cal AD 410`).
    """
    bp = float(c14_age_bp)
    err = max(float(c14_err), 8.0)
    cal_bp, curve_mu, curve_sig = _load_intcal20_arrays(curve_path)

    tot_var = (err * err) + (curve_sig * curve_sig)
    z2 = ((bp - curve_mu) ** 2) / np.maximum(tot_var, 1.0)
    # Integrate with grid spacing weights (IntCal20 switches from 1-yr to 5-yr / 10-yr spacing at depth)
    d_cal = np.gradient(cal_bp)
    log_w = -0.5 * z2 - 0.5 * np.log(np.maximum(tot_var, 1.0))
    log_w -= np.max(log_w)
    weights = np.exp(log_w) * np.maximum(d_cal, 1.0)
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-30:
        approx_yr = int(round(1950.0 - bp * 1.12))
        s_yr = approx_yr - int(round(2.0 * err))
        e_yr = approx_yr + int(round(2.0 * err))
    else:
        cdf = np.cumsum(weights) / w_sum
        # cal_bp increases into the past -> high cal_bp (97.7%) is older calendar start year
        older_bp = float(np.interp(0.97725, cdf, cal_bp))
        younger_bp = float(np.interp(0.02275, cdf, cal_bp))
        med_bp = float(np.interp(0.50, cdf, cal_bp))
        s_yr = int(round(1950.0 - older_bp))
        e_yr = int(round(1950.0 - younger_bp))
        approx_yr = int(round(1950.0 - med_bp))

    if s_yr == 0:
        s_yr = -1
    if e_yr == 0:
        e_yr = 1

    if s_yr < 0 and e_yr < 0:
        lbl = f"{abs(s_yr)}–{abs(e_yr)} cal BC"
    elif s_yr > 0 and e_yr > 0:
        lbl = f"cal AD {s_yr}–{e_yr}"
    else:
        lbl = f"{abs(s_yr)} cal BC – cal AD {e_yr}"

    return {
        "c14_age_bp": int(round(bp)),
        "c14_err": int(round(err)),
        "cal_start_yr": s_yr,
        "cal_end_yr": e_yr,
        "cal_median_yr": approx_yr,
        "label": lbl,
    }


SUPERFICIAL_REGIMES: List[str] = [
    "exposed_bedrock",
    "river_terrace_gravel",
    "alluvial_or_peat_masked",
    "aeolian_blown_sand",
    "glacial_till_or_head",
]

SUPERFICIAL_REGIME_LABELS: Dict[str, str] = {
    "exposed_bedrock": "Thin Soil / Unmasked Bedrock",
    "river_terrace_gravel": "Pleistocene River Terrace / Gravel",
    "alluvial_or_peat_masked": "Holocene Alluvium / Peat Masking",
    "aeolian_blown_sand": "Aeolian Blown Sand / Dune Masking",
    "glacial_till_or_head": "Glacial Till / Periglacial Head",
}


def classify_superficial_taphonomy(
    superficial_desc: str,
    dist_water_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify Quaternary superficial deposit taphonomy & prehistoric horizon burial risk."""
    raw = str(superficial_desc or "").strip()
    up = raw.upper()

    if not up or up in ("NONE", "BEDROCK", "UNMAPPED"):
        return {
            "regime_code": "exposed_bedrock",
            "regime_idx": 0,
            "regime_label": SUPERFICIAL_REGIME_LABELS["exposed_bedrock"],
            "burial_hazard": False,
            "summary": "No thick Quaternary superficial cover mapped; earthworks/cropmarks express directly on bedrock soil.",
        }

    if any(k in up for k in ("ALLUVIUM", "TIDAL FLAT", "SALT MARSH", "LACUSTRINE")):
        return {
            "regime_code": "alluvial_or_peat_masked",
            "regime_idx": 2,
            "regime_label": SUPERFICIAL_REGIME_LABELS["alluvial_or_peat_masked"],
            "burial_hazard": True,
            "summary": "Holocene floodplain/estuarine alluvium can bury Neolithic–Roman land surfaces beneath LiDAR bare-earth & cropmark rooting depth.",
        }

    if "PEAT" in up:
        return {
            "regime_code": "alluvial_or_peat_masked",
            "regime_idx": 2,
            "regime_label": SUPERFICIAL_REGIME_LABELS["alluvial_or_peat_masked"],
            "burial_hazard": True,
            "summary": "Holocene blanket/fen peat growth masks underlying prehistoric land surfaces unless eroded or cut.",
        }

    if any(k in up for k in ("RIVER TERRACE", "GLACIOFLUVIAL", "SUBALLUVIAL", "SAND AND GRAVEL")):
        return {
            "regime_code": "river_terrace_gravel",
            "regime_idx": 1,
            "regime_label": SUPERFICIAL_REGIME_LABELS["river_terrace_gravel"],
            "burial_hazard": False,
            "summary": "Free-draining gravel terrace above active floodplain — prime prehistoric ceremonial/settlement corridor with high cropmark responsiveness.",
        }

    if any(k in up for k in ("BLOWN SAND", "AEOLIAN", "DUNE")):
        return {
            "regime_code": "aeolian_blown_sand",
            "regime_idx": 3,
            "regime_label": SUPERFICIAL_REGIME_LABELS["aeolian_blown_sand"],
            "burial_hazard": True,
            "summary": "Mobile blown sand / coastal dunes can seal or intermittently expose prehistoric occupation horizons.",
        }

    return {
        "regime_code": "glacial_till_or_head",
        "regime_idx": 4,
        "regime_label": SUPERFICIAL_REGIME_LABELS["glacial_till_or_head"],
        "burial_hazard": False,
        "summary": f"Pleistocene superficial drift ({raw.title()}); moisture-retentive clay/till may mute parched summer cropmarks.",
    }


_OS_GRID_OFFSETS: Dict[str, Tuple[int, int]] = {
    "SV": (0, 0), "SW": (1, 0), "SX": (2, 0), "SY": (3, 0), "SZ": (4, 0), "TV": (5, 0), "TW": (6, 0),
    "SQ": (0, 1), "SR": (1, 1), "SS": (2, 1), "ST": (3, 1), "SU": (4, 1), "TQ": (5, 1), "TR": (6, 1),
    "SL": (0, 2), "SM": (1, 2), "SN": (2, 2), "SO": (3, 2), "SP": (4, 2), "TL": (5, 2), "TM": (6, 2),
    "SF": (0, 3), "SG": (1, 3), "SH": (2, 3), "SJ": (3, 3), "SK": (4, 3), "TF": (5, 3), "TG": (6, 3),
    "SA": (0, 4), "SB": (1, 4), "SC": (2, 4), "SD": (3, 4), "SE": (4, 4), "TA": (5, 4), "TB": (6, 4),
    "NV": (0, 5), "NW": (1, 5), "NX": (2, 5), "NY": (3, 5), "NZ": (4, 5), "OV": (5, 5), "OW": (6, 5),
    "NQ": (0, 6), "NR": (1, 6), "NS": (2, 6), "NT": (3, 6), "NU": (4, 6), "OQ": (5, 6), "OR": (6, 6),
}


def parse_os_grid_ref_to_bng(ngr: str) -> Optional[Tuple[float, float]]:
    """Parse 4-, 6-, 8-, or 10-figure OS Grid Reference (e.g. 'SU 12 42' or 'SK07252550') to BNG center `(E, N)`."""
    if not ngr:
        return None
    m = re.match(r"^\s*([A-Za-z]{2})\s*([0-9\s]+?)(?:[;\(,].*)?$", str(ngr))
    if not m:
        return None
    prefix = m.group(1).upper()
    if prefix not in _OS_GRID_OFFSETS:
        return None
    digits = re.sub(r"\s+", "", m.group(2))
    if len(digits) < 4 or len(digits) % 2 != 0 or len(digits) > 10:
        return None
    half = len(digits) // 2
    scale = 10 ** (5 - half)
    ox, oy = _OS_GRID_OFFSETS[prefix]
    e = ox * 100000.0 + int(digits[:half]) * scale + 0.5 * scale
    n = oy * 100000.0 + int(digits[half:]) * scale + 0.5 * scale
    return (e, n)
